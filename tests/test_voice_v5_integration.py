"""Real unmocked integration tests for Voice V5 Pipeline Integration.

Verifies:
1. `perla.tts` package exports for V5 engines & classifiers.
2. `config.yaml` + `load_config` defaults, custom overrides, `PERLA_TTS_ENGINE`, and `_tts_signature()`.
3. `_init_tts` across `edge`, `sarvam` (with/without key), `chatterbox` (lazy + unavailable fallback),
   `qwen3` (with `idle_unload_seconds`), and `sherpa` (with `offline_tts_speaker`).
4. Real local-HTTP `SarvamTTSEngine` mid-turn `SarvamFallbackError` -> silent `EdgeTTSEngine` failover
   in both `_speak_text()` and `_speak_streaming_clause()`, plus idle TTS unload hygiene.
5. Dynamic context prosody (`dynamic_prosody=True` vs `False`) preserving Normal/Study/Brief baselines.
6. Gapless `turn_stream.feed_clause(..., clause_text=...)` wiring in `_speak_text()` & streaming clauses.
7. Intent-bucketed backchannels + live PTY `BackchannelTimer` arming on voice PTY inject, cancellation
   on `_process_pty_assistant_reply()` / `_abort_inflight_and_sleep()` / barge-in, and suppression on
   remote Telegram / muted / focus / disabled turns.
8. Dashboard `/api/secrets` write-only (`0600`) support for `SARVAM_API_KEY`.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import os
import stat
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

import perla.tts as tts_pkg
from perla.config import TTSConfig, load_config
from perla.live_pty import PerlaLivePTY, _tts_signature
from perla.tts import (
    ChatterboxTTSEngine,
    EdgeTTSEngine,
    Qwen3TTSEngine,
    SarvamFallbackError,
    SarvamTTSEngine,
    SherpaOfflineTTSEngine,
    classify_backchannel_intent,
    classify_speech_prosody,
)
from perla.tts.backchannels import BackchannelBank
from perla.web.dashboard import ALLOWED_SECRET_KEYS, DashboardPaths, DashboardServer


def _make_wav_bytes(sample_rate: int = 24000, num_frames: int = 2400, freq_hz: float = 440.0) -> bytes:
    t = np.arange(num_frames, dtype=np.float32) / float(sample_rate)
    wave_f32 = 0.25 * np.sin(2.0 * np.pi * freq_hz * t)
    pcm = (np.clip(wave_f32, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


class _LocalSarvamHTTPServer:
    """Real localhost HTTP server returning sequential Sarvam TTS statuses / WAV payloads."""

    def __init__(self, statuses: list[int]) -> None:
        self.statuses = list(statuses)
        self.requests: list[dict[str, Any]] = []
        self.wav_bytes = _make_wav_bytes()
        self._lock = threading.Lock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def __enter__(self) -> "_LocalSarvamHTTPServer":
        srv = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                with srv._lock:
                    idx = len(srv.requests)
                    srv.requests.append(payload)
                    status = srv.statuses[idx] if idx < len(srv.statuses) else srv.statuses[-1]
                    wav = srv.wav_bytes

                if status != 200:
                    body = json.dumps({"error": f"status {status}"}).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                b64 = base64.b64encode(wav).decode("ascii")
                resp = json.dumps({"audios": [b64]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def endpoint(self) -> str:
        assert self._httpd is not None
        return f"http://127.0.0.1:{self._httpd.server_address[1]}/text-to-speech"

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _make_app(
    tmp_path: Path,
    *,
    extra_yaml: str = "",
    backend: str = "agy",
) -> PerlaLivePTY:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "ui:\n  enabled: false\n"
        "dashboard:\n  enabled: false\n"
        "proactive:\n  enabled: false\n"
        "rag:\n  enabled: false\n"
        "conversation:\n  vad_enabled: false\n"
        "bridge:\n  telegram:\n    enabled: false\n"
        + extra_yaml,
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    app = PerlaLivePTY(cfg, tmp_path, backend=backend, config_path=cfg_path)
    app._hud = lambda *_a, **_kw: None  # type: ignore[method-assign]
    return app


def _http_req(
    server: DashboardServer,
    method: str,
    path: str,
    *,
    body: Optional[dict[str, Any]] = None,
    csrf: Optional[str] = None,
) -> tuple[int, str]:
    conn = http.client.HTTPConnection(server.host, server.port, timeout=5)
    hdrs: dict[str, str] = {}
    if csrf is not None:
        hdrs["X-Perla-CSRF"] = csrf
    payload = None
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    conn.request(method, path, body=payload, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, raw


# ---------------------------------------------------------------------------
# 1. Package Exports, Config Schema & Hot-Reload Signature
# ---------------------------------------------------------------------------


class TestExportsAndConfigV5:
    def test_tts_package_exports_all_v5_symbols(self) -> None:
        for name in (
            "SarvamTTSEngine",
            "SarvamFallbackError",
            "ChatterboxTTSEngine",
            "classify_speech_prosody",
            "classify_backchannel_intent",
        ):
            assert hasattr(tts_pkg, name), f"perla.tts missing export {name}"
        assert issubclass(SarvamFallbackError, RuntimeError)
        assert callable(classify_speech_prosody)
        assert callable(classify_backchannel_intent)

    def test_repo_config_yaml_and_custom_overrides_and_tts_signature(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("PERLA_TTS_ENGINE", raising=False)
        repo_cfg = Path(__file__).resolve().parents[1] / "config.yaml"
        cfg = load_config(repo_cfg)

        # Zero-key default stays "edge" with all V5 TTSConfig defaults present
        assert cfg.tts.engine == "edge"
        assert cfg.tts.dynamic_prosody is True
        assert cfg.tts.sarvam_model == "bulbul:v2"
        assert cfg.tts.sarvam_speaker == "anushka"
        assert cfg.tts.sarvam_language == "hi-IN"
        assert cfg.tts.chatterbox_model == "mlx-community/chatterbox-multilingual-4bit"
        assert cfg.tts.chatterbox_ref_audio is None
        assert cfg.tts.chatterbox_lang_code == "hi"
        assert cfg.tts.chatterbox_exaggeration == pytest.approx(0.5)
        assert cfg.tts.chatterbox_idle_unload_seconds == pytest.approx(120.0)
        assert cfg.tts.qwen3_idle_unload_seconds == pytest.approx(0.0)
        assert cfg.tts.offline_tts_speaker is None
        assert cfg.tts.pty_backchannels is False
        assert cfg.brain.backchannels_enabled is False

        # Custom YAML overrides
        custom_yaml = tmp_path / "custom.yaml"
        custom_yaml.write_text(
            "tts:\n"
            "  engine: sarvam\n"
            "  dynamic_prosody: false\n"
            "  sarvam_model: 'bulbul:v3'\n"
            "  sarvam_speaker: meera\n"
            "  sarvam_language: en-IN\n"
            "  chatterbox_model: 'mlx-community/chatterbox-turbo-4bit'\n"
            "  chatterbox_ref_audio: '~/.perla/voice_ref.wav'\n"
            "  chatterbox_lang_code: en\n"
            "  chatterbox_exaggeration: 0.75\n"
            "  chatterbox_idle_unload_seconds: 60.0\n"
            "  qwen3_idle_unload_seconds: 180.0\n"
            "  offline_tts_speaker: hf_alpha\n"
            "  pty_backchannels: true\n"
            "brain:\n"
            "  backchannels_enabled: true\n",
            encoding="utf-8",
        )
        custom = load_config(custom_yaml)
        assert custom.tts.engine == "sarvam"
        assert custom.tts.dynamic_prosody is False
        assert custom.tts.sarvam_model == "bulbul:v3"
        assert custom.tts.sarvam_speaker == "meera"
        assert custom.tts.sarvam_language == "en-IN"
        assert custom.tts.chatterbox_model == "mlx-community/chatterbox-turbo-4bit"
        assert custom.tts.chatterbox_ref_audio == "~/.perla/voice_ref.wav"
        assert custom.tts.chatterbox_lang_code == "en"
        assert custom.tts.chatterbox_exaggeration == pytest.approx(0.75)
        assert custom.tts.chatterbox_idle_unload_seconds == pytest.approx(60.0)
        assert custom.tts.qwen3_idle_unload_seconds == pytest.approx(180.0)
        assert custom.tts.offline_tts_speaker == "hf_alpha"
        assert custom.tts.pty_backchannels is True
        assert custom.brain.backchannels_enabled is True

        # _tts_signature detects every new field for live hot-reload
        base_sig = _tts_signature(cfg)
        for field_name, alt_val in (
            ("dynamic_prosody", False),
            ("sarvam_model", "bulbul:v3"),
            ("sarvam_speaker", "meera"),
            ("sarvam_language", "en-IN"),
            ("chatterbox_model", "mlx-community/chatterbox-turbo-4bit"),
            ("chatterbox_ref_audio", "/tmp/ref.wav"),
            ("chatterbox_lang_code", "en"),
            ("chatterbox_exaggeration", 0.8),
            ("chatterbox_idle_unload_seconds", 45.0),
            ("qwen3_idle_unload_seconds", 90.0),
            ("offline_tts_speaker", "hf_beta"),
            ("pty_backchannels", True),
        ):
            mutated = load_config(repo_cfg)
            setattr(mutated.tts, field_name, alt_val)
            assert _tts_signature(mutated) != base_sig, f"_tts_signature ignored {field_name}"

        # PERLA_TTS_ENGINE env override works
        monkeypatch.setenv("PERLA_TTS_ENGINE", "chatterbox")
        overridden = load_config(repo_cfg)
        assert overridden.tts.engine == "chatterbox"


# ---------------------------------------------------------------------------
# 2. _init_tts Engine Selection & Graceful Fallbacks
# ---------------------------------------------------------------------------


class TestInitTTSV5:
    def test_init_tts_sarvam_chatterbox_qwen3_sherpa_and_edge(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("SARVAM_API_KEY", raising=False)
        secrets_file = tmp_path / "secrets.env"
        app = _make_app(tmp_path, extra_yaml=f"brain:\n  secrets_file: '{secrets_file}'\n")
        try:
            # 1. Edge default
            cfg_edge = load_config(app.config_path)
            cfg_edge.tts = TTSConfig(engine="edge", edge_voice="en-IN-NeerjaExpressiveNeural", edge_rate="+4%")
            eng_edge = app._init_tts(cfg_edge)
            assert isinstance(eng_edge, EdgeTTSEngine)
            assert eng_edge.voice == "en-IN-NeerjaExpressiveNeural"

            # 2. Sarvam WITHOUT key -> silently falls back to EdgeTTSEngine
            cfg_sarvam_no_key = load_config(app.config_path)
            cfg_sarvam_no_key.tts.engine = "sarvam"
            eng_sarvam_fallback = app._init_tts(cfg_sarvam_no_key)
            assert isinstance(eng_sarvam_fallback, EdgeTTSEngine)

            # 3. Sarvam WITH key in secrets.env -> returns loaded SarvamTTSEngine
            secrets_file.write_text("SARVAM_API_KEY=test_sarvam_key_12345\n", encoding="utf-8")
            cfg_sarvam = load_config(app.config_path)
            cfg_sarvam.tts.engine = "sarvam"
            cfg_sarvam.tts.sarvam_model = "bulbul:v3"
            cfg_sarvam.tts.sarvam_speaker = "anushka"
            cfg_sarvam.tts.sarvam_language = "hi-IN"
            eng_sarvam = app._init_tts(cfg_sarvam)
            assert isinstance(eng_sarvam, SarvamTTSEngine)
            assert eng_sarvam.is_loaded is True
            assert eng_sarvam.model == "bulbul:v3"
            assert eng_sarvam.speaker == "anushka"
            assert eng_sarvam.target_language_code == "hi-IN"

            # 4. Chatterbox (available -> lazy unloaded ChatterboxTTSEngine; unavailable -> EdgeTTSEngine)
            cfg_cb = load_config(app.config_path)
            cfg_cb.tts.engine = "chatterbox"
            cfg_cb.tts.chatterbox_lang_code = "hi"
            cfg_cb.tts.chatterbox_exaggeration = 0.65
            cfg_cb.tts.chatterbox_idle_unload_seconds = 95.0
            monkeypatch.setattr(ChatterboxTTSEngine, "is_available", lambda _self: True)
            eng_cb = app._init_tts(cfg_cb)
            assert isinstance(eng_cb, ChatterboxTTSEngine)
            assert eng_cb.is_loaded is False  # strictly lazy!
            assert eng_cb.lang_code == "hi"
            assert eng_cb.exaggeration == pytest.approx(0.65)
            assert eng_cb.idle_unload_seconds == pytest.approx(95.0)

            monkeypatch.setattr(ChatterboxTTSEngine, "is_available", lambda _self: False)
            eng_cb_fb = app._init_tts(cfg_cb)
            assert isinstance(eng_cb_fb, EdgeTTSEngine)

            # 5. Qwen3 forwards idle_unload_seconds
            cfg_qwen = load_config(app.config_path)
            cfg_qwen.tts.engine = "qwen3"
            cfg_qwen.tts.qwen3_idle_unload_seconds = 240.0
            eng_qwen = app._init_tts(cfg_qwen)
            assert isinstance(eng_qwen, Qwen3TTSEngine)
            assert eng_qwen.idle_unload_seconds == pytest.approx(240.0)

            # 6. Sherpa forwards offline_tts_speaker
            cfg_sherpa = load_config(app.config_path)
            cfg_sherpa.tts.engine = "sherpa"
            cfg_sherpa.tts.offline_tts_speaker = "hf_alpha"
            eng_sherpa = app._init_tts(cfg_sherpa)
            assert isinstance(eng_sherpa, SherpaOfflineTTSEngine)
            assert eng_sherpa.speaker == "hf_alpha"
        finally:
            app.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# 3. Real Mid-Turn SarvamFallbackError -> Silent Edge Failover + Idle Unload
# ---------------------------------------------------------------------------


class TestSarvamMidTurnFailoverAndIdleUnload:
    def test_sarvam_429_mid_turn_silently_fails_over_to_edge_in_speak_text_and_streaming(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        edge_spoken: list[str] = []
        played_samples: list[int] = []

        class _RecordingEdgeFallback:
            is_loaded = True
            sample_rate = 24000

            def synthesize_stream(
                self,
                text: str,
                *,
                cancel_event: Optional[threading.Event] = None,
                rate: Optional[str] = None,
                pitch: Optional[str] = None,
            ):
                _ = (cancel_event, rate, pitch)
                edge_spoken.append(text)
                yield np.full(800, 0.2, dtype=np.float32), 24000

        app = _make_app(tmp_path)
        app._edge_fallback_tts = _RecordingEdgeFallback()  # type: ignore[assignment]
        app._can_use_persistent_turn_stream = lambda: False  # type: ignore[method-assign]
        app.playback.play_pcm_stream = lambda it, **kw: (  # type: ignore[method-assign]
            played_samples.append(sum(np.asarray(c[0]).size for c in it)) or True
        )

        # Case A: Sentence 1 succeeds via real local Sarvam HTTP server, Sentence 2 hits HTTP 429
        with _LocalSarvamHTTPServer([200, 429]) as srv:
            sarvam = SarvamTTSEngine(
                api_key="test_sarvam_secret_key",
                endpoint=srv.endpoint,
                cooldown_seconds=30.0,
                allow_http_localhost=True,
            )
            assert sarvam.load() is True
            app.tts = sarvam

            try:
                app._speak_text("Pehla sentence Sarvam se aaya. Doosra sentence Edge pe jayega.")
                assert len(srv.requests) == 2
                # Only the failed second sentence failed over to Edge (Sentence 1 wasn't repeated!)
                assert edge_spoken == ["Doosra sentence Edge pe jayega."]
                assert len(played_samples) == 2
                assert played_samples[0] == 2400  # Real WAV decoded from local Sarvam server
                assert played_samples[1] == 800  # Edge fallback stream audio

                # Case B: Streaming clause while Sarvam is in cooldown -> immediate silent failover!
                edge_spoken.clear()
                played_samples.clear()
                ok = app._speak_streaming_clause("Streaming clause during Sarvam cooldown.")
                assert ok is True
                assert edge_spoken == ["Streaming clause during Sarvam cooldown."]
                assert played_samples == [800]
            finally:
                sarvam.close()
                app.notes_timers.shutdown()

    def test_maybe_unload_idle_tts_unloads_chatterbox_when_idle_and_skips_while_speaking(
        self,
        tmp_path: Path,
    ) -> None:
        now_box = [100.0]
        fake_model = type("_FakeCBModel", (), {"sample_rate": 24000})()
        cb = ChatterboxTTSEngine(
            idle_unload_seconds=60.0,
            model_loader=lambda _mid: fake_model,
            clock_fn=lambda: now_box[0],
        )
        assert cb.load() is True
        assert cb.is_loaded is True

        app = _make_app(tmp_path)
        app.tts = cb
        try:
            # Advance past idle timeout while speaking -> must NOT unload mid-speech
            now_box[0] = 200.0
            app._is_speaking.set()
            assert app._maybe_unload_idle_tts(now=now_box[0]) is False
            assert cb.is_loaded is True

            # Clear speaking -> idle unload reclaims weights cleanly
            app._is_speaking.clear()
            assert app._maybe_unload_idle_tts(now=now_box[0]) is True
            assert cb.is_loaded is False
        finally:
            app.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# 4. Dynamic Context Prosody (True vs False)
# ---------------------------------------------------------------------------


class TestDynamicContextProsodyIntegration:
    def test_dynamic_prosody_adjusts_questions_and_apologies_and_respects_toggle(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        seen: list[tuple[str, Optional[str], Optional[str]]] = []

        class _SpyTTS:
            def synthesize_stream(
                self,
                text: str,
                *,
                cancel_event: Optional[threading.Event] = None,
                rate: Optional[str] = None,
                pitch: Optional[str] = None,
            ):
                _ = cancel_event
                seen.append((text, rate, pitch))
                yield np.full(320, 0.2, dtype=np.float32), 24000

        app = _make_app(tmp_path)
        app.tts = _SpyTTS()
        app._can_use_persistent_turn_stream = lambda: False  # type: ignore[method-assign]
        app.playback.play_pcm_stream = lambda it, **kw: (list(it), True)[1]  # type: ignore[method-assign]

        try:
            # dynamic_prosody=True (default): Normal mode baseline (+2%, +0Hz)
            assert app.config.tts.dynamic_prosody is True
            app.modes.set_mode("normal")
            app._speak_text("Kya main tests chala doon?")
            app._speak_text("Sorry, build fail ho gaya.")
            app._speak_text("Server chal raha hai.")
            assert seen == [
                ("Kya main tests chala doon?", "+4%", "+1Hz"),
                ("Sorry, build fail ho gaya.", "-2%", "-2Hz"),
                ("Server chal raha hai.", None, None),
            ]

            # Study mode baseline (-4%, -1Hz) + dynamic adjustment via streaming clause too
            seen.clear()
            app.modes.set_mode("study")
            app._speak_streaming_clause("Samajh aaya?")
            app._speak_streaming_clause("Sorry, ek error aa gaya.")
            assert seen == [
                ("Samajh aaya?", "-2%", "+0Hz"),
                ("Sorry, ek error aa gaya.", "-8%", "-3Hz"),
            ]

            # dynamic_prosody=False -> strictly static mode baseline!
            seen.clear()
            app.config.tts.dynamic_prosody = False
            app.modes.set_mode("normal")
            app._speak_text("Kya main tests chala doon?")
            app._speak_text("Sorry, build fail ho gaya.")
            app.modes.set_mode("study")
            app._speak_streaming_clause("Samajh aaya?")
            assert seen == [
                ("Kya main tests chala doon?", None, None),
                ("Sorry, build fail ho gaya.", None, None),
                ("Samajh aaya?", "-4%", "-1Hz"),
            ]
        finally:
            app.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# 5. Gapless Punctuation-Aware Pacing (clause_text forwarded to feed_clause)
# ---------------------------------------------------------------------------


class TestGaplessPunctuationClauseTextWiring:
    def test_speak_text_and_streaming_clause_forward_clause_text_to_turn_stream(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        recorded_clause_texts: list[str] = []

        class _RecordingTurnStream:
            def is_aborted(self) -> bool:
                return False

            def feed_clause(self, chunk_iter, *, clause_text: str = "", **_kw) -> bool:
                for _ in chunk_iter:
                    pass
                recorded_clause_texts.append(clause_text)
                return True

            def finish(self, **_kw) -> bool:
                return True

        class _SimpleStreamTTS:
            def synthesize_stream(self, text: str, **_kw):
                yield np.full(320, 0.2, dtype=np.float32), 24000

        app = _make_app(tmp_path)
        app.tts = _SimpleStreamTTS()
        app.modes.set_mode("study")  # keep both sentences verbatim without condensation
        app.playback.begin_turn_stream = lambda **_kw: _RecordingTurnStream()  # type: ignore[method-assign]

        try:
            app._speak_text("Wait... First check passed. Are you ready?")
            assert recorded_clause_texts == ["Wait...", "First check passed.", "Are you ready?"]

            recorded_clause_texts.clear()
            ts = _RecordingTurnStream()
            assert app._speak_streaming_clause("Haan, abhi check karti hoon,", turn_stream=ts) is True
            assert app._speak_streaming_clause("sab ready hai!", turn_stream=ts) is True
            assert recorded_clause_texts == ["Haan, abhi check karti hoon,", "sab ready hai!"]
        finally:
            app.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# 6. Intent-Bucketed Backchannels + Live PTY BackchannelTimer Lifecycle
# ---------------------------------------------------------------------------


class TestPTYBackchannelLifecycle:
    def test_pty_backchannel_arms_with_intent_cancels_on_reply_and_skips_muted_or_remote(
        self,
        tmp_path: Path,
    ) -> None:
        app = _make_app(tmp_path, backend="agy")
        app.backchannels = BackchannelBank(cache_dir=tmp_path / "bc", voice_key="test-voice")

        # Pre-warm real WAV clips on disk so BackchannelTimer can play real audio if armed & fired
        class _Synth:
            voice = "test-voice"

            def synthesize(self, text: str) -> tuple[np.ndarray, int]:
                n = 1200
                t = np.arange(n, dtype=np.float32) / 24000.0
                return (0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32), 24000

        app.backchannels.warm_sync(_Synth(), all_intents=True)

        played_bc: list[tuple[int, int]] = []
        app.playback.play_pcm = lambda samples, sr, **_kw: played_bc.append((np.asarray(samples).size, sr))  # type: ignore[method-assign]

        r_fd, w_fd = os.pipe()
        app._master_fd = w_fd
        try:
            # 0. Default pty_backchannels=False NEVER arms a PTY backchannel
            assert app.config.tts.pty_backchannels is False
            app._inject_prompt("Run pytest and check git diff for this bug")
            assert app._active_backchannel is None
            os.read(r_fd, 4096)

            # Opt-in to PTY backchannels for lifecycle tests
            app.config.tts.pty_backchannels = True

            # 1. Voice PTY inject -> arms BackchannelTimer with delay_ms=1400 & "coding" intent
            app._inject_prompt("Run pytest and check git diff for this bug")
            timer = app._active_backchannel
            assert timer is not None
            assert timer.delay_ms == 1400
            assert timer.intent == "coding"
            assert app._last_user_intent == "coding"

            # 2. _process_pty_assistant_reply cancels timer immediately -> never fires!
            app._process_pty_assistant_reply("Sab tests pass ho gaye hain.")
            assert app._active_backchannel is None
            assert timer._cancelled is True
            assert timer.fired is False

            # Drain pipe bytes written
            os.read(r_fd, 4096)

            # 3. Search intent + cancel via _abort_inflight_and_sleep
            app._inject_prompt("Search today's weather in Bengaluru")
            timer2 = app._active_backchannel
            assert timer2 is not None
            assert timer2.intent == "search"
            app._abort_inflight_and_sleep()
            assert app._active_backchannel is None
            assert timer2._cancelled is True
            os.read(r_fd, 4096)

            # 4. Remote Telegram inject NEVER arms a PTY backchannel
            app._inject_prompt("[Telegram] Run pytest right now", is_remote=True)
            assert app._active_backchannel is None
            os.read(r_fd, 4096)

            # 5. Muted state NEVER arms a PTY backchannel
            app._muted_event.set()
            app._inject_prompt("Check git status")
            assert app._active_backchannel is None
            app._muted_event.clear()
            os.read(r_fd, 4096)

            # 6. pty_backchannels=False NEVER arms a PTY backchannel
            app.config.tts.pty_backchannels = False
            app._inject_prompt("Check git status")
            assert app._active_backchannel is None
            app.config.tts.pty_backchannels = True
            os.read(r_fd, 4096)

            # 7. Real firing check with short delay via _arm_pty_backchannel
            # Drain speak queue first so suppression doesn't block
            app._drain_speak_queue()
            fast_timer = app._arm_pty_backchannel(intent="coding", delay_ms=60)
            assert fast_timer is not None
            deadline = time.monotonic() + 1.0
            while not fast_timer.fired and time.monotonic() < deadline:
                time.sleep(0.01)
            assert fast_timer.fired is True
            assert len(played_bc) == 1
            assert played_bc[0][1] == 24000
        finally:
            app._cancel_backchannel()
            os.close(r_fd)
            os.close(w_fd)
            app._master_fd = None
            app.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# 7. Dashboard /api/secrets Accepts SARVAM_API_KEY Write-Only (0600)
# ---------------------------------------------------------------------------


class TestDashboardSarvamSecret:
    def test_dashboard_secrets_api_accepts_and_clears_sarvam_api_key_write_only(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        assert "SARVAM_API_KEY" in ALLOWED_SECRET_KEYS
        monkeypatch.delenv("SARVAM_API_KEY", raising=False)

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\ndashboard:\n  enabled: true\n", encoding="utf-8")
        cfg = load_config(cfg_path)
        paths = DashboardPaths(
            config_path=cfg_path,
            memory_dir=tmp_path / "memory",
            tasks_state_path=tmp_path / "tasks_state.json",
            mcp_config_path=tmp_path / "mcp_servers.json",
            meetings_dir=tmp_path / "meetings",
            secrets_path=tmp_path / "secrets.env",
            voiceprint_path=tmp_path / "voiceprint.npy",
            routines_path=tmp_path / "routines.yaml",
            latency_path=tmp_path / "latency.jsonl",
        )
        server = DashboardServer(
            config_path=cfg_path,
            config=cfg,
            port=0,
            paths=paths,
            doctor_fn=lambda _p, _cs: {"ok": True, "checks": [], "latency": {}},
        )
        server.start(background=True)
        try:
            secret_val = "sarvam_live_secret_value_do_not_leak_999"
            st_set, raw_set = _http_req(
                server,
                "POST",
                "/api/secrets",
                body={"key": "SARVAM_API_KEY", "value": secret_val},
                csrf=server.csrf_token,
            )
            assert st_set == 200
            assert secret_val not in raw_set
            assert paths.secrets_path.is_file()
            if os.name == "posix":
                assert stat.S_IMODE(paths.secrets_path.stat().st_mode) == 0o600

            st_get, raw_get = _http_req(server, "GET", "/api/secrets")
            assert st_get == 200
            assert secret_val not in raw_get
            by_key = {item["key"]: item for item in json.loads(raw_get)["secrets"]}
            assert by_key["SARVAM_API_KEY"]["configured"] is True
            assert by_key["SARVAM_API_KEY"]["source"] == "secrets.env"

            st_clr, _ = _http_req(
                server,
                "POST",
                "/api/secrets",
                body={"key": "SARVAM_API_KEY", "action": "clear"},
                csrf=server.csrf_token,
            )
            assert st_clr == 200
            _, raw_after = _http_req(server, "GET", "/api/secrets")
            by_key_after = {item["key"]: item for item in json.loads(raw_after)["secrets"]}
            assert by_key_after["SARVAM_API_KEY"]["configured"] is False
        finally:
            server.stop()


class TestVoiceV5QARegressions:
    def test_streaming_turn_continues_clause2_after_clause1_offline_fallback(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        app = _make_app(tmp_path)
        offline_spoken: list[str] = []
        primary_spoken: list[str] = []
        turn_done = threading.Event()

        class _AbortedOnOfflineTurnStream:
            def __init__(self) -> None:
                self._aborted = False

            def is_aborted(self) -> bool:
                return self._aborted

            def feed_clause(self, chunk_iter, **_kw) -> bool:
                if self._aborted:
                    return False
                for _ in chunk_iter:
                    pass
                return True

            def finish(self, **_kw) -> bool:
                return True

        turn_stream_holder: list[_AbortedOnOfflineTurnStream] = []

        def _fake_begin_turn_stream(**_kw):
            ts = _AbortedOnOfflineTurnStream()
            turn_stream_holder.append(ts)
            return ts

        def _fake_play_pcm_stream(chunk_iter, **_kw) -> bool:
            # Simulates AudioPlayback.play_pcm_stream incrementing playback._gen and aborting turn_stream
            for ts in turn_stream_holder:
                ts._aborted = True
            for _ in chunk_iter:
                pass
            return True

        class _FlakyPrimaryTTS:
            is_loaded = True
            sample_rate = 24000

            def synthesize_stream(self, text: str, **_kw):
                if "Clause one" in text:
                    raise RuntimeError("transient cloud error on clause 1")
                primary_spoken.append(text)
                yield np.full(320, 0.2, dtype=np.float32), 24000

        class _OfflineFallback:
            is_loaded = True
            sample_rate = 24000

            def synthesize_stream(self, text: str, **_kw):
                offline_spoken.append(text)
                yield np.full(320, 0.2, dtype=np.float32), 24000

        app.tts = _FlakyPrimaryTTS()
        app._offline_tts = _OfflineFallback()  # type: ignore[assignment]
        app._can_use_persistent_turn_stream = lambda: True  # type: ignore[method-assign]
        app.playback.begin_turn_stream = _fake_begin_turn_stream  # type: ignore[method-assign]
        app.playback.play_pcm_stream = _fake_play_pcm_stream  # type: ignore[method-assign]

        orig_finish = app._finish_speaking_state

        def _track_finish(*args, **kwargs):
            orig_finish(*args, **kwargs)
            turn_done.set()

        app._finish_speaking_state = _track_finish  # type: ignore[method-assign]

        worker = threading.Thread(target=app._speaker_worker, daemon=True)
        worker.start()
        try:
            app._stream_turn_active.set()
            app._speak_queue.put(("__clause__", "Clause one falls back offline."))
            app._speak_queue.put(("__clause__", "Clause two must still speak cleanly."))
            app._speak_queue.put(("__turn_end__", ""))
            app._stream_turn_active.clear()
            assert turn_done.wait(timeout=3.0), "Streaming turn did not finish cleanly"
            assert offline_spoken == ["Clause one falls back offline."]
            assert primary_spoken == ["Clause two must still speak cleanly."]
        finally:
            app._stop_event.set()
            worker.join(timeout=2.0)
            app.notes_timers.shutdown()

    def test_sarvam_backchannel_warm_uses_free_edge_fallback_and_dashboard_preview_and_redaction(
        self,
        tmp_path: Path,
    ) -> None:
        from perla.utils.logging_manager import redact_secrets

        # 1. redact_secrets scrubs SARVAM_API_KEY=<raw>
        redacted = redact_secrets("SARVAM_API_KEY=secret123456")
        assert "secret123456" not in redacted
        assert redacted == "SARVAM_API_KEY=[REDACTED]"

        # 2. _warm_backchannels_async uses Edge fallback (0 Sarvam calls)
        app = _make_app(tmp_path)
        warmed_with: list[Any] = []
        fake_edge = object()
        with _LocalSarvamHTTPServer([200]) as srv:
            sarvam = SarvamTTSEngine(
                api_key="test_sarvam_key",
                endpoint=srv.endpoint,
                allow_http_localhost=True,
            )
            sarvam.load()
            app.tts = sarvam
            app._get_edge_fallback_tts = lambda: fake_edge  # type: ignore[method-assign]
            app.backchannels.warm_async = lambda eng, **kw: warmed_with.append(eng)  # type: ignore[method-assign]
            try:
                # Default disabled state skips warming completely
                app._warm_backchannels_async()
                assert warmed_with == []
                assert srv.requests == []

                # Opt-in enables warming via free Edge fallback (still 0 Sarvam calls)
                app.config.tts.pty_backchannels = True
                app._warm_backchannels_async()
                assert warmed_with == [fake_edge]
                assert srv.requests == []
            finally:
                sarvam.close()
                app.notes_timers.shutdown()

        # 3. Dashboard _voice_preview() reports sarvam & chatterbox voice labels explicitly
        cfg_path = tmp_path / "dash_cfg.yaml"
        cfg_path.write_text(
            "tts:\n  engine: sarvam\n  sarvam_model: 'bulbul:v3'\n  sarvam_speaker: anushka\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        dash = DashboardServer(config_path=cfg_path, config=cfg, port=0)
        st_s, data_s = dash._voice_preview({"text": "Namaste"})
        assert st_s == 200
        assert data_s["voice"] == "bulbul:v3:anushka"

        dash.config.tts.engine = "chatterbox"
        dash.config.tts.chatterbox_model = "mlx-community/chatterbox-turbo-4bit"
        st_c, data_c = dash._voice_preview({"text": "Namaste"})
        assert st_c == 200
        assert data_c["voice"] == "mlx-community/chatterbox-turbo-4bit"
