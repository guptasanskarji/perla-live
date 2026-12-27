"""Unmocked regression tests for the Tier-1 Hinglish Speaking Glow-Up.

Covers:
1. In-process `miniaudio` MP3 -> float32 PCM decoding + automatic `ffmpeg` fallback.
2. Warm Edge-TTS WebSocket / `aiohttp` session reuse, stale-socket auto-reconnect, and leak-free `close()`.
3. Soft 20ms cosine barge-in fade-out, leading-silence trim (preserving onset cushion), and peak-safe loudness leveling.
4. 1-clause lookahead prefetching + single persistent turn `OutputStream` + instant barge-in invalidation.
5. Mode-aware `rate`/`pitch` prosody (`study`, `brief`, `normal`), expanded ~90-word Hinglish + Dev/CLI lexicon
   with strict word-boundary safety, and Skeptic QA P3 polishes (`_restore_inflight_hud`, `AsyncTelegramJobManager.submit`).
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Optional

import aiohttp
import numpy as np
import pytest
from aiohttp import web

from perla.audio.playback import (
    AudioPlayback,
    normalize_audio_loudness,
    trim_leading_silence,
)
from perla.bridge.telegram import AsyncTelegramJobManager
from perla.config import load_config
from perla.live_pty import PerlaLivePTY
from perla.tts.edge_tts_engine import (
    EdgeTTSEngine,
    _looks_like_mp3_bytes,
)
from perla.tts.text_cleaner import (
    _DEV_CLI_TTS_RESPELL,
    _HINGLISH_TTS_RESPELL,
    _TTS_LEXICON_ALL,
    apply_tts_pronunciation_lexicon,
    clean_for_speech,
    normalize_hinglish_for_indian_english_tts,
)
from perla.utils.modes import VOICE_MODES, VoiceModeManager


def _generate_real_mp3_bytes(duration_s: float = 0.25, freq_hz: float = 440.0, sr: int = 24000) -> bytes:
    """Encode a real sine wave into valid 24kHz mono 48kbps MP3 bytes in memory."""
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin, "ffmpeg is needed to synthesize test MP3 fixtures"
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    pcm = (0.35 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(sr),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-f",
            "mp3",
            "-b:a",
            "48k",
            "pipe:1",
        ],
        input=pcm.tobytes(),
        capture_output=True,
        check=True,
    )
    assert len(proc.stdout) > 256
    return proc.stdout


def _make_minimal_app(tmp_path: Path) -> PerlaLivePTY:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "ui:\n  enabled: false\n"
        "dashboard:\n  enabled: false\n"
        "proactive:\n  enabled: false\n"
        "rag:\n  enabled: false\n"
        "conversation:\n  vad_enabled: false\n"
        "bridge:\n  telegram:\n    enabled: false\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
    app._hud = lambda *_a, **_kw: None  # type: ignore[method-assign]
    return app


# ---------------------------------------------------------------------------
# 1. In-Process miniaudio Decode + Automatic ffmpeg Fallback
# ---------------------------------------------------------------------------


class TestMiniaudioDecodeAndFfmpegFallback:
    def test_in_process_miniaudio_decodes_real_mp3_without_spawning_ffmpeg(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mp3_bytes = _generate_real_mp3_bytes(duration_s=0.3, freq_hz=440.0)
        assert _looks_like_mp3_bytes(mp3_bytes) is True
        assert _looks_like_mp3_bytes(b"MP3_CHUNK_1") is False
        assert _looks_like_mp3_bytes(b"\xff" * 64) is False

        seen_calls: list[dict[str, Any]] = []

        class _RealMP3Communicate:
            def __init__(self, text: str, voice: str, rate: str, pitch: str = "+0Hz") -> None:
                seen_calls.append({"text": text, "voice": voice, "rate": rate, "pitch": pitch})

            async def stream(self):
                for idx in range(0, len(mp3_bytes), 512):
                    yield {"type": "audio", "data": mp3_bytes[idx : idx + 512]}

        monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=_RealMP3Communicate))
        # Prove ffmpeg subprocess is NEVER spawned on the miniaudio fast path!
        monkeypatch.setattr(
            "perla.tts.edge_tts_engine.subprocess.Popen",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("ffmpeg should NOT spawn when miniaudio decodes!")),
        )

        eng = EdgeTTSEngine(voice="en-IN-NeerjaExpressiveNeural", rate="+2%", pitch="+0Hz")
        try:
            eng.load()
            chunks = list(eng.synthesize_stream("Haan bilkul, sab theek chal raha hai.", rate="-4%", pitch="-1Hz"))
            assert len(chunks) >= 2
            samples = np.concatenate([c[0] for c in chunks])
            sr = chunks[0][1]
            assert sr == 24000
            assert samples.dtype == np.float32
            assert samples.size >= 5000  # ~0.3s at 24kHz (~7200 samples + MP3 padding)
            rms = float(np.sqrt(np.mean(samples * samples)))
            assert rms > 0.12
            assert eng._miniaudio_decode_count == 1
            assert eng._ffmpeg_decode_count == 0
            assert seen_calls[0]["rate"] == "-4%"
            assert seen_calls[0]["pitch"] == "-1Hz"
        finally:
            eng.close()

    def test_ffmpeg_fallback_when_miniaudio_unavailable_or_decode_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mp3_bytes = _generate_real_mp3_bytes(duration_s=0.2, freq_hz=520.0)

        class _RealMP3Communicate:
            def __init__(self, text: str, voice: str, rate: str) -> None:
                pass

            async def stream(self):
                for idx in range(0, len(mp3_bytes), 640):
                    yield {"type": "audio", "data": mp3_bytes[idx : idx + 640]}

        monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=_RealMP3Communicate))
        # Simulate miniaudio missing -> must fall back seamlessly to real ffmpeg pipe
        monkeypatch.setattr("perla.tts.edge_tts_engine._load_miniaudio", lambda: None)

        eng = EdgeTTSEngine(voice="en-IN-NeerjaExpressiveNeural", rate="+2%")
        try:
            eng.load()
            samples, sr = eng.synthesize("Fallback decode test")
            assert sr == 24000
            assert samples.dtype == np.float32
            assert samples.size >= 3500
            assert float(np.sqrt(np.mean(samples * samples))) > 0.12
            assert eng._miniaudio_decode_count == 0
            assert eng._ffmpeg_decode_count == 1
        finally:
            eng.close()


# ---------------------------------------------------------------------------
# 2. Warm Edge-TTS WebSocket / Session Reuse & Leak-Free Close
# ---------------------------------------------------------------------------


class TestWarmEdgeWebSocketReuseAndCleanup:
    def test_warm_ws_reuse_stale_reconnect_and_clean_close(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mp3_bytes = _generate_real_mp3_bytes(duration_s=0.18, freq_hz=330.0)
        server_state: dict[str, Any] = {
            "ws_upgrades": 0,
            "ssml_turns": 0,
            "received_ssml": [],
            "drop_next_turn": False,
        }

        async def _ws_handler(request: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            server_state["ws_upgrades"] += 1
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                txt = msg.data
                if "Path:speech.config" in txt:
                    continue
                if "Path:ssml" in txt:
                    if server_state["drop_next_turn"]:
                        server_state["drop_next_turn"] = False
                        await ws.close()
                        break
                    server_state["ssml_turns"] += 1
                    server_state["received_ssml"].append(txt)
                    # Emit binary audio frames using exact Edge Read Aloud framing
                    hdr = b"X-RequestId:test\r\nContent-Type:audio/mpeg\r\nPath:audio\r\n"
                    hdr_len = len(hdr).to_bytes(2, "big")
                    for idx in range(0, len(mp3_bytes), 720):
                        await ws.send_bytes(hdr_len + hdr + mp3_bytes[idx : idx + 720])
                    await ws.send_str("X-RequestId:test\r\nPath:turn.end\r\n\r\n")
            return ws

        # Run a real local aiohttp WebSocket server on a background loop
        srv_loop = asyncio.new_event_loop()
        ready = threading.Event()
        port_holder: dict[str, int] = {}

        async def _start_server():
            app = web.Application()
            app.router.add_get("/edge", _ws_handler)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            sockets = site._server.sockets  # type: ignore[union-attr]
            port_holder["port"] = sockets[0].getsockname()[1]
            port_holder["runner"] = runner  # type: ignore[assignment]
            ready.set()

        def _srv_thread_fn():
            asyncio.set_event_loop(srv_loop)
            srv_loop.run_until_complete(_start_server())
            srv_loop.run_forever()
            srv_loop.run_until_complete(port_holder["runner"].cleanup())  # type: ignore[attr-defined]
            srv_loop.close()

        srv_thread = threading.Thread(target=_srv_thread_fn, name="test-edge-ws-srv", daemon=True)
        srv_thread.start()
        assert ready.wait(timeout=3.0)
        port = port_holder["port"]

        import edge_tts.constants as edge_constants

        monkeypatch.setattr(
            edge_constants,
            "WSS_URL",
            f"ws://127.0.0.1:{port}/edge?TrustedClientToken=TEST",
        )

        eng = EdgeTTSEngine(voice="en-IN-NeerjaExpressiveNeural", rate="+2%", pitch="+0Hz")
        try:
            eng.load()
            # 1) Pre-warm standby WebSocket off critical path
            assert eng.warm_connection(wait=True, timeout=3.0) is True
            assert eng._ws_connect_count == 1
            assert eng._ws_reuse_count == 0
            assert server_state["ws_upgrades"] == 1

            # 2) Turn 1 reuses pre-warmed WS (0 new handshakes!) + passes Study prosody
            s1, sr1 = eng.synthesize("Pehla clause warm socket pe.", rate="-4%", pitch="-1Hz")
            assert sr1 == 24000 and s1.size >= 3000
            assert eng._ws_reuse_count == 1
            assert eng._ws_connect_count == 1
            assert server_state["ws_upgrades"] == 1
            assert "rate='-4%'" in server_state["received_ssml"][0]
            assert "pitch='-1Hz'" in server_state["received_ssml"][0]

            # 3) Turn 2 reuses the SAME open WS again!
            s2, sr2 = eng.synthesize("Doosra clause same socket pe.", rate="+6%", pitch="+0Hz")
            assert sr2 == 24000 and s2.size >= 3000
            assert eng._ws_reuse_count == 2
            assert eng._ws_connect_count == 1
            assert server_state["ws_upgrades"] == 1
            assert "rate='+6%'" in server_state["received_ssml"][1]

            # 4) Stale/closed socket auto-reconnects cleanly on Turn 3
            server_state["drop_next_turn"] = True
            s3, sr3 = eng.synthesize("Teesra clause auto reconnect test.")
            assert sr3 == 24000 and s3.size >= 3000
            assert eng._ws_connect_count == 2
            assert server_state["ws_upgrades"] == 2
        finally:
            loop_thread = eng._loop_thread
            eng.close()
            # Idempotent second close must never raise
            eng.close()
            assert eng._loop is None
            assert eng._session is None
            assert eng._connector is None
            assert eng._standby_ws is None
            assert loop_thread is None or not loop_thread.is_alive()
            srv_loop.call_soon_threadsafe(srv_loop.stop)
            srv_thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# 3. Soft 20ms Cosine Barge-In Fade-Out, Leading-Silence Trim & Loudness DSP
# ---------------------------------------------------------------------------


class TestGaplessAudioDSPAndSoftBargeInFade:
    def test_soft_20ms_cosine_fade_out_eliminates_barge_in_click(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sr = 24000
        captured_blocks: list[np.ndarray] = []
        blocks_before_stop = {"n": 0}
        played_enough = threading.Event()

        class _FakeCallbackStop(Exception):
            pass

        class _CapturingCallbackOutputStream:
            def __init__(self, samplerate, channels, dtype, callback, blocksize=256) -> None:
                self.samplerate = samplerate
                self.channels = channels
                self.dtype = dtype
                self.callback = callback
                self.blocksize = blocksize
                self.active = False
                self._stop = threading.Event()
                self._thread: Optional[threading.Thread] = None

            def start(self) -> None:
                self.active = True

                def _pump() -> None:
                    while not self._stop.is_set():
                        out = np.zeros((self.blocksize, self.channels), dtype=np.float32)
                        try:
                            self.callback(out, self.blocksize, None, None)
                        except _FakeCallbackStop:
                            captured_blocks.append(out[:, 0].copy())
                            self.active = False
                            return
                        captured_blocks.append(out[:, 0].copy())
                        if float(np.max(np.abs(out))) > 0.05:
                            blocks_before_stop["n"] += 1
                            if blocks_before_stop["n"] >= 6:
                                played_enough.set()
                        time.sleep(0.004)

                self._thread = threading.Thread(target=_pump, daemon=True)
                self._thread.start()

            def stop(self) -> None:
                self._stop.set()
                self.active = False
                if self._thread is not None and self._thread.is_alive():
                    self._thread.join(timeout=1.0)

            def abort(self) -> None:
                self.stop()

            def close(self) -> None:
                self.stop()

        fake_sd = types.SimpleNamespace(
            OutputStream=_CapturingCallbackOutputStream,
            CallbackStop=_FakeCallbackStop,
        )
        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

        pb = AudioPlayback()
        # Smooth 220 Hz loud tone lasting 1.0s
        t = np.arange(sr, dtype=np.float32) / float(sr)
        tone = (0.55 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        res_holder: dict[str, bool] = {}

        def _play() -> None:
            res_holder["ok"] = pb.play_pcm_stream(
                [(tone, sr)],
                sample_rate=sr,
                trim_silence=False,
                normalize=False,
            )

        play_thread = threading.Thread(target=_play, daemon=True)
        play_thread.start()
        assert played_enough.wait(timeout=2.0)

        # Trigger barge-in stop mid-waveform!
        pb.stop()
        play_thread.join(timeout=2.0)
        assert res_holder["ok"] is False

        full_out = np.concatenate(captured_blocks)
        assert full_out.size > 1500
        # Find the last non-zero sample emitted before silence
        nz = np.flatnonzero(np.abs(full_out) > 1e-4)
        assert nz.size > 480
        tail_end = int(nz[-1]) + 1
        # Inspect the final 480 samples (~20ms at 24kHz) of the fade-out
        fade_region = full_out[max(0, tail_end - 480) : tail_end]
        # Sample-to-sample steps during cosine fade must be smooth (no hard 0.55 jump!)
        max_step = float(np.max(np.abs(np.diff(fade_region))))
        assert max_step < 0.08, f"Hard-cut click detected! max_step={max_step:.4f}"
        # Envelope must decay smoothly to near-zero at the end of the 20ms fade
        early_rms = float(np.sqrt(np.mean(fade_region[:120] ** 2)))
        late_rms = float(np.sqrt(np.mean(fade_region[-120:] ** 2)))
        assert early_rms > late_rms * 3.0
        assert abs(float(fade_region[-1])) < 0.03

    def test_leading_silence_trim_preserves_onset_cushion_and_loudness_is_peak_safe(self) -> None:
        sr = 24000
        # 200ms leading silence + 150ms consonant/speech burst
        silence = np.full(int(sr * 0.20), 1e-4, dtype=np.float32)
        t = np.arange(int(sr * 0.15), dtype=np.float32) / float(sr)
        speech = (0.35 * np.sin(2.0 * np.pi * 600.0 * t)).astype(np.float32)
        raw = np.concatenate([silence, speech])

        trimmed = trim_leading_silence(raw, sample_rate=sr, keep_ms=12.0, onset_ramp_ms=5.0)
        # Trimmed ~188ms of dead air, retaining 12ms (~288 samples) cushion + full 150ms speech!
        expected_len = speech.size + int(round(sr * 0.012))
        assert abs(trimmed.size - expected_len) <= 4
        # Full speech body is untouched after the 12ms cushion
        assert np.allclose(trimmed[-speech.size :], speech, atol=1e-4)

        # Pure silence stays non-empty (not wiped out)
        zeros = np.zeros(800, dtype=np.float32)
        assert trim_leading_silence(zeros, sample_rate=sr).size == 800

        # Peak-safe loudness leveling (~ -18 dBFS target = 0.1259 RMS)
        quiet = (0.04 * np.sin(2.0 * np.pi * 400.0 * t)).astype(np.float32)
        norm_quiet = normalize_audio_loudness(quiet, target_dbfs=-18.0, peak_ceiling=0.92)
        quiet_rms = float(np.sqrt(np.mean(norm_quiet * norm_quiet)))
        assert 0.10 <= quiet_rms <= 0.15

        loud = (0.95 * np.sin(2.0 * np.pi * 400.0 * t)).astype(np.float32)
        norm_loud = normalize_audio_loudness(loud, target_dbfs=-18.0, peak_ceiling=0.92)
        assert float(np.max(np.abs(norm_loud))) <= 0.92 + 1e-6

        # Quiet clip with an extreme transient spike -> boosted without clipping past ceiling!
        spiky = quiet.copy()
        spiky[500] = 1.0
        spiky[501] = -1.0
        norm_spiky = normalize_audio_loudness(spiky, target_dbfs=-18.0, peak_ceiling=0.92)
        assert float(np.max(np.abs(norm_spiky))) <= 0.92 + 1e-6


# ---------------------------------------------------------------------------
# 4. 1-Clause Lookahead Prefetch + Persistent Turn Stream + Barge-In Invalidation
# ---------------------------------------------------------------------------


class TestLookaheadPrefetchAndPersistentTurnStream:
    def test_prefetch_synthesizes_clause_2_during_clause_1_on_single_output_stream_and_barge_in_discards(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        sr = 24000
        stream_opens = {"count": 0}
        emitted_tags: list[float] = []

        class _FakeCallbackStop(Exception):
            pass

        class _PersistentCountingOutputStream:
            def __init__(self, samplerate, channels, dtype, callback, blocksize=256) -> None:
                stream_opens["count"] += 1
                self.callback = callback
                self.blocksize = blocksize
                self.channels = channels
                self.active = False
                self._stop = threading.Event()
                self._thread: Optional[threading.Thread] = None

            def start(self) -> None:
                self.active = True

                def _pump() -> None:
                    while not self._stop.is_set():
                        out = np.zeros((self.blocksize, self.channels), dtype=np.float32)
                        try:
                            self.callback(out, self.blocksize, None, None)
                        except _FakeCallbackStop:
                            self.active = False
                            return
                        peak = float(np.max(np.abs(out)))
                        if peak > 0.01:
                            emitted_tags.append(peak)
                        time.sleep(0.005)

                self._thread = threading.Thread(target=_pump, daemon=True)
                self._thread.start()

            def stop(self) -> None:
                self._stop.set()
                self.active = False
                if self._thread is not None and self._thread.is_alive():
                    self._thread.join(timeout=1.0)

            def abort(self) -> None:
                self.stop()

            def close(self) -> None:
                self.stop()

        fake_sd = types.SimpleNamespace(
            OutputStream=_PersistentCountingOutputStream,
            CallbackStop=_FakeCallbackStop,
        )
        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

        app = _make_minimal_app(tmp_path)
        events: dict[str, float] = {}
        clause1_playing = threading.Event()
        clause2_synthesized = threading.Event()
        synth_order: list[str] = []

        class _TimedMultiClauseTTS:
            def synthesize_stream(
                self,
                text: str,
                cancel_event: Optional[threading.Event] = None,
                rate: Optional[str] = None,
                pitch: Optional[str] = None,
            ):
                synth_order.append(text)
                if "First" in text:
                    events["c1_synth_start"] = time.monotonic()
                    # Yield 20 chunks slowly (~120ms total) so clause 2 has time to prefetch in parallel
                    for i in range(6):
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        if i == 1:
                            clause1_playing.set()
                        time.sleep(0.025)
                        yield np.full(1024, 0.20, dtype=np.float32), sr
                    events["c1_feed_done"] = time.monotonic()
                else:
                    events["c2_synth_start"] = time.monotonic()
                    clause2_synthesized.set()
                    yield np.full(1024, 0.25, dtype=np.float32), sr
                    events["c2_synth_done"] = time.monotonic()

        app.tts = _TimedMultiClauseTTS()
        try:
            # 1) Normal multi-sentence turn: ONE OutputStream + clause 2 prefetches BEFORE clause 1 finishes!
            app._speak_text("First sentence plays here. Second sentence prefetches now.")
            assert len(synth_order) == 2
            assert stream_opens["count"] == 1, f"Expected 1 persistent OutputStream, got {stream_opens['count']}"
            assert events["c2_synth_start"] < events["c1_feed_done"], (
                "Clause 2 must start synthesizing during Clause 1 playback!"
            )

            # 2) Barge-in during Clause 1 MUST discard prefetched Clause 2 immediately (never played!)
            stream_opens["count"] = 0
            played_clauses: list[str] = []
            c1_started = threading.Event()
            c2_prefetched = threading.Event()
            barge_done = threading.Event()

            class _BargeCheckTTS:
                def synthesize_stream(
                    self,
                    text: str,
                    cancel_event: Optional[threading.Event] = None,
                    rate: Optional[str] = None,
                    pitch: Optional[str] = None,
                ):
                    if "Alpha" in text:
                        c1_started.set()
                        for _ in range(15):
                            if cancel_event is not None and cancel_event.is_set():
                                return
                            yield np.full(1024, 0.2, dtype=np.float32), sr
                            time.sleep(0.02)
                    else:
                        c2_prefetched.set()
                        yield np.full(1024, 0.8, dtype=np.float32), sr

            orig_hud = app._hud

            def _track_hud(state: str, title: str = "", subtitle: str = "") -> None:
                if state == "speaking" and subtitle:
                    played_clauses.append(subtitle)
                orig_hud(state, title, subtitle)

            app._hud = _track_hud  # type: ignore[method-assign]
            app.tts = _BargeCheckTTS()

            def _trigger_barge() -> None:
                assert c1_started.wait(timeout=2.0)
                c2_prefetched.wait(timeout=1.0)
                time.sleep(0.03)
                app.trigger_barge_in()
                barge_done.set()

            bt = threading.Thread(target=_trigger_barge, daemon=True)
            bt.start()
            full_barge_text = "Alpha clause starts first. Beta clause must never play after barge in."
            app._speak_text(full_barge_text)
            bt.join(timeout=2.0)
            assert barge_done.is_set()
            # Exclude initial full-turn HUD banner (`full_barge_text`); Clause 2 must NEVER become active!
            sentence_captions = [c for c in played_clauses if c != full_barge_text]
            assert any("Alpha" in caption for caption in sentence_captions)
            assert not any("Beta" in caption for caption in sentence_captions), (
                f"Prefetched Clause 2 leaked after barge-in: {sentence_captions}"
            )
        finally:
            app.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# 5. Mode-Aware Prosody, Expanded Hinglish + Dev Lexicon & P3 Polishes
# ---------------------------------------------------------------------------


class TestModeProsodyLexiconAndP3Polishes:
    def test_mode_aware_rate_and_pitch_wiring(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        mgr = VoiceModeManager("normal")
        assert mgr.tts_rate is None and mgr.tts_pitch is None
        assert mgr.get_tts_prosody("+2%", "+0Hz") == ("+2%", "+0Hz")

        mgr.set_mode("study")
        assert mgr.tts_rate == "-4%" and mgr.tts_pitch == "-1Hz"
        assert mgr.get_tts_prosody("+2%", "+0Hz") == ("-4%", "-1Hz")

        mgr.set_mode("brief")
        assert mgr.tts_rate == "+6%" and mgr.tts_pitch == "+0Hz"
        assert mgr.get_tts_prosody("+2%", "+0Hz") == ("+6%", "+0Hz")
        assert VOICE_MODES["study"].tts_rate == "-4%"
        assert VOICE_MODES["brief"].tts_rate == "+6%"

        # Verify PerlaLivePTY._speak_text forwards active mode rate/pitch to TTS engine
        app = _make_minimal_app(tmp_path)
        observed_prosody: list[tuple[Optional[str], Optional[str]]] = []

        class _ProsodySpyTTS:
            def synthesize_stream(
                self,
                text: str,
                cancel_event: Optional[threading.Event] = None,
                rate: Optional[str] = None,
                pitch: Optional[str] = None,
            ):
                observed_prosody.append((rate, pitch))
                yield np.ones(400, dtype=np.float32) * 0.2, 24000

        app.tts = _ProsodySpyTTS()
        app.playback.play_pcm_stream = lambda it, **kw: (list(it), True)[1]  # type: ignore[method-assign]

        try:
            app.modes.set_mode("study")
            app._speak_text("Explain closures clearly.")
            app.modes.set_mode("brief")
            app._speak_text("All checks passed.")
            app.modes.set_mode("normal")
            app._speak_text("Normal speed check.")
            assert observed_prosody == [
                ("-4%", "-1Hz"),
                ("+6%", "+0Hz"),
                (None, None),
            ]
        finally:
            app.notes_timers.shutdown()

    def test_expanded_hinglish_and_dev_cli_lexicon_and_word_boundary_safety(self) -> None:
        assert len(_TTS_LEXICON_ALL) >= 85
        assert len(_HINGLISH_TTS_RESPELL) >= 50
        assert len(_DEV_CLI_TTS_RESPELL) >= 30

        # Hinglish contractions & common words
        h_in = "nhi krdo krna bta btao gyi gya kyu rha rhi bilkul bahut"
        h_out = normalize_hinglish_for_indian_english_tts(h_in)
        assert h_out == "nahee kar do karna bata bataao gayi gaya kyun rahaa rahee bilkool bahot"

        # Full Hinglish + Dev/CLI pronunciation lexicon
        dev_in = (
            "agy par tmux aur pytest chala krdo, oauth sqlite jsonl mcp kws vad "
            "stt tts onnx venv pypi kubectl sab check nhi gya kyu"
        )
        dev_out = apply_tts_pronunciation_lexicon(dev_in)
        for expected in (
            "A G Y",
            "tee-mux",
            "pie-test",
            "kar do",
            "oh-auth",
            "sequel-lite",
            "JSON lines",
            "M C P",
            "K W S",
            "V A D",
            "S T T",
            "T T S",
            "on-ix",
            "vee-env",
            "pie-pie",
            "kube-control",
            "nahee",
            "gaya",
            "kyun",
        ):
            assert expected in dev_out, f"Missing {expected!r} in {dev_out!r}"

        # clean_for_speech default keeps canonical spelling for HUD captions; apply_lexicon=True respells
        assert "pytest" in clean_for_speech("Run `pytest` in `tmux` on `agy`.")
        phonetic = clean_for_speech("Run `pytest` in `tmux` on `agy`.", apply_lexicon=True)
        assert "pie-test" in phonetic and "tee-mux" in phonetic and "A G Y" in phonetic

        # Strict word-boundary safety: substrings & hyphenated identifiers MUST NOT be mangled!
        safe_sentence = (
            "Check status, attest, button, obtain, subtask, agony, mythology, "
            "whisper-large-v3-turbo, and pytest-cov."
        )
        assert apply_tts_pronunciation_lexicon(safe_sentence) == safe_sentence

    def test_p3_polishes_restore_inflight_hud_and_telegram_submit_after_stop(
        self,
        tmp_path: Path,
    ) -> None:
        # P3-1: _restore_inflight_hud must NOT flicker to idle while speaking or in follow-up
        app = _make_minimal_app(tmp_path)
        hud_calls: list[str] = []
        app._hud = lambda state, *_a, **_kw: hud_calls.append(state)  # type: ignore[method-assign]
        try:
            app._is_speaking.set()
            app._restore_inflight_hud()
            assert hud_calls == []

            app._is_speaking.clear()
            app._follow_up_event.set()
            app._restore_inflight_hud()
            assert hud_calls == []

            app._follow_up_event.clear()
            app._restore_inflight_hud()
            assert hud_calls == ["idle"]
        finally:
            app.notes_timers.shutdown()

        # P3-2: AsyncTelegramJobManager.submit must never start a worker after stop()
        mgr = AsyncTelegramJobManager(on_push=lambda *_a: None, sync_wait_seconds=0.05)
        ran = threading.Event()
        mgr.stop()
        promoted, msg, route, job_id = mgr.submit(
            chat_id="123",
            label="after-stop",
            work_fn=lambda _c, _p: (ran.set() or "done", "local"),
        )
        assert promoted is False
        assert job_id is None
        assert route == "local"
        assert "band ho raha hai" in msg
        assert not ran.is_set()


# ---------------------------------------------------------------------------
# 6. Skeptic QA Wave-5 Regressions (1 P0 + 2 P1 + 4 P2 + 3 P3)
# ---------------------------------------------------------------------------


class TestSkepticQAWave5Regressions:
    # --- P0-1: Backpressured mp3_queue full (8/8) at EOF & Error ---

    @pytest.mark.parametrize("use_miniaudio", [True, False])
    def test_p0_1_backpressured_full_mp3_queue_at_eof_never_deadlocks(
        self,
        use_miniaudio: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Generate ~1.0s MP3 and slice into >20 small chunks so mp3_queue (maxsize=8) fills 8/8!
        mp3_bytes = _generate_real_mp3_bytes(duration_s=0.9, freq_hz=440.0)
        chunk_size = max(128, len(mp3_bytes) // 24)
        mp3_chunks = [mp3_bytes[i : i + chunk_size] for i in range(0, len(mp3_bytes), chunk_size)]
        assert len(mp3_chunks) >= 20

        class _FastBurstCommunicate:
            def __init__(self, text: str, voice: str, rate: str) -> None:
                pass

            async def stream(self):
                for part in mp3_chunks:
                    yield {"type": "audio", "data": part}

        monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=_FastBurstCommunicate))

        eng = EdgeTTSEngine(
            voice="en-IN-NeerjaExpressiveNeural",
            rate="+2%",
            use_miniaudio=use_miniaudio,
        )
        result: dict[str, Any] = {"chunks": [], "error": None}

        def _slow_consume() -> None:
            try:
                for pcm, sr in eng.synthesize_stream("Backpressure deadlock regression test"):
                    result["chunks"].append((pcm, sr))
                    # Deliberately slow consumer so producer fills mp3_queue 8/8 and exits while full
                    time.sleep(0.012)
            except BaseException as exc:
                result["error"] = exc

        try:
            eng.load()
            t = threading.Thread(target=_slow_consume, daemon=True)
            t.start()
            t.join(timeout=8.0)
            assert not t.is_alive(), f"DEADLOCK detected on full mp3_queue (use_miniaudio={use_miniaudio})!"
            assert result["error"] is None
            assert len(result["chunks"]) >= 2
            total_samples = sum(c[0].size for c in result["chunks"])
            assert total_samples >= 15000
        finally:
            eng.close()

    def test_p0_1_full_mp3_queue_at_producer_error_never_deadlocks_or_drops_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mp3_bytes = _generate_real_mp3_bytes(duration_s=0.6, freq_hz=440.0)
        chunk_size = max(128, len(mp3_bytes) // 18)
        mp3_chunks = [mp3_bytes[i : i + chunk_size] for i in range(0, len(mp3_bytes), chunk_size)]

        class _ErrorAfterFullQueueCommunicate:
            def __init__(self, text: str, voice: str, rate: str) -> None:
                pass

            async def stream(self):
                for part in mp3_chunks:
                    yield {"type": "audio", "data": part}
                raise RuntimeError("upstream network drop at full queue")

        monkeypatch.setitem(
            sys.modules,
            "edge_tts",
            types.SimpleNamespace(Communicate=_ErrorAfterFullQueueCommunicate),
        )
        eng = EdgeTTSEngine(voice="en-IN-NeerjaExpressiveNeural", rate="+2%", use_miniaudio=True)
        done = threading.Event()
        chunks_out: list[np.ndarray] = []

        def _consume() -> None:
            for pcm, _sr in eng.synthesize_stream("Error after full queue test"):
                chunks_out.append(pcm)
                time.sleep(0.01)
            done.set()

        try:
            eng.load()
            t = threading.Thread(target=_consume, daemon=True)
            t.start()
            assert done.wait(timeout=6.0), "Deadlocked on producer error when mp3_queue was full!"
            t.join(timeout=2.0)
            assert len(chunks_out) >= 1
        finally:
            eng.close()

    # --- P1-1: EdgeTTSEngine.close() vs synthesize_stream() / _ensure_loop() Race ---

    def test_p1_1_close_racing_with_synthesize_stream_never_resurrects_or_raises_closed_loop(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mp3_bytes = _generate_real_mp3_bytes(duration_s=0.35, freq_hz=440.0)

        class _SlowStreamCommunicate:
            def __init__(self, text: str, voice: str, rate: str) -> None:
                pass

            async def stream(self):
                for idx in range(0, len(mp3_bytes), 512):
                    await asyncio.sleep(0.008)
                    yield {"type": "audio", "data": mp3_bytes[idx : idx + 512]}

        monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=_SlowStreamCommunicate))

        eng = EdgeTTSEngine(voice="en-IN-NeerjaExpressiveNeural", rate="+2%")
        eng.load()

        # 1) Active race between synthesize_stream() and close() across multiple iterations
        for _ in range(5):
            errors: list[BaseException] = []
            started = threading.Event()

            def _synth() -> None:
                try:
                    started.set()
                    for _pcm, _sr in eng.synthesize_stream("Race close test"):
                        pass
                except BaseException as exc:
                    errors.append(exc)

            th = threading.Thread(target=_synth, daemon=True)
            th.start()
            assert started.wait(timeout=1.0)
            time.sleep(0.005)
            eng.close()
            th.join(timeout=4.0)
            assert not th.is_alive(), "synthesize_stream() hung after close()!"
            assert not any("Event loop is closed" in str(e) for e in errors), f"Unexpected race error: {errors}"
            assert eng._loop is None

            # 2) Post-close calls MUST NOT resurrect the loop or raise!
            assert list(eng.synthesize_stream("Post close must be empty")) == []
            assert eng.warm_connection(wait=True, timeout=1.0) is False
            assert eng._loop is None
            assert eng._loop_thread is None

            # 3) Explicit load() cleanly re-enables the engine
            eng.load()
            assert eng._loop is not None

        eng.close()
        assert eng._loop is None

    # --- P1-2: Prefetch Thread Cleanup & Parent Cancel Propagation ---

    def test_p1_2_feed_clause_raising_cancels_current_pre_and_joins_all_prefetch_threads(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        app = _make_minimal_app(tmp_path)
        cancelled_clauses: list[str] = []
        clause2_started = threading.Event()

        class _BlockingLookaheadTTS:
            def synthesize_stream(
                self,
                text: str,
                cancel_event: Optional[threading.Event] = None,
                rate: Optional[str] = None,
                pitch: Optional[str] = None,
            ):
                if "Two" in text:
                    clause2_started.set()
                for _ in range(80):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled_clauses.append(text)
                        return
                    yield np.full(512, 0.2, dtype=np.float32), 24000
                    if cancel_event is not None:
                        cancel_event.wait(0.01)

        feed_calls = {"n": 0}

        class _FailingSecondClauseTurnStream:
            def feed_clause(self, chunk_iter, **_kw) -> bool:
                feed_calls["n"] += 1
                if feed_calls["n"] == 1:
                    # Wait briefly so Clause 2 prefetch starts, then finish Clause 1
                    clause2_started.wait(timeout=1.5)
                    next(iter(chunk_iter), None)
                    return True
                # Raise mid-consumption of Clause 2 while current_pre & prefetched Clause 3 are active!
                next(iter(chunk_iter), None)
                raise RuntimeError("simulated audio device disconnect")

            def finish(self, **_kw) -> bool:
                return False

        app.tts = _BlockingLookaheadTTS()
        app._can_use_persistent_turn_stream = lambda: True  # type: ignore[method-assign]
        app.playback.begin_turn_stream = lambda **_kw: _FailingSecondClauseTurnStream()  # type: ignore[method-assign]
        app.config.tts.fallback_to_macos_say = False

        try:
            app._speak_text("One starts cleanly. Two fails mid feed. Three is prefetched.")
            # Every single perla-tts-pre worker MUST have exited (shutdown(wait=True))!
            alive_pre = [t for t in threading.enumerate() if t.name.startswith("perla-tts-pre") and t.is_alive()]
            assert alive_pre == [], f"Leaked prefetch threads survived _speak_text(): {alive_pre}"
            assert any("Two" in txt for txt in cancelled_clauses), (
                f"current_pre (Clause Two) was NOT cancelled on feed_clause exception: {cancelled_clauses}"
            )

            # Also verify _speaker_worker() joins its prefetch_pool cleanly on stop
            worker_clause2_started = threading.Event()
            worker_clause2_cancelled = threading.Event()

            class _SlowWorkerTTS:
                def synthesize_stream(self, text: str, cancel_event=None, **_kw):
                    if "Second" in text:
                        worker_clause2_started.set()
                    for _ in range(100):
                        if cancel_event is not None and cancel_event.is_set():
                            if "Second" in text:
                                worker_clause2_cancelled.set()
                            return
                        yield np.full(256, 0.15, dtype=np.float32), 24000
                        time.sleep(0.01)

            app.tts = _SlowWorkerTTS()
            app._can_use_persistent_turn_stream = lambda: False  # type: ignore[method-assign]
            app.playback.play_pcm_stream = lambda it, **_kw: (  # type: ignore[method-assign]
                [time.sleep(0.01) for _ in zip(range(3), it)],
                True,
            )[1]
            app._speak_queue.put(("__clause__", "First worker clause"))
            app._speak_queue.put(("__clause__", "Second worker clause"))
            wt = threading.Thread(target=app._speaker_worker, daemon=True)
            wt.start()
            assert worker_clause2_started.wait(timeout=2.0)
            app._stop_event.set()
            wt.join(timeout=3.0)
            assert not wt.is_alive()
            assert worker_clause2_cancelled.is_set()
            alive_clause_pre = [
                t for t in threading.enumerate() if t.name.startswith("perla-clause-pre") and t.is_alive()
            ]
            assert alive_clause_pre == [], f"Leaked speaker_worker prefetch threads: {alive_clause_pre}"
        finally:
            app._stop_event.set()
            app.notes_timers.shutdown()

    # --- P2-1: Concurrent warm_connection() Coalescing ---

    def test_p2_1_concurrent_warm_connection_coalesces_to_single_ws_handshake(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        server_state = {"ws_upgrades": 0}

        async def _slow_ws_handler(request: web.Request) -> web.WebSocketResponse:
            # Delay slightly before upgrade so concurrent callers genuinely overlap in flight
            await asyncio.sleep(0.06)
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            server_state["ws_upgrades"] += 1
            async for _msg in ws:
                pass
            return ws

        srv_loop = asyncio.new_event_loop()
        ready = threading.Event()
        holder: dict[str, Any] = {}

        async def _start():
            app = web.Application()
            app.router.add_get("/edge", _slow_ws_handler)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            holder["port"] = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
            holder["runner"] = runner
            ready.set()

        def _run_srv():
            asyncio.set_event_loop(srv_loop)
            srv_loop.run_until_complete(_start())
            srv_loop.run_forever()
            srv_loop.run_until_complete(holder["runner"].cleanup())
            srv_loop.close()

        srv_thread = threading.Thread(target=_run_srv, daemon=True)
        srv_thread.start()
        assert ready.wait(timeout=3.0)

        import edge_tts.constants as edge_constants

        monkeypatch.setattr(
            edge_constants,
            "WSS_URL",
            f"ws://127.0.0.1:{holder['port']}/edge?TrustedClientToken=TEST",
        )

        eng = EdgeTTSEngine(voice="en-IN-NeerjaExpressiveNeural", rate="+2%")
        try:
            eng.load()
            barrier = threading.Barrier(5)
            results: list[bool] = []
            res_lock = threading.Lock()

            def _call_warm() -> None:
                barrier.wait(timeout=3.0)
                ok = eng.warm_connection(wait=True, timeout=4.0)
                with res_lock:
                    results.append(ok)

            threads = [threading.Thread(target=_call_warm, daemon=True) for _ in range(5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
                assert not t.is_alive()

            assert results == [True] * 5
            assert eng._ws_connect_count == 1
            assert server_state["ws_upgrades"] == 1
        finally:
            eng.close()
            srv_loop.call_soon_threadsafe(srv_loop.stop)
            srv_thread.join(timeout=3.0)

    # --- P2-2: AudioPlayback OutputStream Leak on start() Failure ---

    def test_p2_2_output_stream_start_failure_closes_stream_and_clears_playback_state(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        closed_instances: list[Any] = []

        class _FakeCallbackStop(Exception):
            pass

        class _StartFailingCallbackStream:
            def __init__(self, samplerate, channels, dtype, callback, blocksize=256) -> None:
                self.closed = False

            def start(self) -> None:
                raise RuntimeError("PortAudio start failed")

            def close(self) -> None:
                self.closed = True
                closed_instances.append(self)

        fake_sd = types.SimpleNamespace(
            OutputStream=_StartFailingCallbackStream,
            CallbackStop=_FakeCallbackStop,
        )
        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

        pb = AudioPlayback()
        # 1) _TurnAudioStream._open_for_rate()
        ts = pb.begin_turn_stream(sample_rate=24000)
        assert ts is not None
        with pytest.raises(RuntimeError, match="PortAudio start failed"):
            ts.feed_clause([np.full(512, 0.2, dtype=np.float32)], trim_silence=False, normalize=False)
        assert len(closed_instances) == 1
        assert pb._out_stream is None
        assert pb._active_cb_state is None
        assert pb._stream_playing is False
        ts.finish(aborted=True)

        # 2) play_pcm_stream() callback path (stub fallback_play_chunks so we test stream cleanup directly)
        closed_instances.clear()
        pb._fallback_play_chunks = lambda *a, **kw: True  # type: ignore[method-assign]
        pb.play_pcm_stream(
            [np.full(512, 0.2, dtype=np.float32)],
            sample_rate=24000,
            trim_silence=False,
            normalize=False,
        )
        assert len(closed_instances) == 1
        assert pb._out_stream is None
        assert pb._active_cb_state is None
        assert pb._stream_playing is False

        # 3) play_pcm_stream() legacy blocking OutputStream path
        closed_instances.clear()

        class _StartFailingLegacyStream:
            def __init__(self, samplerate, channels, dtype) -> None:
                pass

            def start(self) -> None:
                raise RuntimeError("Legacy start failed")

            def close(self) -> None:
                closed_instances.append(self)

        monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(OutputStream=_StartFailingLegacyStream))
        pb.play_pcm_stream(
            [np.full(512, 0.2, dtype=np.float32)],
            sample_rate=24000,
            trim_silence=False,
            normalize=False,
        )
        assert len(closed_instances) == 1
        assert pb._out_stream is None
        assert pb._active_cb_state is None
        assert pb._stream_playing is False

    # --- P2-3: Stale pending_next Clause Race on Query Supersede ---

    def test_p2_3_query_supersede_drops_stale_pending_next_and_preserves_turn_b_thinking_hud(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        app = _make_minimal_app(tmp_path)
        hud_history: list[tuple[str, str, str]] = []
        app._hud = lambda state, title="", subtitle="": hud_history.append((state, title, subtitle))  # type: ignore[method-assign]

        c1_playing = threading.Event()
        c2_prefetched = threading.Event()
        supersede_done = threading.Event()
        spoken_clauses: list[str] = []

        class _SupersedeTTS:
            def synthesize_stream(self, text: str, cancel_event=None, **_kw):
                if "ClauseTwoStale" in text:
                    c2_prefetched.set()
                yield np.full(512, 0.2, dtype=np.float32), 24000

        def _fake_play_pcm_stream(chunk_iter, **_kw) -> bool:
            # Capture which clause is actively speaking via last speaking HUD caption
            if hud_history and hud_history[-1][0] == "speaking":
                spoken_clauses.append(hud_history[-1][2])
            if spoken_clauses and "ClauseOne" in spoken_clauses[-1]:
                c1_playing.set()
                # Wait until supersede bumps _speech_gen while ClauseTwoStale is in pending_next!
                supersede_done.wait(timeout=2.0)
                list(chunk_iter)
                return False
            list(chunk_iter)
            return True

        app.tts = _SupersedeTTS()
        app._can_use_persistent_turn_stream = lambda: False  # type: ignore[method-assign]
        app.playback.play_pcm_stream = _fake_play_pcm_stream  # type: ignore[method-assign]

        wt = threading.Thread(target=app._speaker_worker, daemon=True)
        wt.start()
        try:
            app._stream_turn_active.set()
            app._speak_queue.put(("__clause__", "ClauseOne from Turn A"))
            app._speak_queue.put(("__clause__", "ClauseTwoStale from Turn A"))

            assert c1_playing.wait(timeout=2.0)
            assert c2_prefetched.wait(timeout=2.0)

            # Simulate Turn B supersede (bumps _speech_gen & sets Thinking HUD WITHOUT setting _barge_in_event!)
            app._speech_gen += 1
            app._hud("processing", "Perla · Updated query...", "Turn B new question")
            app._stream_turn_active.clear()
            supersede_done.set()

            # Let speaker worker process supersede cleanly
            deadline = time.monotonic() + 2.0
            while app._is_speaking.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.08)

            assert not any("ClauseTwoStale" in c for c in spoken_clauses), (
                f"Stale pending_next played after supersede: {spoken_clauses}"
            )
            assert not app._follow_up_event.is_set(), (
                "Superseded turn must NOT arm _follow_up_event while Turn B is thinking!"
            )
            assert hud_history[-1][0] == "processing", (
                f"Superseded turn overwrote Turn B Thinking HUD: {hud_history}"
            )

            # Timing 2: Clause 1 finishes (returns True) right AFTER _speech_gen bumped ->
            # pending_next popped at top of _speaker_worker loop MUST be dropped cleanly!
            hud_history.clear()
            spoken_clauses.clear()
            c1_playing.clear()
            c2_prefetched.clear()
            supersede_done.clear()

            def _fake_play_returns_true_on_c1(chunk_iter, **_kw) -> bool:
                if hud_history and hud_history[-1][0] == "speaking":
                    spoken_clauses.append(hud_history[-1][2])
                if spoken_clauses and "ClauseOne" in spoken_clauses[-1]:
                    c1_playing.set()
                    supersede_done.wait(timeout=2.0)
                    list(chunk_iter)
                    return True
                list(chunk_iter)
                return True

            app.playback.play_pcm_stream = _fake_play_returns_true_on_c1  # type: ignore[method-assign]
            app._stream_turn_active.set()
            app._speak_queue.put(("__clause__", "ClauseOne timing two"))
            app._speak_queue.put(("__clause__", "ClauseTwoStale timing two"))
            assert c1_playing.wait(timeout=2.0)
            assert c2_prefetched.wait(timeout=2.0)

            app._speech_gen += 1
            app._hud("processing", "Perla · Thinking...", "Turn C new question")
            app._stream_turn_active.clear()
            supersede_done.set()

            deadline = time.monotonic() + 2.0
            while app._is_speaking.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.08)

            assert not any("ClauseTwoStale" in c for c in spoken_clauses), (
                f"Stale pending_next leaked when Clause 1 returned True: {spoken_clauses}"
            )
            assert not app._follow_up_event.is_set()
            assert hud_history[-1][0] == "processing"
        finally:
            app._stop_event.set()
            wt.join(timeout=3.0)
            app.notes_timers.shutdown()

    # --- P2-4: miniaudio in pyproject.toml + Closed Connector Guard ---

    def test_p2_4_miniaudio_dependency_and_closed_connector_fallback_guard(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
        pyproject_text = pyproject_path.read_text(encoding="utf-8")
        assert '"miniaudio>=1.61"' in pyproject_text

        eng = EdgeTTSEngine(voice="en-IN-NeerjaExpressiveNeural", use_warm_ws=False)
        open_conn = types.SimpleNamespace(closed=False)
        closed_conn = types.SimpleNamespace(closed=True)
        eng._connector = open_conn
        assert eng._live_connector() is open_conn
        eng._connector = closed_conn
        assert eng._live_connector() is None

        # Verify synthesize_stream passes connector=None when self._connector is closed
        seen_connectors: list[Any] = []
        mp3_bytes = _generate_real_mp3_bytes(duration_s=0.15, freq_hz=440.0)

        class _ConnectorSpyCommunicate:
            __module__ = "edge_tts.communicate"

            def __init__(self, text: str, voice: str, rate: str, pitch: str = "+0Hz", connector: Any = None) -> None:
                seen_connectors.append(connector)

            async def stream(self):
                yield {"type": "audio", "data": mp3_bytes}

        monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=_ConnectorSpyCommunicate))
        try:
            eng.load()
            eng._connector = closed_conn
            chunks = list(eng.synthesize_stream("Closed connector check"))
            assert len(chunks) >= 1
            assert seen_connectors == [None]
        finally:
            eng.close()

    # --- P3-1, P3-2, P3-3: Fade Hold, NaN/Stereo Sanitization, Lexicon Edge Cases ---

    def test_p3_1_multiblock_short_tail_fade_never_double_attenuates(self) -> None:
        from perla.audio.playback import _CallbackStreamState, _make_audio_callback

        class _Stop(Exception):
            pass

        state = _CallbackStreamState(max_samples=4096, sample_rate=24000, fade_out_ms=20.0)
        assert state.fade_out_samples == 480
        state.samples_emitted = 512
        state.last_sample = 0.60
        # Short queued tail (only 100 samples < 480) ending at 0.60
        state.buf.append(np.full(100, 0.60, dtype=np.float32))
        state.buf_samples = 100
        state.abort_and_clear()

        cb = _make_audio_callback(state, lambda: False, _Stop)
        blocks: list[np.ndarray] = []
        for _ in range(3):
            out = np.zeros((256, 1), dtype=np.float32)
            try:
                cb(out, 256, None, None)
                blocks.append(out[:, 0].copy())
            except _Stop:
                blocks.append(out[:, 0].copy())
                break

        full = np.concatenate(blocks)[:480]
        # Exact theoretical cosine fade of constant 0.60 across all 480 samples (ZERO double-attenuation!)
        idx = np.arange(480, dtype=np.float32)
        expected = 0.60 * (0.5 * (1.0 + np.cos(np.pi * (idx + 1.0) / 480.0))).astype(np.float32)
        assert np.allclose(full, expected, atol=1e-5), (
            f"Multi-block fade deviated from pure cosine (double-attenuation bug): "
            f"boundary jump={abs(float(full[256] - full[255])):.5f}"
        )

    def test_p3_2_nan_inf_sanitization_and_2d_stereo_downmix(self) -> None:
        from perla.audio.playback import _to_float32

        dirty = np.array([0.2, np.nan, np.inf, -np.inf, -0.5, 2.5], dtype=np.float32)
        clean = _to_float32(dirty)
        assert np.all(np.isfinite(clean))
        assert np.allclose(clean, np.array([0.2, 0.0, 1.0, -1.0, -0.5, 1.0], dtype=np.float32))

        normed = normalize_audio_loudness(dirty)
        assert np.all(np.isfinite(normed))
        assert float(np.max(np.abs(normed))) <= 0.92 + 1e-6

        # 2D stereo (N, 2) must downmix to 1D mono (N,) via mean, NOT flatten to (2*N,)!
        stereo = np.column_stack(
            [
                np.full(100, 0.4, dtype=np.float32),
                np.full(100, 0.0, dtype=np.float32),
            ]
        )
        mono = _to_float32(stereo)
        assert mono.shape == (100,)
        assert np.allclose(mono, np.full(100, 0.2, dtype=np.float32))

    def test_p3_3_lexicon_edge_cases_btao_hn_file_ext_and_trailing_ellipsis(self) -> None:
        # 1) "btao" aligned with "batao" -> "bataao"
        assert apply_tts_pronunciation_lexicon("btao aur batao") == "bataao aur bataao"

        # 2) Uppercase "HN" preserved (Hacker News), while lowercase/titlecase "hn"/"Hn" -> "haan"/"Haan"
        assert apply_tts_pronunciation_lexicon("Check HN today") == "Check HN today"
        assert apply_tts_pronunciation_lexicon("hn bilkul") == "haan bilkool"
        assert apply_tts_pronunciation_lexicon("Hn, sab theek hai.") == "Haan, sab theek hai."

        # 3) File extension ".pls" must NOT expand to ".please", while standalone "pls." still expands
        assert apply_tts_pronunciation_lexicon("Open playlist.pls now") == "Open playlist.pls now"
        assert apply_tts_pronunciation_lexicon("Check pls.") == "Check please."

        # 4) Trailing ellipsis becomes clean period (no trailing comma), mid-sentence ellipsis -> ", "
        assert apply_tts_pronunciation_lexicon("Ek second...") == "Ek second."
        assert (
            apply_tts_pronunciation_lexicon("Ek second... chalo start karte hain")
            == "Ek second, chullo start karte hain"
        )
        assert apply_tts_pronunciation_lexicon("Really?...") == "Really?"
