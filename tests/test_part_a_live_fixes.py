"""Regression tests for all 6 Part A live production bug fixes."""

from __future__ import annotations

import io
import json
import os
import platform
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from perla.audio.barge_in import AdaptiveBargeInDetector, BargeInSettings
from perla.brain.engine import StandaloneBrain
from perla.brain.tools import BrainToolRegistry
from perla.bridge.telegram import build_bridge_from_config
from perla.config import BrainConfig, load_config
from perla.live_pty import (
    PerlaLivePTY,
    compute_follow_up_timeout,
    is_self_echo,
    match_sleep_command,
)
from perla.meetings.copilot import _SystemAudioCapture
from perla.proactive import SILENT_PILL, ProactiveNotification, ProactiveScheduler
from perla.stt.apple_speech import (
    AppleSpeechStreamSession,
    AppleSpeechSTTEngine,
    is_suspicious_oov_token,
    should_accept_apple_final,
)
from perla.stt.faster_whisper_engine import FasterWhisperEngine
from perla.stt.whisper_mlx import WhisperMLXEngine

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_test_app(tmp_path: Path, backend: str = "agy") -> PerlaLivePTY:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "ui:\n  enabled: false\n"
        "logging:\n  enabled: false\n"
        "conversation:\n  vad_enabled: false\n  barge_in: true\n  barge_in_grace_seconds: 0.45\n  follow_up_timeout: 15.0\n"
        "tts:\n  fallback_to_macos_say: false\n",
        encoding="utf-8",
    )
    app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend=backend, config_path=cfg_path)
    app.hud = MagicMock()
    return app


# =====================================================================
# Fix 1: Phantom Pre-Speech Barge-In + Adaptive Follow-Up Loop
# =====================================================================


class TestFix1BargeInAndAdaptiveFollowUp:
    def test_barge_in_detector_blocks_pre_speech_audio_started_false(self):
        det = AdaptiveBargeInDetector(BargeInSettings(required_frames=3, grace_seconds=0.45))

        # Simulate 2s Edge-TTS download window: tts_rms=0.0, room noise mic_rms=0.03, audio NOT started
        for _ in range(10):
            assert (
                det.evaluate(
                    mic_rms=0.035,
                    vad_prob=0.95,
                    tts_rms=0.0,
                    elapsed_since_speak=2.5,
                    using_speakers=True,
                    audio_started=False,
                )
                is False
            )
        assert det.consecutive_frames == 0

        # Once audio starts, grace window (0.45s) still suppresses early triggers
        for _ in range(5):
            assert (
                det.evaluate(
                    mic_rms=0.035,
                    vad_prob=0.95,
                    tts_rms=0.0,
                    elapsed_since_speak=0.20,
                    using_speakers=True,
                    audio_started=True,
                )
                is False
            )

        # Past grace window with audio started -> genuine speech triggers on required_frames=3
        results = [
            det.evaluate(
                mic_rms=0.035,
                vad_prob=0.95,
                tts_rms=0.0,
                elapsed_since_speak=0.80,
                using_speakers=True,
                audio_started=True,
            )
            for _ in range(3)
        ]
        assert results == [False, False, True]

    def test_monitor_barge_in_never_triggers_before_playback_arms(self, tmp_path: Path, monkeypatch):
        app = _make_test_app(tmp_path)
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: True)

        # Produce loud room noise frames while TTS is fetching (_is_speaking=True, _barge_in_armed=False)
        loud = np.full(1280, 1500, dtype=np.int16)  # ~0.045 RMS
        calls = {"n": 0}

        def fake_read():
            calls["n"] += 1
            if calls["n"] >= 8:
                app._is_speaking.clear()
                return None
            return loud

        app.capture.read_chunk = fake_read  # type: ignore[method-assign]
        barge_triggered = {"called": False}
        app.trigger_barge_in = lambda pre_roll=None: barge_triggered.__setitem__("called", True)  # type: ignore[method-assign]

        app._speak_started_at = time.monotonic() - 3.0  # 3s into synthesis fetch!
        app._current_tts_rms = 0.0
        app._disarm_barge_in()
        app._is_speaking.set()

        app._monitor_barge_in()
        assert barge_triggered["called"] is False

        # Now arm barge-in with onset > grace_seconds -> should trigger cleanly
        calls["n"] = 0
        app._tts_audio_started_ts = time.monotonic() - 1.0
        app._barge_in_armed.set()
        app._is_speaking.set()

        def fake_trigger(pre_roll=None):
            barge_triggered["called"] = True
            app._is_speaking.clear()

        app.trigger_barge_in = fake_trigger  # type: ignore[method-assign]
        app._monitor_barge_in()
        assert barge_triggered["called"] is True

    def test_speak_text_arms_barge_in_only_on_first_pcm_frame_and_disarms_after(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_test_app(tmp_path)
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        armed_before_yield = {"val": None}
        armed_during_play = {"val": None}

        class FakeStreamingTTS:
            def synthesize_stream(self, text: str):
                # During network fetch BEFORE yielding first PCM frame, barge-in MUST be disarmed
                armed_before_yield["val"] = app._barge_in_armed.is_set()
                yield np.ones(1200, dtype=np.float32) * 0.2, 24000

        def fake_play_pcm_stream(chunk_iter, sample_rate=24000, on_level=None, cancel_event=None, on_audio_start=None):
            for samples, _sr in chunk_iter:
                if on_audio_start is not None:
                    on_audio_start()
                armed_during_play["val"] = app._barge_in_armed.is_set()
                assert samples.size > 0
            return True

        app.tts = FakeStreamingTTS()
        app.playback.play_pcm_stream = fake_play_pcm_stream  # type: ignore[method-assign]

        app._speak_text("Hello world.")
        assert armed_before_yield["val"] is False
        assert armed_during_play["val"] is True
        assert app._barge_in_armed.is_set() is False
        assert app._tts_audio_started_ts == 0.0

    def test_adaptive_follow_up_timeout_and_consecutive_empty_decay(self, tmp_path: Path, monkeypatch):
        # Declarative statement -> shorter timeout (5-6s)
        t_decl = compute_follow_up_timeout("Build succeeded cleanly.", base_timeout=15.0)
        assert 5.0 <= t_decl <= 6.0

        # Question ending in '?' -> normal timeout (10-12s)
        t_q = compute_follow_up_timeout("Should I run the unit tests now?", base_timeout=15.0)
        assert 10.0 <= t_q <= 12.0

        # Confirmation prompt in Hinglish -> normal timeout (10-12s)
        t_hi = compute_follow_up_timeout("Kya main commit karun", base_timeout=15.0)
        assert 10.0 <= t_hi <= 12.0

        # Decay on consecutive empty hits -> exits cleanly to 0.0 (standby)
        t_decay_1 = compute_follow_up_timeout("Done.", base_timeout=15.0, consecutive_empty=1)
        assert 0.0 < t_decay_1 < t_decl
        t_decay_2 = compute_follow_up_timeout("Done.", base_timeout=15.0, consecutive_empty=2)
        assert t_decay_2 == 0.0

        # _finish_speaking_state skips re-arming follow-up once consecutive_empty >= 2
        app = _make_test_app(tmp_path)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)
        app._last_spoken_text = "Done."
        app._consecutive_empty_follow_ups = 2
        app._is_speaking.set()
        app._finish_speaking_state(interrupted=False)
        assert app._follow_up_event.is_set() is False


# =====================================================================
# Fix 2: Silent Proactive Respect-Gate Bypass
# =====================================================================


class TestFix2ProactiveRespectGate:
    def test_get_proactive_gate_context_uses_is_speaking_and_active_title(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_test_app(tmp_path)
        monkeypatch.setattr("perla.live_pty.is_dnd_active", lambda: True)
        monkeypatch.setattr("perla.live_pty.get_frontmost_app", lambda: "Google Chrome")
        monkeypatch.setattr(
            "perla.live_pty.get_active_browser_tab",
            lambda _app="": ("Google Chrome", "Meet - abc-defg-hij", "https://meet.google.com/abc-defg-hij"),
        )

        # Must NOT raise AttributeError (previously crashed on self._speaking_event)
        ctx = app._get_proactive_gate_context()
        assert ctx["dnd_active"] is True
        assert ctx["active_app"] == "Google Chrome"
        assert "Meet - abc-defg-hij" in ctx["active_title"]
        assert ctx["mic_busy"] is False

        # Reflects real _is_speaking state
        app._is_speaking.set()
        assert app._get_proactive_gate_context()["mic_busy"] is True
        app._is_speaking.clear()

        # Scheduler evaluates Google Meet tab title -> SILENT_PILL
        assert app.proactive._current_delivery_mode() == SILENT_PILL

    def test_proactive_scheduler_fails_safe_to_silent_pill_on_gate_error(self, tmp_path: Path):
        delivered: list[ProactiveNotification] = []

        def broken_gate():
            raise AttributeError("simulated gate bug")

        sched = ProactiveScheduler(
            state_path=tmp_path / "p_state.json",
            on_notify=delivered.append,
            gate_context_fn=broken_gate,
        )
        # MUST fail-safe to SILENT_PILL, NEVER SPEAK!
        assert sched._current_delivery_mode() == SILENT_PILL

        note = sched._dispatch("break_coach", "Perla · Break", "Take a break")
        assert note is not None
        assert note.delivery == SILENT_PILL
        assert len(delivered) == 1
        assert delivered[0].delivery == SILENT_PILL


# =====================================================================
# Fix 3: Missed Sleep Commands & self_echo Dropping "Go to sleep."
# =====================================================================


class TestFix3SleepCommandsAndSelfEcho:
    def test_sleep_commands_with_prefixes_trailing_phrases_and_up_to_7_words(self):
        positives = (
            "Go to sleep.",
            "Sorry badla, go to sleep",
            "Okay Perla, go to sleep",
            "Hey Wendy, go to sleep",
            "Theek hai Perla, so jao",
            "Haan accha so ja",
            "Please Paula, good night",
            "OK parla, stop listening",
            "Hey Perla, sleep mode",
            "Okay standby mode",
            "Please go to standby",
            "Sorry okay Perla go to sleep",
        )
        for phrase in positives:
            assert match_sleep_command(phrase) is True, f"Should match sleep: {phrase!r}"

        # Follow-up single-word "Slip." / "Sleep."
        assert match_sleep_command("Slip.", in_follow_up=True) is True
        assert match_sleep_command("Sleep.", in_follow_up=True) is True
        assert match_sleep_command("Slip.", in_follow_up=False) is False

        # Negations, coding prompts, and >7-word sentences must NOT hijack
        negatives = (
            "Don't go to sleep",
            "Please do not go to sleep",
            "Abhi mat so jao",
            "Select all rows from users",
            "Go to settings and check",
            "Stop the server",
            "Explain how Python sleep works in detail",
            "one two three four five six seven eight go to sleep",
        )
        for phrase in negatives:
            assert match_sleep_command(phrase) is False, f"False sleep match on: {phrase!r}"

    def test_self_echo_never_drops_go_to_sleep(self):
        # Previously: Perla said "Aage bolo ya go to sleep" and user's "Go to sleep." was dropped as self_echo!
        assert is_self_echo("Go to sleep.", "Aage bolo ya go to sleep", elapsed_seconds=0.8) is False
        assert is_self_echo("Sorry badla, go to sleep", "Say go to sleep anytime", elapsed_seconds=1.2) is False
        assert is_self_echo("So jao", "Theek hai so jao", elapsed_seconds=0.5) is False

        # Regular echo snippets still get caught cleanly
        assert is_self_echo("Awesome.", "Awesome. Sab fix ho gaya!", elapsed_seconds=0.8) is True


# =====================================================================
# Fix 4: Hinglish & Proper-Noun STT Escalation
# =====================================================================


class TestFix4HinglishAndOOVSTTEscalation:
    def test_swift_source_and_session_parse_churn_and_confidence(self, tmp_path: Path):
        swift_src = (REPO_ROOT / "ui" / "PerlaSTT.swift").read_text(encoding="utf-8")
        assert "transcriptionConfidence" in swift_src
        assert "partial_revisions" in swift_src
        assert "volatile_churn" in swift_src

        if sys.platform == "darwin":
            binary = REPO_ROOT / "ui" / "perla-stt"
            assert binary.is_file() and os.access(binary, os.X_OK)
            assert binary.stat().st_mtime >= (REPO_ROOT / "ui" / "PerlaSTT.swift").stat().st_mtime - 2.0
            mac_ver = platform.mac_ver()[0]
            mac_major = int(mac_ver.split(".")[0]) if mac_ver and mac_ver.split(".")[0].isdigit() else 0
            if not os.environ.get("CI") and mac_major >= 26:
                proc = subprocess.run([str(binary), "--check"], capture_output=True, text=True, timeout=5.0)
                assert proc.returncode == 0

        # Verify AppleSpeechStreamSession parses final JSON churn + confidence cleanly
        lines = [
            json.dumps({"type": "ready", "locale": "en_IN", "prepare_ms": 20}),
            json.dumps({"type": "partial", "text": "Now"}),
            json.dumps({"type": "partial", "text": "Ne figeri"}),
            json.dumps({"type": "partial", "text": "Ne figeri start, Kariye"}),
            json.dumps(
                {
                    "type": "final",
                    "text": "Ne figeri start, Kariye",
                    "finalize_ms": 90,
                    "partial_revisions": 2,
                    "volatile_churn": 0.667,
                    "confidence": 0.61,
                }
            ),
        ]
        raw_stdout = ("\n".join(lines) + "\n").encode("utf-8")
        sess = AppleSpeechStreamSession(binary_path=tmp_path / "dummy")
        sess._proc = SimpleNamespace(stdout=io.BytesIO(raw_stdout))  # type: ignore[assignment]
        sess._read_stdout_loop()

        assert sess.final_text == "Ne figeri start, Kariye"
        assert sess.partial_revisions == 2
        assert abs(sess.volatile_churn - 0.667) < 1e-6
        assert sess.final_confidence == 0.61

    def test_should_accept_apple_final_escalates_hinglish_oov_churn_and_ambiguous(self, tmp_path: Path):
        # Live production Hinglish & garble slips -> MUST escalate (False)
        for bad_utterance in (
            "Ne figeri start, Kariye",
            "Naya feature start kariye",
            "Please kijiye",
            "Chalo naya module banao",
            "Mujhe abhi batao",
            "Mat roko aage dekho",
            "Ye file band karo phir kholo",
            "Start figeri now please",
            "Tell badla to check",
            "Check notaryan module status",
            "Huh",
            "Buan",
            "Mhm",
        ):
            assert should_accept_apple_final(bad_utterance) is False, f"Should escalate: {bad_utterance!r}"

        for oov_tok in ("figeri", "buan", "badla", "notaryan"):
            assert is_suspicious_oov_token(oov_tok) is True

        # High volatile churn escalates even clean English
        assert should_accept_apple_final("Open Chrome", volatile_churn=0.55) is False
        assert should_accept_apple_final("Open Chrome", volatile_churn=0.10) is True

        # Clean English commands still fast-accepted
        for good_utterance in (
            "Open Chrome",
            "Check git status",
            "What is the weather in New Delhi?",
            "Explain how Python decorators work",
        ):
            assert should_accept_apple_final(good_utterance, confidence=0.90, volatile_churn=0.0) is True

        # Verify AppleSpeechSTTEngine.transcribe escalates on high stream_volatile_churn
        whisper_calls: list[bool] = []

        class FakeWhisper:
            def transcribe(self, audio, sample_rate=16000, fast_wake=False):
                whisper_calls.append(fast_wake)
                return "naya feature start kariye"

        eng = AppleSpeechSTTEngine(
            binary_path=tmp_path / "missing",
            engine_mode="hybrid",
            smart_hybrid=True,
            fallback=FakeWhisper(),  # type: ignore[arg-type]
        )
        pcm = np.zeros(1600, dtype=np.int16)
        out = eng.transcribe(pcm, stream_final="Open Chrome", stream_volatile_churn=0.75)
        assert out == "naya feature start kariye"
        assert eng.last_route == "whisper_hybrid_escalated"
        assert whisper_calls == [False]


# =====================================================================
# Fix 5: MLX Metal Lock + Option 4–6 Wiring Fixes
# =====================================================================


class TestFix5ThreadSafetyAndOption4To6Wiring:
    def test_whisper_mlx_and_faster_whisper_thread_safety_mutex(self):
        # 1) WhisperMLXEngine mutual exclusion across concurrent transcribe + unload
        active = {"count": 0, "max_seen": 0}
        probe_lock = threading.Lock()

        def fake_mlx_transcribe(audio_f32, **kwargs):
            with probe_lock:
                active["count"] += 1
                active["max_seen"] = max(active["max_seen"], active["count"])
            time.sleep(0.03)
            with probe_lock:
                active["count"] -= 1
            return {"text": "hello perla", "segments": []}

        mlx_eng = WhisperMLXEngine(model="fake-model")
        mlx_eng._mlx_whisper = SimpleNamespace(transcribe=fake_mlx_transcribe)
        mlx_eng._loaded = True
        mlx_eng._model_path = "fake-model"

        audio = np.ones(1600, dtype=np.float32) * 0.1
        results: list[str] = []
        threads = [
            threading.Thread(target=lambda: results.append(mlx_eng.transcribe(audio)))
            for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert active["max_seen"] == 1
        assert len(results) == 4

        # 2) FasterWhisperEngine mutual exclusion
        fw_active = {"count": 0, "max_seen": 0}

        class FakeFWModel:
            def transcribe(self, audio_f32, **kwargs):
                with probe_lock:
                    fw_active["count"] += 1
                    fw_active["max_seen"] = max(fw_active["max_seen"], fw_active["count"])
                time.sleep(0.03)
                with probe_lock:
                    fw_active["count"] -= 1
                return [{"text": "hello windows"}], None

        fw_eng = FasterWhisperEngine(model="small")
        fw_eng._primary_model = FakeFWModel()
        fw_eng._loaded = True

        fw_results: list[str] = []
        fw_threads = [
            threading.Thread(target=lambda: fw_results.append(fw_eng.transcribe(audio)))
            for _ in range(4)
        ]
        for t in fw_threads:
            t.start()
        for t in fw_threads:
            t.join(timeout=5.0)

        assert fw_active["max_seen"] == 1
        assert len(fw_results) == 4

    def test_windows_wasapi_loopback_capture_and_mic_fallback(self, monkeypatch):
        opened_kwargs: dict = {}
        closed_state = {"stopped": False, "closed": False, "terminated": False}
        read_count = {"n": 0}

        class FakeWASAPIStream:
            def read(self, frames_per_buf: int, exception_on_overflow: bool = False) -> bytes:
                read_count["n"] += 1
                if read_count["n"] > 2:
                    time.sleep(0.02)
                    return b""
                # Stereo 48kHz int16 frame
                stereo = np.full((frames_per_buf, 2), 4000, dtype=np.int16)
                return stereo.tobytes()

            def stop_stream(self) -> None:
                closed_state["stopped"] = True

            def close(self) -> None:
                closed_state["closed"] = True

        class FakePyAudio:
            def get_default_wasapi_loopback(self):
                return {"index": 7, "name": "Speakers (Loopback)", "maxInputChannels": 2, "defaultSampleRate": 48000.0}

            def open(self, **kwargs):
                opened_kwargs.update(kwargs)
                return FakeWASAPIStream()

            def terminate(self) -> None:
                closed_state["terminated"] = True

        fake_pa_mod = types.ModuleType("pyaudiowpatch")
        fake_pa_mod.PyAudio = FakePyAudio  # type: ignore[attr-defined]
        fake_pa_mod.paInt16 = 8  # type: ignore[attr-defined]

        monkeypatch.setattr("perla.meetings.copilot.sys.platform", "win32")
        monkeypatch.setattr("perla.meetings.copilot.is_windows_wasapi_available", lambda: True)
        monkeypatch.setattr(
            "perla.meetings.copilot.get_windows_loopback_device",
            lambda: {"index": 7, "name": "Speakers (Loopback)", "maxInputChannels": 2, "defaultSampleRate": 48000.0},
        )
        monkeypatch.setitem(sys.modules, "pyaudiowpatch", fake_pa_mod)

        cap = _SystemAudioCapture(sample_rate=16000)
        mode = cap.start()
        try:
            assert mode == "windows-wasapi-loopback"
            assert opened_kwargs["input_device_index"] == 7
            assert opened_kwargs["channels"] == 2
            assert opened_kwargs["rate"] == 48000
            time.sleep(0.06)
            drained = cap.drain_audio()
            assert drained.dtype == np.float32
            assert drained.size > 0
        finally:
            cap.stop()

        assert closed_state["stopped"] is True
        assert closed_state["closed"] is True
        assert closed_state["terminated"] is True

    def test_meeting_suggestion_hooked_into_proactive_tick_never_auto_records(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_test_app(tmp_path)
        app.proactive.state_path = tmp_path / "proactive_state.json"
        app.proactive._calendar_fetcher = lambda hrs, now: (True, [], "")
        monkeypatch.setattr("perla.live_pty.get_frontmost_app", lambda: "Google Chrome")
        monkeypatch.setattr(
            "perla.live_pty.get_active_browser_tab",
            lambda _app="": ("Google Chrome", "Meet - xyz-1234-abc", "https://meet.google.com/xyz-1234-abc"),
        )

        app.proactive.tick()

        # Subtle HUD pill shown, NEVER auto-recorded, NEVER spoken aloud!
        assert app.meetings.is_recording is False
        assert app._speak_queue.empty() is True
        hud_calls = [str(c) for c in app.hud.update.call_args_list]
        assert any("meeting record karo" in c for c in hud_calls)

    def test_standalone_telegram_bridge_has_lazy_stt_transcriber(self, tmp_path: Path, monkeypatch):
        cfg = load_config(REPO_ROOT / "config.yaml")
        cfg.brain.secrets_file = str(tmp_path / "missing_secrets.env")

        init_count = {"n": 0}

        class FakeWhisper:
            def __init__(self, **kwargs):
                init_count["n"] += 1

            def transcribe(self, audio_f32, sample_rate=16000, fast_wake=False):
                return "hello from telegram voice note"

        monkeypatch.setattr("perla.stt.whisper_mlx.WhisperMLXEngine", FakeWhisper)
        if sys.platform == "win32":
            monkeypatch.setattr("perla.stt.faster_whisper_engine.FasterWhisperEngine", FakeWhisper)

        bridge = build_bridge_from_config(cfg)
        try:
            # Transcriber is wired, but Whisper is NOT instantiated until first voice note!
            assert bridge.transcriber is not None
            assert init_count["n"] == 0

            pcm = np.ones(1600, dtype=np.float32) * 0.1
            assert bridge.transcriber(pcm) == "hello from telegram voice note"
            assert init_count["n"] == 1
            # Second call reuses the lazily created engine
            assert bridge.transcriber(pcm) == "hello from telegram voice note"
            assert init_count["n"] == 1
        finally:
            bridge.notes_timers.shutdown()

    def test_brain_tools_passes_brain_config_to_vision_client(self, tmp_path: Path, monkeypatch):
        custom_cfg = BrainConfig(
            provider="gemini",
            secrets_file=str(tmp_path / "custom_secrets.env"),
            timeout_seconds=42.0,
        )
        seen_configs: list = []

        class FakeVisionClient:
            def __init__(self, config=None, **kwargs):
                seen_configs.append(config)

            def analyze_image(self, img_bytes, question, mime_type="image/jpeg"):
                return SimpleNamespace(text="Terminal showing pytest passed.", error="")

        monkeypatch.setattr(
            "perla.vision.privacy.check_active_screen_privacy",
            lambda: (SimpleNamespace(allowed=True, reason=""), {}),
        )
        monkeypatch.setattr(
            "perla.vision.capture.capture_vision_image",
            lambda: (b"jpeg-bytes", "image/jpeg", {}),
        )
        monkeypatch.setattr("perla.vision.vision_client.VisionClient", FakeVisionClient)

        brain = StandaloneBrain(config=custom_cfg)
        try:
            assert brain.tools.brain_config is custom_cfg
            out = brain.tools.execute("inspect_active_screen", {"question": "What is on screen?"})
            assert "pytest passed" in out
            assert len(seen_configs) == 1
            assert seen_configs[0] is custom_cfg
        finally:
            brain.close()
            brain.notes_timers.shutdown()

        # Direct BrainToolRegistry instantiation also forwards brain_config
        reg = BrainToolRegistry(brain_config=custom_cfg)
        try:
            seen_configs.clear()
            reg.execute("inspect_active_screen", {"question": "Check screen"})
            assert seen_configs == [custom_cfg]
        finally:
            reg.close()
            reg.notes_timers.shutdown()


# =====================================================================
# Fix 6: Zero-Disk Streaming PTY TTS + Stale _turn_sent_ts Outlier Fix
# =====================================================================


class TestFix6StreamingPtyTTSAndStaleTurnLatency:
    def test_pty_speak_text_uses_zero_disk_streaming_tts_and_preserves_fallback(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_test_app(tmp_path, backend="agy")
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        stream_calls: list[str] = []
        sync_calls: list[str] = []
        pcm_stream_calls: int = 0

        class StreamingEngine:
            def synthesize_stream(self, text: str):
                stream_calls.append(text)
                yield np.ones(1200, dtype=np.float32) * 0.15, 24000

            def synthesize(self, text: str):
                sync_calls.append(text)
                return np.ones(1200, dtype=np.float32) * 0.15, 24000

        def fake_play_pcm_stream(chunk_iter, sample_rate=24000, on_level=None, cancel_event=None, on_audio_start=None):
            nonlocal pcm_stream_calls
            pcm_stream_calls += 1
            for _samples, _sr in chunk_iter:
                if on_audio_start is not None:
                    on_audio_start()
            return True

        app.tts = StreamingEngine()
        app.playback.play_pcm_stream = fake_play_pcm_stream  # type: ignore[method-assign]

        app._speak_text("First sentence. Second sentence.")
        assert len(stream_calls) == 2
        assert pcm_stream_calls == 2
        assert sync_calls == []  # Never fell back to blocking disk WAV synthesize()!

        # Fallback path: TTS engine without synthesize_stream still works via synthesize() + _play_interruptible()
        played_fallback: list[int] = []

        class SyncOnlyEngine:
            def synthesize(self, text: str):
                sync_calls.append(text)
                return np.ones(800, dtype=np.float32) * 0.1, 24000

        app.tts = SyncOnlyEngine()
        app._play_interruptible = lambda samples, sr: (played_fallback.append(len(samples)) or True)  # type: ignore[method-assign]

        app._speak_text("Fallback works.")
        assert sync_calls == ["Fallback works."]
        assert played_fallback == [800]

    def test_stale_turn_sent_ts_ignored_and_reset_on_cancel_mute_sleep(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_test_app(tmp_path, backend="agy")
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        recorded: list[dict] = []
        app.profiler.record = lambda **kwargs: recorded.append(kwargs)  # type: ignore[method-assign]

        class StreamingEngine:
            def synthesize_stream(self, text: str):
                yield np.ones(800, dtype=np.float32) * 0.1, 24000

        app.tts = StreamingEngine()
        app.playback.play_pcm_stream = lambda it, **kw: (list(it), True)[1]  # type: ignore[method-assign]

        # 1) Bogus 68-minute stale _turn_sent_ts (>180s) MUST be ignored & cleared
        app._turn_sent_ts = time.monotonic() - 4100.0
        app._turn_stt_ms = 500.0
        app._speak_text("Done.")
        assert recorded == []
        assert app._turn_sent_ts == 0.0
        assert app._turn_stt_ms is None

        # 2) Fresh turn (1.2s) records accurate llm_ms cleanly
        app._turn_sent_ts = time.monotonic() - 1.2
        app._turn_stt_ms = 320.0
        app._speak_text("Fresh answer.")
        assert len(recorded) == 1
        assert 900.0 <= recorded[0]["llm_ms"] <= 5000.0
        assert app._turn_sent_ts == 0.0

        # 3) Reset on barge-in, stop_now, mute, and sleep command
        app._turn_sent_ts = time.monotonic()
        app.trigger_barge_in()
        assert app._turn_sent_ts == 0.0

        app._turn_sent_ts = time.monotonic()
        app.trigger_stop_now()
        assert app._turn_sent_ts == 0.0

        app._turn_sent_ts = time.monotonic()
        app.toggle_mute(True)
        assert app._turn_sent_ts == 0.0
        app.toggle_mute(False)

        app._turn_sent_ts = time.monotonic()
        assert app._handle_quick_command("Sorry badla, go to sleep") is True
        assert app._turn_sent_ts == 0.0
