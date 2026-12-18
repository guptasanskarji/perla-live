"""Regression tests for Mute -> Unmute wake recovery, AudioCapture health/restart, and barge-in safety."""

from __future__ import annotations

import stat
import sys
import threading
import time
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock

import numpy as np
import pytest

from perla.audio.capture import AudioCapture
from perla.config import load_config
from perla.live_pty import PerlaLivePTY


def _make_app(tmp_path: Path) -> PerlaLivePTY:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "ui:",
                "  enabled: false",
                "logging:",
                "  enabled: false",
                "dashboard:",
                "  enabled: false",
                "proactive:",
                "  enabled: false",
                "rag:",
                "  enabled: false",
                "wake:",
                '  phrase: "hey perla"',
                "  speech_threshold: 0.01",
                "  min_speech_seconds: 0.16",
                "  end_silence_seconds: 0.16",
                "conversation:",
                "  vad_enabled: false",
                "  barge_in: true",
                '  barge_in_speaker_mode: "adaptive"',
                "  barge_in_frames: 2",
                "  barge_in_grace_seconds: 0.0",
                "  initial_timeout: 2.0",
                "  silence_duration: 0.16",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
    app.hud = MagicMock()
    app.kws._ready = False
    return app


def _write_fake_aec_script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class _ControllableCapture:
    """Thread-safe test capture with real AudioCapture-like lifecycle & stall hooks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._running: bool = True
        self._stalled: bool = False
        self.using_hardware_aec: bool = True
        self.stop_calls: int = 0
        self.start_calls: int = 0
        self.restart_calls: int = 0
        self.drain_calls: int = 0
        self.events: list[str] = []

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def is_stalled(self, max_silence_seconds: float = 4.0) -> bool:
        with self._lock:
            return self._stalled

    def set_stalled(self, stalled: bool) -> None:
        with self._lock:
            self._stalled = stalled

    def push_chunks(self, chunks: list[np.ndarray]) -> None:
        with self._lock:
            self._chunks.extend(chunks)

    def read_chunk(self, timeout: float = 0.0) -> Optional[np.ndarray]:
        with self._lock:
            if not self._running or not self._chunks:
                return None
            return self._chunks.pop(0)

    def drain(self) -> None:
        with self._lock:
            self.drain_calls += 1
            self.events.append("drain")
            self._chunks.clear()

    def drain_keep_tail(self, keep_chunks: int = 4) -> None:
        with self._lock:
            if keep_chunks <= 0:
                self._chunks.clear()
            else:
                self._chunks = self._chunks[-keep_chunks:]

    def stop(self) -> None:
        with self._lock:
            self.stop_calls += 1
            self._running = False
            self._chunks.clear()
            self.events.append("stop")

    def start(self) -> None:
        with self._lock:
            self.start_calls += 1
            self._running = True
            self._stalled = False
            self.events.append("start")

    def restart(self) -> None:
        with self._lock:
            self.restart_calls += 1
            self._running = True
            self._stalled = False
            self._chunks.clear()
            self.events.append("restart")


class _LegacyMockCapture:
    """Mock capture without `.restart()` to verify stop()+start() fallback."""

    def __init__(self) -> None:
        self.stop_calls = 0
        self.start_calls = 0
        self.drain_calls = 0
        self.using_hardware_aec = False

    def read_chunk(self, timeout: float = 0.0) -> Optional[np.ndarray]:
        return None

    def drain(self) -> None:
        self.drain_calls += 1

    def stop(self) -> None:
        self.stop_calls += 1

    def start(self) -> None:
        self.start_calls += 1


class TestAudioCaptureHealthAndRestart:
    """Real AudioCapture health tracking, stall detection, and thread-safe restart."""

    def test_is_stalled_detects_dead_aec_proc_and_recovers_on_restart(self, tmp_path: Path, monkeypatch):
        if sys.platform != "darwin":
            pytest.skip("Hardware AEC subprocess path is macOS-specific")

        fake_aec = _write_fake_aec_script(
            tmp_path / "fake_aec_stream.py",
            "\n".join(
                [
                    "import struct, sys, time",
                    "chunk = struct.pack('<1280h', *([400] * 1280))",
                    "while True:",
                    "    try:",
                    "        sys.stdout.buffer.write(chunk)",
                    "        sys.stdout.buffer.flush()",
                    "        time.sleep(0.02)",
                    "    except BrokenPipeError:",
                    "        break",
                ]
            ),
        )
        monkeypatch.setattr("perla.audio.capture._is_builtin_speaker_output", lambda: True)

        cap = AudioCapture(
            sample_rate=16000,
            chunk_size=1280,
            hardware_aec=True,
            aec_binary=fake_aec,
        )
        try:
            # Before start: not running, NOT stalled
            assert cap.is_running is False
            assert cap.is_stalled(max_silence_seconds=0.05) is False

            cap.start()
            assert cap.is_running is True
            assert cap.using_hardware_aec is True

            # Wait for at least one real PCM chunk from the helper
            chunk = cap.read_chunk(timeout=1.0)
            assert chunk is not None and chunk.shape == (1280,)
            assert cap.is_stalled(max_silence_seconds=1.0) is False

            # Simulate AEC subprocess crashing/dying unexpectedly
            proc = cap._aec_proc
            assert proc is not None
            proc.kill()
            proc.wait(timeout=1.0)
            deadline = time.monotonic() + 1.0
            while cap.is_running and time.monotonic() < deadline:
                time.sleep(0.01)

            assert cap.is_running is False
            assert cap.is_stalled(max_silence_seconds=60.0) is True

            # Restart must recover cleanly and stream fresh chunks again
            cap.restart()
            assert cap.is_running is True
            assert cap.is_stalled(max_silence_seconds=1.0) is False
            fresh = cap.read_chunk(timeout=1.0)
            assert fresh is not None and fresh.shape == (1280,)

            # Explicit stop: not running, NOT stalled
            cap.stop()
            assert cap.is_running is False
            assert cap.is_stalled(max_silence_seconds=0.0) is False
        finally:
            cap.stop()

    def test_is_stalled_detects_silent_hung_aec_and_concurrent_restarts_are_thread_safe(
        self, tmp_path: Path, monkeypatch
    ):
        if sys.platform != "darwin":
            pytest.skip("Hardware AEC subprocess path is macOS-specific")

        # Stays alive but never emits stdout bytes (simulates CoreAudio VoiceProcessingIO stall)
        hung_aec = _write_fake_aec_script(
            tmp_path / "fake_aec_hung.py",
            "\n".join(
                [
                    "import sys, time",
                    "while True:",
                    "    time.sleep(0.2)",
                ]
            ),
        )
        monkeypatch.setattr("perla.audio.capture._is_builtin_speaker_output", lambda: True)

        cap = AudioCapture(
            sample_rate=16000,
            chunk_size=1280,
            hardware_aec=True,
            aec_binary=hung_aec,
        )
        try:
            cap.start()
            assert cap.is_running is True
            assert cap.is_stalled(max_silence_seconds=0.25) is False
            time.sleep(0.32)
            assert cap.is_running is True
            assert cap.is_stalled(max_silence_seconds=0.25) is True

            # Concurrent restart/start/stop stress under lifecycle lock
            errors: list[Exception] = []

            def _worker(idx: int) -> None:
                try:
                    if idx % 2 == 0:
                        cap.restart()
                    else:
                        cap.stop()
                        cap.start()
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=6.0)

            assert errors == []
            assert cap.is_running is True
        finally:
            cap.stop()
            assert cap.is_running is False


class TestMuteUnmuteWakeRecovery:
    """End-to-end mute -> unmute -> Hey Perla wake, PTT, watchdog, and barge-in recovery."""

    def test_toggle_mute_unmute_resets_stale_state_and_wakes_immediately(self, tmp_path: Path, monkeypatch):
        app = _make_app(tmp_path)
        capture = _ControllableCapture()
        app.capture = capture  # type: ignore[assignment]
        app.stt = MagicMock()
        app.stt.transcribe.return_value = "Hey Perla, open calendar"

        vad_resets = {"n": 0}
        orig_vad_reset = app.vad.reset
        app.vad.reset = lambda: (vad_resets.__setitem__("n", vad_resets["n"] + 1), orig_vad_reset())[1]  # type: ignore[method-assign]

        kws_resets = {"n": 0}
        orig_kws_reset = app.kws.reset
        app.kws.reset = lambda: (kws_resets.__setitem__("n", kws_resets["n"] + 1), orig_kws_reset())[1]  # type: ignore[method-assign]

        logged_events: list[tuple[str, dict]] = []
        monkeypatch.setattr("perla.live_pty.log_event", lambda name, **kw: logged_events.append((name, kw)))
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: True)

        dispatched: list[str] = []
        dispatched_evt = threading.Event()

        def fake_dispatch(query: str, stt_ms: Optional[float] = None) -> None:
            dispatched.append(query)
            dispatched_evt.set()

        app._dispatch_user_query = fake_dispatch  # type: ignore[method-assign]
        app._handle_quick_command = lambda _text: False  # type: ignore[method-assign]
        app._resolve_one_breath_remainder = lambda _audio, sample_rate, fast_remainder: (fast_remainder, 0.0)  # type: ignore[method-assign]

        t = threading.Thread(target=app._voice_worker, daemon=True)
        t.start()
        try:
            # 1) Mute: _voice_worker MUST release microphone via capture.stop()
            app.toggle_mute(True)
            deadline = time.monotonic() + 1.5
            while capture.stop_calls < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert capture.stop_calls == 1
            assert capture.is_running is False

            # Simulate stale speaking/barge-in/cancel state left over before unmute
            app._is_speaking.set()
            app._barge_in_event.set()
            app._brain_cancel_event.set()
            app._follow_up_event.set()
            app._barge_in_audio = [np.zeros(1280, dtype=np.int16)]
            app._consecutive_empty_follow_ups = 3

            # 2) Unmute: stale state cleared immediately, _voice_worker restarts capture + resets VAD/KWS
            app.toggle_mute(False)
            assert not app.is_muted
            assert not app._is_speaking.is_set()
            assert not app._barge_in_event.is_set()
            assert not app._brain_cancel_event.is_set()
            assert not app._follow_up_event.is_set()
            assert app._barge_in_audio is None
            assert app._consecutive_empty_follow_ups == 0

            deadline = time.monotonic() + 1.5
            while capture.restart_calls < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert capture.restart_calls == 1
            assert capture.is_running is True
            assert vad_resets["n"] >= 2
            assert kws_resets["n"] >= 2
            assert ("capture_restarted", {"reason": "unmute"}) in logged_events

            # 3) Speak "Hey Perla, open calendar" right after unmute -> MUST wake immediately!
            speech = [np.full(1280, 4500, dtype=np.int16) for _ in range(4)]
            silence = [np.zeros(1280, dtype=np.int16) for _ in range(4)]
            capture.push_chunks(speech + silence)

            assert dispatched_evt.wait(timeout=2.0), "Wake phrase failed to trigger after unmute!"
            assert dispatched == ["open calendar"]
        finally:
            app._stop_event.set()
            t.join(timeout=2.0)

    def test_unmute_restart_falls_back_to_stop_and_start_for_legacy_mock_capture(self, tmp_path: Path):
        app = _make_app(tmp_path)
        legacy = _LegacyMockCapture()
        app.capture = legacy  # type: ignore[assignment]

        t = threading.Thread(target=app._voice_worker, daemon=True)
        t.start()
        try:
            app.toggle_mute(True)
            deadline = time.monotonic() + 1.0
            while legacy.stop_calls < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert legacy.stop_calls == 1

            app.toggle_mute(False)
            deadline = time.monotonic() + 1.0
            while legacy.start_calls < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert legacy.stop_calls >= 2
            assert legacy.start_calls == 1
        finally:
            app._stop_event.set()
            t.join(timeout=2.0)

    def test_push_to_talk_while_muted_unmutes_and_restarts_capture_before_recording(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_app(tmp_path)
        capture = _ControllableCapture()
        app.capture = capture  # type: ignore[assignment]
        app.stt = MagicMock()
        app.stt.transcribe.return_value = "check my calendar"
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: True)

        capture_was_running_on_record = {"val": False}
        dispatched: list[str] = []
        done_evt = threading.Event()

        def fake_record_utterance(**_kwargs):
            capture_was_running_on_record["val"] = capture.is_running
            return np.full(3200, 3000, dtype=np.int16)

        def fake_dispatch(query: str, stt_ms: Optional[float] = None) -> None:
            dispatched.append(query)
            done_evt.set()

        app._record_utterance = fake_record_utterance  # type: ignore[method-assign]
        app._transcribe_utterance = lambda _audio, sample_rate, stream_final=None: "check my calendar"  # type: ignore[method-assign]
        app._handle_quick_command = lambda _text: False  # type: ignore[method-assign]
        app._dispatch_user_query = fake_dispatch  # type: ignore[method-assign]

        t = threading.Thread(target=app._voice_worker, daemon=True)
        t.start()
        try:
            # Mute first so mic is released
            app.toggle_mute(True)
            deadline = time.monotonic() + 1.0
            while capture.stop_calls < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert capture.is_running is False

            # Trigger PTT while muted -> must unmute, restart capture, then record & dispatch
            app.trigger_push_to_talk()
            assert not app.is_muted
            assert done_evt.wait(timeout=2.0), "PTT while muted did not complete utterance!"
            assert capture.restart_calls == 1
            assert capture_was_running_on_record["val"] is True
            assert dispatched == ["check my calendar"]
        finally:
            app._stop_event.set()
            t.join(timeout=2.0)

    def test_standby_watchdog_auto_restarts_stalled_capture_with_rate_limit(self, tmp_path: Path, monkeypatch):
        app = _make_app(tmp_path)
        capture = _ControllableCapture()
        # Keep stalled=True even after restart to prove watchdog rate-limits and doesn't spin!
        restart_events: list[float] = []

        def stubborn_restart() -> None:
            capture.restart_calls += 1
            restart_events.append(time.monotonic())

        capture.restart = stubborn_restart  # type: ignore[method-assign]
        capture.set_stalled(True)
        app.capture = capture  # type: ignore[assignment]

        logged_events: list[tuple[str, dict]] = []
        monkeypatch.setattr("perla.live_pty.log_event", lambda name, **kw: logged_events.append((name, kw)))

        vad_resets = {"n": 0}
        orig_vad_reset = app.vad.reset
        app.vad.reset = lambda: (vad_resets.__setitem__("n", vad_resets["n"] + 1), orig_vad_reset())[1]  # type: ignore[method-assign]

        t = threading.Thread(target=app._voice_worker, daemon=True)
        t.start()
        try:
            # Wait for first auto-restart, then let loop spin ~200ms to confirm rate limit holds
            deadline = time.monotonic() + 1.5
            while capture.restart_calls < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.2)

            assert capture.restart_calls == 1
            assert vad_resets["n"] >= 1
            assert ("capture_restarted", {"reason": "stalled"}) in logged_events
        finally:
            app._stop_event.set()
            t.join(timeout=2.0)

    def test_monitor_barge_in_exits_immediately_on_mute(self, tmp_path: Path, monkeypatch):
        app = _make_app(tmp_path)
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: True)

        # Keep speaking active while chunks flow; mute on 3rd chunk must exit immediately
        reads = {"n": 0}
        quiet = np.zeros(1280, dtype=np.int16)

        def fake_read():
            reads["n"] += 1
            if reads["n"] == 3:
                app._muted_event.set()
            return quiet

        app.capture.read_chunk = fake_read  # type: ignore[method-assign]
        app._is_speaking.set()
        app._tts_fetching.set()

        t0 = time.monotonic()
        app._monitor_barge_in(stale_timeout=5.0)
        elapsed = time.monotonic() - t0

        assert reads["n"] == 3
        assert elapsed < 0.5

        # Already muted on entry -> immediate no-op return without reading any chunk
        reads["n"] = 0
        app._monitor_barge_in(stale_timeout=5.0)
        assert reads["n"] == 0

    def test_monitor_barge_in_self_recovers_from_stuck_is_speaking(self, tmp_path: Path, monkeypatch):
        app = _make_app(tmp_path)
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: True)

        # Case A: Stuck _is_speaking with real AudioPlayback (is_playing=False), not armed, not fetching, rms=0.0
        # Even when capture is returning None (starved), _monitor_barge_in MUST escape and clear _is_speaking!
        app.capture.read_chunk = lambda timeout=0.0: None  # type: ignore[method-assign]
        app._is_speaking.set()
        app._barge_in_armed.clear()
        app._tts_fetching.clear()
        app._current_tts_rms = 0.0
        assert app.playback.is_playing is False

        t0 = time.monotonic()
        app._monitor_barge_in(stale_timeout=0.12)
        elapsed = time.monotonic() - t0

        assert app._is_speaking.is_set() is False
        assert 0.10 <= elapsed < 1.0

        # Case B: Legitimate TTS network fetch (_tts_fetching=True) MUST NOT prematurely clear _is_speaking
        app._is_speaking.set()
        app._tts_fetching.set()

        def stop_later() -> None:
            time.sleep(0.18)
            app._stop_event.set()

        stopper = threading.Thread(target=stop_later, daemon=True)
        stopper.start()
        app._monitor_barge_in(stale_timeout=0.05)
        stopper.join(timeout=1.0)
        assert app._is_speaking.is_set() is True
