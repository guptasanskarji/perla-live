"""Regression tests for CoreAudio perla-aec stall/route-change watchdog and infinite chunk-starvation fixes."""

from __future__ import annotations

import json
import os
import stat
import subprocess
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

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_app(tmp_path: Path, *, initial_timeout: float = 0.25, max_listen_seconds: float = 6.0) -> PerlaLivePTY:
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
                f"  initial_timeout: {initial_timeout}",
                "  silence_duration: 0.16",
                f"  max_listen_seconds: {max_listen_seconds}",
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


class _StallableCapture:
    """Thread-safe capture double with controllable stall, restart callback, and chunk queue."""

    def __init__(self, *, stalled: bool = False, on_restart=None) -> None:
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._stalled = stalled
        self._on_restart = on_restart
        self.using_hardware_aec = True
        self.restart_calls = 0
        self.drain_calls = 0
        self.stop_calls = 0
        self.start_calls = 0

    @property
    def is_running(self) -> bool:
        with self._lock:
            return not self._stalled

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
            if not self._chunks:
                return None
            return self._chunks.pop(0)

    def drain(self) -> None:
        with self._lock:
            self.drain_calls += 1
            self._chunks.clear()

    def drain_keep_tail(self, keep_chunks: int = 4) -> None:
        with self._lock:
            self._chunks = self._chunks[-keep_chunks:] if keep_chunks > 0 else []

    def stop(self) -> None:
        with self._lock:
            self.stop_calls += 1
            self._chunks.clear()

    def start(self) -> None:
        with self._lock:
            self.start_calls += 1

    def restart(self) -> None:
        cb = None
        with self._lock:
            self.restart_calls += 1
            self._chunks.clear()
            cb = self._on_restart
        if cb is not None:
            cb(self)


class TestRecordUtteranceStallRecovery:
    """Verify _record_utterance() never hangs infinitely on capture starvation or CoreAudio stall."""

    def test_record_utterance_exits_cleanly_when_stalled_before_speech_onset(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_app(tmp_path, initial_timeout=0.15)
        cap = _StallableCapture(stalled=True)
        app.capture = cap  # type: ignore[assignment]

        logged: list[tuple[str, dict]] = []
        monkeypatch.setattr("perla.live_pty.log_event", lambda name, **kw: logged.append((name, kw)))

        t0 = time.monotonic()
        audio = app._record_utterance(wait_timeout=0.15, silence_duration=0.16)
        elapsed = time.monotonic() - t0

        assert audio is None
        assert cap.restart_calls == 1
        assert ("capture_restarted", {"reason": "record_stalled"}) in logged
        # Must respect wall_elapsed >= (wait_timeout + 1.0) and never hang
        assert 1.05 <= elapsed < 2.5

    def test_record_utterance_exits_cleanly_when_stalled_after_barge_in_initial_chunks(
        self, tmp_path: Path, monkeypatch
    ):
        """Reproduces the exact 22:40:34 barge-in hang: initial_chunks set speech_started=True then capture stalled."""
        app = _make_app(tmp_path, initial_timeout=2.0, max_listen_seconds=15.0)
        # Keep stalled even after restart to prove we never hang forever
        cap = _StallableCapture(stalled=True)
        app.capture = cap  # type: ignore[assignment]

        logged: list[tuple[str, dict]] = []
        monkeypatch.setattr("perla.live_pty.log_event", lambda name, **kw: logged.append((name, kw)))

        initial = [np.full(1280, 4500, dtype=np.int16) for _ in range(3)]
        t0 = time.monotonic()
        audio = app._record_utterance(
            wait_timeout=2.0,
            silence_duration=0.24,
            initial_chunks=initial,
        )
        elapsed = time.monotonic() - t0

        assert audio is not None
        assert audio.shape == (1280 * 3,)
        assert cap.restart_calls == 1
        assert ("capture_restarted", {"reason": "record_stalled"}) in logged
        # Restart triggers immediately on stalled capture, then breaks cleanly after 3.0s no_chunk_sec
        assert 2.8 <= elapsed < 4.5

    def test_record_utterance_recovers_mid_utterance_when_restart_resumes_chunks(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_app(tmp_path, initial_timeout=2.0)

        speech_after = [np.full(1280, 5000, dtype=np.int16) for _ in range(3)]
        # compute_adaptive_silence_timeout enforces a 0.35s floor -> 6 chunks (0.48s) cleanly endpoints
        silence_after = [np.zeros(1280, dtype=np.int16) for _ in range(6)]

        def _recover_on_restart(c: _StallableCapture) -> None:
            c.set_stalled(False)
            # Push resumed chunks slightly asynchronously (after _restart_capture_safely's drain() finishes)
            def _feed() -> None:
                time.sleep(0.05)
                c.push_chunks(speech_after + silence_after)

            threading.Thread(target=_feed, daemon=True).start()

        cap = _StallableCapture(stalled=True, on_restart=_recover_on_restart)
        app.capture = cap  # type: ignore[assignment]

        logged: list[tuple[str, dict]] = []
        monkeypatch.setattr("perla.live_pty.log_event", lambda name, **kw: logged.append((name, kw)))

        initial = [np.full(1280, 4000, dtype=np.int16) for _ in range(2)]
        t0 = time.monotonic()
        audio = app._record_utterance(
            wait_timeout=2.0,
            silence_duration=0.16,
            initial_chunks=initial,
        )
        elapsed = time.monotonic() - t0

        assert audio is not None
        # Combined initial (2) + resumed speech (3) + trailing silence to endpoint (>=2)
        assert audio.size >= 1280 * 7
        assert cap.restart_calls == 1
        assert ("capture_restarted", {"reason": "record_stalled"}) in logged
        assert elapsed < 1.5


class TestStandbyWakeAndBargeInStallRecovery:
    """Verify standby wake recording loop and _monitor_barge_in() recover from stalled capture."""

    def test_standby_wake_recording_loop_breaks_on_starvation_and_recovers(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_app(tmp_path)
        logged: list[tuple[str, dict]] = []
        monkeypatch.setattr("perla.live_pty.log_event", lambda name, **kw: logged.append((name, kw)))
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: True)

        dispatched: list[str] = []
        dispatched_evt = threading.Event()
        app.stt = MagicMock()
        app.stt.transcribe.return_value = "Hey Perla, open notes"
        app._handle_quick_command = lambda _t: False  # type: ignore[method-assign]
        app._resolve_one_breath_remainder = lambda _a, sample_rate, fast_remainder: (fast_remainder, 0.0)  # type: ignore[method-assign]

        def fake_dispatch(query: str, stt_ms: Optional[float] = None) -> None:
            dispatched.append(query)
            dispatched_evt.set()

        app._dispatch_user_query = fake_dispatch  # type: ignore[method-assign]

        recovered_evt = threading.Event()

        def _on_restart(c: _StallableCapture) -> None:
            c.set_stalled(False)
            recovered_evt.set()

        cap = _StallableCapture(stalled=False, on_restart=_on_restart)
        app.capture = cap  # type: ignore[assignment]

        # Push 1 speech chunk to enter the standby wake recording loop, then starve capture & mark stalled!
        cap.push_chunks([np.full(1280, 5000, dtype=np.int16)])

        t = threading.Thread(target=app._voice_worker, daemon=True)
        t.start()
        try:
            # Wait briefly until the first speech chunk is consumed, then simulate CoreAudio stall
            deadline = time.monotonic() + 1.0
            while cap._chunks and time.monotonic() < deadline:
                time.sleep(0.01)
            cap.set_stalled(True)

            # Wake recording loop must break after ~2.5s starvation, restart capture, and return to standby
            assert recovered_evt.wait(timeout=4.5), "Standby wake recording loop hung on chunk starvation!"
            assert ("capture_restarted", {"reason": "wake_record_stalled"}) in logged

            # Give _restart_capture_safely time to finish drain(), then speak a full wake utterance
            time.sleep(0.08)
            speech = [np.full(1280, 4500, dtype=np.int16) for _ in range(4)]
            silence = [np.zeros(1280, dtype=np.int16) for _ in range(4)]
            cap.push_chunks(speech + silence)

            assert dispatched_evt.wait(timeout=2.0), "Standby failed to wake after stall recovery!"
            assert dispatched == ["open notes"]
        finally:
            app._stop_event.set()
            t.join(timeout=2.0)

    def test_monitor_barge_in_restarts_stalled_capture_once(self, tmp_path: Path, monkeypatch):
        app = _make_app(tmp_path)
        logged: list[tuple[str, dict]] = []
        monkeypatch.setattr("perla.live_pty.log_event", lambda name, **kw: logged.append((name, kw)))
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: True)

        cap = _StallableCapture(stalled=True)
        app.capture = cap  # type: ignore[assignment]
        app._is_speaking.set()
        app._tts_fetching.set()

        def stop_soon() -> None:
            time.sleep(0.18)
            app._stop_event.set()

        stopper = threading.Thread(target=stop_soon, daemon=True)
        stopper.start()
        app._monitor_barge_in(stale_timeout=5.0)
        stopper.join(timeout=1.0)

        assert cap.restart_calls == 1
        assert ("capture_restarted", {"reason": "barge_in_stalled"}) in logged


class TestAudioCaptureInstantDeadAecDetection:
    """Verify AudioCapture detects unexpected perla-aec exit immediately (zero 4-5s wait)."""

    def test_is_stalled_true_immediately_on_unexpected_aec_exit(self, tmp_path: Path, monkeypatch):
        if sys.platform != "darwin":
            pytest.skip("Hardware AEC subprocess path is macOS-specific")

        # Emits 2 chunks after passing startup health check, then exits with code 12 (simulating watchdog exit)
        exiting_aec = _write_fake_aec_script(
            tmp_path / "fake_aec_exit12.py",
            "\n".join(
                [
                    "import struct, sys, time",
                    "chunk = struct.pack('<1280h', *([300] * 1280))",
                    "for _ in range(3):",
                    "    sys.stdout.buffer.write(chunk)",
                    "    sys.stdout.buffer.flush()",
                    "    time.sleep(0.04)",
                    "sys.exit(12)",
                ]
            ),
        )
        monkeypatch.setattr("perla.audio.capture._is_builtin_speaker_output", lambda: True)

        cap = AudioCapture(
            sample_rate=16000,
            chunk_size=1280,
            hardware_aec=True,
            aec_binary=exiting_aec,
        )
        try:
            cap.start()
            assert cap.using_hardware_aec is True
            first = cap.read_chunk(timeout=1.0)
            assert first is not None and first.shape == (1280,)

            # Wait for subprocess to exit with code 12 -> _aec_exited & is_stalled MUST flip True immediately!
            deadline = time.monotonic() + 1.5
            while not cap._aec_exited.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)

            assert cap._aec_exited.is_set() is True
            assert cap.is_running is False
            # Even with a huge max_silence_seconds, dead AEC MUST report stalled immediately (0s wait)
            assert cap.is_stalled(max_silence_seconds=120.0) is True

            # Explicit stop clears _aec_exited and reports not stalled
            cap.stop()
            assert cap._aec_exited.is_set() is False
            assert cap.is_stalled(max_silence_seconds=0.0) is False
        finally:
            cap.stop()

    def test_restart_rechecks_should_use_hardware_aec_fresh(self, tmp_path: Path, monkeypatch):
        if sys.platform != "darwin":
            pytest.skip("Hardware AEC subprocess path is macOS-specific")

        steady_aec = _write_fake_aec_script(
            tmp_path / "fake_aec_steady.py",
            "\n".join(
                [
                    "import struct, sys, time",
                    "chunk = struct.pack('<1280h', *([200] * 1280))",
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
        on_speakers = {"val": True}
        monkeypatch.setattr("perla.audio.capture._is_builtin_speaker_output", lambda: on_speakers["val"])

        class _DummyStream:
            def __init__(self, **_kwargs):
                self.active = False

            def start(self):
                self.active = True

            def stop(self):
                self.active = False

            def close(self):
                self.active = False

        monkeypatch.setattr("perla.audio.capture.sd.InputStream", _DummyStream)
        monkeypatch.setattr(
            "perla.audio.capture.sd.query_devices",
            lambda *_a, **_kw: {"name": "MacBook Pro Microphone", "default_samplerate": 16000, "max_input_channels": 1},
        )

        cap = AudioCapture(
            sample_rate=16000,
            chunk_size=1280,
            hardware_aec=True,
            aec_binary=steady_aec,
            prefer_builtin_mic=False,
        )
        try:
            cap.start()
            assert cap.using_hardware_aec is True

            # Simulate AirPods connect -> default output no longer built-in speakers -> restart switches to PortAudio
            on_speakers["val"] = False
            cap.restart()
            assert cap.using_hardware_aec is False
            assert cap.is_running is True
            assert cap._aec_exited.is_set() is False
        finally:
            cap.stop()


class TestPerlaAecSwiftWatchdogInvariants:
    """Verify ui/PerlaAEC.swift watchdog & CoreAudio route-change listener contracts."""

    def test_perla_aec_swift_source_invariants_and_binary_check(self):
        swift_path = REPO_ROOT / "ui" / "PerlaAEC.swift"
        src = swift_path.read_text(encoding="utf-8")

        # Heap-allocated atomic callback counter incremented on successful AudioUnitRender
        assert "let callbackCount: UnsafeMutablePointer<Int32>" in src
        assert "let stopFlag: UnsafeMutablePointer<Int32>" in src
        assert "OSAtomicIncrement32Barrier(c.callbackCount)" in src
        # Monotonic 3.0s callback stall watchdog exiting with code 12
        assert "DispatchTime.now().uptimeNanoseconds" in src
        assert "CoreAudio input stalled; exiting for restart" in src
        assert "exitCode = 12" in src
        assert "3_000_000_000" in src
        # CoreAudio default input + output route-change listeners and clean removal on exit
        assert "kAudioObjectSystemObject" in src
        assert "kAudioHardwarePropertyDefaultInputDevice" in src
        assert "kAudioHardwarePropertyDefaultOutputDevice" in src
        assert "AudioObjectAddPropertyListenerBlock" in src
        assert "AudioObjectRemovePropertyListenerBlock" in src

        if sys.platform == "darwin" and not os.environ.get("CI"):
            aec_bin = REPO_ROOT / "ui" / "perla-aec"
            assert aec_bin.is_file()
            assert aec_bin.stat().st_mtime >= swift_path.stat().st_mtime, (
                "ui/perla-aec binary is older than ui/PerlaAEC.swift"
            )
            proc = subprocess.run([str(aec_bin), "--check"], capture_output=True, text=True, timeout=5.0)
            assert proc.returncode == 0
            info = json.loads(proc.stdout.strip())
            assert info.get("available") is True
            assert info.get("mode") == "rt-ringbuffer"
