"""Wave QA-3 regression tests: P2 subprocess/FD cleanup, interruptible say, wall-clock alarms, Telegram hardening, and RT audio."""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from perla.actions.commands import InstantCommandEngine, SafetyGate
from perla.audio.capture import AudioCapture
from perla.audio.cues import AudioCues
from perla.brain.engine import StandaloneBrain
from perla.brain.providers import ResolvedProvider
from perla.brain.streaming_client import OpenAICompatStreamingClient, parse_sse_stream
from perla.bridge.telegram import REMOTE_SAFE_BRAIN_TOOLS, TelegramBridge
from perla.config import BrainConfig, CuesConfig, load_config
from perla.live_pty import PerlaLivePTY
from perla.memory.store import PersonalMemoryManager, _is_missing_fts5_error
from perla.tts.macos_fallback import MacOSFallbackTTS
from perla.ui.hud import PerlaHUD
from perla.utils import context as ctx_mod
from perla.utils.notes_timers import NotesAndTimersManager, parse_clock_time_seconds
from perla.utils.subprocess_utils import close_proc_pipes, reap_popen_async, win_no_window_kwargs


class TestQA3SubprocessAndMacOSFallback:
    """BUG-P2-01 & BUG-P2-02."""

    def test_reaper_and_hud_stop_clean_up_procs_and_pipes(self, tmp_path: Path, monkeypatch):
        waited = threading.Event()
        closed = {"in": False, "out": False, "err": False}

        class FakePipe:
            def __init__(self, key: str) -> None:
                self._key = key

            def close(self) -> None:
                closed[self._key] = True

        class FakeProc:
            def __init__(self) -> None:
                self.stdin = FakePipe("in")
                self.stdout = FakePipe("out")
                self.stderr = FakePipe("err")
                self._rc = 0

            def poll(self):
                return self._rc

            def wait(self, timeout=None):
                waited.set()
                return 0

            def terminate(self):
                pass

            def kill(self):
                pass

        p = FakeProc()
        reap_popen_async(p, timeout=1.0)
        assert waited.wait(timeout=1.5)
        time.sleep(0.03)
        assert closed == {"in": True, "out": True, "err": True}

        # AudioCues non-blocking afplay schedules reaper
        chime = tmp_path / "wake.wav"
        chime.write_bytes(b"RIFF")
        reaped: list[object] = []
        monkeypatch.setattr("perla.audio.cues.sys.platform", "darwin")
        monkeypatch.setattr("perla.audio.cues.subprocess.Popen", lambda *a, **kw: FakeProc())
        monkeypatch.setattr("perla.audio.cues.reap_popen_async", lambda proc, **kw: reaped.append(proc))
        cues = AudioCues(CuesConfig(enabled=True, wake_detected=str(chime)))
        cues.play_wake(blocking=False)
        assert len(reaped) == 1

        # PerlaHUD.stop() closes all pipes even when terminate() is needed
        hud = PerlaHUD(tmp_path, enabled=False)
        hud_closed = {"in": False, "out": False}
        hud_proc = SimpleNamespace(
            stdin=SimpleNamespace(close=lambda: hud_closed.__setitem__("in", True)),
            stdout=SimpleNamespace(close=lambda: hud_closed.__setitem__("out", True)),
            stderr=None,
            wait=MagicMock(side_effect=[TimeoutError("slow"), 0]),
            terminate=MagicMock(),
            kill=MagicMock(),
        )
        hud._proc = hud_proc  # type: ignore[assignment]
        hud.stop()
        assert hud_proc.terminate.called
        assert hud_closed == {"in": True, "out": True}
        close_proc_pipes(None)  # no-op safety

    def test_macos_fallback_say_is_immediately_interruptible(self, monkeypatch):
        terminated = threading.Event()
        waited = {"n": 0}

        class FakeSayProc:
            def __init__(self) -> None:
                self.returncode: int | None = None

            def poll(self):
                return self.returncode

            def terminate(self):
                terminated.set()
                self.returncode = -15

            def wait(self, timeout=None):
                waited["n"] += 1
                return self.returncode or 0

            def kill(self):
                terminated.set()
                self.returncode = -9

        monkeypatch.setattr("perla.tts.macos_fallback.subprocess.Popen", lambda *a, **kw: FakeSayProc())
        cancel = threading.Event()

        def _barge_in():
            time.sleep(0.05)
            cancel.set()

        threading.Thread(target=_barge_in, daemon=True).start()
        t0 = time.monotonic()
        ok = MacOSFallbackTTS.speak("Long fallback speech sentence.", cancel_event=cancel)
        elapsed = time.monotonic() - t0
        assert ok is False
        assert terminated.is_set()
        assert waited["n"] >= 1
        assert elapsed < 1.0


class TestQA3StreamingClientAndAlarms:
    """BUG-P2-03 & BUG-P2-04."""

    def test_sse_ignores_non_dict_json_and_cancel_calls_socket_shutdown(self):
        lines = [
            'data: [1, 2, 3]\n',
            'data: "keepalive"\n',
            'data: null\n',
            'data: 42\n',
            'data: {"choices": [{"delta": {"content": "Hello!"}}]}\n',
            'data: [DONE]\n',
        ]
        res = parse_sse_stream(lines)
        assert res.content == "Hello!"

        # _watch_cancel calls sock.shutdown(SHUT_RDWR) BEFORE conn.close()
        events: list[str] = []
        shutdown_called = threading.Event()

        class FakeSock:
            def shutdown(self, how):
                events.append(f"shutdown:{how}")
                shutdown_called.set()

        class FakeResp:
            status = 200

            def readline(self):
                shutdown_called.wait(timeout=1.5)
                raise OSError("socket shutdown")

        class FakeConn:
            def __init__(self):
                self.sock = FakeSock()

            def request(self, *a, **kw):
                pass

            def getresponse(self):
                return FakeResp()

            def close(self):
                events.append("close")

        client = OpenAICompatStreamingClient()
        client._open_connection = lambda parsed, timeout: FakeConn()  # type: ignore[method-assign]
        prov = ResolvedProvider(
            name="groq",
            display_name="Groq",
            base_url="https://api.groq.com/openai/v1",
            model="llama",
            api_key="key",
        )
        cancel = threading.Event()

        def _cancel_soon():
            time.sleep(0.04)
            cancel.set()

        threading.Thread(target=_cancel_soon, daemon=True).start()
        stream_res = client.stream_chat(prov, [{"role": "user", "content": "hi"}], cancel_event=cancel)
        assert stream_res.cancelled is True
        assert f"shutdown:{socket.SHUT_RDWR}" in events
        assert events.index(f"shutdown:{socket.SHUT_RDWR}") < events.index("close")

    def test_kal_raat_12_baje_and_wall_clock_sleep_resilient_alarm(self, tmp_path: Path):
        # BUG-P2-04a: "kal raat 12 baje" at May 10 14:00 = May 12 00:00 (34 hours away, NOT 10 hours!)
        ref = datetime(2026, 5, 10, 14, 0, tzinfo=timezone.utc)
        secs_kal, _ = parse_clock_time_seconds("kal raat 12 baje yaad dilana", now=ref)
        assert secs_kal is not None
        assert secs_kal == 34 * 3600

        secs_aaj, _ = parse_clock_time_seconds("aaj raat 12 baje yaad dilana", now=ref)
        assert secs_aaj is not None
        assert secs_aaj == 10 * 3600

        # BUG-P2-04b: Wall-clock scheduler fires immediately if wall-clock jumps past fire_at_epoch (OS sleep)
        fired: list[tuple[str, str]] = []
        fired_ev = threading.Event()

        def _on_fired(title: str, msg: str) -> None:
            fired.append((title, msg))
            fired_ev.set()

        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
            on_timer_fired=_on_fired,
        )
        try:
            nt.set_timer(3600, label="Post-sleep alarm")
            # Simulate Mac waking up after 2 hours of sleep: wall clock is now past fire_at_epoch!
            with nt._lock:
                for entry in nt._timers.values():
                    entry.fire_at_epoch = time.time() - 5.0
                nt._sched_wake.set()
            assert fired_ev.wait(timeout=1.5)
            assert any("Post-sleep alarm" in msg for _t, msg in fired)
        finally:
            nt.shutdown()


class TestQA3StandbyTelegramWindowsMemoryAndAudio:
    """BUG-P2-05, BUG-P2-07, BUG-P2-08, BUG-P2-09, BUG-P2-10."""

    def test_standby_12s_recording_breaks_immediately_on_mute_or_ptt(self, tmp_path: Path, monkeypatch):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\nlogging:\n  enabled: false\nconversation:\n  vad_enabled: false\n", encoding="utf-8")
        cfg = load_config(cfg_path)
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app.kws._ready = False
        app.stt = MagicMock()

        loud_chunk = np.full(1280, 6000, dtype=np.int16)
        reads = {"n": 0}

        def fake_read_chunk():
            reads["n"] += 1
            if reads["n"] == 3:
                app._muted_event.set()
            if reads["n"] >= 6:
                app._stop_event.set()
            return loud_chunk

        app.capture.read_chunk = fake_read_chunk  # type: ignore[method-assign]
        t = threading.Thread(target=app._voice_worker, daemon=True)
        t.start()
        time.sleep(0.15)
        app._stop_event.set()
        t.join(timeout=1.5)
        # Broke out immediately on mute — did NOT record 12s or call STT!
        assert app.stt.transcribe.call_count == 0

    def test_telegram_bridge_restricts_remote_tools_and_closes_brain_on_stop(self, tmp_path: Path):
        brain = StandaloneBrain(
            config=BrainConfig(provider="groq"),
            memory=PersonalMemoryManager(memory_dir=tmp_path / "mem"),
            notes_timers=NotesAndTimersManager(notes_path=tmp_path / "n.md", state_path=tmp_path / "t.json"),
        )
        brain_closed = {"val": False}
        orig_close = brain.close

        def tracked_close():
            brain_closed["val"] = True
            orig_close()

        brain.close = tracked_close  # type: ignore[method-assign]

        api_aborted = {"val": False}
        fake_api = SimpleNamespace(
            abort_active=lambda: api_aborted.__setitem__("val", True),
            get_updates=lambda **kw: [],
        )
        bridge = TelegramBridge(
            bot_token="123456:fake",
            allowed_chat_id="42",
            memory=brain.memory,
            notes_timers=brain.notes_timers,
            brain=brain,
            api_client=fake_api,  # type: ignore[arg-type]
        )
        try:
            # Caller-owned brain.tools must NOT be mutated in place (NEW-P1-01)
            assert brain.tools.allowed_tools is None
            # TelegramBridge's isolated brain MUST strictly enforce REMOTE_SAFE_BRAIN_TOOLS
            schema_names = {s["function"]["name"] for s in bridge.brain.tools.schemas()}
            assert schema_names.issubset(REMOTE_SAFE_BRAIN_TOOLS)
            assert "inspect_active_screen" not in schema_names
            assert "read_local_document" not in schema_names
            assert "read_clipboard" not in schema_names

            # Even a direct forced call to blocked tools on bridge.brain is refused!
            blocked_out = bridge.brain.tools.execute("read_local_document", {"path": "/etc/hosts"})
            assert "disabled in remote safety mode" in blocked_out
            blocked_screen = bridge.brain.tools.execute("inspect_active_screen", {"question": "look"})
            assert "disabled in remote safety mode" in blocked_screen
        finally:
            bridge.stop()
            bridge.notes_timers.shutdown()
        assert api_aborted["val"] is True
        # Caller-owned brain must NOT be closed by TelegramBridge.stop() (QA-5 P2)
        assert brain_closed["val"] is False
        brain.close()
        assert brain_closed["val"] is True

    def test_windows_no_window_applescript_escape_and_nontext_clipboard(self, monkeypatch):
        # CREATE_NO_WINDOW helper
        monkeypatch.setattr("perla.utils.subprocess_utils.sys.platform", "win32")
        monkeypatch.setattr("perla.utils.subprocess_utils.subprocess.CREATE_NO_WINDOW", 0x08000000, raising=False)
        assert win_no_window_kwargs() == {"creationflags": 0x08000000}

        # AppleScript _keystroke escapes backslash BEFORE quote
        scripts: list[str] = []
        eng = InstantCommandEngine(SafetyGate(dry_run=False))
        monkeypatch.setattr("perla.actions.commands.has_accessibility_permission", lambda: True)
        eng._run_osascript = lambda s, timeout=2.5: (scripts.append(s) or True, "")  # type: ignore[method-assign]
        ok, _ = eng._keystroke('\\"', [])
        assert ok is True
        assert 'keystroke "\\\\\\""' in scripts[-1]

        # Non-text clipboard (e.g. copied PNG image) is NOT clobbered by read_selected_or_clipboard()
        wrote_clip = {"n": 0}
        monkeypatch.setattr(ctx_mod.sys, "platform", "darwin")
        monkeypatch.setattr(ctx_mod, "has_accessibility_permission", lambda: True)
        monkeypatch.setattr(ctx_mod, "read_clipboard", lambda timeout=1.5: "")
        monkeypatch.setattr(ctx_mod, "_macos_clipboard_has_non_text_data", lambda: True)
        monkeypatch.setattr(ctx_mod, "_write_clipboard", lambda txt: wrote_clip.__setitem__("n", wrote_clip["n"] + 1))
        snippet, source = ctx_mod.read_selected_or_clipboard()
        assert (snippet, source) == ("", "")
        assert wrote_clip["n"] == 0

    def test_memory_wal_transient_lock_preserves_fts5_and_atomic_markdown(self, tmp_path: Path):
        # Transient lock errors must NOT be classified as missing FTS5
        assert _is_missing_fts5_error(sqlite3.OperationalError("database is locked")) is False
        assert _is_missing_fts5_error(sqlite3.OperationalError("no such module: fts5")) is True

        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        mem.remember("I love masala chai")
        with mem._connect() as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            busy = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(busy) >= 5000
        assert mem._fts5_available is True
        assert "masala chai" in mem.memory_path.read_text(encoding="utf-8")

    def test_phase_continuous_resampling_and_perla_aec_rt_safety(self):
        # 1) Phase-continuous resampling 44100 -> 16000 over 50 blocks produces exact sample count (no drift!)
        cap = AudioCapture(sample_rate=16000, chunk_size=1280, max_queue_chunks=200)
        cap._hw_sample_rate = 44100
        # 50 blocks of 882 samples at 44100 Hz = exactly 1.0 second = 16000 samples @ 16 kHz!
        t = np.arange(44100, dtype=np.float64) / 44100.0
        tone = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype(np.int16)
        for i in range(50):
            cap._push_samples(tone[i * 882 : (i + 1) * 882])
        chunks: list[np.ndarray] = []
        while True:
            c = cap.read_chunk()
            if c is None:
                break
            chunks.append(c)
        total_out = sum(c.size for c in chunks) + cap._pending.size
        assert abs(total_out - 16000) <= 2

        # 2) ui/PerlaAEC.swift uses lock-free ring buffer + DispatchSource and compiled binary passes --check
        repo_root = Path(__file__).resolve().parent.parent
        swift_src = (repo_root / "ui" / "PerlaAEC.swift").read_text(encoding="utf-8")
        assert "LockFreePCMRingBuffer" in swift_src
        assert "DispatchSource.makeSignalSource" in swift_src
        if sys.platform == "darwin":
            aec_bin = repo_root / "ui" / "perla-aec"
            assert aec_bin.is_file()
            if not os.environ.get("CI"):
                proc = subprocess.run([str(aec_bin), "--check"], capture_output=True, text=True, timeout=5.0)
                assert proc.returncode == 0
                info = json.loads(proc.stdout.strip())
                assert info.get("available") is True
                assert info.get("mode") == "rt-ringbuffer"
