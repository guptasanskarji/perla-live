"""Wave QA-1 regression tests: P0 critical crashes/deadlocks, live-confirmed P1, and test log hygiene."""

from __future__ import annotations

import json
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from perla.actions.commands import InstantCommandEngine, SafetyGate, search_local_files
from perla.audio.playback import AudioPlayback
from perla.brain.tools import BrainToolRegistry
from perla.bridge.telegram import TelegramBridge
from perla.config import PerlaConfig, load_config
from perla.live_pty import PerlaLivePTY, _QueuedSpeech
from perla.memory.store import PersonalMemoryManager
from perla.proactive import SPEAK, ProactiveNotification, ProactiveScheduler
from perla.tts.edge_tts_engine import EdgeTTSEngine
from perla.utils import logging_manager
from perla.web.dashboard import DashboardPaths, DashboardServer


def _make_app(tmp_path: Path, backend: str = "agy") -> PerlaLivePTY:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("ui:\n  enabled: false\nlogging:\n  enabled: false\n", encoding="utf-8")
    cfg = load_config(cfg_path)
    app = PerlaLivePTY(cfg, tmp_path, backend=backend, config_path=cfg_path)
    app.hud = MagicMock()
    return app


class TestQA1LogIsolation:
    """BUG-P3-01: pytest must NEVER write to real ~/.perla/logs/events.jsonl."""

    def test_log_event_isolated_to_tmp_path(self):
        real_events = Path.home() / ".perla" / "logs" / "events.jsonl"
        before_size = real_events.stat().st_size if real_events.is_file() else -1

        logging_manager.log_event("qa1_isolation_probe", detail="never_touch_home")
        logging_manager._EVENT_WRITER.flush(timeout=1.0)

        iso_events = logging_manager.resolve_log_dir() / "events.jsonl"
        assert iso_events.is_file()
        assert "qa1_isolation_probe" in iso_events.read_text(encoding="utf-8")
        assert iso_events.resolve() != real_events.resolve()

        after_size = real_events.stat().st_size if real_events.is_file() else -1
        assert after_size == before_size


class TestQA1FindFilesAndWindowsOpen:
    """BUG-P0-01 & BUG-P0-02: search_local_files signature + os.startfile safety."""

    def test_unmocked_find_files_tool_and_telegram_bridge(self, tmp_path: Path, monkeypatch):
        desktop = tmp_path / "Desktop"
        desktop.mkdir()
        target = desktop / "quarterly_budget_qa1.pdf"
        target.write_text("budget", encoding="utf-8")

        # Point Path.home() to tmp_path and force cross-platform walk (no Spotlight index needed on tmp_path)
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        monkeypatch.setattr("perla.actions.commands.sys.platform", "linux")

        # Both limit= and backward-compatible max_results= work
        assert search_local_files("quarterly_budget_qa1", roots=[desktop], limit=2) == [target]
        assert search_local_files("quarterly_budget_qa1", roots=[desktop], max_results=2) == [target]

        # Real BrainToolRegistry.execute("find_files", ...) — unmocked!
        reg = BrainToolRegistry(
            memory=PersonalMemoryManager(memory_dir=tmp_path / "mem"),
        )
        try:
            tool_out = reg.execute("find_files", {"query": "quarterly_budget_qa1", "max_results": 3})
            assert "quarterly_budget_qa1.pdf" in tool_out
        finally:
            reg.close()
            reg.notes_timers.shutdown()

        # Real TelegramBridge.process_text("find file ...") — unmocked!
        bridge = TelegramBridge(
            bot_token="123456:fake",
            allowed_chat_id="42",
            memory=PersonalMemoryManager(memory_dir=tmp_path / "mem2"),
        )
        try:
            tg_out = bridge.process_text("find file quarterly_budget_qa1")
            assert "quarterly_budget_qa1.pdf" in tg_out
        finally:
            bridge.notes_timers.shutdown()

    def test_windows_open_uses_os_startfile_not_cmd_shell(self, monkeypatch):
        started: list[str] = []
        popen_called = {"n": 0}

        monkeypatch.setattr("perla.actions.commands.sys.platform", "win32")
        monkeypatch.setattr(
            "perla.actions.commands.os.startfile",
            lambda target: started.append(str(target)),
            raising=False,
        )
        monkeypatch.setattr(
            "perla.actions.commands.subprocess.Popen",
            lambda *a, **kw: popen_called.__setitem__("n", popen_called["n"] + 1),
        )

        eng = InstantCommandEngine(SafetyGate(dry_run=False))
        evil_path = r"C:\Users\me\report & calc.exe | whoami ^ test.pdf"
        ok, err = eng._win_open_app(evil_path)
        assert ok is True
        assert err == ""
        assert started == [evil_path]
        assert popen_called["n"] == 0


class TestQA1EdgeTTSEngine:
    """BUG-P0-03: executor offload, cancel_event unblocks hanging ffmpeg, reap wait, CREATE_NO_WINDOW."""

    def test_stdin_write_off_loop_thread_and_cancel_unblocks_and_reaps(self, monkeypatch):
        write_threads: list[str] = []
        popen_kwargs_seen: list[dict] = []
        terminated = threading.Event()
        waited = {"count": 0}
        pipes_closed = {"in": False, "out": False, "err": False}

        class FakeStdin:
            def write(self, data: bytes) -> int:
                write_threads.append(threading.current_thread().name)
                return len(data)

            def flush(self) -> None:
                pass

            def close(self) -> None:
                pipes_closed["in"] = True

        class FakeStdout:
            def __init__(self) -> None:
                self._sent_first = False

            def read(self, n: int) -> bytes:
                if not self._sent_first:
                    self._sent_first = True
                    return np.ones(64, dtype=np.float32).tobytes()
                # Simulate hanging ffmpeg waiting for more input until terminated!
                terminated.wait(timeout=3.0)
                return b""

            def close(self) -> None:
                pipes_closed["out"] = True

        class FakeStderr:
            def read(self) -> bytes:
                return b""

            def close(self) -> None:
                pipes_closed["err"] = True

        class FakeProc:
            def __init__(self) -> None:
                self.stdin = FakeStdin()
                self.stdout = FakeStdout()
                self.stderr = FakeStderr()
                self._rc: int | None = None

            def poll(self):
                return self._rc

            def terminate(self) -> None:
                terminated.set()
                # Force kill fallback path too by raising once on wait if needed
                self._rc = None

            def kill(self) -> None:
                terminated.set()
                self._rc = -9

            def wait(self, timeout=None) -> int:
                waited["count"] += 1
                if self._rc is None:
                    raise TimeoutError("simulated stubborn ffmpeg")
                return self._rc

        class FakeCommunicate:
            def __init__(self, text, voice, rate):
                pass

            async def stream(self):
                yield {"type": "audio", "data": b"fake-mp3-chunk"}
                while not terminated.is_set():
                    await __import__("asyncio").sleep(0.01)

        fake_edge_tts = types.ModuleType("edge_tts")
        fake_edge_tts.Communicate = FakeCommunicate  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "edge_tts", fake_edge_tts)
        monkeypatch.setattr("perla.tts.edge_tts_engine.shutil.which", lambda _x: "/usr/bin/ffmpeg")
        monkeypatch.setattr("perla.tts.edge_tts_engine.sys.platform", "win32")
        monkeypatch.setattr(
            "perla.tts.edge_tts_engine.subprocess.CREATE_NO_WINDOW",
            0x08000000,
            raising=False,
        )

        def fake_popen(cmd, **kw):
            popen_kwargs_seen.append(dict(kw))
            return FakeProc()

        monkeypatch.setattr("perla.tts.edge_tts_engine.subprocess.Popen", fake_popen)

        engine = EdgeTTSEngine()
        cancel = threading.Event()
        try:
            chunks = []
            t0 = time.monotonic()

            def _cancel_soon():
                time.sleep(0.06)
                cancel.set()

            threading.Thread(target=_cancel_soon, daemon=True).start()
            for samples, sr in engine.synthesize_stream("hello world", cancel_event=cancel):
                chunks.append((samples, sr))
            elapsed = time.monotonic() - t0

            assert len(chunks) == 1
            assert elapsed < 1.5  # Unblocked promptly by cancel_event, NOT stuck 3s!
            assert write_threads, "stdin.write should have been called"
            assert all(t != "perla-edge-tts-loop" for t in write_threads)
            assert popen_kwargs_seen[0].get("creationflags") == 0x08000000
            assert waited["count"] >= 2  # wait after terminate AND wait after kill!
            assert pipes_closed == {"in": True, "out": True, "err": True}
        finally:
            engine.close()


class TestQA1PlaybackSafetyAndSampleRate:
    """BUG-P0-04: single-owner stream.close() never races stream.write(); chunk sample rate respected."""

    def test_stop_never_closes_during_write_and_respects_chunk_sample_rates(self, monkeypatch):
        opened_rates: list[int] = []
        created_streams: list[object] = []
        race_detected = {"val": False}
        in_write = threading.Event()
        allow_write_finish = threading.Event()

        class FakeOutputStream:
            def __init__(self, samplerate, channels, dtype):
                self.samplerate = samplerate
                self.close_count = 0
                opened_rates.append(int(samplerate))
                created_streams.append(self)
                self.aborted = False

            def start(self):
                pass

            def write(self, data):
                in_write.set()
                allow_write_finish.wait(timeout=1.0)

            def abort(self):
                self.aborted = True
                allow_write_finish.set()

            def stop(self):
                pass

            def close(self):
                if in_write.is_set() and not allow_write_finish.is_set():
                    race_detected["val"] = True
                self.close_count += 1

        fake_sd = types.ModuleType("sounddevice")
        fake_sd.OutputStream = FakeOutputStream  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

        pb = AudioPlayback()

        # 1) Multi-rate chunks open streams at each chunk's actual sample rate
        allow_write_finish.set()
        in_write.clear()
        ok = pb.play_pcm_stream(
            [
                (np.ones(400, dtype=np.float32) * 0.1, 16000),
                (np.ones(400, dtype=np.float32) * 0.1, 22050),
            ],
            sample_rate=24000,
        )
        assert ok is True
        assert opened_rates == [16000, 22050]
        assert len(created_streams) == 2
        assert all(s.close_count == 1 for s in created_streams)  # type: ignore[attr-defined]

        # 2) Concurrent stop() during stream.write() aborts cleanly & closes exactly once
        allow_write_finish.clear()
        in_write.clear()
        created_streams.clear()
        result_holder = {"ok": None}

        def _play():
            result_holder["ok"] = pb.play_pcm_stream(
                [(np.ones(4800, dtype=np.float32) * 0.1, 24000)],
                sample_rate=24000,
            )

        t = threading.Thread(target=_play, daemon=True)
        t.start()
        assert in_write.wait(timeout=1.0)
        pb.stop()
        t.join(timeout=2.0)

        assert result_holder["ok"] is False
        assert race_detected["val"] is False
        assert len(created_streams) == 1
        assert created_streams[0].close_count == 1  # type: ignore[attr-defined]


class TestQA1DashboardMemorySync:
    """BUG-P0-05: GET /api/memory with populated facts + MEMORY.md edit survives remember()."""

    def test_populated_memory_api_and_markdown_sync_survives_remember(self, tmp_path: Path):
        mem_dir = tmp_path / "memory"
        mem = PersonalMemoryManager(memory_dir=mem_dir)
        mem.remember("I prefer dark roast espresso")
        mem.remember("My dog is named Bruno")

        paths = DashboardPaths(
            config_path=tmp_path / "config.yaml",
            secrets_path=tmp_path / "secrets.env",
            memory_dir=mem_dir,
            tasks_state_path=tmp_path / "tasks.json",
            mcp_config_path=tmp_path / "mcp.json",
            meetings_dir=tmp_path / "meetings",
            routines_path=tmp_path / "routines.yaml",
            latency_path=tmp_path / "latency.jsonl",
            voiceprint_path=tmp_path / "voiceprint.json",
        )
        srv = DashboardServer(config=PerlaConfig(), paths=paths, port=0)
        url = srv.start()
        try:
            # 1) GET /api/memory with populated facts succeeds (no AttributeError e.memory_id)
            with urllib.request.urlopen(f"{url}/api/memory", timeout=3.0) as resp:
                assert resp.status == 200
                data = json.loads(resp.read().decode("utf-8"))
            assert data["fact_count"] == 2
            assert all("id" in f and "fact" in f and "created_at" in f for f in data["facts"])

            # 2) Edit MEMORY.md via POST /api/memory/doc (replace espresso with matcha, add new bullet)
            edited_md = (
                "# Perla Personal Memory\n\n"
                "- [2026-12-18] I prefer iced matcha latte\n"
                "- [2026-12-18] My dog is named Bruno\n"
                "- Edited directly in Dashboard\n"
            )
            req = urllib.request.Request(
                f"{url}/api/memory/memory",
                data=json.dumps({"content": edited_md}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Perla-CSRF": srv.csrf_token,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                assert resp.status == 200
                save_res = json.loads(resp.read().decode("utf-8"))
            assert save_res["ok"] is True
            assert save_res["fact_count"] == 3

            # 3) Subsequent voice remember() MUST preserve all dashboard edits!
            mem.remember("I work in Bengaluru")
            facts_now = [e.fact for e in mem.list_facts()]
            assert "I prefer iced matcha latte" in facts_now
            assert "Edited directly in Dashboard" in facts_now
            assert "I work in Bengaluru" in facts_now
            assert "I prefer dark roast espresso" not in facts_now
            md_on_disk = mem.memory_path.read_text(encoding="utf-8")
            assert "Edited directly in Dashboard" in md_on_disk
            assert "I work in Bengaluru" in md_on_disk

            # 4) Secret guard blocks API key in MEMORY.md edit
            bad_req = urllib.request.Request(
                f"{url}/api/memory/memory",
                data=json.dumps({"content": "- gsk_1234567890abcdef123456"}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Perla-CSRF": srv.csrf_token,
                },
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(bad_req, timeout=3.0)
            assert exc_info.value.code == 400
        finally:
            srv.stop()


class TestQA1BargeInBreakCoachAndLatency:
    """BUG-P1-01, BUG-P1-02, BUG-P2-06."""

    def test_inter_sentence_barge_in_disarmed_and_no_double_barge_in(self, tmp_path: Path, monkeypatch):
        app = _make_app(tmp_path)
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        armed_at_fetch: list[bool] = []
        fetching_at_fetch: list[bool] = []
        armed_at_play: list[bool] = []

        class MultiSentenceTTS:
            def synthesize_stream(self, text: str, cancel_event=None):
                armed_at_fetch.append(app._barge_in_armed.is_set())
                fetching_at_fetch.append(app._tts_fetching.is_set())
                yield np.ones(800, dtype=np.float32) * 0.2, 24000

        def fake_play(chunk_iter, sample_rate=24000, on_level=None, cancel_event=None, on_audio_start=None):
            for _samples, _sr in chunk_iter:
                # Must still be disarmed until on_audio_start fires!
                assert app._barge_in_armed.is_set() is False
                if on_audio_start is not None:
                    on_audio_start()
                armed_at_play.append(app._barge_in_armed.is_set())
            return True

        app.tts = MultiSentenceTTS()
        app.playback.play_pcm_stream = fake_play  # type: ignore[method-assign]

        app._speak_text("Sentence one. Sentence two.")
        assert armed_at_fetch == [False, False]
        assert fetching_at_fetch == [True, True]
        assert armed_at_play == [True, True]

        # Streaming clause #2 also disarms before fetch
        armed_at_fetch.clear()
        fetching_at_fetch.clear()
        assert app._speak_streaming_clause("Clause one.") is True
        assert app._barge_in_armed.is_set() is True
        assert app._speak_streaming_clause("Clause two.") is True
        assert armed_at_fetch == [False, False]
        assert fetching_at_fetch == [True, True]
        app._finish_speaking_state(interrupted=False)

        # Double barge-in guard: _monitor_barge_in returns immediately if _barge_in_event is already set
        trigger_count = {"n": 0}
        app.trigger_barge_in = lambda pre_roll=None: trigger_count.__setitem__("n", trigger_count["n"] + 1)  # type: ignore[method-assign]
        app._is_speaking.set()
        app._barge_in_event.set()
        app._monitor_barge_in()
        assert trigger_count["n"] == 0

    def test_break_coach_silent_overnight_or_when_idle(self, tmp_path: Path):
        t0 = datetime(2026, 12, 18, 22, 0, tzinfo=timezone.utc)
        delivered: list[ProactiveNotification] = []
        sched = ProactiveScheduler(
            morning_briefing=False,
            break_interval_minutes=90,
            state_path=tmp_path / "proactive.json",
            on_notify=delivered.append,
            calendar_fetcher=lambda hrs, now: (True, [], ""),
            gate_context_fn=lambda: {"is_muted": False, "mode": "normal", "dnd_active": False},
            clock_fn=lambda: t0,
        )

        # 1) Never interacted since startup -> MUST stay silent even after 3 hours
        assert sched.check_break_coach(now=t0 + timedelta(hours=3)) is None
        assert delivered == []

        # 2) User interacts once at 22:00, then leaves computer overnight
        sched.record_user_activity(now=t0)
        for hours in (1.6, 3.2, 5.0, 7.0):
            assert sched.check_break_coach(now=t0 + timedelta(hours=hours)) is None
        assert delivered == []

    def test_proactive_speech_never_consumes_user_turn_latency(self, tmp_path: Path, monkeypatch):
        app = _make_app(tmp_path)
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        recorded: list[dict] = []
        app.profiler.record = lambda **kw: recorded.append(kw)  # type: ignore[method-assign]

        class FakeTTS:
            def synthesize_stream(self, text: str, cancel_event=None):
                yield np.ones(400, dtype=np.float32) * 0.1, 24000

        app.tts = FakeTTS()
        app.playback.play_pcm_stream = lambda it, **kw: (list(it), True)[1]  # type: ignore[method-assign]

        # Pending user turn latency waiting for real LLM reply
        app._turn_sent_ts = time.monotonic() - 1.5
        app._turn_stt_ms = 240.0

        # Proactive notification queues speech tagged record_latency=False
        note = ProactiveNotification(
            kind="morning_briefing",
            title="Perla · Morning Briefing",
            message="Good morning!",
            delivery=SPEAK,
        )
        app._on_proactive_notification(note)
        queued = app._speak_queue.get_nowait()
        assert isinstance(queued, _QueuedSpeech)
        assert queued == "Good morning!"
        assert queued.record_latency is False

        # Speaking proactive item MUST NOT consume _turn_sent_ts or record latency
        app._speak_text(str(queued), record_latency=queued.record_latency)
        assert recorded == []
        assert app._turn_sent_ts > 0.0
        assert app._turn_stt_ms == 240.0

        # Real user-turn LLM reply IS tagged record_latency=True and records latency
        app._enqueue_speech("Actual LLM answer.", record_latency=True)
        llm_item = app._speak_queue.get_nowait()
        assert llm_item.record_latency is True
        app._speak_text(str(llm_item), record_latency=llm_item.record_latency)
        assert len(recorded) == 1
        assert recorded[0]["stt_ms"] == 240.0
        assert app._turn_sent_ts == 0.0
