"""Comprehensive regression tests for Wave QA-V3-B (BUG-13 through BUG-20)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from perla.actions.browser_agent import BrowserActionGuard
from perla.audio import capture as capture_mod
from perla.audio.capture import AudioCapture
from perla.brain.apple_fm import MAX_INSTRUCTIONS_TOKENS, AppleFoundationModelsClient
from perla.bridge.telegram import (
    MAX_INCOMING_PHOTO_BYTES,
    TelegramAPIError,
    TelegramBridge,
    _build_multipart_form,
    is_allowed_outbound_file,
)
from perla.config import PerlaConfig
from perla.gateway.session_watcher import MultiSessionManager
from perla.live_pty import PerlaLivePTY
from perla.memory import PersonalMemoryManager
from perla.proactive.automations import PersonalAutomationManager
from perla.utils.notes_timers import NotesAndTimersManager
from perla.web.dashboard import DashboardPaths, DashboardServer

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# BUG-13: PerlaAEC.swift heap atomics, monotonic clock, live output_device JSON
# ---------------------------------------------------------------------------


class TestBug13PerlaAecSwiftHardening:
    def test_perla_aec_swift_uses_heap_atomics_and_monotonic_clock(self):
        swift_path = REPO_ROOT / "ui" / "PerlaAEC.swift"
        src = swift_path.read_text(encoding="utf-8")

        assert "let stopFlag: UnsafeMutablePointer<Int32>" in src
        assert "let callbackCount: UnsafeMutablePointer<Int32>" in src
        assert "&ctx.stopFlag" not in src
        assert "&c.stopFlag" not in src
        assert "&c.callbackCount" not in src
        assert "&ctx.callbackCount" not in src
        assert "OSAtomicAdd32Barrier(0," in src
        assert "OSAtomicCompareAndSwap32Barrier(0, 1," in src
        assert "OSAtomicIncrement32Barrier(c.callbackCount)" in src
        assert "DispatchTime.now().uptimeNanoseconds" in src
        assert "Date()" not in src
        assert "queryDefaultOutputDeviceName" in src

        if sys.platform == "darwin" and not os.environ.get("CI"):
            aec_bin = REPO_ROOT / "ui" / "perla-aec"
            assert aec_bin.is_file()
            proc = subprocess.run([str(aec_bin), "--check"], capture_output=True, text=True, timeout=5.0)
            assert proc.returncode == 0
            info = json.loads(proc.stdout.strip())
            assert info.get("available") is True
            assert info.get("mode") == "rt-ringbuffer"
            assert isinstance(info.get("output_device"), str)
            assert len(info["output_device"]) > 0

            dur_proc = subprocess.run([str(aec_bin), "--duration", "0.35"], capture_output=True, timeout=6.0)
            assert dur_proc.returncode == 0
            assert len(dur_proc.stdout) >= 4000


# ---------------------------------------------------------------------------
# BUG-14: AudioCapture per-process stop_event & live CoreAudio output query
# ---------------------------------------------------------------------------


class TestBug14AudioCaptureRaceAndLiveOutputDevice:
    def test_stale_aec_reader_cannot_mark_newer_process_exited(self):
        cap = AudioCapture(hardware_aec=True)
        old_eof = threading.Event()

        class _FakeStdout:
            def read(self, _n: int) -> bytes:
                old_eof.wait(timeout=2.0)
                return b""

        class _FakeProc:
            def __init__(self, alive: bool) -> None:
                self.stdout = _FakeStdout()
                self._alive = alive

            def poll(self):
                return None if self._alive else 1

            def wait(self, timeout: float = 0.2):
                return 1

        old_proc = _FakeProc(alive=False)
        new_proc = _FakeProc(alive=True)
        old_stop = threading.Event()
        cap._aec_proc = new_proc  # type: ignore[assignment]
        cap._aec_exited.clear()

        t = threading.Thread(
            target=cap._aec_reader_loop,
            args=(old_proc, old_stop),
            daemon=True,
        )
        t.start()
        old_eof.set()
        t.join(timeout=2.0)

        # Because self._aec_proc is new_proc (not old_proc), old reader MUST NOT set _aec_exited!
        assert not cap._aec_exited.is_set()

    def test_is_builtin_speaker_output_uses_live_coreaudio_over_stale_portaudio(self, monkeypatch):
        # PortAudio stale cache claims MacBook Pro Speakers, but live CoreAudio reports AirPods Pro
        monkeypatch.setattr(
            capture_mod.sd,
            "query_devices",
            lambda *_a, **_kw: {"name": "MacBook Pro Speakers"},
        )
        monkeypatch.setattr(
            capture_mod,
            "_query_live_coreaudio_output_device",
            lambda *_a, **_kw: "AirPods Pro",
        )
        assert capture_mod._is_builtin_speaker_output() is False

        monkeypatch.setattr(
            capture_mod,
            "_query_live_coreaudio_output_device",
            lambda *_a, **_kw: "MacBook Pro Speakers",
        )
        assert capture_mod._is_builtin_speaker_output() is True


# ---------------------------------------------------------------------------
# BUG-15: Outbound .env/secrets variants + multipart filename & bounded read
# ---------------------------------------------------------------------------


class TestBug15OutboundFileAndMultipartHardening:
    @pytest.mark.parametrize(
        "filename",
        [
            "prod.env",
            ".envrc",
            ".env-local",
            "secrets.json",
            ".netrc",
            ".npmrc",
            ".pypirc",
        ],
    )
    def test_outbound_file_gate_blocks_env_and_credential_variants(self, tmp_path: Path, filename: str):
        allowed_dir = tmp_path / "Documents"
        allowed_dir.mkdir()
        target = allowed_dir / filename
        target.write_text("TOKEN=secret123\n", encoding="utf-8")

        ok, reason = is_allowed_outbound_file(target, [allowed_dir])
        assert ok is False
        assert "blocked" in reason.lower()

    def test_multipart_sanitizes_filename_and_enforces_bounded_read(self, tmp_path: Path):
        # Filename with quote/backslash/newline characters cannot inject multipart headers
        weird = tmp_path / 'report"evil.txt'
        weird.write_bytes(b"hello world")
        body, ctype = _build_multipart_form({"chat_id": "1"}, "document", weird, max_bytes=1024)
        assert "multipart/form-data; boundary=" in ctype
        assert b'filename="report_evil.txt"' in body
        assert b'filename="report"evil.txt"' not in body

        # Bounded read rejects a file larger than max_bytes
        big = tmp_path / "grown.bin"
        big.write_bytes(b"x" * 2048)
        with pytest.raises(TelegramAPIError):
            _build_multipart_form({"chat_id": "1"}, "document", big, max_bytes=1024)


# ---------------------------------------------------------------------------
# BUG-16: AppleFoundationModelsClient SIGKILL escalation & half-budget retry
# ---------------------------------------------------------------------------


class TestBug16AppleFmSigkillAndHalfBudgetRetry:
    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGTERM-ignore escalation test")
    def test_cancel_escalates_to_sigkill_when_helper_ignores_sigterm(self, tmp_path: Path):
        stub = tmp_path / "stub_ignore_term.py"
        stub.write_text(
            f"#!{sys.executable}\n"
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "for _ in sys.stdin:\n"
            "    time.sleep(30)\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)

        client = AppleFoundationModelsClient(binary_path=stub)
        cancel = threading.Event()
        threading.Timer(0.15, cancel.set).start()

        t0 = time.monotonic()
        res = client.stream_chat(
            [{"role": "user", "content": "hello"}],
            cancel_event=cancel,
            timeout=10.0,
        )
        elapsed = time.monotonic() - t0
        assert res.cancelled is True
        assert elapsed < 3.0
        assert client._proc is None

    def test_compact_retry_halves_budgets_and_omits_previous_summary(self, tmp_path: Path):
        client = AppleFoundationModelsClient(
            binary_path=tmp_path / "missing",
            soft_token_cap=2800,
            summary_max_tokens=500,
        )
        client._rolling_summary = "PREVIOUS_SUMMARY_SENTINEL_XYZ"
        long_instructions = "Rule " * 2000
        long_history = "Past turn detail " * 800
        messages = [
            {"role": "system", "content": long_instructions},
            {"role": "user", "content": long_history},
            {"role": "assistant", "content": "Acknowledged previous history."},
            {"role": "user", "content": "Current question " * 400},
        ]

        normal_payload, _, _, _ = client._prepare_request(messages, force_rotate=True, compact_retry=False)
        retry_payload, _, rotated, retry_summary = client._prepare_request(
            messages,
            force_rotate=True,
            compact_retry=True,
        )

        assert rotated is True
        assert retry_payload["reset"] is True
        assert "PREVIOUS_SUMMARY_SENTINEL_XYZ" not in retry_summary
        assert "PREVIOUS_SUMMARY_SENTINEL_XYZ" not in retry_payload["prompt"]
        assert len(retry_payload["instructions"]) < len(normal_payload["instructions"])
        assert len(retry_payload["instructions"]) <= (MAX_INSTRUCTIONS_TOKENS // 2) * 5


# ---------------------------------------------------------------------------
# BUG-17: MultiSessionManager concurrent watch serialization & stale tail guard
# ---------------------------------------------------------------------------


class TestBug17SessionWatcherConcurrencyGuard:
    def test_concurrent_watch_unwatch_and_stale_tail_do_not_leak_or_corrupt(self, tmp_path: Path):
        agy_dir = tmp_path / "agy"
        s1_dir = agy_dir / "sess-one" / ".system_generated" / "logs"
        s2_dir = agy_dir / "sess-two" / ".system_generated" / "logs"
        s1_dir.mkdir(parents=True)
        s2_dir.mkdir(parents=True)
        t1 = s1_dir / "transcript.jsonl"
        t2 = s2_dir / "transcript.jsonl"
        t1.write_text(json.dumps({"type": "USER_INPUT", "content": "Task One"}) + "\n", encoding="utf-8")
        t2.write_text(json.dumps({"type": "USER_INPUT", "content": "Task Two"}) + "\n", encoding="utf-8")

        updates: list[tuple[str, str]] = []
        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            on_update=lambda info, txt: updates.append((info.session_id, txt)),
            poll_interval=0.05,
        )
        try:
            errors: list[Exception] = []

            def _toggle(ref: str) -> None:
                try:
                    for _ in range(4):
                        mgr.watch_session(ref)
                except Exception as exc:
                    errors.append(exc)

            th1 = threading.Thread(target=_toggle, args=("sess-one",))
            th2 = threading.Thread(target=_toggle, args=("sess-two",))
            th1.start()
            th2.start()
            th1.join(timeout=5.0)
            th2.join(timeout=5.0)
            assert errors == []

            # Now watch strictly sess-two; writing to sess-one must NOT fire callbacks or touch _last_summary
            ok, _ = mgr.watch_session("sess-two")
            assert ok is True
            updates.clear()
            with open(t1, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "PLANNER_RESPONSE", "content": "STALE_ONE_REPLY"}) + "\n")
            time.sleep(0.18)
            assert all(sid != "sess-one" for sid, _ in updates)
            assert "STALE_ONE_REPLY" not in mgr.last_summary
        finally:
            mgr.stop()


# ---------------------------------------------------------------------------
# BUG-18: Dashboard shared automations + path-keyed lock serialization
# ---------------------------------------------------------------------------


class TestBug18DashboardAutomationsLocking:
    def test_live_pty_passes_shared_automations_to_dashboard(self, tmp_path: Path):
        cfg = PerlaConfig()
        cfg.ui.enabled = False
        cfg.proactive.enabled = False
        cfg.bridge.telegram.enabled = False
        cfg.dashboard.enabled = True
        app = PerlaLivePTY(cfg, tmp_path, backend="auto")
        try:
            assert app.dashboard is not None
            assert app.dashboard._automations is app.automations
        finally:
            app.notes_timers.shutdown()

    def test_two_automation_managers_share_path_lock_and_avoid_lost_updates(self, tmp_path: Path):
        auto_path = tmp_path / "automations.json"
        m1 = PersonalAutomationManager(path=auto_path)
        m2 = PersonalAutomationManager(path=auto_path)
        assert m1._lock is m2._lock

        def _add_many(mgr: PersonalAutomationManager, prefix: str) -> None:
            for i in range(10):
                mgr.add_rule(
                    name=f"{prefix}-{i}",
                    schedule_kind="daily",
                    hour=9,
                    minute=i,
                    weekday=None,
                    channel="telegram",
                    action_kind="reminder",
                    query=f"task {prefix}-{i}",
                )

        t1 = threading.Thread(target=_add_many, args=(m1, "A"))
        t2 = threading.Thread(target=_add_many, args=(m2, "B"))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        final_rules = m1.list_rules()
        assert len(final_rules) == 20
        names = {r.name for r in final_rules}
        assert len(names) == 20

        # DashboardServer using the shared manager sees all 20 rules
        cfg = PerlaConfig()
        paths = DashboardPaths.from_config(tmp_path / "config.yaml", cfg)
        paths.automations_path = auto_path
        dash = DashboardServer(
            config=cfg,
            paths=paths,
            automations=m1,
        )
        assert dash._get_automations()["count"] == 20


# ---------------------------------------------------------------------------
# BUG-19: PersonalAutomationManager.check_due() midnight rollover
# ---------------------------------------------------------------------------


class TestBug19AutomationMidnightRollover:
    def test_check_due_fires_2359_daily_and_weekly_rules_at_000030_once(self, tmp_path: Path):
        mgr = PersonalAutomationManager(path=tmp_path / "auto.json")
        # 2026-12-18 is Friday (weekday=4); 2026-12-19 is Saturday (weekday=5)
        mgr.add_rule(
            name="Nightly daily check",
            schedule_kind="daily",
            hour=23,
            minute=59,
            weekday=None,
            channel="telegram",
            action_kind="reminder",
            query="Lock doors",
        )
        mgr.add_rule(
            name="Friday late weekly check",
            schedule_kind="weekly",
            hour=23,
            minute=59,
            weekday=4,  # Friday
            channel="telegram",
            action_kind="reminder",
            query="Friday wrap-up",
        )
        mgr.add_rule(
            name="Saturday late weekly check",
            schedule_kind="weekly",
            hour=23,
            minute=59,
            weekday=5,  # Saturday — must NOT fire on Friday->Saturday rollover!
            channel="telegram",
            action_kind="reminder",
            query="Saturday wrap-up",
        )

        rollover_now = datetime(2026, 12, 19, 0, 0, 30, tzinfo=timezone.utc)
        due = mgr.check_due(now_dt=rollover_now)
        due_names = {r.name for r in due}
        assert due_names == {"Nightly daily check", "Friday late weekly check"}

        # Dedup: checking again 20 seconds later must NOT re-fire!
        due_again = mgr.check_due(now_dt=datetime(2026, 12, 19, 0, 0, 50, tzinfo=timezone.utc))
        assert due_again == []

        # And last_run_date was recorded as yesterday (2026-12-18), so tonight's 23:59 STILL fires!
        tonight_due = mgr.check_due(now_dt=datetime(2026, 12, 19, 23, 59, 10, tzinfo=timezone.utc))
        assert {r.name for r in tonight_due} == {"Nightly daily check", "Saturday late weekly check"}


# ---------------------------------------------------------------------------
# BUG-20: Hygiene Pack (10 MB image doc cap, snapshot updates, Swift _exit, docs)
# ---------------------------------------------------------------------------


class TestBug20HygienePack:
    def test_image_document_enforces_10mb_photo_cap(self, tmp_path: Path):
        class _FakeAPI:
            def __init__(self) -> None:
                self.get_file_called = False

            def get_file(self, _fid: str) -> dict[str, Any]:
                self.get_file_called = True
                return {"file_path": "img.png"}

            def send_message(self, *_a, **_kw) -> dict[str, Any]:
                return {"ok": True}

        api = _FakeAPI()
        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="555002",
            memory=PersonalMemoryManager(memory_dir=tmp_path / "m"),
            notes_timers=NotesAndTimersManager(notes_path=tmp_path / "n.md", state_path=tmp_path / "t.json"),
            api_client=api,  # type: ignore[arg-type]
            automations=PersonalAutomationManager(path=tmp_path / "a.json"),
            chat_log_path=tmp_path / "chat.jsonl",
        )
        try:
            reply = bridge.handle_update(
                {
                    "update_id": 1,
                    "message": {
                        "chat": {"id": 555002},
                        "document": {
                            "file_id": "big_img",
                            "file_name": "huge.png",
                            "file_size": MAX_INCOMING_PHOTO_BYTES + 1024 * 1024,  # 11 MB (<15 MB, >10 MB!)
                        },
                    },
                }
            )
            assert reply is not None and "10 MB" in reply
            assert api.get_file_called is False
        finally:
            bridge.notes_timers.shutdown()

    @pytest.mark.parametrize(
        "tool_name",
        [
            "browser_type",
            "browser_press_key",
            "browser_fill_form",
            "browser_navigate_back",
            "browser_navigate_forward",
        ],
    )
    def test_browser_guard_updates_last_snapshot_on_mutating_and_history_tools(self, tool_name: str):
        guard = BrowserActionGuard()
        snap = f"Snapshot after {tool_name} [ref=e5]"
        guard.process_output(tool_name, snap)
        assert guard.last_snapshot == snap

    def test_swift_apple_llm_uses_async_signal_safe_exit_and_docs_hygiene(self):
        apple_llm_src = (REPO_ROOT / "ui" / "PerlaAppleLLM.swift").read_text(encoding="utf-8")
        assert "_exit(0)" in apple_llm_src
        if sys.platform == "darwin" and not os.environ.get("CI"):
            bin_path = REPO_ROOT / "ui" / "perla-apple-llm"
            assert bin_path.is_file()
            proc = subprocess.run([str(bin_path), "--check"], capture_output=True, text=True, timeout=5.0)
            assert proc.returncode == 0
            data = json.loads(proc.stdout.strip())
            assert "available" in data and "context_tokens" in data

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        meeting_lines = [ln for ln in readme.splitlines() if ln.strip().startswith("swiftc ") and "PerlaMeetingAudio.swift" in ln]
        assert meeting_lines and all("-framework AudioToolbox" in ln for ln in meeting_lines)

        watcher_src = (REPO_ROOT / "perla" / "gateway" / "session_watcher.py").read_text(encoding="utf-8")
        assert "/Users/apple/" not in watcher_src
        assert "/Users/user/projects/foo" in watcher_src


class TestCleanShutdownWorkerJoin:
    def test_cleanup_runtime_joins_registered_worker_threads_before_exit(self, tmp_path: Path):
        """Regression for macOS exit SIGSEGV (cffi/PortAudio Pa_Terminate while worker still alive)."""
        from perla.config import load_config
        from perla.live_pty import PerlaLivePTY

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text('ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n')
        cfg = load_config(str(cfg_path))
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)

        exited = threading.Event()

        def _fake_worker() -> None:
            while not app._stop_event.is_set():
                time.sleep(0.01)
            time.sleep(0.05)
            exited.set()

        t = app._register_worker_thread(threading.Thread(target=_fake_worker, name="fake-voice", daemon=True))
        t.start()
        assert t.is_alive()

        app._cleanup_runtime()
        assert exited.is_set()
        assert not t.is_alive()
        assert app._barge_in_event.is_set()

    def test_shutdown_blocks_capture_restart_joins_adhoc_threads_and_stops_audio_post_join(self, tmp_path: Path):
        """Regression for P2-01: stop guard on capture restart, ad-hoc thread registration,
        multi-pass join drain, and post-join capture.stop()/playback.stop() ordering."""
        from perla.config import load_config
        from perla.live_pty import PerlaLivePTY

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n")
        cfg = load_config(str(cfg_path))
        app = PerlaLivePTY(cfg, tmp_path, backend="auto", config_path=cfg_path)

        events: list[str] = []

        class _OrderedCapture:
            restart_calls = 0
            start_calls = 0

            def restart(self) -> None:
                self.restart_calls += 1

            def start(self) -> None:
                self.start_calls += 1

            def stop(self) -> None:
                events.append("capture_stop")

            def drain(self) -> None:
                return

        class _OrderedPlayback:
            def stop(self) -> None:
                events.append("playback_stop")

        app.capture = _OrderedCapture()  # type: ignore[assignment]
        app.playback = _OrderedPlayback()  # type: ignore[assignment]

        screen_started = threading.Event()
        diag_started = threading.Event()
        vision_started = threading.Event()
        brain_started = threading.Event()
        child_exited = threading.Event()

        def _fake_screen(_prompt: str) -> None:
            screen_started.set()
            app._stop_event.wait(timeout=3.0)

            def _pass2_child() -> None:
                time.sleep(0.03)
                events.append("pass2_child_exit")
                child_exited.set()

            app._register_worker_thread(
                threading.Thread(target=_pass2_child, name="perla-pass2-child", daemon=True)
            ).start()
            events.append("screen_exit")

        def _fake_diag() -> str:
            diag_started.set()
            app._stop_event.wait(timeout=3.0)
            time.sleep(0.03)
            events.append("diag_exit")
            return ""

        class _SlowVision:
            def analyze_image(self, *_a, **_kw):
                vision_started.set()
                app._stop_event.wait(timeout=3.0)
                time.sleep(0.02)
                events.append("vision_exit")
                return types.SimpleNamespace(error=None)

        class _SlowBrain:
            def respond(self, *_a, **_kw):
                brain_started.set()
                app._stop_event.wait(timeout=3.0)
                time.sleep(0.02)
                events.append("brain_exit")
                return types.SimpleNamespace(error=None)

            def close(self) -> None:
                return

        app._handle_screen_request = _fake_screen  # type: ignore[method-assign]
        app._handle_diagnostics_request = _fake_diag  # type: ignore[method-assign]
        app.vision = _SlowVision()  # type: ignore[assignment]
        app.brain = _SlowBrain()  # type: ignore[assignment]
        app.config.brain.backchannels_enabled = False

        app.handle_hud_action("capture_screen")
        app.handle_hud_action("run_diagnostics")
        app._start_standalone_vision_turn("what is this", b"jpeg-bytes")
        app._start_standalone_turn("hello")

        assert screen_started.wait(timeout=2.0)
        assert diag_started.wait(timeout=2.0)
        assert vision_started.wait(timeout=2.0)
        assert brain_started.wait(timeout=2.0)

        with app._worker_threads_lock:
            reg_names = {t.name for t in app._worker_threads}
        assert {"perla-screen", "perla-diagnostics", "perla-vision-turn", "perla-brain-turn"}.issubset(reg_names)

        app._cleanup_runtime()

        assert child_exited.is_set()
        for marker in ("screen_exit", "diag_exit", "vision_exit", "brain_exit", "pass2_child_exit"):
            assert marker in events
        last_worker_exit = max(
            events.index(m)
            for m in ("screen_exit", "diag_exit", "vision_exit", "brain_exit", "pass2_child_exit")
        )
        last_capture_stop = len(events) - 1 - events[::-1].index("capture_stop")
        last_playback_stop = len(events) - 1 - events[::-1].index("playback_stop")
        assert last_capture_stop > last_worker_exit
        assert last_playback_stop > last_worker_exit

        assert app._stop_event.is_set()
        assert app._restart_capture_safely(reason="stalled") is False
        assert app.capture.restart_calls == 0
        assert app.capture.start_calls == 0
