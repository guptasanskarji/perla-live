"""Unmocked regression tests for Skeptic QA Veteran Wave-4 fixes (4 P1 + 6 P2 + 5 P3)."""

from __future__ import annotations

import http.server
import json
import os
import sqlite3
import stat
import sys
import threading
import time
import types
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np

from perla.bridge.telegram import (
    AsyncTelegramJobManager,
    TelegramAPIError,
    TelegramBridge,
    TelegramHTTPClient,
    build_bridge_from_config,
    run_agy_headless_query,
)
from perla.config import PerlaConfig
from perla.gateway.session_watcher import (
    MultiSessionManager,
    _is_agy_print_timeout,
    _sqlite_readonly_uri,
)
from perla.live_pty import (
    PerlaLivePTY,
    is_inflight_cancel_or_sleep,
    is_substantive_supersede,
    match_sleep_command,
)
from perla.memory import PersonalMemoryManager
from perla.proactive.automations import PersonalAutomationManager
from perla.proactive.scheduler import (
    _IMPORTANT_OVERRIDE_HINTS,
    ProactiveNotification,
    ProactiveScheduler,
    _parse_and_filter_important_gmail,
    fetch_important_gmail_summary,
)
from perla.stt.whisper_mlx import WhisperMLXEngine, _DualModelCache
from perla.utils.notes_timers import NotesAndTimersManager


def _wait_for(predicate, timeout: float = 2.0, step: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return False


def _write_executable_py(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body.lstrip()}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class _RecordingHUD:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            self.calls.append(dict(kwargs))

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.calls)


def _make_minimal_config() -> PerlaConfig:
    cfg = PerlaConfig()
    cfg.ui.enabled = False
    cfg.cues.enabled = False
    cfg.proactive.enabled = False
    cfg.rag.enabled = False
    cfg.logging.enabled = False
    cfg.conversation.vad_enabled = False
    cfg.bridge.telegram.enabled = False
    return cfg


# ---------------------------------------------------------------------------
# P1 #1: HUD Auto-Reset checks real `_is_speaking` (not nonexistent `_speaking_event`)
# ---------------------------------------------------------------------------


def test_p1_1_hud_action_auto_reset_uses_real_is_speaking(tmp_path: Path) -> None:
    cfg = _make_minimal_config()
    app = PerlaLivePTY(cfg, base_dir=tmp_path, backend="agy", headless=True)
    hud = _RecordingHUD()
    app.hud = hud  # type: ignore[assignment]
    app._hud_action_reset_sec = 0.04
    try:
        assert hasattr(app, "_is_speaking")
        assert not hasattr(app, "_speaking_event")

        # While _is_speaking is set, action HUD must NOT clobber to idle
        app._is_speaking.set()
        app._hud("action", "Perla · Done", "Speaking now")
        time.sleep(0.09)
        assert [c["state"] for c in hud.snapshot()] == ["action"]

        # Once _is_speaking is cleared, action HUD auto-resets cleanly to idle
        app._is_speaking.clear()
        app._hud("action", "Perla · Done", "Brief pill")
        assert _wait_for(lambda: len(hud.snapshot()) >= 3 and hud.snapshot()[-1]["state"] == "idle")
    finally:
        app._cancel_hud_reset_timer()
        app.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# P1 #2: _is_agy_print_timeout() ignores rc == 0 and long stdout
# ---------------------------------------------------------------------------


def test_p1_2_is_agy_print_timeout_rc0_and_stderr_short_stdout(tmp_path: Path) -> None:
    assert _is_agy_print_timeout(3, "", "") is True
    assert _is_agy_print_timeout(0, "DEADLINE_EXCEEDED print_timeout print timeout", "deadline_exceeded") is False
    assert _is_agy_print_timeout(1, "", "Error: DEADLINE_EXCEEDED while waiting") is True
    assert _is_agy_print_timeout(1, "print timeout reached", "") is True
    long_stdout = ("normal output " * 60) + "DEADLINE_EXCEEDED mentioned in docs"
    assert len(long_stdout) > 600
    assert _is_agy_print_timeout(1, long_stdout, "generic failure") is False

    # End-to-end unmocked subprocess: rc == 0 discussing DEADLINE_EXCEEDED must NOT auto-resume
    agy_dir = tmp_path / "agy_brain"
    sess_dir = agy_dir / "conv-rc0-test" / ".system_generated" / "logs"
    sess_dir.mkdir(parents=True)
    (sess_dir / "transcript.jsonl").write_text(
        json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nExplain timeouts\n</USER_REQUEST>"})
        + "\n",
        encoding="utf-8",
    )
    count_file = tmp_path / "calls.txt"
    fake_agy = _write_executable_py(
        tmp_path / "fake_agy_rc0.py",
        f"""
import pathlib, sys
p = pathlib.Path({str(count_file)!r})
n = int(p.read_text()) + 1 if p.exists() else 1
p.write_text(str(n))
print("Here is how to fix DEADLINE_EXCEEDED and print_timeout errors.")
sys.exit(0)
""",
    )
    mgr = MultiSessionManager(
        agy_brain_dir=agy_dir,
        claude_projects_dir=tmp_path / "claude_empty",
        pinned_sessions_path=tmp_path / "pinned.json",
        agy_binary=str(fake_agy),
    )
    ok, reply = mgr.send_prompt("Explain timeout codes", ref="conv-rc0-test", auto_resume=True, timeout=10.0)
    assert ok is True
    assert "DEADLINE_EXCEEDED" in reply
    assert count_file.read_text().strip() == "1"


# ---------------------------------------------------------------------------
# P1 #3, P2 #7, P3 #14: Gmail MCP single-server boot, env expansion, shared deadline, no OTP
# ---------------------------------------------------------------------------


def test_p1_3_p2_7_p3_14_gmail_mcp_single_server_env_expansion_and_deadline(tmp_path: Path) -> None:
    unrelated_marker = tmp_path / "unrelated_booted.txt"
    received_email_file = tmp_path / "received_email.txt"

    unrelated_srv = _write_executable_py(
        tmp_path / "unrelated_mcp.py",
        f"""
import pathlib, sys
pathlib.Path({str(unrelated_marker)!r}).write_text("BOOTED")
sys.exit(0)
""",
    )

    gmail_srv = _write_executable_py(
        tmp_path / "gmail_mcp.py",
        f"""
import json, pathlib, sys
email_out = pathlib.Path({str(received_email_file)!r})
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {{"jsonrpc": "2.0", "id": mid, "result": {{"protocolVersion": "2024-11-05"}}}}
        sys.stdout.write(json.dumps(resp) + "\\n")
        sys.stdout.flush()
    elif method == "tools/list":
        resp = {{"jsonrpc": "2.0", "id": mid, "result": {{"tools": [
            {{"name": "search_gmail_messages", "description": "search", "inputSchema": {{}}}},
            {{"name": "get_gmail_messages_content_batch", "description": "batch", "inputSchema": {{}}}},
        ]}}}}
        sys.stdout.write(json.dumps(resp) + "\\n")
        sys.stdout.flush()
    elif method == "tools/call":
        params = msg.get("params") or {{}}
        name = params.get("name")
        args = params.get("arguments") or {{}}
        if name == "search_gmail_messages":
            email_out.write_text(str(args.get("user_google_email", "")))
            txt = "Message ID: 1111aaaa\\nMessage ID: 2222bbbb"
        else:
            txt = (
                "Message ID: 1111aaaa\\n"
                "Subject: Your login OTP is 938271\\n"
                "From: Auth Service <noreply@auth.example>\\n"
                "List-Unsubscribe: <https://auth.example/unsub>\\n"
                "---\\n"
                "Message ID: 2222bbbb\\n"
                "Subject: [acme/app] Run failed: Main CI\\n"
                "From: GitHub <notifications@github.com>\\n"
            )
        resp = {{"jsonrpc": "2.0", "id": mid, "result": {{"content": [{{"type": "text", "text": txt}}]}}}}
        sys.stdout.write(json.dumps(resp) + "\\n")
        sys.stdout.flush()
""",
    )

    secrets_file = tmp_path / "secrets.env"
    secrets_file.write_text("TEST_QA4_GMAIL_ADDR=qa4-user@example.com\n", encoding="utf-8")

    mcp_cfg = tmp_path / "mcp_servers.json"
    mcp_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "playwright-browser": {
                        "command": sys.executable,
                        "args": [str(unrelated_srv)],
                    },
                    "google-workspace": {
                        "command": sys.executable,
                        "args": [str(gmail_srv)],
                        "env": {"USER_GOOGLE_EMAIL": "${TEST_QA4_GMAIL_ADDR}"},
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    summary = fetch_important_gmail_summary(mcp_cfg, timeout=5.0, secrets_path=secrets_file)
    assert not unrelated_marker.exists(), "Unrelated MCP server must NEVER be spawned by Morning Briefing!"
    assert received_email_file.read_text().strip() == "qa4-user@example.com"
    assert "GitHub: [acme/app] Run failed: Main CI" in summary
    assert "OTP" not in summary and "938271" not in summary

    # Shared deadline test: a hanging Gmail MCP server must abort near timeout (~2s), NOT hang 4x timeout
    slow_srv = _write_executable_py(
        tmp_path / "slow_gmail_mcp.py",
        """
import json, sys, time
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05"}}) + "\\n")
        sys.stdout.flush()
    elif method == "tools/list":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"tools": [
            {"name": "search_gmail_messages"},
            {"name": "get_gmail_messages_content_batch"},
        ]}}) + "\\n")
        sys.stdout.flush()
    elif method == "tools/call":
        time.sleep(15.0)
""",
    )
    slow_cfg = tmp_path / "slow_mcp.json"
    slow_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "google-workspace": {
                        "command": sys.executable,
                        "args": [str(slow_srv)],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    t0 = time.monotonic()
    slow_res = fetch_important_gmail_summary(slow_cfg, timeout=2.0)
    elapsed = time.monotonic() - t0
    assert slow_res == ""
    assert elapsed < 4.5, f"Expected shared 2.0s deadline, took {elapsed:.2f}s"


def test_p1_3_dispatch_user_query_nonblocking_morning_briefing(tmp_path: Path) -> None:
    cfg = _make_minimal_config()
    cfg.proactive.enabled = True
    cfg.proactive.morning_briefing = True
    cfg.proactive.morning_start_hour = 0
    cfg.proactive.tick_seconds = 60.0

    app = PerlaLivePTY(cfg, base_dir=tmp_path, backend="agy", headless=True)
    app.hud = _RecordingHUD()  # type: ignore[assignment]
    briefing_delivered = threading.Event()
    delivered_notes: list[ProactiveNotification] = []

    def _slow_mail_fetch() -> str:
        time.sleep(0.35)
        return "Important mails: GitHub: Build green."

    def _on_note(note: ProactiveNotification) -> None:
        delivered_notes.append(note)
        briefing_delivered.set()

    morning = datetime(2026, 12, 22, 9, 0, tzinfo=timezone.utc)
    app.proactive = ProactiveScheduler(
        enabled=True,
        morning_briefing=True,
        morning_start_hour=7,
        tick_seconds=60.0,
        state_path=tmp_path / "proactive_nonblock.json",
        notes_timers=app.notes_timers,
        on_notify=_on_note,
        weather_fetcher=lambda city: (True, f"{city}: 23°C"),
        calendar_fetcher=lambda hrs, now: (True, [], ""),
        mcp_mail_summary_fn=_slow_mail_fetch,
        gate_context_fn=lambda: {"is_muted": False, "mode": "normal", "dnd_active": False},
        clock_fn=lambda: morning,
    )
    app.proactive.start()
    try:
        t0 = time.monotonic()
        app._dispatch_user_query("what time is it")
        dispatch_elapsed = time.monotonic() - t0
        assert dispatch_elapsed < 0.15, f"Voice dispatch blocked on morning briefing ({dispatch_elapsed:.2f}s)!"
        assert app.proactive._user_interacted_today is True
        with app._worker_threads_lock:
            assert any(t.name == "perla-morning-briefing" for t in app._worker_threads)

        assert briefing_delivered.wait(timeout=2.0) is True
        assert any("Build green" in n.message for n in delivered_notes)
    finally:
        app.proactive.stop()
        with app._worker_threads_lock:
            threads = list(app._worker_threads)
        for t in threads:
            t.join(timeout=2.0)
        app.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# P1 #4: Cooperative Cancel & Teardown across Live PTY, Headless agy, SessionWatcher, Brain, JobManager
# ---------------------------------------------------------------------------


def test_p1_4_dispatch_remote_agy_query_cooperative_cancel_and_lock_release(tmp_path: Path) -> None:
    cfg = _make_minimal_config()
    app = PerlaLivePTY(cfg, base_dir=tmp_path, backend="agy", headless=False)
    app.hud = _RecordingHUD()  # type: ignore[assignment]
    r_fd, w_fd = os.pipe()
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text("", encoding="utf-8")
    app._master_fd = w_fd
    app._child_pid = os.getpid()
    app._transcript_path = transcript

    try:
        cancel_ev = threading.Event()
        result_box: list[tuple[bool, str]] = []

        def _caller() -> None:
            result_box.append(
                app.dispatch_remote_agy_query("long running task", timeout=30.0, cancel_event=cancel_ev)
            )

        t = threading.Thread(target=_caller, daemon=True)
        t0 = time.monotonic()
        t.start()
        assert _wait_for(lambda: app._remote_reply_active is True, timeout=1.0)
        cancel_ev.set()
        t.join(timeout=1.5)
        elapsed = time.monotonic() - t0

        assert not t.is_alive()
        assert elapsed < 1.0
        assert result_box == [(False, "agy query cancelled")]
        assert app._remote_reply_active is False
        # Lock must be cleanly released!
        assert app._remote_agy_lock.acquire(blocking=False) is True
        try:
            # Second caller blocked waiting on _remote_agy_lock must also exit promptly on cancel!
            cancel_ev2 = threading.Event()
            res2: list[tuple[bool, str]] = []
            t2 = threading.Thread(
                target=lambda: res2.append(
                    app.dispatch_remote_agy_query("queued task", timeout=30.0, cancel_event=cancel_ev2)
                ),
                daemon=True,
            )
            t2.start()
            time.sleep(0.05)
            cancel_ev2.set()
            t2.join(timeout=1.0)
            assert not t2.is_alive()
            assert res2 == [(False, "agy query cancelled")]
        finally:
            app._remote_agy_lock.release()
    finally:
        app._master_fd = None
        os.close(r_fd)
        os.close(w_fd)
        app.notes_timers.shutdown()


def test_p1_4_run_agy_headless_query_cooperative_cancel_reaps_child(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    slow_agy = _write_executable_py(
        tmp_path / "slow_headless_agy.py",
        f"""
import os, pathlib, time
pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))
time.sleep(30.0)
""",
    )
    cancel_ev = threading.Event()
    out_box: list[tuple[bool, str]] = []
    t = threading.Thread(
        target=lambda: out_box.append(
            run_agy_headless_query("sleep forever", timeout=30.0, binary=str(slow_agy), cancel_event=cancel_ev)
        ),
        daemon=True,
    )
    t0 = time.monotonic()
    t.start()
    assert _wait_for(lambda: pid_file.is_file() and pid_file.read_text().strip().isdigit(), timeout=2.0)
    child_pid = int(pid_file.read_text().strip())

    cancel_ev.set()
    t.join(timeout=2.5)
    elapsed = time.monotonic() - t0
    assert not t.is_alive()
    assert elapsed < 2.5
    assert out_box == [(False, "agy headless query cancelled")]

    # Verify child process was terminated and reaped (no orphan!)
    child_dead = False
    try:
        os.kill(child_pid, 0)
    except OSError:
        child_dead = True
    assert child_dead is True, f"Child process {child_pid} still alive after cooperative cancel!"


def test_p1_4_live_fn_and_brain_and_headless_wrapper_forward_cancel_event(tmp_path: Path) -> None:
    # 1. MultiSessionManager.send_prompt passes cancel_event to live_fn + falls back for legacy callable
    agy_dir = tmp_path / "agy_brain"
    sess_dir = agy_dir / "live-conv-1" / ".system_generated" / "logs"
    sess_dir.mkdir(parents=True)
    (sess_dir / "transcript.jsonl").write_text(
        json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nLive test\n</USER_REQUEST>"})
        + "\n",
        encoding="utf-8",
    )

    seen_cancel: list[Any] = []

    def _modern_live_fn(prompt: str, timeout: float = 90.0, cancel_event: threading.Event | None = None):
        seen_cancel.append(cancel_event)
        return (True, f"modern:{prompt}")

    ev = threading.Event()
    mgr1 = MultiSessionManager(
        agy_brain_dir=agy_dir,
        claude_projects_dir=tmp_path / "empty_claude",
        pinned_sessions_path=tmp_path / "p1.json",
        live_agy_conversation_id="live-conv-1",
        live_agy_responder=_modern_live_fn,
    )
    ok1, rep1 = mgr1.send_prompt("hello live", ref="live-conv-1", cancel_event=ev)
    assert ok1 is True and rep1 == "modern:hello live"
    assert seen_cancel == [ev]

    def _legacy_live_fn(prompt: str):
        return (True, f"legacy:{prompt}")

    mgr2 = MultiSessionManager(
        agy_brain_dir=agy_dir,
        claude_projects_dir=tmp_path / "empty_claude",
        pinned_sessions_path=tmp_path / "p2.json",
        live_agy_conversation_id="live-conv-1",
        live_agy_responder=_legacy_live_fn,
    )
    ok2, rep2 = mgr2.send_prompt("hello legacy", ref="live-conv-1", cancel_event=ev)
    assert ok2 is True and rep2 == "legacy:hello legacy"

    # 2. TelegramBridge._answer_prompt_with_llm passes cancel_event to brain.respond + legacy TypeError fallback
    mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
    nt = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=tmp_path / "tasks.json")
    auto = PersonalAutomationManager(path=tmp_path / "auto.json")
    try:
        brain_cancel_seen: list[Any] = []

        class _ModernFakeBrain:
            def respond(self, prompt: str, *, auto_persona: bool = False, cancel_event: Any = None):
                brain_cancel_seen.append(cancel_event)
                return types.SimpleNamespace(text="modern brain reply", error="", cancelled=False)

        class _LegacyFakeBrain:
            def respond(self, prompt: str, *, auto_persona: bool = False):
                return types.SimpleNamespace(text="legacy brain reply", error="")

        b1 = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="1001",
            memory=mem,
            notes_timers=nt,
            automations=auto,
            brain=_ModernFakeBrain(),  # type: ignore[arg-type]
            route_to_agy=False,
        )
        ans1, route1 = b1._answer_prompt_with_llm("hi", allow_agy=False, cancel_event=ev)
        assert ans1 == "modern brain reply" and route1 == "brain"
        assert brain_cancel_seen == [ev]
        b1.stop()

        b2 = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="1001",
            memory=mem,
            notes_timers=nt,
            automations=auto,
            brain=_LegacyFakeBrain(),  # type: ignore[arg-type]
            route_to_agy=False,
        )
        ans2, route2 = b2._answer_prompt_with_llm("hi", allow_agy=False, cancel_event=ev)
        assert ans2 == "legacy brain reply" and route2 == "brain"
        b2.stop()

        # 3. build_bridge_from_config _headless_agy accepts cancel_event
        fake_agy = _write_executable_py(tmp_path / "echo_agy.py", "print('ok')\n")
        cfg = _make_minimal_config()
        cfg.bridge.telegram.route_to_agy = True
        cfg.gateway.backends["agy"] = {"binary": str(fake_agy), "extra_args": []}
        b3 = build_bridge_from_config(
            cfg,
            memory=mem,
            notes_timers=nt,
            brain=_ModernFakeBrain(),  # type: ignore[arg-type]
            automations=auto,
            allow_headless_agy=True,
        )
        try:
            assert b3.agy_responder is not None
            pre_cancelled = threading.Event()
            pre_cancelled.set()
            ok_h, msg_h = b3.agy_responder("hi", 10.0, cancel_event=pre_cancelled)
            assert ok_h is False and "cancelled" in msg_h.lower()
        finally:
            b3.stop()
    finally:
        nt.shutdown()


def test_p1_4_async_job_manager_stopped_reject_prune_live_and_concurrency() -> None:
    mgr = AsyncTelegramJobManager(
        max_concurrent=1,
        sync_wait_seconds=0.04,
        max_recent=4,
    )
    release_stubborn = threading.Event()
    started = threading.Event()

    def _stubborn_work(cancel_ev: threading.Event, _prog):
        started.set()
        release_stubborn.wait(timeout=5.0)
        return ("finished eventually", "local")

    try:
        promoted, _ack, route, jid1 = mgr.submit(chat_id="1", label="stubborn", work_fn=_stubborn_work)
        assert promoted is True and route == "job_ack" and jid1 == 1
        assert started.wait(timeout=1.0) is True

        # Cancel Job #1 while its thread is STILL ALIVE
        ok_c, _ = mgr.cancel_job(1)
        assert ok_c is True
        assert mgr.active_count() == 1, "Cancelled-but-still-alive worker must still count toward max_concurrent!"

        # Attempting to submit another job must be rejected while stubborn worker is alive
        p2, msg2, _r2, jid2 = mgr.submit(chat_id="1", label="overflow", work_fn=lambda _c, _p: ("ok", "local"))
        assert p2 is False and jid2 is None and "limit full" in msg2

        # Release stubborn worker -> concurrency slot frees up
        release_stubborn.set()
        assert _wait_for(lambda: mgr.active_count() == 0, timeout=1.5)

        # Verify _prune_locked NEVER evicts a job with a live thread even when > max_recent
        mgr2 = AsyncTelegramJobManager(max_concurrent=4, sync_wait_seconds=0.03, max_recent=4)
        rel_live = threading.Event()
        live_started = threading.Event()
        try:
            def _live_job(_c, _p):
                live_started.set()
                rel_live.wait(timeout=5.0)
                return ("done", "local")

            _p, _a, _r, live_id = mgr2.submit(chat_id="1", label="live-keep", work_fn=_live_job)
            assert live_id == 1 and live_started.wait(timeout=1.0)
            mgr2.cancel_job(1)  # status='cancelled', but thread is STILL ALIVE!
            # Submit 6 fast completed jobs to trigger _prune_locked() past max_recent=4
            for i in range(6):
                mgr2.submit(chat_id="1", label=f"fast-{i}", work_fn=lambda _c, _p: ("fast", "local"))
            assert 1 in mgr2._jobs, "_prune_locked must NEVER evict a job with a live thread!"
            live_thread = mgr2._jobs[1].thread
            assert live_thread is not None and live_thread.is_alive()
            rel_live.set()
            mgr2.stop(timeout=2.0)
            assert not live_thread.is_alive()

            # Submit after stop() must cleanly reject without spawning any thread
            p_after, msg_after, _r_after, jid_after = mgr2.submit(
                chat_id="1", label="post-stop", work_fn=lambda _c, _p: ("nope", "local")
            )
            assert p_after is False and jid_after is None and "band ho raha" in msg_after
        finally:
            rel_live.set()
            mgr2.stop(timeout=2.0)
    finally:
        release_stubborn.set()
        mgr.stop(timeout=2.0)


# ---------------------------------------------------------------------------
# P2 #5: TelegramHTTPClient._active_resps tracks & aborts ALL concurrent HTTP calls
# ---------------------------------------------------------------------------


def test_p2_5_telegram_http_client_abort_active_closes_all_concurrent_responses() -> None:
    both_entered = threading.Event()
    entered_count = 0
    entered_lock = threading.Lock()
    release_server = threading.Event()

    class _HangingHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal entered_count
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "200")
            self.end_headers()
            # Write partial header/body then hold socket open so client blocks in resp.read()
            try:
                self.wfile.write(b'{"ok": true, "result": "')
                self.wfile.flush()
            except OSError:
                return
            with entered_lock:
                entered_count += 1
                if entered_count >= 2:
                    both_entered.set()
            release_server.wait(timeout=10.0)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HangingHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    client = TelegramHTTPClient("123456:TESTTOKEN", base_url=f"http://127.0.0.1:{port}")
    errors: list[Exception] = []
    err_lock = threading.Lock()

    def _call(method: str) -> None:
        try:
            client.call_json(method, {}, timeout=15.0)
        except Exception as exc:
            with err_lock:
                errors.append(exc)

    try:
        t1 = threading.Thread(target=_call, args=("getUpdates",), daemon=True)
        t2 = threading.Thread(target=_call, args=("sendMessage",), daemon=True)
        t1.start()
        t2.start()

        assert both_entered.wait(timeout=2.0), "Both concurrent requests should reach the HTTP server"
        assert _wait_for(lambda: len(client._active_resps) == 2, timeout=1.0)

        t0 = time.monotonic()
        client.abort_active()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
        elapsed = time.monotonic() - t0

        assert not t1.is_alive() and not t2.is_alive()
        assert elapsed < 2.0
        assert len(errors) == 2
        assert all(isinstance(e, TelegramAPIError) for e in errors)
        assert len(client._active_resps) == 0
    finally:
        release_server.set()
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# P2 #6 & P3 #12: WhisperMLXEngine.unload_primary_model() with KWS + _DualModelCache lock coverage
# ---------------------------------------------------------------------------


def test_p2_6_whisper_mlx_unload_primary_model_when_kws_active(monkeypatch) -> None:
    class _FakeHolder:
        model: Any = None
        model_path: Any = None

        @classmethod
        def get_model(cls, model_path: str, dtype: Any):
            cls.model = object()
            cls.model_path = model_path
            return cls.model

    fake_transcribe_mod = types.ModuleType("mlx_whisper.transcribe")
    fake_transcribe_mod.ModelHolder = _FakeHolder  # type: ignore[attr-defined]
    fake_transcribe_mod.load_model = lambda path, dtype=None: f"weights:{path}"  # type: ignore[attr-defined]

    fake_mlx_whisper = types.ModuleType("mlx_whisper")
    fake_mlx_whisper.transcribe = lambda audio, **kw: (  # type: ignore[attr-defined]
        _FakeHolder.get_model(kw["path_or_hf_repo"], "float16"),
        {"text": "ok"},
    )[1]

    monkeypatch.setitem(sys.modules, "mlx_whisper", fake_mlx_whisper)
    monkeypatch.setitem(sys.modules, "mlx_whisper.transcribe", fake_transcribe_mod)
    _DualModelCache._models.clear()
    _DualModelCache._installed = False
    _DualModelCache._patched_holder = None

    # Case 1: KWS active -> wake_model is None -> unload_primary_model() MUST unload!
    eng_kws = WhisperMLXEngine(model="primary-large", wake_model=None)
    eng_kws.load()
    assert eng_kws._primary_loaded is True
    assert len(_DualModelCache._models) == 1
    assert eng_kws.unload_primary_model() is True
    assert eng_kws._primary_loaded is False
    assert eng_kws._loaded is False
    assert len(_DualModelCache._models) == 0
    assert _FakeHolder.model is None

    # Case 2: Shared wake_model == primary model -> unload_primary_model() returns False
    eng_shared = WhisperMLXEngine(model="primary-large", wake_model="primary-large")
    eng_shared.load()
    assert eng_shared._primary_loaded is True
    assert eng_shared.unload_primary_model() is False
    assert eng_shared._primary_loaded is True
    assert eng_shared.unload_models() is True


def test_p3_12_dual_model_cache_lock_guards_model_holder_mutations(monkeypatch) -> None:
    lock_violations: list[str] = []

    class _LockAssertingMeta(type):
        _model: Any = None
        _model_path: Any = None

        @property
        def model(cls) -> Any:
            return cls._model

        @model.setter
        def model(cls, value: Any) -> None:
            if not _DualModelCache._lock.locked():
                lock_violations.append("model set without _DualModelCache._lock!")
            cls._model = value

        @property
        def model_path(cls) -> Any:
            return cls._model_path

        @model_path.setter
        def model_path(cls, value: Any) -> None:
            if not _DualModelCache._lock.locked():
                lock_violations.append("model_path set without _DualModelCache._lock!")
            cls._model_path = value

    class _GuardedHolder(metaclass=_LockAssertingMeta):
        @classmethod
        def get_model(cls, model_path: str, dtype: Any):
            return f"orig:{model_path}"

    fake_transcribe_mod = types.ModuleType("mlx_whisper.transcribe")
    fake_transcribe_mod.ModelHolder = _GuardedHolder  # type: ignore[attr-defined]
    fake_transcribe_mod.load_model = lambda path, dtype=None: f"weights:{path}:{dtype}"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_whisper.transcribe", fake_transcribe_mod)

    _DualModelCache._models.clear()
    _DualModelCache._installed = False
    _DualModelCache._patched_holder = None
    _DualModelCache.install()

    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            for j in range(30):
                p = f"model-{(idx + j) % 3}"
                _GuardedHolder.get_model(p, "float16")
                if j % 5 == 0:
                    _DualModelCache.remove(p)
                if j % 11 == 0:
                    _DualModelCache.clear()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert not errors
    assert not lock_violations, f"ModelHolder mutated outside _DualModelCache._lock: {lock_violations}"
    _DualModelCache.clear()


# ---------------------------------------------------------------------------
# P2 #8 & P3 #11: Telegram Voice Notes async support + Ack always precedes completion push
# ---------------------------------------------------------------------------


class _OrderedFakeTelegramAPI:
    def __init__(self, *, ack_send_delay: float = 0.0) -> None:
        self._lock = threading.Lock()
        self.sent_messages: list[tuple[str, str]] = []
        self.sent_voices: list[tuple[str, Path]] = []
        self.ack_send_delay = ack_send_delay

    def get_file(self, file_id: str) -> dict[str, Any]:
        return {"file_path": f"voice/{file_id}.ogg"}

    def download_file(self, remote_path: str, dest_path: Path, **_kw: Any) -> Path:
        dest_path.write_bytes(b"OggS-fake-voice")
        return dest_path

    def send_message(self, chat_id: str | int, text: str) -> dict[str, Any]:
        if self.ack_send_delay > 0.0 and "par kaam kar rahi hoon" in text:
            time.sleep(self.ack_send_delay)
        with self._lock:
            self.sent_messages.append((str(chat_id), text))
        return {"message_id": len(self.sent_messages)}

    def send_voice(self, chat_id: str | int, ogg_path: Path, **_kw: Any) -> dict[str, Any]:
        with self._lock:
            self.sent_voices.append((str(chat_id), Path(ogg_path)))
        return {"message_id": 999}

    def snapshot_messages(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self.sent_messages)


def test_p2_8_telegram_voice_notes_async_support_and_skip_tts_on_ack(tmp_path: Path) -> None:
    api = _OrderedFakeTelegramAPI()
    mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
    nt = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=tmp_path / "tasks.json")
    auto = PersonalAutomationManager(path=tmp_path / "auto.json")
    release_slow = threading.Event()

    def _agy(prompt: str, timeout: float = 90.0, cancel_event: Any = None, on_progress: Any = None):
        if "SLOW" in prompt:
            release_slow.wait(timeout=3.0)
            return (True, "Slow voice task done!")
        return (True, "Quick voice answer!")

    transcripts = iter(["FAST voice question", "SLOW voice task"])

    def _synth(text: str) -> Path:
        p = tmp_path / f"tts_{time.monotonic_ns()}.ogg"
        p.write_bytes(b"OggS-tts")
        return p

    bridge = TelegramBridge(
        bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
        allowed_chat_id="777",
        memory=mem,
        notes_timers=nt,
        automations=auto,
        agy_responder=_agy,
        route_to_agy=True,
        chat_log_path=tmp_path / "tg_voice.jsonl",
        api_client=api,  # type: ignore[arg-type]
        transcriber=lambda _pcm: next(transcripts),
        ogg_decoder=lambda _p: np.ones(1600, dtype=np.float32),
        voice_synthesizer=_synth,
        voice_replies=True,
        sync_wait_seconds=0.06,
    )
    try:
        # 1. Fast voice note -> synchronous reply + TTS voice note sent!
        fast_reply = bridge.handle_update(
            {"update_id": 1, "message": {"chat": {"id": 777}, "voice": {"file_id": "v1"}}}
        )
        assert fast_reply == "Quick voice answer!"
        assert len(api.sent_voices) == 1

        # 2. Slow voice note -> instant async job_ack, ZERO TTS for ack, then async completion push!
        t0 = time.monotonic()
        ack_reply = bridge.handle_update(
            {"update_id": 2, "message": {"chat": {"id": 777}, "voice": {"file_id": "v2"}}}
        )
        assert (time.monotonic() - t0) < 0.6
        assert ack_reply is not None and "par kaam kar rahi hoon" in ack_reply
        assert "Job #" not in ack_reply and "[Job #" not in ack_reply
        assert len(api.sent_voices) == 1, "Must skip TTS voice synthesis on job_ack!"

        release_slow.set()
        assert _wait_for(
            lambda: any("Slow voice task done!" in m for _cid, m in api.snapshot_messages()),
            timeout=2.0,
        )
        assert not any("Job #" in m or "[Job #" in m for _cid, m in api.snapshot_messages())
    finally:
        release_slow.set()
        bridge.stop(timeout=2.0)
        nt.shutdown()


def test_p3_11_ack_always_sent_before_completion_push(tmp_path: Path) -> None:
    # Worst-case race: ack send takes 120ms, while worker finishes 10ms after sync_wait=40ms expires!
    api = _OrderedFakeTelegramAPI(ack_send_delay=0.12)
    mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
    nt = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=tmp_path / "tasks.json")
    auto = PersonalAutomationManager(path=tmp_path / "auto.json")

    def _race_agy(prompt: str, timeout: float = 90.0, cancel_event: Any = None, on_progress: Any = None):
        time.sleep(0.055)  # finishes right after sync_wait=0.04, DURING api.send_message(ack)
        return (True, "Race finished cleanly")

    bridge = TelegramBridge(
        bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
        allowed_chat_id="888",
        memory=mem,
        notes_timers=nt,
        automations=auto,
        agy_responder=_race_agy,
        route_to_agy=True,
        chat_log_path=tmp_path / "tg_order.jsonl",
        api_client=api,  # type: ignore[arg-type]
        sync_wait_seconds=0.04,
    )
    try:
        ack = bridge.handle_update(
            {"update_id": 1, "message": {"chat": {"id": 888}, "text": "tight race task"}}
        )
        assert ack is not None and "par kaam kar rahi hoon" in ack
        assert "Job #" not in ack and "[Job #" not in ack
        assert _wait_for(lambda: len(api.snapshot_messages()) >= 2, timeout=2.0)

        msgs = [m for _cid, m in api.snapshot_messages()]
        assert "par kaam kar rahi hoon" in msgs[0], f"Ack was overtaken! Order: {msgs}"
        assert "Race finished cleanly" in msgs[1], f"Completion not second! Order: {msgs}"
        assert "Job #" not in msgs[1] and "[Job #" not in msgs[1]
    finally:
        bridge.stop(timeout=2.0)
        nt.shutdown()


# ---------------------------------------------------------------------------
# P2 #9 & P3 #13: KWS "sleep" aborts in-flight turn + Dropped in-flight noise restores Thinking HUD
# ---------------------------------------------------------------------------


def test_p2_9_kws_sleep_aborts_inflight_turn(tmp_path: Path) -> None:
    cfg = _make_minimal_config()
    cfg.conversation.continuous_mode = True
    app = PerlaLivePTY(cfg, base_dir=tmp_path, backend="standalone", headless=True)
    hud = _RecordingHUD()
    app.hud = hud  # type: ignore[assignment]

    # Set up active in-flight query
    with app._inflight_lock:
        app._inflight_query = "summarize architecture"
        app._inflight_ts = time.monotonic()
        app._inflight_answered = False
    app._stream_turn_active.set()
    app._brain_cancel_event.clear()
    app._follow_up_event.clear()

    fired = threading.Event()

    class _FakeKWS:
        is_ready = True
        active_engine = "test_kws"

        def process_frame_detailed(self, _chunk):
            fired.set()
            return types.SimpleNamespace(triggered=True, action="sleep", keyword="go to sleep", score=0.95)

    class _OneChunkCapture:
        is_running = True

        def __init__(self) -> None:
            self.sent = False

        def read_chunk(self):
            if not self.sent:
                self.sent = True
                return np.zeros(1280, dtype=np.int16)
            app._stop_event.set()
            return None

    app.kws = _FakeKWS()  # type: ignore[assignment]
    app.capture = _OneChunkCapture()  # type: ignore[assignment]
    app.voiceprint.enabled = False
    try:
        worker = threading.Thread(target=app._voice_worker, daemon=True)
        worker.start()
        assert fired.wait(timeout=2.0)
        worker.join(timeout=2.0)
        assert not worker.is_alive()

        assert app._brain_cancel_event.is_set() is True, "KWS sleep MUST cancel in-flight brain turn!"
        assert app._has_inflight_query() is False
        assert app._follow_up_event.is_set() is False
        assert any(c["state"] == "idle" for c in hud.snapshot())
    finally:
        app._stop_event.set()
        app.notes_timers.shutdown()


def test_p3_13_dropped_inflight_noise_restores_thinking_hud(tmp_path: Path) -> None:
    cfg = _make_minimal_config()
    cfg.conversation.continuous_mode = True
    cfg.conversation.silence_duration = 0.8
    cfg.wake.speech_threshold = 0.001
    app = PerlaLivePTY(cfg, base_dir=tmp_path, backend="standalone", headless=True)
    hud = _RecordingHUD()
    app.hud = hud  # type: ignore[assignment]

    with app._inflight_lock:
        app._inflight_query = "check deployment logs"
        app._inflight_ts = time.monotonic()
        app._inflight_answered = False

    class _NonTriggerKWS:
        is_ready = True
        active_engine = "test_kws"

        def process_frame_detailed(self, _chunk):
            return types.SimpleNamespace(triggered=False, action="", keyword="", score=0.0)

    class _LoudOneChunkCapture:
        is_running = True

        def __init__(self) -> None:
            self.sent = False

        def read_chunk(self):
            if not self.sent:
                self.sent = True
                return np.full(1280, 5000, dtype=np.int16)
            app._stop_event.set()
            return None

    app.kws = _NonTriggerKWS()  # type: ignore[assignment]
    app.capture = _LoudOneChunkCapture()  # type: ignore[assignment]
    app.voiceprint.enabled = False
    app._record_utterance = lambda **_kw: np.full(1600, 5000, dtype=np.int16)  # type: ignore[method-assign]
    app._transcribe_utterance = lambda _audio, **_kw: "no wait"  # type: ignore[method-assign]

    try:
        worker = threading.Thread(target=app._voice_worker, daemon=True)
        worker.start()
        worker.join(timeout=2.0)
        assert not worker.is_alive()

        titles = [str(c.get("title", "")) for c in hud.snapshot()]
        assert "Perla · Transcribing..." in titles
        assert titles[-1] == "Perla · Thinking...", f"Expected HUD restored to Thinking..., got {titles}"
    finally:
        app._stop_event.set()
        app.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# P2 #10: Windows & POSIX SQLite Read-Only URI encoding (no %5C backslashes)
# ---------------------------------------------------------------------------


def test_p2_10_sqlite_readonly_uri_windows_and_posix_and_real_db(tmp_path: Path) -> None:
    win_uri = _sqlite_readonly_uri(PureWindowsPath(r"C:\Users\Alice Smith\app#1\conversation_summaries.db"))
    assert win_uri == "file:///C:/Users/Alice%20Smith/app%231/conversation_summaries.db?mode=ro"
    assert "%5C" not in win_uri and "\\" not in win_uri

    posix_uri = _sqlite_readonly_uri(PurePosixPath("/tmp/my folder/db#2.sqlite"))
    assert posix_uri == "file:///tmp/my%20folder/db%232.sqlite?mode=ro"

    # Real SQLite DB under path with spaces & '#'
    parent = tmp_path / "dir with space #1"
    brain_dir = parent / "brain"
    brain_dir.mkdir(parents=True)
    db_path = parent / "conversation_summaries.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE conversation_summaries "
            "(conversation_id TEXT, title TEXT, parent_conversation_id TEXT, nesting_depth INTEGER, status TEXT)"
        )
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?)",
            ("conv-win-1", "Cross Platform SQLite Test", "", 0, "active"),
        )
        conn.commit()
    finally:
        conn.close()

    mgr = MultiSessionManager(
        agy_brain_dir=brain_dir,
        claude_projects_dir=tmp_path / "claude_empty",
        pinned_sessions_path=tmp_path / "pinned.json",
    )
    meta = mgr._load_agy_summaries_meta()
    assert "conv-win-1" in meta
    assert meta["conv-win-1"]["title"] == "Cross Platform SQLite Test"


# ---------------------------------------------------------------------------
# P3 #14 & P3 #15: OTP override hint removed + supersede/cancel edge phrases
# ---------------------------------------------------------------------------


def test_p3_14_otp_removed_from_important_override_hints() -> None:
    assert "otp" not in _IMPORTANT_OVERRIDE_HINTS
    raw = (
        "Message ID: abc123\n"
        "Subject: Your OTP code is 491028\n"
        "From: Bank Alerts <noreply@bank.example>\n"
        "List-Unsubscribe: <https://bank.example/unsub>\n"
        "---\n"
        "Message ID: def456\n"
        "Subject: Action Required: Invoice #42 overdue\n"
        "From: Billing <billing@vendor.example>\n"
    )
    items = _parse_and_filter_important_gmail(raw, max_items=5)
    assert items == [("Billing", "Action Required: Invoice #42 overdue")]


def test_p3_15_supersede_and_cancel_edge_phrases() -> None:
    assert is_substantive_supersede("no wait") is False
    assert is_substantive_supersede("no wait please") is False
    assert is_substantive_supersede("no wait also add unit tests") is True

    assert is_inflight_cancel_or_sleep("actually never mind") is True
    assert is_inflight_cancel_or_sleep("actually forget it") is True
    assert is_inflight_cancel_or_sleep("actually cancel that") is True
    assert match_sleep_command("actually go to sleep") is True
