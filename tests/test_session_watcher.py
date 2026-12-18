"""Comprehensive unmocked tests for Multi-Session Watcher & Prompt Router (`agy` & `claude`)."""

from __future__ import annotations

import http.client
import json
import os
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any

from perla.bridge import TelegramBridge
from perla.config import load_config
from perla.gateway.session_watcher import (
    TAIL_READ_BYTES,
    MultiSessionManager,
    SessionInfo,
    format_age,
)
from perla.live_pty import PerlaLivePTY
from perla.memory import PersonalMemoryManager
from perla.proactive.automations import PersonalAutomationManager
from perla.utils.notes_timers import NotesAndTimersManager
from perla.web.dashboard import DashboardPaths, DashboardServer


def _make_agy_session(
    brain_dir: Path,
    session_id: str,
    records: list[dict[str, Any]],
    *,
    mtime: float | None = None,
) -> Path:
    transcript = brain_dir / session_id / ".system_generated" / "logs" / "transcript.jsonl"
    transcript.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    transcript.write_text(body, encoding="utf-8")
    if mtime is not None:
        os.utime(transcript, (mtime, mtime))
    return transcript


def _make_claude_session(
    projects_dir: Path,
    project_slug: str,
    session_id: str,
    records: list[dict[str, Any]],
    *,
    mtime: float | None = None,
    subdir: str = "",
) -> Path:
    base = projects_dir / project_slug
    if subdir:
        base = base / subdir
    base.mkdir(parents=True, exist_ok=True)
    fp = base / f"{session_id}.jsonl"
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    fp.write_text(body, encoding="utf-8")
    if mtime is not None:
        os.utime(fp, (mtime, mtime))
    return fp


def _write_fake_cli(tmp_path: Path, name: str, log_file: Path, reply: str) -> Path:
    """Create a real executable script capturing argv into `log_file` and printing `reply`."""
    script = tmp_path / name
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys, pathlib\n"
        f"pathlib.Path({str(log_file)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n"
        f"print({reply!r})\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


class _FakeTelegramAPI:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def send_message(self, chat_id: Any, text: str) -> dict[str, Any]:
        self.sent.append((str(chat_id), text))
        return {"ok": True}


def _http_req(
    server: DashboardServer,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    csrf: str | None = None,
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


class TestSessionDiscoveryAndResolution:
    def test_discovers_sorts_skips_empty_and_subagents(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"
        now = time.time()

        # Empty agy transcript -> must be skipped
        empty_agy = agy_dir / "empty-agy-000" / ".system_generated" / "logs" / "transcript.jsonl"
        empty_agy.parent.mkdir(parents=True, exist_ok=True)
        empty_agy.write_text("", encoding="utf-8")

        # Older agy session
        _make_agy_session(
            agy_dir,
            "11111111-aaaa-bbbb-cccc-000000000001",
            [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "content": "<USER_REQUEST>\nRefactor payment webhook retry queue\n</USER_REQUEST>\n<ADDITIONAL_METADATA>ts</ADDITIONAL_METADATA>",
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "content": "Added exponential backoff to webhook retries.",
                },
            ],
            mtime=now - 3600,
        )

        # Newest claude session
        _make_claude_session(
            claude_dir,
            "-Users-apple-Desktop-innovate-perla-live",
            "22222222-dddd-eeee-ffff-000000000002",
            [
                {"type": "mode", "sessionId": "22222222-dddd-eeee-ffff-000000000002"},
                {
                    "type": "user",
                    "sessionId": "22222222-dddd-eeee-ffff-000000000002",
                    "cwd": "/Users/apple/Desktop/innovate/perla-live",
                    "message": {
                        "role": "user",
                        "content": [{"type": "text", "text": "Fix audio capture stall recovery"}],
                    },
                },
                {
                    "type": "assistant",
                    "uuid": "u-1",
                    "message": {
                        "id": "m-1",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "All 14 audio capture tests pass."}],
                    },
                },
            ],
            mtime=now - 30,
        )

        # Internal Claude subagent session -> must be skipped
        _make_claude_session(
            claude_dir,
            "-Users-apple-Desktop-innovate-perla-live",
            "agent-subagent-999",
            [
                {
                    "type": "user",
                    "message": {"role": "user", "content": "Internal subagent noise"},
                }
            ],
            mtime=now - 5,
            subdir="subagents",
        )

        # Middle agy session
        _make_agy_session(
            agy_dir,
            "33333333-1111-2222-3333-000000000003",
            [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "content": "<USER_REQUEST>\n[Telegram] Summarize quarterly budget sheet\n</USER_REQUEST>",
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "content": "Quarterly net spend is 42k.",
                },
            ],
            mtime=now - 180,
        )

        mgr = MultiSessionManager(agy_brain_dir=agy_dir, claude_projects_dir=claude_dir)
        sessions = mgr.list_sessions(limit=10)

        assert len(sessions) == 3
        assert [s.index for s in sessions] == [1, 2, 3]
        assert sessions[0].kind == "claude"
        assert sessions[0].session_id == "22222222-dddd-eeee-ffff-000000000002"
        assert "perla-live" in sessions[0].title
        assert "audio capture" in sessions[0].title.lower()
        assert sessions[0].active_recently is True

        assert sessions[1].kind == "agy"
        assert "quarterly budget" in sessions[1].title.lower()
        assert sessions[1].active_recently is True

        assert sessions[2].kind == "agy"
        assert "payment webhook" in sessions[2].title.lower()
        assert sessions[2].active_recently is False

        # Resolve by 1-based number, '#N', exact ID, ID prefix, and title substring
        assert mgr.resolve_session("1").session_id == "22222222-dddd-eeee-ffff-000000000002"  # type: ignore[union-attr]
        assert mgr.resolve_session("#2").session_id == "33333333-1111-2222-3333-000000000003"  # type: ignore[union-attr]
        assert mgr.resolve_session("11111111-aaaa-bbbb-cccc-000000000001").index == 3  # type: ignore[union-attr]
        assert mgr.resolve_session("33333333").index == 2  # type: ignore[union-attr]
        assert mgr.resolve_session("WEBHOOK").index == 3  # type: ignore[union-attr]
        assert mgr.resolve_session("nonexistent-xyz") is None

    def test_format_age_labels(self) -> None:
        now = 1_700_000_000.0
        assert format_age(now - 10, now=now) == "just now"
        assert format_age(now - 185, now=now) == "3m ago"
        assert format_age(now - 7205, now=now) == "2h ago"
        assert format_age(now - 172805, now=now) == "2d ago"


class TestBoundedTailSummaryAndRedaction:
    def test_bounded_tail_read_and_secret_redaction(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"

        # Build a large (>200 KB) transcript so early history is far outside the 64 KB tail
        filler = "x" * 2000
        records: list[dict[str, Any]] = [
            {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nDeploy checkout service\n</USER_REQUEST>"},
            {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "EARLY_MARKER_OUTSIDE_TAIL"},
        ]
        for idx in range(2, 120):
            records.append({"step_index": idx, "type": "GENERIC", "content": filler})
        # Tail records containing sensitive secrets that MUST be redacted
        records.append(
            {
                "step_index": 120,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>\nCheck key gsk_1234567890abcdef1234567890abcdef for deploy\n</USER_REQUEST>",
            }
        )
        records.append(
            {
                "step_index": 121,
                "type": "PLANNER_RESPONSE",
                "content": "Verified with GROQ_API_KEY=gsk_secret99999999999999999999 and AIzaSyD1234567890abcdef1234567890abcd — tests are green!",
            }
        )

        transcript = _make_agy_session(agy_dir, "big-session-001", records)
        assert transcript.stat().st_size > TAIL_READ_BYTES * 3

        mgr = MultiSessionManager(agy_brain_dir=agy_dir, claude_projects_dir=claude_dir)
        ok, summary = mgr.summarize_session("1")
        assert ok is True
        assert "EARLY_MARKER_OUTSIDE_TAIL" not in summary
        assert "tests are green!" in summary
        assert "gsk_1234567890abcdef1234567890abcdef" not in summary
        assert "gsk_secret99999999999999999999" not in summary
        assert "AIzaSyD1234567890abcdef1234567890abcd" not in summary
        assert "REDACTED" in summary


class TestLiveBackgroundWatching:
    def test_ignores_history_waits_for_newline_fires_on_update_and_stops_cleanly(
        self,
        tmp_path: Path,
    ) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"
        now = time.time()

        agy_file = _make_agy_session(
            agy_dir,
            "live-watch-agy-1",
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nBuild search API\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "OLD_HISTORY_REPLY"},
            ],
            mtime=now - 10,
        )
        claude_file = _make_claude_session(
            claude_dir,
            "-Users-apple-Desktop-myapp",
            "live-watch-claude-2",
            [
                {
                    "type": "user",
                    "sessionId": "live-watch-claude-2",
                    "message": {"role": "user", "content": "Tune database indexes"},
                },
                {
                    "type": "assistant",
                    "uuid": "old-c1",
                    "message": {
                        "id": "m-old",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "OLD_CLAUDE_REPLY"}],
                    },
                },
            ],
            mtime=now - 60,
        )

        updates: list[tuple[SessionInfo, str]] = []
        got_update = threading.Event()

        def _on_update(info: SessionInfo, summary: str) -> None:
            updates.append((info, summary))
            got_update.set()

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=claude_dir,
            on_update=_on_update,
            poll_interval=0.05,
        )
        try:
            ok, msg = mgr.watch_session("1")
            assert ok is True
            assert "Watching [agy] #1" in msg
            assert "OLD_HISTORY_REPLY" in msg
            assert mgr.watched_session is not None
            assert mgr.watched_session.session_id == "live-watch-agy-1"

            # Wait briefly to verify pre-existing history is NOT replayed via on_update
            time.sleep(0.15)
            assert updates == []

            # Append a PARTIAL JSON line WITHOUT trailing '\n' -> must be ignored!
            partial_rec = json.dumps(
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "content": "Deploy complete with token sk-secret1234567890abcdef1234567890",
                }
            )
            with open(agy_file, "ab") as fh:
                fh.write(partial_rec.encode("utf-8"))
                fh.flush()

            time.sleep(0.18)
            assert updates == []

            # Now write the completing '\n' -> must trigger on_update with redacted text!
            with open(agy_file, "ab") as fh:
                fh.write(b"\n")
                fh.flush()

            assert got_update.wait(timeout=2.0) is True
            assert len(updates) == 1
            upd_info, upd_text = updates[0]
            assert upd_info.session_id == "live-watch-agy-1"
            assert "Deploy complete" in upd_text
            assert "sk-secret1234567890abcdef1234567890" not in upd_text
            assert "REDACTED" in upd_text

            # Switch watcher to Claude session #2 -> old thread must stop cleanly
            old_thread = mgr._watch_thread
            got_update.clear()
            ok2, msg2 = mgr.watch_session("2")
            assert ok2 is True
            assert "Watching [claude] #2" in msg2
            assert old_thread is not None and not old_thread.is_alive()

            # Append new Claude assistant reply
            with open(claude_file, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "type": "assistant",
                            "uuid": "new-c2",
                            "message": {
                                "id": "m-new",
                                "role": "assistant",
                                "content": [{"type": "text", "text": "Created composite index on orders(user_id)."}],
                            },
                        }
                    )
                    + "\n"
                )

            assert got_update.wait(timeout=2.0) is True
            assert updates[-1][0].kind == "claude"
            assert "composite index" in updates[-1][1]

            # Unwatch stops thread cleanly
            active_thread = mgr._watch_thread
            unwatch_msg = mgr.unwatch_session()
            assert "Stopped watching [claude] #2" in unwatch_msg
            assert mgr.watched_session is None
            assert active_thread is not None and not active_thread.is_alive()
            assert mgr._watch_thread is None
        finally:
            mgr.stop()


class TestPromptRoutingAndRemoteSafety:
    def test_routes_live_pty_headless_agy_claude_and_blocks_unsafe_remote(
        self,
        tmp_path: Path,
    ) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"
        now = time.time()

        _make_agy_session(
            agy_dir,
            "live-own-agy-id",
            [{"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nLive PTY session\n</USER_REQUEST>"}],
            mtime=now - 10,
        )
        _make_agy_session(
            agy_dir,
            "other-agy-id-2",
            [{"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nBackground agy session\n</USER_REQUEST>"}],
            mtime=now - 20,
        )
        _make_claude_session(
            claude_dir,
            "-Users-apple-Desktop-demo",
            "claude-uuid-333",
            [
                {
                    "type": "user",
                    "sessionId": "claude-uuid-333",
                    "message": {"role": "user", "content": "Claude coding session"},
                }
            ],
            mtime=now - 30,
        )

        agy_argv_log = tmp_path / "agy_argv.json"
        claude_argv_log = tmp_path / "claude_argv.json"
        fake_agy = _write_fake_cli(
            tmp_path,
            "fake_agy.py",
            agy_argv_log,
            "Headless agy reply ok (key gsk_abcdef1234567890abcdef1234567890)",
        )
        fake_claude = _write_fake_cli(
            tmp_path,
            "fake_claude.py",
            claude_argv_log,
            "Claude resume reply ok",
        )

        live_calls: list[tuple[str, float]] = []

        def _live_responder(prompt: str, timeout: float = 90.0) -> tuple[bool, str]:
            live_calls.append((prompt, timeout))
            return (True, f"LivePTY answered: {prompt}")

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=claude_dir,
            live_agy_conversation_id="live-own-agy-id",
            live_agy_responder=_live_responder,
            agy_binary=str(fake_agy),
            claude_binary=str(fake_claude),
        )
        try:
            sessions = mgr.list_sessions()
            assert [s.session_id for s in sessions] == [
                "live-own-agy-id",
                "other-agy-id-2",
                "claude-uuid-333",
            ]

            # 1. Own live PTY agy session -> calls live_agy_responder (not subprocess!)
            ok1, rep1 = mgr.send_prompt("run smoke check", ref="1", remote=True, timeout=30.0)
            assert ok1 is True
            assert rep1 == "LivePTY answered: run smoke check"
            assert live_calls == [("run smoke check", 30.0)]
            assert not agy_argv_log.exists()

            # 2. Other agy session -> invokes headless agy --conversation <id> --print ...
            ok2, rep2 = mgr.send_prompt("summarize diff", ref="2", remote=True, timeout=45.0)
            assert ok2 is True
            assert "Headless agy reply ok" in rep2
            assert "gsk_abcdef1234567890abcdef1234567890" not in rep2
            assert "REDACTED" in rep2
            agy_argv = json.loads(agy_argv_log.read_text(encoding="utf-8"))
            assert agy_argv == [
                "--conversation",
                "other-agy-id-2",
                "--print",
                "--output-format",
                "text",
                "--disable-slash-commands",
                "--print-timeout",
                "45s",
                "--",
                "summarize diff",
            ]

            # 3. Claude session -> invokes verified claude --resume <id> --print ...
            ok3, rep3 = mgr.send_prompt("explain failing test", ref="3", remote=True, timeout=40.0)
            assert ok3 is True
            assert rep3 == "Claude resume reply ok"
            claude_argv = json.loads(claude_argv_log.read_text(encoding="utf-8"))
            assert claude_argv == [
                "--resume",
                "claude-uuid-333",
                "--print",
                "--output-format",
                "text",
                "--disable-slash-commands",
                "--",
                "explain failing test",
            ]

            # 4. Strict Remote SafetyGate refusal on dangerous Telegram prompts!
            agy_argv_log.unlink()
            for bad_prompt in (
                "run rm -rf /tmp/work",
                "sudo reboot now",
                "lock my screen please",
                "delete all files in Documents",
            ):
                ok_bad, msg_bad = mgr.send_prompt(bad_prompt, ref="2", remote=True)
                assert ok_bad is False
                assert "safetygate" in msg_bad.lower() or "blocked" in msg_bad.lower()
            assert not agy_argv_log.exists()
        finally:
            mgr.stop()


class TestNaturalCommandsAndTelegramIntegration:
    def test_hinglish_and_english_commands_and_telegram_bridge(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"
        now = time.time()

        _make_agy_session(
            agy_dir,
            "tg-agy-100",
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nPrepare release checklist\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Checklist ready with 5 items."},
            ],
            mtime=now - 15,
        )
        claude_file = _make_claude_session(
            claude_dir,
            "-Users-apple-Desktop-billing",
            "tg-claude-200",
            [
                {
                    "type": "user",
                    "sessionId": "tg-claude-200",
                    "message": {"role": "user", "content": "Audit invoice parser"},
                },
                {
                    "type": "assistant",
                    "uuid": "c-1",
                    "message": {
                        "id": "cm-1",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Invoice parser handles GST cleanly."}],
                    },
                },
            ],
            mtime=now - 40,
        )

        claude_argv_log = tmp_path / "tg_claude_argv.json"
        fake_claude = _write_fake_cli(tmp_path, "fake_tg_claude.py", claude_argv_log, "All invoice checks green.")
        fake_api = _FakeTelegramAPI()

        routed_live: list[str] = []

        def _live_fn(prompt: str, timeout: float = 90.0) -> tuple[bool, str]:
            routed_live.append(prompt)
            return (True, f"LiveReply: {prompt}")

        pushed_event = threading.Event()

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=claude_dir,
            live_agy_conversation_id="tg-agy-100",
            live_agy_responder=_live_fn,
            claude_binary=str(fake_claude),
            poll_interval=0.05,
        )
        bridge = TelegramBridge(
            bot_token="123456:fake_token_value",
            allowed_chat_id="999888",
            memory=PersonalMemoryManager(memory_dir=tmp_path / "mem"),
            notes_timers=NotesAndTimersManager(state_path=tmp_path / "tasks.json"),
            automations=PersonalAutomationManager(path=tmp_path / "auto.json"),
            session_watcher=mgr,
            chat_log_path=tmp_path / "tg_chat.jsonl",
            api_client=fake_api,  # type: ignore[arg-type]
            route_to_agy=False,
        )
        # Wire on_update to bridge proactive push (like PerlaLivePTY / standalone bridge)
        def _push_update(info: SessionInfo, summary: str) -> None:
            bridge.send_proactive_message(summary)
            pushed_event.set()

        mgr.on_update = _push_update

        try:
            # List phrases
            for phrase in ("sessions batao", "list sessions", "active sessions", "mere sessions", "show sessions"):
                reply = bridge.process_text(phrase)
                assert "Prepare release checklist" in reply
                assert "Audit invoice parser" in reply
                assert bridge._last_route == "session"

            # Watch via Hinglish
            w_reply = bridge.process_text("session 2 ko watch karo")
            assert "Watching [claude] #2" in w_reply
            assert "Invoice parser handles GST cleanly." in w_reply

            # Status phrases
            for st_phrase in (
                "session status",
                "watched session status",
                "session ka last status batao",
                "session 2 status",
                "session 2 ka status batao",
                "summarize session 2",
            ):
                st_reply = bridge.process_text(st_phrase)
                assert "Invoice parser handles GST cleanly." in st_reply

            # Prompt to targeted session #1 (live agy)
            p1 = bridge.process_text("session 1 ko bolo check version bump")
            assert p1 == "LiveReply: check version bump"
            assert routed_live[-1] == "check version bump"

            # Prompt to watched session #2 via "send to session" (must NOT trigger outbound file delivery!)
            p2 = bridge.process_text("send to session verify tax rounding")
            assert p2 == "All invoice checks green."
            assert bridge._last_route == "session"
            assert json.loads(claude_argv_log.read_text(encoding="utf-8"))[-1] == "verify tax rounding"

            # Other prompt phrasings
            p3 = bridge.process_text("watched session ko bolo re-check totals")
            assert p3 == "All invoice checks green."
            p4 = bridge.process_text("prompt session 1: confirm changelog")
            assert p4 == "LiveReply: confirm changelog"
            p5 = bridge.process_text("ask session 1 list open TODOs")
            assert p5 == "LiveReply: list open TODOs"
            p6 = bridge.process_text("ask watched session check edge cases")
            assert p6 == "All invoice checks green."

            # Remote SafetyGate blocks dangerous command via Telegram
            blocked = bridge.process_text("session 2 ko bolo sudo rm -rf /tmp/data")
            assert "safetygate" in blocked.lower() or "blocked" in blocked.lower()

            # Appending new reply to watched Claude session pushes proactive update to Telegram
            with open(claude_file, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "type": "assistant",
                            "uuid": "c-2",
                            "message": {
                                "id": "cm-2",
                                "role": "assistant",
                                "content": [{"type": "text", "text": "Tax rounding fixed for paise precision."}],
                            },
                        }
                    )
                    + "\n"
                )
            assert pushed_event.wait(timeout=2.0) is True
            assert any("Tax rounding fixed" in msg for _cid, msg in fake_api.sent)

            # Unwatch phrases
            u_reply = bridge.process_text("session watch band karo")
            assert "Stopped watching [claude] #2" in u_reply
            assert bridge.process_text("unwatch session") == "Abhi koi session watch nahi ho raha hai."
            assert bridge.process_text("stop watching session") == "Abhi koi session watch nahi ho raha hai."
        finally:
            mgr.stop()
            bridge.stop()
            bridge.notes_timers.shutdown()


class TestDashboardSessionsEndpointsAndUI:
    def test_dashboard_sessions_api_csrf_and_xss_safe_html(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"
        now = time.time()

        # Include an XSS payload in session title to verify safe rendering / JSON
        _make_agy_session(
            agy_dir,
            "dash-agy-1",
            [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "content": "<USER_REQUEST>\n<img src=x onerror=alert(1)> Build dashboard\n</USER_REQUEST>",
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "content": "Dashboard API ready.",
                },
            ],
            mtime=now - 5,
        )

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
            agy_brain_dir=agy_dir,
            claude_projects_dir=claude_dir,
        )
        server = DashboardServer(
            config_path=cfg_path,
            config=cfg,
            port=0,
            paths=paths,
            doctor_fn=lambda p, cs: {"ok": True, "checks": [], "latency": {}},
        )
        server.start(background=True)
        try:
            # 1. HTML contains compact XSS-safe Sessions Watcher card & stays 100% offline
            st_html, html_body = _http_req(server, "GET", "/")
            assert st_html == 200
            assert "sessions-watcher-card" in html_body
            assert "Sessions Watcher" in html_body
            assert "loadSessions()" in html_body
            assert "ev.currentTarget.dataset.ref" in html_body
            assert "https://" not in html_body
            assert "http://" not in html_body

            # 2. GET /api/sessions lists discovered session
            st_list, raw_list = _http_req(server, "GET", "/api/sessions")
            assert st_list == 200
            data = json.loads(raw_list)
            assert data["count"] == 1
            assert data["watched"] is None
            assert data["sessions"][0]["session_id"] == "dash-agy-1"
            assert data["sessions"][0]["kind"] == "agy"

            # 3. POST /api/sessions/watch without CSRF -> 403
            st_no_csrf, _ = _http_req(server, "POST", "/api/sessions/watch", body={"ref": "1"})
            assert st_no_csrf == 403

            # 4. POST /api/sessions/unwatch without CSRF -> 403
            st_unw_no_csrf, _ = _http_req(server, "POST", "/api/sessions/unwatch", body={})
            assert st_unw_no_csrf == 403

            # 5. POST /api/sessions/watch with valid CSRF -> 200
            st_watch, raw_watch = _http_req(
                server,
                "POST",
                "/api/sessions/watch",
                body={"ref": "1"},
                csrf=server.csrf_token,
            )
            assert st_watch == 200
            wdata = json.loads(raw_watch)
            assert wdata["ok"] is True
            assert wdata["watched"]["session_id"] == "dash-agy-1"
            assert "Dashboard API ready." in wdata["last_summary"]

            # 6. POST /api/sessions/unwatch with valid CSRF -> 200
            st_unw, raw_unw = _http_req(
                server,
                "POST",
                "/api/sessions/unwatch",
                body={},
                csrf=server.csrf_token,
            )
            assert st_unw == 200
            udata = json.loads(raw_unw)
            assert udata["ok"] is True
            assert udata["watched"] is None
        finally:
            server.stop()


class TestLivePTYVoiceIntegration:
    def test_voice_commands_hud_and_telegram_update_push(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"
        now = time.time()

        _make_agy_session(
            agy_dir,
            "pty-agy-1",
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nVerify voice pipeline\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Voice pipeline healthy."},
            ],
            mtime=now - 5,
        )

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "dashboard:\n  enabled: false\n"
            "proactive:\n  enabled: false\n"
            "rag:\n  enabled: false\n"
            "bridge:\n  telegram:\n    enabled: false\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        hud_calls: list[tuple[str, str, str]] = []
        tg_pushes: list[str] = []
        spoken: list[str] = []

        app._hud = lambda state, title="", detail="": hud_calls.append((state, title, detail))  # type: ignore[method-assign]
        app._push_proactive_telegram = lambda txt: (tg_pushes.append(txt) or True)  # type: ignore[method-assign]
        app._enqueue_speech = lambda txt, record_latency=False: spoken.append(str(txt))  # type: ignore[method-assign]

        app.session_watcher = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=claude_dir,
            on_update=app._on_watched_session_update,
            poll_interval=0.05,
        )
        try:
            assert app._handle_quick_command("sessions batao") is True
            assert any("Verify voice pipeline" in s for s in spoken)

            assert app._handle_quick_command("watch session 1") is True
            assert app.session_watcher.watched_session is not None

            # Trigger _on_watched_session_update with secret -> must redact before HUD & Telegram push
            app._on_watched_session_update(
                app.session_watcher.watched_session,
                "[agy] #1 update: done with gsk_1234567890abcdef1234567890abcdef",
            )
            assert len(tg_pushes) == 1
            assert "gsk_1234567890abcdef1234567890abcdef" not in tg_pushes[0]
            assert "REDACTED" in tg_pushes[0]
            assert any("Session #1" in title for _st, title, _det in hud_calls)

            assert app._handle_quick_command("unwatch session") is True
            assert app.session_watcher.watched_session is None
        finally:
            app.session_watcher.stop()
            app.notes_timers.shutdown()
            app.meetings.shutdown()
            if app.log_maintainer is not None:
                app.log_maintainer.stop()
