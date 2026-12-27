"""Comprehensive tests for category-pinned sessions and Telegram `/study`, `/cat`, `/sessions`."""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from perla.bridge.telegram import (
    BOT_COMMANDS,
    TelegramBridge,
    TelegramHTTPClient,
)
from perla.gateway.session_watcher import (
    MultiSessionManager,
    PinnedSession,
    format_resume_command,
    normalize_category,
)
from perla.memory import PersonalMemoryManager
from perla.proactive.automations import PersonalAutomationManager
from perla.utils.notes_timers import NotesAndTimersManager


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
) -> Path:
    base = projects_dir / project_slug
    base.mkdir(parents=True, exist_ok=True)
    fp = base / f"{session_id}.jsonl"
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    fp.write_text(body, encoding="utf-8")
    if mtime is not None:
        os.utime(fp, (mtime, mtime))
    return fp


def _write_fake_cli(tmp_path: Path, name: str, log_file: Path, reply: str) -> Path:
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


class _RecordingTelegramAPI:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.sent: list[tuple[str, str]] = []
        self.commands_registered: list[list[dict[str, str]]] = []
        self.sent_event = threading.Event()

    def send_message(self, chat_id: Any, text: str, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            self.sent.append((str(chat_id), text))
        self.sent_event.set()
        return {"ok": True, "message_id": len(self.sent)}

    def set_my_commands(self, commands: list[dict[str, str]] | None = None) -> bool:
        with self._lock:
            self.commands_registered.append(list(commands or []))
        return True

    def snapshot_messages(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self.sent)


def _make_bridge(
    tmp_path: Path,
    *,
    session_watcher: Any,
    agy_responder: Any = None,
    brain: Any = None,
    api: Any = None,
    sync_wait_seconds: float = 2.0,
) -> TelegramBridge:
    return TelegramBridge(
        bot_token="test-token-123",
        allowed_chat_id="999001",
        memory=PersonalMemoryManager(memory_dir=tmp_path / "mem"),
        notes_timers=NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        ),
        automations=PersonalAutomationManager(path=tmp_path / "autos.json"),
        session_watcher=session_watcher,
        agy_responder=agy_responder,
        brain=brain,
        chat_log_path=tmp_path / "tg_chat.jsonl",
        voice_replies=False,
        api_client=api or _RecordingTelegramAPI(),
        sync_wait_seconds=sync_wait_seconds,
        vault_dir=tmp_path / "vault",
    )


class TestPinnedSessionCategoriesAndHelpers:
    def test_pinned_session_normalization_and_resume_command(self) -> None:
        assert normalize_category(None) == ""
        assert normalize_category("") == ""
        assert normalize_category("  Study! ") == "study"
        assert normalize_category("System Design 101") == "system-design-101"
        assert normalize_category("work_2026") == "work_2026"
        assert normalize_category("a" * 40) == "a" * 24
        assert normalize_category("!!!") == ""

        ps_empty = PinnedSession(kind="agy", session_id="194e3eec-1f66-4620-9a7d-32fdc44dbe54", title="perla-study")
        assert ps_empty.category == ""
        assert "category" not in ps_empty.to_json_dict()
        assert ps_empty.resume_command == "agy --resume 194e3eec-1f66-4620-9a7d-32fdc44dbe54"

        ps_cat = PinnedSession(
            kind="CLAUDE",
            session_id="claude-sess-123",
            title="Sprint Work",
            category="  Work_Core!! ",
        )
        assert ps_cat.kind == "claude"
        assert ps_cat.category == "work_core"
        assert ps_cat.to_json_dict()["category"] == "work_core"
        assert ps_cat.resume_command == "claude --resume claude-sess-123"

        assert format_resume_command("agy", "194e3eec-1f66-4620-9a7d-32fdc44dbe54") == (
            "agy --resume 194e3eec-1f66-4620-9a7d-32fdc44dbe54"
        )
        assert format_resume_command("claude", "abc-123") == "claude --resume abc-123"
        assert format_resume_command("agy", "../etc/passwd") == ""
        assert format_resume_command("agy", "bad; rm -rf /") == ""
        assert format_resume_command("other", "abc-123") == ""

    def test_legacy_pinned_json_backwards_compat_and_title_fallback(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        pinned_path = tmp_path / "pinned_sessions.json"
        now = time.time()

        study_id = "194e3eec-1f66-4620-9a7d-32fdc44dbe54"
        _make_agy_session(
            agy_dir,
            study_id,
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nStudy Raft\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Covered leader election and log replication."},
            ],
            mtime=now - 60,
        )
        # Legacy JSON with NO "category" field
        pinned_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "pinned": [
                        {
                            "kind": "agy",
                            "session_id": study_id,
                            "title": "perla-study",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            pinned_sessions_path=pinned_path,
        )
        # No explicit category yet, so list_category_sessions() is empty
        assert mgr.list_category_sessions() == {}

        # Fallback: title "perla-study" matches category token "study"
        study_pin = mgr.get_pinned_by_category("study")
        assert study_pin is not None
        assert study_pin.session_id == study_id
        assert study_pin.title == "perla-study"
        assert study_pin.category == ""

        # resolve_session("study") resolves via category fallback
        resolved = mgr.resolve_session("study")
        assert resolved is not None
        assert resolved.session_id == study_id

    def test_category_persistence_uniqueness_and_repin(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"
        pinned_path = tmp_path / "pinned_sessions.json"
        now = time.time()

        s1 = "11111111-aaaa-bbbb-cccc-000000000001"
        s2 = "22222222-dddd-eeee-ffff-000000000002"
        s3 = "33333333-1111-2222-3333-000000000003"
        _make_agy_session(
            agy_dir,
            s1,
            [{"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nDSA Prep\n</USER_REQUEST>"}],
            mtime=now - 100,
        )
        _make_agy_session(
            agy_dir,
            s2,
            [{"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nSystem Design Prep\n</USER_REQUEST>"}],
            mtime=now - 50,
        )
        _make_claude_session(
            claude_dir,
            "-Users-apple-work",
            s3,
            [{"type": "user", "sessionId": s3, "message": {"role": "user", "content": "Backend refactor"}}],
            mtime=now - 20,
        )

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=claude_dir,
            pinned_sessions_path=pinned_path,
        )

        # Pin s1 without category -> JSON must NOT contain "category" key
        ok0, _ = mgr.pin_session(s1)
        assert ok0 is True
        raw0 = json.loads(pinned_path.read_text(encoding="utf-8"))
        assert "category" not in raw0["pinned"][0]

        # Re-pin already-pinned s1 with category="Study!" -> assigns normalized "study"
        ok1, msg1 = mgr.pin_session(s1, category="Study!")
        assert ok1 is True
        assert "[study]" in msg1
        assert f"agy --resume {s1}" in msg1
        assert mgr.get_pinned_by_category("study").session_id == s1  # type: ignore[union-attr]

        # Pin s3 under category="work"
        ok_w, msg_w = mgr.set_session_category(s3, "work")
        assert ok_w is True
        assert f"claude --resume {s3}" in msg_w

        cats = mgr.list_category_sessions()
        assert set(cats.keys()) == {"study", "work"}
        assert cats["study"].session_id == s1
        assert cats["work"].session_id == s3

        # Re-assign category="study" to s2 -> clears "study" from s1 while keeping s1 pinned!
        ok2, _ = mgr.pin_session(s2, category="study")
        assert ok2 is True
        assert mgr.get_pinned_by_category("study").session_id == s2  # type: ignore[union-attr]

        raw_after = json.loads(pinned_path.read_text(encoding="utf-8"))
        by_id = {e["session_id"]: e for e in raw_after["pinned"]}
        assert s1 in by_id
        assert "category" not in by_id[s1]
        assert by_id[s2]["category"] == "study"
        assert by_id[s3]["category"] == "work"

        # resolve_session("study") points to s2; resolve_session("work") points to s3
        assert mgr.resolve_session("study").session_id == s2  # type: ignore[union-attr]
        assert mgr.resolve_session("work").session_id == s3  # type: ignore[union-attr]

    def test_idle_agy_session_pin_and_send_prompt_to_session(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        pinned_path = tmp_path / "pinned_sessions.json"
        log_file = tmp_path / "agy_argv.json"
        fake_agy = _write_fake_cli(tmp_path, "fake_agy", log_file, "Idle Study session replied cleanly!")

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            pinned_sessions_path=pinned_path,
            agy_binary=str(fake_agy),
        )

        # Reject invalid session IDs
        ok_bad, _ = mgr.pin_session_by_id("agy", "../etc/passwd", category="study")
        assert ok_bad is False
        ok_bad2, _ = mgr.pin_session_by_id("agy", "abc; rm -rf /", category="study")
        assert ok_bad2 is False

        # Pin a brand-new idle UUID with NO transcript.jsonl on disk yet!
        idle_id = "194e3eec-1f66-4620-9a7d-32fdc44dbe54"
        ok_idle, msg_idle = mgr.pin_session(idle_id, category="study", title="perla-study")
        assert ok_idle is True
        assert f"agy --resume {idle_id}" in msg_idle
        if os.name == "posix":
            assert stat.S_IMODE(pinned_path.stat().st_mode) == 0o600

        # Resolvable by category AND ID even before any transcript exists
        res_cat = mgr.resolve_session("study")
        assert res_cat is not None
        assert res_cat.session_id == idle_id
        assert res_cat.category == "study"

        # Summarize idle pinned session cleanly (no harsh error)
        ok_sum, summary = mgr.summarize_session("study")
        assert ok_sum is True
        assert "perla-study" in summary

        # send_prompt_to_session dispatches cleanly to the idle agy conversation ID
        ok_send, reply = mgr.send_prompt_to_session(
            idle_id,
            "Explain consistent hashing with virtual nodes",
            remote=True,
        )
        assert ok_send is True
        assert "Idle Study session replied cleanly!" in reply
        argv = json.loads(log_file.read_text(encoding="utf-8"))
        assert "--conversation" in argv
        assert idle_id in argv
        assert any(a.startswith("--print=Explain consistent hashing") for a in argv)

    def test_natural_hinglish_voice_shortcuts_resolve_category_sessions(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        pinned_path = tmp_path / "pinned_sessions.json"
        log_file = tmp_path / "agy_argv.json"
        fake_agy = _write_fake_cli(tmp_path, "fake_agy", log_file, "Consistency models explained.")
        now = time.time()

        study_id = "194e3eec-1f66-4620-9a7d-32fdc44dbe54"
        _make_agy_session(
            agy_dir,
            study_id,
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nStart\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Finished B-Tree vs LSM-Tree notes."},
            ],
            mtime=now - 30,
        )
        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            pinned_sessions_path=pinned_path,
            agy_binary=str(fake_agy),
        )
        mgr.pin_session(study_id, category="study", title="perla-study")

        # "study me dekho" -> summarizes the pinned Study session
        res_status = mgr.handle("study me dekho", source="voice")
        assert res_status.matched is True
        assert res_status.action == "status"
        assert "LSM-Tree" in res_status.message

        # "session study ko batao ..." -> routes prompt to Study session
        res_prompt = mgr.handle("session study ko batao compare linearizability vs serializability", source="voice")
        assert res_prompt.matched is True
        assert res_prompt.action == "send_prompt"
        assert "Consistency models explained." in res_prompt.message
        argv = json.loads(log_file.read_text(encoding="utf-8"))
        assert study_id in argv


class TestTelegramStudyCatAndSessionsCommands:
    def test_study_routes_to_pinned_session_not_main_and_enforces_safety(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        pinned_path = tmp_path / "pinned_sessions.json"
        study_id = "194e3eec-1f66-4620-9a7d-32fdc44dbe54"
        now = time.time()

        _make_agy_session(
            agy_dir,
            study_id,
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nTopic 1\n</USER_REQUEST>"},
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "content": "Completed CAP theorem notes with secret sk-1234567890abcdefghijklmnop.",
                },
            ],
            mtime=now - 20,
        )

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            pinned_sessions_path=pinned_path,
        )
        mgr.pin_session(study_id, category="study", title="perla-study")

        calls: list[dict[str, Any]] = []

        def _spy_send(session_id: str, prompt: str, *, remote: bool = False, **kwargs: Any) -> tuple[bool, str]:
            calls.append({"session_id": session_id, "prompt": prompt, "remote": remote})
            return (True, "Raft uses leader election with randomized timeouts.")

        mgr.send_prompt_to_session = _spy_send  # type: ignore[method-assign]

        main_agy = MagicMock(return_value=(True, "MAIN PERLA SHOULD NOT BE CALLED"))
        main_brain = MagicMock()
        api = _RecordingTelegramAPI()
        bridge = _make_bridge(
            tmp_path,
            session_watcher=mgr,
            agy_responder=main_agy,
            brain=main_brain,
            api=api,
        )
        try:
            # 1. `/study <prompt>` via Telegram update routes exclusively to Study session with remote=True
            reply = bridge.handle_update(
                {
                    "update_id": 1,
                    "message": {
                        "chat": {"id": 999001},
                        "text": "/study Explain Raft leader election",
                    },
                }
            )
            assert reply is not None
            assert "Raft uses leader election" in reply
            assert len(calls) == 1
            assert calls[0]["session_id"] == study_id
            assert calls[0]["prompt"] == "Explain Raft leader election"
            assert calls[0]["remote"] is True
            main_agy.assert_not_called()
            main_brain.respond.assert_not_called()

            # 2. `/study` and `/study status` show title, kind, ID, resume command, and REDACTED summary
            for cmd in ("/study", "/study status"):
                st = bridge.process_text(cmd)
                assert "perla-study" in st
                assert "agy" in st
                assert study_id in st
                assert f"agy --resume {study_id}" in st
                assert "CAP theorem" in st
                assert "sk-1234567890abcdefghijklmnop" not in st

            # 3. `/study <dangerous prompt>` is blocked by check_remote_safety BEFORE reaching session_watcher
            blocked = bridge.handle_update(
                {
                    "update_id": 2,
                    "message": {
                        "chat": {"id": 999001},
                        "text": "/study sudo rm -rf /",
                    },
                }
            )
            assert blocked is not None
            assert "SafetyGate" in blocked
            assert len(calls) == 1  # NOT incremented!
            main_agy.assert_not_called()
        finally:
            bridge.stop()

    def test_study_unpinned_and_study_pin_idle_and_existing(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        pinned_path = tmp_path / "pinned_sessions.json"
        existing_id = "aaaaaaaa-1111-2222-3333-444444444444"
        idle_id = "194e3eec-1f66-4620-9a7d-32fdc44dbe54"

        _make_agy_session(
            agy_dir,
            existing_id,
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nAlgorithms\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Dynamic programming patterns."},
            ],
            mtime=time.time() - 10,
        )
        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            pinned_sessions_path=pinned_path,
        )
        main_agy = MagicMock(return_value=(True, "MAIN SHOULD NOT RUN"))
        bridge = _make_bridge(tmp_path, session_watcher=mgr, agy_responder=main_agy)
        try:
            # Unpinned `/study` and `/study <prompt>` reply with clear `/study pin` instructions
            unpinned_status = bridge.process_text("/study")
            assert "/study pin" in unpinned_status
            unpinned_prompt = bridge.process_text("/study explain tries")
            assert "/study pin" in unpinned_prompt
            main_agy.assert_not_called()

            # `/study pin 1` pins existing session #1 under category="study"
            pin_res = bridge.process_text("/study pin 1")
            assert "[study]" in pin_res
            assert f"agy --resume {existing_id}" in pin_res
            assert mgr.get_pinned_by_category("study").session_id == existing_id  # type: ignore[union-attr]

            # `/study pin <idle_uuid>` pins a brand-new idle agy ID (no transcript.jsonl yet) under category="study"
            pin_idle_res = bridge.process_text(f"/study pin {idle_id}")
            assert "[study]" in pin_idle_res
            assert f"agy --resume {idle_id}" in pin_idle_res
            assert mgr.get_pinned_by_category("study").session_id == idle_id  # type: ignore[union-attr]

            # `/study status` works cleanly on idle pinned session
            idle_status = bridge.process_text("/study status")
            assert idle_id in idle_status
            assert f"agy --resume {idle_id}" in idle_status
        finally:
            bridge.stop()

    def test_cat_commands_sessions_display_and_bot_commands(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"
        pinned_path = tmp_path / "pinned_sessions.json"
        now = time.time()

        study_id = "194e3eec-1f66-4620-9a7d-32fdc44dbe54"
        work_id = "bbbbbbbb-5555-6666-7777-888888888888"

        _make_agy_session(
            agy_dir,
            study_id,
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nStudy plan\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Week 1: Distributed Systems."},
            ],
            mtime=now - 10,
        )
        _make_claude_session(
            claude_dir,
            "-Users-apple-work",
            work_id,
            [
                {"type": "user", "sessionId": work_id, "message": {"role": "user", "content": "Q4 roadmap"}},
                {
                    "type": "assistant",
                    "uuid": "w-1",
                    "message": {
                        "id": "wm-1",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Prioritized API migration."}],
                    },
                },
            ],
            mtime=now - 30,
        )

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=claude_dir,
            pinned_sessions_path=pinned_path,
        )
        routed_calls: list[tuple[str, str, bool]] = []

        def _spy_send(session_id: str, prompt: str, *, remote: bool = False, **kwargs: Any) -> tuple[bool, str]:
            routed_calls.append((session_id, prompt, remote))
            return (True, f"Reply from {session_id[:8]}: {prompt}")

        mgr.send_prompt_to_session = _spy_send  # type: ignore[method-assign]
        main_agy = MagicMock(return_value=(True, "MAIN SHOULD NOT RUN"))
        bridge = _make_bridge(tmp_path, session_watcher=mgr, agy_responder=main_agy)
        try:
            # Empty `/cat list`
            empty_cats = bridge.process_text("/cat list")
            assert "/cat pin" in empty_cats

            # Pin `study` and `work`
            p_study = bridge.process_text(f"/study pin {study_id}")
            assert "[study]" in p_study
            p_work = bridge.process_text(f"/cat pin work {work_id}")
            assert "[work]" in p_work
            assert f"claude --resume {work_id}" in p_work

            # `/cat list` lists both categories with resume commands
            cat_list = bridge.process_text("/cat list")
            assert "[study]" in cat_list
            assert f"agy --resume {study_id}" in cat_list
            assert "[work]" in cat_list
            assert f"claude --resume {work_id}" in cat_list

            # `/cat work <prompt>` routes to work session with remote=True, NOT main session
            work_reply = bridge.handle_update(
                {
                    "update_id": 10,
                    "message": {
                        "chat": {"id": 999001},
                        "text": "/cat work Draft release checklist",
                    },
                }
            )
            assert work_reply is not None
            assert "Draft release checklist" in work_reply
            assert routed_calls == [(work_id, "Draft release checklist", True)]
            main_agy.assert_not_called()

            # `/cat work status` shows work session details & summary
            work_st = bridge.process_text("/cat work status")
            assert work_id in work_st
            assert f"claude --resume {work_id}" in work_st
            assert "API migration" in work_st

            # `/sessions` shows `[study]` badge, `[work]` badge, and resume commands
            sess_out = bridge.process_text("/sessions")
            assert "[study]" in sess_out
            assert f"agy --resume {study_id}" in sess_out
            assert "[work]" in sess_out
            assert f"claude --resume {work_id}" in sess_out

            # `/help` documents `/study`, `/cat`, and `/sessions`
            help_text = bridge.process_text("/help")
            assert "/study" in help_text
            assert "/cat" in help_text
            assert "/sessions" in help_text

            # `BOT_COMMANDS` registers study, cat, sessions
            cmd_names = {c["command"] for c in BOT_COMMANDS}
            assert {"study", "cat", "sessions", "help", "quiz", "radar", "roast"}.issubset(cmd_names)

            # `TelegramHTTPClient.set_my_commands` calls Bot API `setMyCommands`
            client = TelegramHTTPClient("fake-bot-token")
            captured: list[tuple[str, dict[str, Any]]] = []

            def _fake_call_json(method: str, payload: dict[str, Any] | None = None, **kwargs: Any) -> Any:
                captured.append((method, dict(payload or {})))
                return True

            client.call_json = _fake_call_json  # type: ignore[method-assign]
            assert client.set_my_commands() is True
            assert captured[0][0] == "setMyCommands"
            assert any(c["command"] == "study" for c in captured[0][1]["commands"])
        finally:
            bridge.stop()

    def test_study_slow_prompt_promotes_async_and_pushes_reply(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        pinned_path = tmp_path / "pinned_sessions.json"
        study_id = "194e3eec-1f66-4620-9a7d-32fdc44dbe54"

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            pinned_sessions_path=pinned_path,
        )
        mgr.pin_session_by_id("agy", study_id, title="perla-study", category="study")

        release_ev = threading.Event()

        def _slow_send(session_id: str, prompt: str, *, remote: bool = False, **kwargs: Any) -> tuple[bool, str]:
            assert session_id == study_id
            assert remote is True
            release_ev.wait(timeout=3.0)
            return (True, "Deep dive on MVCC isolation levels complete.")

        mgr.send_prompt_to_session = _slow_send  # type: ignore[method-assign]
        main_agy = MagicMock(return_value=(True, "MAIN SHOULD NOT RUN"))
        api = _RecordingTelegramAPI()
        bridge = _make_bridge(
            tmp_path,
            session_watcher=mgr,
            agy_responder=main_agy,
            api=api,
            sync_wait_seconds=0.05,
        )
        try:
            ack = bridge.handle_update(
                {
                    "update_id": 20,
                    "message": {
                        "chat": {"id": 999001},
                        "text": "/study Explain PostgreSQL MVCC",
                    },
                }
            )
            assert ack is not None
            assert "Study:" in ack
            release_ev.set()

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msgs = api.snapshot_messages()
                if any("MVCC isolation levels complete" in text for _cid, text in msgs):
                    break
                time.sleep(0.03)

            msgs = api.snapshot_messages()
            assert any("MVCC isolation levels complete" in text for _cid, text in msgs)
            main_agy.assert_not_called()
        finally:
            release_ev.set()
            bridge.stop()


class TestSkepticQARegressions:
    def test_pin_explicit_kind_resolves_index_and_rejects_bogus_word(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"
        pinned_path = tmp_path / "pinned_sessions.json"
        now = time.time()

        s1_id = "11111111-aaaa-bbbb-cccc-000000000001"
        s2_id = "22222222-dddd-eeee-ffff-000000000002"
        _make_agy_session(
            agy_dir,
            s1_id,
            [{"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nDistributed Systems\n</USER_REQUEST>"}],
            mtime=now - 5,
        )
        _make_claude_session(
            claude_dir,
            "-Users-apple-work",
            s2_id,
            [{"type": "user", "sessionId": s2_id, "message": {"role": "user", "content": "Sprint tasks"}}],
            mtime=now - 30,
        )
        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=claude_dir,
            pinned_sessions_path=pinned_path,
        )
        bridge = _make_bridge(tmp_path, session_watcher=mgr)
        try:
            # Populate index #1 (s1_id) and #2 (s2_id)
            sessions = mgr.list_sessions()
            assert [s.session_id for s in sessions] == [s1_id, s2_id]

            # P1 #1: `/study pin agy 1` MUST resolve session #1, NOT pin bogus session_id="1"
            res_pin1 = bridge.process_text("/study pin agy 1")
            assert "[study]" in res_pin1
            assert s1_id in res_pin1
            study_pin = mgr.get_pinned_by_category("study")
            assert study_pin is not None
            assert study_pin.session_id == s1_id
            assert study_pin.session_id != "1"

            # `/cat pin work claude 2` resolves session #2, NOT bogus session_id="2"
            res_pin2 = bridge.process_text("/cat pin work claude 2")
            assert "[work]" in res_pin2
            assert s2_id in res_pin2
            work_pin = mgr.get_pinned_by_category("work")
            assert work_pin is not None
            assert work_pin.session_id == s2_id
            assert work_pin.session_id != "2"

            # `/study pin agy notes` (no matching session, not a UUID/ID) must NOT persist session_id="notes"
            res_notes = bridge.process_text("/study pin agy notes")
            assert "nahi mila" in res_notes
            assert mgr.get_pinned_by_category("study").session_id == s1_id  # type: ignore[union-attr]
            saved = json.loads(pinned_path.read_text(encoding="utf-8"))
            assert all(e["session_id"] != "notes" for e in saved["pinned"])

            # Explicit kind + real idle UUID still works cleanly!
            idle_claude_id = "99999999-8888-7777-6666-555555555555"
            res_idle = bridge.process_text(f"/cat pin coding claude {idle_claude_id}")
            assert "[coding]" in res_idle
            assert f"claude --resume {idle_claude_id}" in res_idle
            coding_pin = mgr.get_pinned_by_category("coding")
            assert coding_pin is not None
            assert coding_pin.kind == "claude"
            assert coding_pin.session_id == idle_claude_id
        finally:
            bridge.stop()

    def test_exact_category_beats_fuzzy_title_substring_on_repin(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        pinned_path = tmp_path / "pinned_sessions.json"
        now = time.time()

        dsa_id = "aaaaaaaa-aaaa-aaaa-aaaa-000000000001"
        sys_id = "bbbbbbbb-bbbb-bbbb-bbbb-000000000002"
        _make_agy_session(
            agy_dir,
            dsa_id,
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nStudy DSA\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Old DSA graph traversal notes."},
            ],
            mtime=now - 10,
        )
        _make_agy_session(
            agy_dir,
            sys_id,
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nSystem Design\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Fresh System Design sharding notes."},
            ],
            mtime=now - 60,
        )
        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            pinned_sessions_path=pinned_path,
        )

        # Pin Study DSA first, then re-pin `study` to System Design (whose title does NOT contain "study")
        assert mgr.pin_session(dsa_id, category="study", title="Study DSA")[0] is True
        assert mgr.pin_session(sys_id, category="study", title="System Design")[0] is True

        # P1 #2: resolve_session("study") and "study me dekho" MUST target System Design, NOT Study DSA!
        resolved = mgr.resolve_session("study")
        assert resolved is not None
        assert resolved.session_id == sys_id
        assert resolved.title == "System Design"

        res_dekho = mgr.handle("study me dekho", source="voice")
        assert res_dekho.matched is True
        assert "Fresh System Design sharding notes." in res_dekho.message
        assert "Old DSA graph traversal notes." not in res_dekho.message

    def test_bot_mention_slash_commands_and_live_agy_routing(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"
        pinned_path = tmp_path / "pinned_sessions.json"
        now = time.time()

        study_id = "194e3eec-1f66-4620-9a7d-32fdc44dbe54"
        work_id = "cccccccc-1111-2222-3333-444444444444"
        _make_agy_session(
            agy_dir,
            study_id,
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nStudy\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Consensus algorithms summary."},
            ],
            mtime=now - 10,
        )
        _make_claude_session(
            claude_dir,
            "-Users-apple-work",
            work_id,
            [
                {"type": "user", "sessionId": work_id, "message": {"role": "user", "content": "Work sprint"}},
                {
                    "type": "assistant",
                    "uuid": "w-2",
                    "message": {"id": "wm-2", "role": "assistant", "content": [{"type": "text", "text": "Work ok."}]},
                },
            ],
            mtime=now - 20,
        )

        # P2 #5: pinned study session IS the live_agy_conversation_id -> routes safely via live_agy_responder
        live_calls: list[str] = []

        def _live_responder(prompt: str, timeout: float = 90.0, **kwargs: Any) -> tuple[bool, str]:
            live_calls.append(prompt)
            return (True, f"Live agy reply: {prompt}")

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=claude_dir,
            pinned_sessions_path=pinned_path,
            live_agy_conversation_id=study_id,
            live_agy_responder=_live_responder,
        )
        mgr.pin_session(study_id, category="study", title="perla-study")
        mgr.pin_session(work_id, category="work", title="work-sprint")

        # Spy on send_prompt_to_session ONLY for work_id while letting study_id hit real live_agy_responder
        orig_send = mgr.send_prompt_to_session
        work_calls: list[tuple[str, str, bool]] = []

        def _hybrid_send(session_id: str, prompt: str, *, remote: bool = False, **kwargs: Any) -> tuple[bool, str]:
            if session_id == work_id:
                work_calls.append((session_id, prompt, remote))
                return (True, f"Work reply: {prompt}")
            return orig_send(session_id, prompt, remote=remote, **kwargs)

        mgr.send_prompt_to_session = _hybrid_send  # type: ignore[method-assign]

        main_agy = MagicMock(return_value=(True, "MAIN SHOULD NOT RUN"))
        bridge = _make_bridge(tmp_path, session_watcher=mgr, agy_responder=main_agy)
        try:
            st = bridge.process_text("/study@MyBotName status")
            assert study_id in st
            assert f"agy --resume {study_id}" in st

            rep_study = bridge.handle_update(
                {
                    "update_id": 31,
                    "message": {
                        "chat": {"id": 999001},
                        "text": "/study@MyBotName Explain Paxos",
                    },
                }
            )
            assert rep_study is not None
            assert "Live agy reply: Explain Paxos" in rep_study
            assert live_calls == ["Explain Paxos"]

            rep_work = bridge.handle_update(
                {
                    "update_id": 32,
                    "message": {
                        "chat": {"id": 999001},
                        "text": "/cat@MyBotName work Review deployment",
                    },
                }
            )
            assert rep_work is not None
            assert "Work reply: Review deployment" in rep_work
            assert work_calls == [(work_id, "Review deployment", True)]

            sess_out = bridge.process_text("/sessions@MyBotName")
            assert "[study]" in sess_out
            assert f"agy --resume {study_id}" in sess_out
            assert "[work]" in sess_out
            assert f"claude --resume {work_id}" in sess_out
            main_agy.assert_not_called()
        finally:
            bridge.stop()

    def test_pin_not_found_redacts_secret_and_idle_pin_resolves_over_50_sessions(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        pinned_path = tmp_path / "pinned_sessions.json"
        now = time.time()

        # Create 55 active agy sessions (more than the top-50 pool window)
        for i in range(55):
            _make_agy_session(
                agy_dir,
                f"bulk-sess-{i:03d}",
                [{"step_index": 0, "type": "USER_INPUT", "content": f"<USER_REQUEST>\nBulk {i}\n</USER_REQUEST>"}],
                mtime=now - i,
            )

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            pinned_sessions_path=pinned_path,
        )

        # P2 #3: pin_session not-found error redacts secrets and clips overly long ref
        ok_miss, msg_miss = mgr.pin_session("missing sk-1234567890abcdefghijklmnop " + ("x" * 200))
        assert ok_miss is False
        assert "sk-1234567890abcdefghijklmnop" not in msg_miss
        assert len(msg_miss) < 220

        # P2 #4: idle pinned session resolves by exact ID even when >50 sessions exist
        idle_id = "194e3eec-1f66-4620-9a7d-32fdc44dbe54"
        ok_p, _ = mgr.pin_session_by_id("agy", idle_id, title="perla-study", category="study")
        assert ok_p is True
        resolved_idle = mgr.resolve_session(idle_id)
        assert resolved_idle is not None
        assert resolved_idle.session_id == idle_id
        assert resolved_idle.category == "study"
