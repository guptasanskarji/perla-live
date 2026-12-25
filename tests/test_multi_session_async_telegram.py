"""Comprehensive unmocked regression tests for:
1. Verified official Voiceprint SHA-256 & manifest integrity
2. Multi-Session Orchestrator (simultaneous watching, Dashboard multi-watch, auto-resume on agy
   print-timeout, cooperative cancellation, and direct session-to-session prompt relay)
3. Native Async Telegram Progress & Completion Pusher (sync fast-path, async ack + non-blocking
   poll loop, throttled redacted progress pushes, final completion/failure push, 'jobs' /
   'cancel job <id>', max_concurrent cap, pre-launch SafetyGate, and clean thread-joined stop)
"""

from __future__ import annotations

import http.client
import json
import os
import re
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any

from perla.bridge import (
    AsyncTelegramJobManager,
    TelegramBridge,
    load_telegram_chat_history,
)
from perla.config import load_config
from perla.gateway.session_watcher import MultiSessionManager, SessionInfo
from perla.memory import PersonalMemoryManager
from perla.proactive.automations import PersonalAutomationManager
from perla.utils.model_provisioner import NEURAL_MODELS, validate_download_url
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
) -> Path:
    base = projects_dir / project_slug
    base.mkdir(parents=True, exist_ok=True)
    fp = base / f"{session_id}.jsonl"
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    fp.write_text(body, encoding="utf-8")
    if mtime is not None:
        os.utime(fp, (mtime, mtime))
    return fp


def _write_executable_py(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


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


class _ThreadSafeTelegramAPI:
    """Thread-safe in-memory Telegram client recording all pushed messages."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.sent: list[tuple[str, str]] = []
        self._update_queue: list[dict[str, Any]] = []
        self.sent_event = threading.Event()

    def push_incoming(self, update: dict[str, Any]) -> None:
        with self._lock:
            self._update_queue.append(update)

    def get_updates(self, *, offset: int = 0, timeout: int = 1) -> list[dict[str, Any]]:
        with self._lock:
            batch = [u for u in self._update_queue if int(u.get("update_id", 0)) >= offset]
            self._update_queue = []
        if batch:
            return batch
        time.sleep(0.02)
        return []

    def send_message(self, chat_id: Any, text: str) -> dict[str, Any]:
        with self._lock:
            self.sent.append((str(chat_id), text))
        self.sent_event.set()
        return {"ok": True}

    def snapshot_messages(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self.sent)


class TestPart1VoiceprintManifest:
    def test_verified_official_voiceprint_sha256_and_size(self) -> None:
        vp = NEURAL_MODELS["voiceprint"]
        assert vp.size_bytes == 29_596_979
        assert vp.sha256 == "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5"
        assert vp.archive is False
        assert validate_download_url(vp.url) == vp.url

        hex64 = re.compile(r"^[0-9a-f]{64}$")
        for key in ("kws", "voiceprint", "smart_turn"):
            spec = NEURAL_MODELS[key]
            assert hex64.match(spec.sha256)
            assert spec.url.startswith("https://")


class TestPart2MultiSessionSimultaneousWatch:
    def test_simultaneous_multi_watch_updates_targeted_unwatch_and_limits(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"
        now = time.time()

        s1_path = _make_agy_session(
            agy_dir,
            "multi-agy-1",
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nAlpha API service\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Alpha ready."},
            ],
            mtime=now - 10,
        )
        s2_path = _make_claude_session(
            claude_dir,
            "-Users-apple-Desktop-beta",
            "multi-claude-2",
            [
                {"type": "user", "sessionId": "multi-claude-2", "message": {"role": "user", "content": "Beta worker queue"}},
                {
                    "type": "assistant",
                    "uuid": "b-1",
                    "message": {"id": "bm-1", "role": "assistant", "content": [{"type": "text", "text": "Beta ready."}]},
                },
            ],
            mtime=now - 20,
        )
        _make_agy_session(
            agy_dir,
            "multi-agy-3",
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nGamma analytics\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Gamma ready."},
            ],
            mtime=now - 30,
        )

        updates: list[tuple[str, str]] = []
        upd_lock = threading.Lock()
        got_both = threading.Event()
        got_second_only = threading.Event()

        def _on_update(info: SessionInfo, summary: str) -> None:
            with upd_lock:
                updates.append((info.session_id, summary))
                ids = {sid for sid, _ in updates}
                if {"multi-agy-1", "multi-claude-2"}.issubset(ids):
                    got_both.set()
                if any("Beta second event" in txt for _sid, txt in updates):
                    got_second_only.set()

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=claude_dir,
            on_update=_on_update,
            poll_interval=0.05,
            max_watched=2,
            pinned_sessions_path=tmp_path / "pinned.json",
        )
        try:
            ok1, msg1 = mgr.watch_session("1")
            assert ok1 is True
            assert "Watching [agy] #1" in msg1
            assert [s.session_id for s in mgr.watched_sessions] == ["multi-agy-1"]

            # Add second session simultaneously
            ok2, msg2 = mgr.watch_session("2", add=True)
            assert ok2 is True
            assert "[2/2 watched]" in msg2
            assert [s.session_id for s in mgr.watched_sessions] == ["multi-agy-1", "multi-claude-2"]
            # Backwards-compatible watched_session points to most recently added
            assert mgr.watched_session is not None
            assert mgr.watched_session.session_id == "multi-claude-2"

            # Duplicate add is idempotent
            ok_dup, msg_dup = mgr.watch_session("2", add=True)
            assert ok_dup is True
            assert "Already watching" in msg_dup
            assert len(mgr.watched_sessions) == 2

            # Exceeding max_watched=2 returns clean error without evicting active watchers
            ok_cap, msg_cap = mgr.watch_session("3", add=True)
            assert ok_cap is False
            assert "Maximum 2" in msg_cap
            assert len(mgr.watched_sessions) == 2

            # get_state includes watched_sessions and watched_count alongside watched
            st = mgr.get_state()
            assert st["watched_count"] == 2
            assert len(st["watched_sessions"]) == 2
            assert st["watched"]["session_id"] == "multi-claude-2"

            # Appending to BOTH transcripts triggers on_update for BOTH sessions simultaneously!
            with open(s1_path, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "step_index": 2,
                            "type": "PLANNER_RESPONSE",
                            "content": "Alpha live event with gsk_secret111111111111111111111111",
                        }
                    )
                    + "\n"
                )
            with open(s2_path, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "type": "assistant",
                            "uuid": "b-2",
                            "message": {
                                "id": "bm-2",
                                "role": "assistant",
                                "content": [{"type": "text", "text": "Beta live event ok."}],
                            },
                        }
                    )
                    + "\n"
                )

            assert got_both.wait(timeout=2.5) is True
            with upd_lock:
                alpha_msgs = [txt for sid, txt in updates if sid == "multi-agy-1"]
                beta_msgs = [txt for sid, txt in updates if sid == "multi-claude-2"]
            assert any("Alpha live event" in m and "gsk_secret111111111111111111111111" not in m for m in alpha_msgs)
            assert any("Beta live event ok." in m for m in beta_msgs)

            # Targeted unwatch of session #1 stops ONLY #1 while #2 stays live!
            h1_thread = mgr._watched_handles[s1_path].thread
            h2_thread = mgr._watched_handles[s2_path].thread
            unw1 = mgr.unwatch_session("1")
            assert "Stopped watching [agy] #1" in unw1
            assert "1 still watched" in unw1
            assert not h1_thread.is_alive()
            assert h2_thread.is_alive()
            assert [s.session_id for s in mgr.watched_sessions] == ["multi-claude-2"]

            # Session #2 still receives updates after #1 is unwatched
            with open(s2_path, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "type": "assistant",
                            "uuid": "b-3",
                            "message": {
                                "id": "bm-3",
                                "role": "assistant",
                                "content": [{"type": "text", "text": "Beta second event after #1 unwatched."}],
                            },
                        }
                    )
                    + "\n"
                )
            assert got_second_only.wait(timeout=2.0) is True

            # Unwatch all stops everything cleanly
            unw_all = mgr.unwatch_session("all")
            assert "Stopped watching [claude] #2" in unw_all
            assert not h2_thread.is_alive()
            assert mgr.watched_sessions == []
            assert mgr.watched_session is None
        finally:
            mgr.stop()

    def test_hinglish_and_english_multi_watch_commands_and_dashboard_api(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"
        now = time.time()

        _make_agy_session(
            agy_dir,
            "cmd-agy-1",
            [{"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nFrontend build\n</USER_REQUEST>"}],
            mtime=now - 5,
        )
        _make_agy_session(
            agy_dir,
            "cmd-agy-2",
            [{"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nBackend tests\n</USER_REQUEST>"}],
            mtime=now - 15,
        )
        _make_agy_session(
            agy_dir,
            "cmd-agy-3",
            [{"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nInfra deploy\n</USER_REQUEST>"}],
            mtime=now - 25,
        )

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=claude_dir,
            poll_interval=0.05,
            pinned_sessions_path=tmp_path / "pinned.json",
        )
        try:
            r1 = mgr.handle("watch session 1")
            assert r1.matched and r1.action == "watch"

            r2 = mgr.handle("watch add 2")
            assert r2.matched and r2.action == "watch_add"
            assert len(mgr.watched_sessions) == 2

            r3 = mgr.handle("session 3 bhi watch karo")
            assert r3.matched and r3.action == "watch_add"
            assert len(mgr.watched_sessions) == 3

            # Duplicate via "also watch session 2"
            r4 = mgr.handle("also watch session 2")
            assert r4.matched and r4.action == "watch_add"
            assert len(mgr.watched_sessions) == 3

            # List watched sessions (English + Hinglish)
            for phrase in ("watched sessions", "kaunse sessions watch ho rahe hain"):
                rw = mgr.handle(phrase)
                assert rw.matched and rw.action == "list_watched"
                assert "Watched sessions (3/5)" in rw.message
                assert "Frontend build" in rw.message
                assert "Backend tests" in rw.message
                assert "Infra deploy" in rw.message

            # Targeted unwatch via command
            ru1 = mgr.handle("unwatch session 2")
            assert ru1.matched and ru1.action == "unwatch"
            assert {s.session_id for s in mgr.watched_sessions} == {"cmd-agy-1", "cmd-agy-3"}

            # Unwatch all via command
            ru_all = mgr.handle("unwatch all")
            assert ru_all.matched and ru_all.action == "unwatch"
            assert "Stopped watching all 2 sessions" in ru_all.message
            assert mgr.watched_sessions == []
        finally:
            mgr.stop()

        # Dashboard API multi-watch & targeted unwatch + offline XSS-safe HTML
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
            pinned_sessions_path=tmp_path / "pinned_dash.json",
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
            st_html, html_body = _http_req(server, "GET", "/")
            assert st_html == 200
            assert "+Watch" in html_body
            assert "Unwatch All" in html_body
            assert "watched_sessions" in html_body
            assert "https://" not in html_body
            assert "http://" not in html_body

            st1, raw1 = _http_req(
                server, "POST", "/api/sessions/watch", body={"ref": "1"}, csrf=server.csrf_token
            )
            assert st1 == 200
            assert json.loads(raw1)["watched_count"] == 1

            st2, raw2 = _http_req(
                server,
                "POST",
                "/api/sessions/watch",
                body={"ref": "2", "add": True},
                csrf=server.csrf_token,
            )
            assert st2 == 200
            d2 = json.loads(raw2)
            assert d2["watched_count"] == 2
            assert len(d2["watched_sessions"]) == 2

            # Targeted unwatch of #1 leaves #2 active
            st3, raw3 = _http_req(
                server,
                "POST",
                "/api/sessions/unwatch",
                body={"ref": "1"},
                csrf=server.csrf_token,
            )
            assert st3 == 200
            d3 = json.loads(raw3)
            assert d3["watched_count"] == 1
            assert d3["watched"]["session_id"] == "cmd-agy-2"

            # Unwatch all
            st4, raw4 = _http_req(
                server,
                "POST",
                "/api/sessions/unwatch",
                body={},
                csrf=server.csrf_token,
            )
            assert st4 == 200
            assert json.loads(raw4)["watched_count"] == 0
        finally:
            server.stop()


class TestPart2AutoResumeAndSessionRelay:
    def test_auto_resume_on_agy_print_timeout_and_cooperative_cancel(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        _make_agy_session(
            agy_dir,
            "resume-agy-1",
            [{"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nLong training run\n</USER_REQUEST>"}],
        )

        state_file = tmp_path / "agy_calls.json"
        fake_agy = _write_executable_py(
            tmp_path / "fake_resume_agy.py",
            f"""
import json, pathlib, sys, time
sf = pathlib.Path({str(state_file)!r})
calls = json.loads(sf.read_text()) if sf.exists() else []
calls.append(sys.argv[1:])
sf.write_text(json.dumps(calls))
prompt_arg = next((a for a in sys.argv[1:] if a.startswith("--print=")), "")
if "SLEEP_FOREVER" in prompt_arg:
    time.sleep(30)
    print("should never reach")
    sys.exit(0)
if "ALWAYS_TIMEOUT" in prompt_arg or (len(calls) == 1 and "DEADLINE_TEST" in prompt_arg):
    print("Error: DEADLINE_EXCEEDED print_timeout while background task running", file=sys.stderr)
    sys.exit(3)
print("Auto-resumed and completed with token gsk_secret999999999999999999999999")
""",
        )

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            agy_binary=str(fake_agy),
            pinned_sessions_path=tmp_path / "pinned.json",
        )
        try:
            # 1. auto_resume=False (default) -> fails after 1 invocation
            ok_no, msg_no = mgr.send_prompt("DEADLINE_TEST build", ref="1", timeout=15.0)
            assert ok_no is False
            assert "DEADLINE_EXCEEDED" in msg_no
            assert len(json.loads(state_file.read_text())) == 1

            # 2. auto_resume=True -> resumes automatically, fires on_progress, redacts secret
            state_file.unlink()
            progress_seen: list[str] = []
            ok_yes, msg_yes = mgr.send_prompt(
                "DEADLINE_TEST build",
                ref="1",
                timeout=15.0,
                auto_resume=True,
                max_resumes=2,
                on_progress=progress_seen.append,
            )
            assert ok_yes is True
            assert "Auto-resumed and completed" in msg_yes
            assert "gsk_secret999999999999999999999999" not in msg_yes
            assert "REDACTED" in msg_yes
            assert len(progress_seen) == 1
            assert "auto-resuming (1/2)" in progress_seen[0].lower()

            recorded_calls = json.loads(state_file.read_text())
            assert len(recorded_calls) == 2
            assert any("The previous command hit print-timeout" in a for a in recorded_calls[1])

            # 3. Exhausting max_resumes=1 returns clean failure after 2 total calls (initial + 1 resume)
            always_to = _write_executable_py(
                tmp_path / "fake_always_to.py",
                f"""
import json, pathlib, sys
sf = pathlib.Path({str(state_file)!r})
calls = json.loads(sf.read_text()) if sf.exists() else []
calls.append(sys.argv[1:])
sf.write_text(json.dumps(calls))
print("DEADLINE_EXCEEDED", file=sys.stderr)
sys.exit(3)
""",
            )
            state_file.unlink(missing_ok=True)
            mgr_to = MultiSessionManager(
                agy_brain_dir=agy_dir,
                claude_projects_dir=tmp_path / "claude",
                agy_binary=str(always_to),
                pinned_sessions_path=tmp_path / "pinned.json",
            )
            ok_to, msg_to = mgr_to.send_prompt("run build", ref="1", auto_resume=True, max_resumes=1)
            assert ok_to is False
            assert "DEADLINE_EXCEEDED" in msg_to
            assert len(json.loads(state_file.read_text())) == 2  # initial + 1 resume

            # 3b. Explicit "run and wait" cue in handle() automatically enables auto_resume=True
            state_file.unlink(missing_ok=True)
            res_raw = mgr.handle("session 1 ko bolo DEADLINE_TEST run and wait", source="voice")
            assert res_raw.matched is True
            assert res_raw.action == "send_prompt"
            assert "Auto-resumed and completed" in res_raw.message
            assert len(json.loads(state_file.read_text())) == 2

            # 4. Cooperative cancel_event terminates running subprocess quickly
            state_file.unlink(missing_ok=True)
            cancel_ev = threading.Event()
            t_cancel = threading.Timer(0.25, cancel_ev.set)
            t_cancel.start()
            t0 = time.monotonic()
            ok_c, msg_c = mgr.send_prompt(
                "SLEEP_FOREVER task",
                ref="1",
                timeout=20.0,
                auto_resume=True,
                cancel_event=cancel_ev,
            )
            elapsed = time.monotonic() - t0
            t_cancel.join(timeout=1.0)
            assert ok_c is False
            assert "cancelled" in msg_c.lower()
            assert elapsed < 3.0
        finally:
            mgr.stop()

    def test_direct_session_to_session_relay_redaction_safety_and_commands(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        claude_dir = tmp_path / "claude_projects"
        now = time.time()

        # Source session #1 (agy) with an embedded secret in its latest reply
        _make_agy_session(
            agy_dir,
            "relay-src-1",
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nArchitecture plan\n</USER_REQUEST>"},
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "content": "Migrate queue to SQLite WAL using key gsk_topsecret1234567890abcdef123456",
                },
            ],
            mtime=now - 10,
        )
        # Target session #2 (claude)
        _make_claude_session(
            claude_dir,
            "-Users-apple-Desktop-impl",
            "relay-dst-2",
            [
                {"type": "user", "sessionId": "relay-dst-2", "message": {"role": "user", "content": "Implementation repo"}},
            ],
            mtime=now - 20,
        )
        # Unsafe source session #3 (contains dangerous shell command)
        _make_agy_session(
            agy_dir,
            "relay-unsafe-3",
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nCleanup script\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Please run sudo rm -rf /tmp/prod"},
            ],
            mtime=now - 30,
        )

        claude_argv_log = tmp_path / "relay_claude_argv.json"
        fake_claude = _write_executable_py(
            tmp_path / "fake_relay_claude.py",
            f"""
import json, pathlib, sys
pathlib.Path({str(claude_argv_log)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
print("Target Claude received relayed plan cleanly.")
""",
        )

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=claude_dir,
            claude_binary=str(fake_claude),
            pinned_sessions_path=tmp_path / "pinned.json",
        )
        try:
            # 1. Relay from #1 -> #2 with instruction, verifying secret redaction before dispatch
            ok, reply = mgr.relay_prompt(
                "1",
                "2",
                instruction="Verify WAL checkpoint sizing",
                remote=True,
                timeout=30.0,
            )
            assert ok is True
            assert "Target Claude received relayed plan cleanly." in reply
            argv = json.loads(claude_argv_log.read_text(encoding="utf-8"))
            sent_prompt = argv[-1]
            assert "Relayed from agy session" in sent_prompt
            assert "Verify WAL checkpoint sizing" in sent_prompt
            assert "Migrate queue to SQLite WAL" in sent_prompt
            assert "gsk_topsecret1234567890abcdef123456" not in sent_prompt
            assert "REDACTED" in sent_prompt

            # 2. Remote SafetyGate blocks dangerous instruction AND dangerous relayed source content
            claude_argv_log.unlink()
            ok_bad_i, msg_bad_i = mgr.relay_prompt("1", "2", instruction="sudo rm -rf /", remote=True)
            assert ok_bad_i is False
            assert "safetygate" in msg_bad_i.lower() or "blocked" in msg_bad_i.lower()

            ok_bad_s, msg_bad_s = mgr.relay_prompt("3", "2", remote=True)
            assert ok_bad_s is False
            assert "safetygate" in msg_bad_s.lower() or "blocked" in msg_bad_s.lower()
            assert not claude_argv_log.exists()

            # 3. Natural commands: "relay session 1 to 2", "relay 1 to 2: ...", "<src> ka prompt <dst> me bhejo"
            for cmd in (
                "relay session 1 to 2",
                "relay 1 to 2: double check locking",
                "1 ka prompt 2 me bhejo",
            ):
                res = mgr.handle(cmd, source="telegram")
                assert res.matched is True
                assert res.action == "relay"
                assert "Target Claude received relayed plan cleanly." in res.message

            # 4. Implicit Hinglish pattern must NOT hijack normal chat when sessions don't resolve
            non_match = mgr.handle("random phrase ka prompt dusra phrase me bhejo", source="telegram")
            assert non_match.matched is False
        finally:
            mgr.stop()


class TestPart3NativeAsyncTelegramPusher:
    def test_fast_sync_vs_slow_async_ack_progress_completion_and_nonblocking_poll(
        self,
        tmp_path: Path,
    ) -> None:
        api = _ThreadSafeTelegramAPI()
        chat_log = tmp_path / "tg_async.jsonl"
        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        nt = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=tmp_path / "tasks.json")
        auto = PersonalAutomationManager(path=tmp_path / "auto.json")

        release_slow = threading.Event()
        slow_started = threading.Event()

        def _fake_agy(
            prompt: str,
            timeout: float = 90.0,
            cancel_event: threading.Event | None = None,
            on_progress=None,
        ) -> tuple[bool, str]:
            if "FAST" in prompt:
                return (True, "Instant AGY answer!")
            slow_started.set()
            # Wait until promoted to async (> sync_wait_seconds)
            time.sleep(0.18)
            if on_progress is not None:
                # 1st progress should push (with secret redacted)
                on_progress("Step 1/2 running with gsk_progsecret1234567890abcdef1234")
                # Immediate 2nd progress within throttle window should be throttled
                on_progress("Step 1.5 throttled duplicate")
                time.sleep(0.08)
                # 3rd progress after throttle window should push
                on_progress("Step 2/2 wrapping up")
            release_slow.wait(timeout=5.0)
            if cancel_event is not None and cancel_event.is_set():
                return (False, "Cancelled inside agy")
            return (True, "Slow AGY finished with token gsk_donetoken1234567890abcdef12345")

        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="424242",
            memory=mem,
            notes_timers=nt,
            automations=auto,
            agy_responder=_fake_agy,
            route_to_agy=True,
            chat_log_path=chat_log,
            api_client=api,  # type: ignore[arg-type]
            sync_wait_seconds=0.10,
            progress_throttle_seconds=0.05,
            max_concurrent_jobs=2,
        )
        try:
            assert isinstance(bridge.job_manager, AsyncTelegramJobManager)
            assert bridge.client is api

            # 1. Fast reply returns synchronously in 1 message with ZERO ack!
            fast_rep = bridge.handle_update(
                {"update_id": 1, "message": {"chat": {"id": 424242}, "text": "FAST ping"}}
            )
            assert fast_rep == "Instant AGY answer!"
            assert len(api.snapshot_messages()) == 1
            assert api.snapshot_messages()[0][1] == "Instant AGY answer!"

            # 2. Slow reply promotes to async after sync_wait_seconds and returns crisp ack immediately!
            t0 = time.monotonic()
            ack_rep = bridge.handle_update(
                {"update_id": 2, "message": {"chat": {"id": 424242}, "text": "SLOW deep analysis"}}
            )
            elapsed = time.monotonic() - t0
            assert elapsed < 1.0
            assert ack_rep is not None
            assert "par kaam kar rahi hoon — complete hote hi update bhej dungi!" in ack_rep
            assert "Job #" not in ack_rep and "[Job #" not in ack_rep
            assert "cancel job" not in ack_rep
            assert slow_started.wait(timeout=1.0) is True

            # 3. Poll loop is FREE: user can immediately send 'FAST hi' & 'jobs' while Job #2 runs!
            hi_rep = bridge.handle_update(
                {"update_id": 3, "message": {"chat": {"id": 424242}, "text": "FAST hi"}}
            )
            assert hi_rep == "Instant AGY answer!"

            jobs_rep = bridge.handle_update(
                {"update_id": 4, "message": {"chat": {"id": 424242}, "text": "running jobs"}}
            )
            assert jobs_rep is not None
            assert "Running jobs (1/2)" in jobs_rep
            assert "Job #2" in jobs_rep

            # Wait briefly for progress events, then let Job #2 finish
            time.sleep(0.35)
            release_slow.set()

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if any("Slow AGY finished" in m for _cid, m in api.snapshot_messages()):
                    break
                time.sleep(0.03)

            all_sent = [m for _cid, m in api.snapshot_messages()]
            prog_msgs = [m for m in all_sent if "abhi chal raha hai (" in m]
            done_msgs = [m for m in all_sent if "Slow AGY finished" in m]
            assert len(prog_msgs) == 2
            assert all("Job #" not in m and "[Job #" not in m for m in prog_msgs)
            assert any("Step 1/2" in m and "gsk_progsecret1234567890abcdef1234" not in m and "REDACTED" in m for m in prog_msgs)
            assert not any("Step 1.5 throttled duplicate" in m for m in prog_msgs)
            assert any("Step 2/2 wrapping up" in m for m in prog_msgs)

            assert len(done_msgs) == 1
            assert "Slow AGY finished" in done_msgs[0]
            assert "Job #" not in done_msgs[0] and "[Job #" not in done_msgs[0]
            assert "gsk_donetoken1234567890abcdef12345" not in done_msgs[0]
            assert "REDACTED" in done_msgs[0]

            # All progress & completion pushes also persisted & redacted in telegram_chat.jsonl
            hist = load_telegram_chat_history(chat_log, limit=50)
            assert any(h["route"] == "job_progress" for h in hist)
            assert any("Slow AGY finished" in h["text"] for h in hist)
            assert all("gsk_progsecret" not in h["text"] and "gsk_donetoken" not in h["text"] for h in hist)
        finally:
            release_slow.set()
            bridge.stop(timeout=2.0)
            nt.shutdown()

    def test_cancel_job_max_concurrent_safety_gate_and_clean_stop(self, tmp_path: Path) -> None:
        api = _ThreadSafeTelegramAPI()
        chat_log = tmp_path / "tg_cancel.jsonl"
        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        nt = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=tmp_path / "tasks.json")
        auto = PersonalAutomationManager(path=tmp_path / "auto.json")

        cancel_observed = threading.Event()

        def _cancellable_agy(
            prompt: str,
            timeout: float = 90.0,
            cancel_event: threading.Event | None = None,
            on_progress=None,
        ) -> tuple[bool, str]:
            for _ in range(100):
                if cancel_event is not None and cancel_event.is_set():
                    cancel_observed.set()
                    return (False, "Stopped early")
                time.sleep(0.03)
            return (True, "Should have been cancelled")

        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="515151",
            memory=mem,
            notes_timers=nt,
            automations=auto,
            agy_responder=_cancellable_agy,
            route_to_agy=True,
            chat_log_path=chat_log,
            api_client=api,  # type: ignore[arg-type]
            sync_wait_seconds=0.06,
            max_concurrent_jobs=2,
        )
        try:
            # 1. SafetyGate blocks unsafe command BEFORE launching any async job
            blk = bridge.handle_update(
                {"update_id": 1, "message": {"chat": {"id": 515151}, "text": "sudo rm -rf /tmp/data"}}
            )
            assert blk is not None and "Remote SafetyGate blocked" in blk
            assert bridge.job_manager.list_jobs() == []

            # 2. Launch 2 slow jobs -> hits max_concurrent=2
            ack1 = bridge.handle_update(
                {"update_id": 2, "message": {"chat": {"id": 515151}, "text": "Long task one"}}
            )
            ack2 = bridge.handle_update(
                {"update_id": 3, "message": {"chat": {"id": 515151}, "text": "Long task two"}}
            )
            assert ack1 is not None and "par kaam kar rahi hoon" in ack1 and "Job #" not in ack1
            assert ack2 is not None and "par kaam kar rahi hoon" in ack2 and "Job #" not in ack2

            # 3rd slow job rejected cleanly due to max_concurrent cap
            busy = bridge.handle_update(
                {"update_id": 4, "message": {"chat": {"id": 515151}, "text": "Long task three"}}
            )
            assert busy is not None and "2/2 background jobs" in busy

            # 3. Cancel Job #1 via Telegram control command
            cancel_rep = bridge.handle_update(
                {"update_id": 5, "message": {"chat": {"id": 515151}, "text": "cancel job 1"}}
            )
            assert cancel_rep is not None and "Job #1 cancel signal" in cancel_rep
            assert cancel_observed.wait(timeout=1.5) is True

            # Verify Job #1 does NOT push a spurious completion message after cancel
            time.sleep(0.15)
            assert not any(
                "Stopped early" in m or "Should have been cancelled" in m
                for _cid, m in api.snapshot_messages()
            )

            # 4. bridge.stop() cancels remaining Job #2 and joins its thread cleanly!
            job2_thread = bridge.job_manager._jobs[2].thread
            assert job2_thread is not None
            bridge.stop(timeout=2.0)
            assert not job2_thread.is_alive()
            assert bridge.job_manager.active_count() == 0
        finally:
            bridge.stop(timeout=2.0)
            nt.shutdown()

    def test_telegram_async_session_prompt_with_auto_resume_end_to_end(self, tmp_path: Path) -> None:
        agy_dir = tmp_path / "agy_brain"
        _make_agy_session(
            agy_dir,
            "tg-resume-1",
            [{"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nDeploy pipeline\n</USER_REQUEST>"}],
        )

        state_file = tmp_path / "tg_resume_state.json"
        fake_agy = _write_executable_py(
            tmp_path / "fake_tg_resume_agy.py",
            f"""
import json, pathlib, sys, time
sf = pathlib.Path({str(state_file)!r})
calls = json.loads(sf.read_text()) if sf.exists() else []
calls.append(sys.argv[1:])
sf.write_text(json.dumps(calls))
time.sleep(0.15)
if len(calls) == 1:
    print("DEADLINE_EXCEEDED: print_timeout", file=sys.stderr)
    sys.exit(3)
print("Pipeline deploy succeeded after auto-resume!")
""",
        )

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            agy_binary=str(fake_agy),
            pinned_sessions_path=tmp_path / "pinned.json",
        )
        api = _ThreadSafeTelegramAPI()
        chat_log = tmp_path / "tg_sess_resume.jsonl"
        nt = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=tmp_path / "tasks.json")
        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="616161",
            memory=PersonalMemoryManager(memory_dir=tmp_path / "mem"),
            notes_timers=nt,
            automations=PersonalAutomationManager(path=tmp_path / "auto.json"),
            session_watcher=mgr,
            chat_log_path=chat_log,
            api_client=api,  # type: ignore[arg-type]
            route_to_agy=False,
            sync_wait_seconds=0.06,
            progress_throttle_seconds=0.0,
        )
        try:
            ack = bridge.handle_update(
                {
                    "update_id": 1,
                    "message": {"chat": {"id": 616161}, "text": "session 1 ko bolo deploy staging"},
                }
            )
            assert ack is not None
            assert "par kaam kar rahi hoon" in ack
            assert "Job #" not in ack and "[Job #" not in ack

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if any("Pipeline deploy succeeded after auto-resume!" in m for _cid, m in api.snapshot_messages()):
                    break
                time.sleep(0.05)

            msgs = [m for _cid, m in api.snapshot_messages()]
            assert any(
                "abhi chal raha hai (" in m and "auto-resuming" in m.lower() and "[Job #" not in m
                for m in msgs
            )
            assert any(
                "Pipeline deploy succeeded after auto-resume!" in m
                and "Job #" not in m
                and "[Job #" not in m
                for m in msgs
            )
            assert len(json.loads(state_file.read_text())) == 2
        finally:
            bridge.stop(timeout=2.0)
            mgr.stop()
            nt.shutdown()
