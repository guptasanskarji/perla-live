"""Comprehensive tests for Smart Telegram Routing (agy -> Free Brain fallback) & Dashboard Chat Viewer."""

from __future__ import annotations

import http.client
import json
import os
import stat
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from perla.brain import session as brain_session
from perla.bridge import (
    TelegramBridge,
    append_telegram_chat_message,
    clear_telegram_chat_history,
    is_agy_failure_response,
    load_telegram_chat_history,
    run_agy_headless_query,
)
from perla.bridge import telegram as telegram_mod
from perla.config import load_config
from perla.live_pty import PerlaLivePTY
from perla.memory import PersonalMemoryManager
from perla.utils.notes_timers import NotesAndTimersManager
from perla.web.dashboard import DashboardPaths, DashboardServer


class _FakeTelegramAPI:
    def __init__(self) -> None:
        self.sent_messages: list[tuple[str, str]] = []

    def send_message(self, chat_id, text: str) -> dict:
        self.sent_messages.append((str(chat_id), text))
        return {"ok": True}


class _StubBrain:
    def __init__(self, reply_prefix: str = "Brain fallback") -> None:
        self.calls: list[str] = []
        self.reply_prefix = reply_prefix

    def respond(self, text: str, **kwargs):
        self.calls.append(text)
        return SimpleNamespace(text=f"{self.reply_prefix}: {text}", error="")


class TestSmartTelegramRouting:
    def test_config_defaults_and_non_breaking_yaml(self):
        cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
        assert cfg.bridge.telegram.enabled is False
        assert cfg.bridge.telegram.route_to_agy is True
        assert cfg.bridge.telegram.agy_timeout_seconds == 90.0

    def test_routing_priority_local_then_agy_then_brain_fallback(self, tmp_path: Path):
        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        )
        chat_log = tmp_path / "tg_chat.jsonl"
        api = _FakeTelegramAPI()
        brain = _StubBrain("FreeBrain")
        agy_calls: list[tuple[str, float]] = []
        agy_behavior = {"mode": "ok"}

        def fake_agy(prompt: str, timeout: float = 90.0) -> tuple[bool, str]:
            agy_calls.append((prompt, timeout))
            mode = agy_behavior["mode"]
            if mode == "ok":
                return (True, f"AGY answered: {prompt}")
            if mode == "timeout":
                return (False, "agy session timeout/unavailable")
            if mode == "quota":
                return (True, "Error: Quota exceeded and subscription expired. Upgrade your plan.")
            if mode == "raise":
                raise RuntimeError("agy socket closed")
            return (False, "")

        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="555001",
            memory=mem,
            notes_timers=nt,
            brain=brain,  # type: ignore[arg-type]
            agy_responder=fake_agy,
            route_to_agy=True,
            agy_timeout_seconds=45.0,
            chat_log_path=chat_log,
            api_client=api,  # type: ignore[arg-type]
        )
        try:
            # 1. Local reflex (todo) MUST stay local and never touch agy or Brain
            r_local = bridge.handle_update(
                {"update_id": 1, "message": {"chat": {"id": 555001}, "text": "todo add karo test cascade"}}
            )
            assert r_local is not None and "test cascade" in r_local
            assert agy_calls == []
            assert brain.calls == []

            # 2. General query hits active agy first when available
            r_agy = bridge.handle_update(
                {"update_id": 2, "message": {"chat": {"id": 555001}, "text": "Summarize my repo architecture"}}
            )
            assert r_agy == "AGY answered: Summarize my repo architecture"
            assert len(agy_calls) == 1
            assert agy_calls[0] == ("Summarize my repo architecture", 45.0)
            assert brain.calls == []

            # 3. agy timeout -> automatic fallback to Free StandaloneBrain
            agy_behavior["mode"] = "timeout"
            r_fb_to = bridge.handle_update(
                {"update_id": 3, "message": {"chat": {"id": 555001}, "text": "Explain asyncio gather"}}
            )
            assert r_fb_to == "FreeBrain: Explain asyncio gather"
            assert brain.calls == ["Explain asyncio gather"]

            # 4. agy returns quota/subscription error text -> automatic fallback to Free StandaloneBrain
            agy_behavior["mode"] = "quota"
            r_fb_q = bridge.handle_update(
                {"update_id": 4, "message": {"chat": {"id": 555001}, "text": "Explain SQLite WAL mode"}}
            )
            assert r_fb_q == "FreeBrain: Explain SQLite WAL mode"
            assert brain.calls[-1] == "Explain SQLite WAL mode"

            # 5. agy raises exception -> automatic fallback to Free StandaloneBrain
            agy_behavior["mode"] = "raise"
            r_fb_ex = bridge.handle_update(
                {"update_id": 5, "message": {"chat": {"id": 555001}, "text": "Explain Python dataclasses"}}
            )
            assert r_fb_ex == "FreeBrain: Explain Python dataclasses"

            # Verify persisted routes in telegram_chat.jsonl
            history = load_telegram_chat_history(chat_log, limit=20)
            out_routes = [m["route"] for m in history if m["direction"] == "out"]
            assert out_routes == ["local", "agy", "brain", "brain", "brain"]

            # 6. route_to_agy=False bypasses agy completely
            bridge.route_to_agy = False
            agy_behavior["mode"] = "ok"
            prev_agy_count = len(agy_calls)
            r_direct = bridge.process_text("Direct brain question")
            assert r_direct == "FreeBrain: Direct brain question"
            assert len(agy_calls) == prev_agy_count
        finally:
            nt.shutdown()

    def test_remote_safety_gate_blocks_before_agy_and_brain(self, tmp_path: Path):
        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        )
        chat_log = tmp_path / "tg_safety.jsonl"
        api = _FakeTelegramAPI()
        brain = _StubBrain()
        agy_called: list[str] = []

        def fake_agy(prompt: str, timeout: float = 90.0) -> tuple[bool, str]:
            agy_called.append(prompt)
            return (True, "SHOULD NEVER RUN")

        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="555002",
            memory=mem,
            notes_timers=nt,
            brain=brain,  # type: ignore[arg-type]
            agy_responder=fake_agy,
            route_to_agy=True,
            chat_log_path=chat_log,
            api_client=api,  # type: ignore[arg-type]
        )
        try:
            # Unauthorized user never reaches SafetyGate, agy, Brain, or chat history
            assert (
                bridge.handle_update(
                    {"update_id": 1, "message": {"chat": {"id": 999999}, "text": "Hello from intruder"}}
                )
                is None
            )
            assert agy_called == []
            assert brain.calls == []
            assert load_telegram_chat_history(chat_log) == []

            # Authorized dangerous commands MUST be blocked BEFORE agy OR Brain
            for dangerous in ("sudo rm -rf /tmp/x", "lock my screen", "shutdown laptop", "delete all files"):
                reply = bridge.handle_update(
                    {"update_id": 2, "message": {"chat": {"id": 555002}, "text": dangerous}}
                )
                assert reply is not None and "Remote SafetyGate blocked" in reply
            assert agy_called == []
            assert brain.calls == []
        finally:
            nt.shutdown()

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell script test for headless agy runner")
    def test_run_agy_headless_query_real_subprocess_and_failure_detection(self, tmp_path: Path):
        assert is_agy_failure_response("Error: not logged in, please run agy login") is True
        assert is_agy_failure_response("429 Too Many Requests: quota exceeded") is True
        assert is_agy_failure_response("Here is a concise summary of your Python code.") is False

        # Build a real executable stub simulating `agy --print`
        fake_bin = tmp_path / "fake_agy"
        args_dump = tmp_path / "args.txt"
        fake_bin.write_text(
            "#!/bin/sh\n"
            f'printf "%s\\n" "$@" > "{args_dump}"\n'
            'if [ "$FAKE_AGY_MODE" = "fail" ]; then\n'
            '  echo "Subscription expired: upgrade your plan" >&2\n'
            "  exit 1\n"
            "fi\n"
            'if [ "$FAKE_AGY_MODE" = "quota_stdout" ]; then\n'
            '  echo "Quota exceeded for this account"\n'
            "  exit 0\n"
            "fi\n"
            'echo "Headless AGY reply OK"\n',
            encoding="utf-8",
        )
        fake_bin.chmod(0o755)

        old_mode = os.environ.get("FAKE_AGY_MODE")
        try:
            os.environ["FAKE_AGY_MODE"] = "ok"
            ok, reply = run_agy_headless_query(
                "What is the capital of India?",
                timeout=15.0,
                binary=str(fake_bin),
                extra_args=["--model", "gemini-4-neon-high", "--dangerously-skip-permissions", "--mode", "accept-edits"],
            )
            assert ok is True
            assert reply == "Headless AGY reply OK"
            passed_args = args_dump.read_text(encoding="utf-8").splitlines()
            assert "--print=What is the capital of India?" in passed_args
            assert passed_args.index("--output-format") < passed_args.index("--print=What is the capital of India?")
            assert "--disable-slash-commands" in passed_args
            assert "--output-format" in passed_args
            assert "--model" in passed_args
            assert "--dangerously-skip-permissions" not in passed_args
            assert "--mode" not in passed_args

            os.environ["FAKE_AGY_MODE"] = "fail"
            ok2, reason2 = run_agy_headless_query("hello", timeout=10.0, binary=str(fake_bin))
            assert ok2 is False
            assert "Subscription expired" in reason2

            os.environ["FAKE_AGY_MODE"] = "quota_stdout"
            ok3, _ = run_agy_headless_query("hello", timeout=10.0, binary=str(fake_bin))
            assert ok3 is False
        finally:
            if old_mode is None:
                os.environ.pop("FAKE_AGY_MODE", None)
            else:
                os.environ["FAKE_AGY_MODE"] = old_mode


class TestPerlaLivePTYRemoteAgyDispatch:
    @pytest.mark.skipif(sys.platform == "win32", reason="Uses POSIX os.pipe for master_fd PTY simulation")
    def test_dispatch_remote_agy_query_captures_transcript_and_skips_speaker_tts(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "gateway:\n  active_backend: agy\n"
            "bridge:\n  telegram:\n    enabled: true\n    route_to_agy: true\n    agy_timeout_seconds: 5.0\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        try:
            # Telegram bridge should automatically wire dispatch_remote_agy_query for live agy PTY
            assert app.telegram_bridge is not None
            assert app.telegram_bridge.agy_responder == app.dispatch_remote_agy_query

            # Before PTY master_fd is attached, returns (False, ...) immediately
            ok_inactive, reason_inactive = app.dispatch_remote_agy_query("Hello?", timeout=1.0)
            assert ok_inactive is False
            assert "not active" in reason_inactive.lower()

            # Attach real pipe as simulated PTY master_fd and a temp transcript.jsonl
            r_fd, w_fd = os.pipe()
            transcript = tmp_path / "transcript.jsonl"
            transcript.write_text("", encoding="utf-8")
            app._master_fd = w_fd
            app._transcript_path = transcript

            watcher_thread = threading.Thread(target=app._transcript_watcher, daemon=True)
            watcher_thread.start()

            try:
                # Producer thread waits until prompt hits the PTY pipe, then appends agy PLANNER_RESPONSE
                injected_chunks: list[bytes] = []

                def _simulate_agy_reply():
                    data = os.read(r_fd, 4096)
                    injected_chunks.append(data)
                    time.sleep(0.05)
                    with open(transcript, "a", encoding="utf-8") as fh:
                        fh.write(
                            json.dumps({"type": "PLANNER_RESPONSE", "content": "Remote agy answer from PTY!"})
                            + "\n"
                        )
                        fh.flush()

                sim_t = threading.Thread(target=_simulate_agy_reply, daemon=True)
                sim_t.start()

                ok, reply = app.dispatch_remote_agy_query("Check build status", timeout=3.0)
                sim_t.join(timeout=2.0)

                assert ok is True
                assert reply == "Remote agy answer from PTY!"
                assert b"[Telegram] Check build status" in b"".join(injected_chunks)
                # CRITICAL: Laptop speakers must NOT enqueue remote phone turn for TTS!
                assert app._speak_queue.empty() is True

                # Subsequent normal local agy reply MUST still enqueue into _speak_queue!
                with open(transcript, "a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps({"type": "PLANNER_RESPONSE", "content": "Local voice reply works!"}) + "\n"
                    )
                    fh.flush()

                spoken_item = app._speak_queue.get(timeout=2.0)
                assert str(spoken_item) == "Local voice reply works!"

                # Timeout returns (False, ...) cleanly without hanging
                ok_to, reason_to = app.dispatch_remote_agy_query("No reply test", timeout=0.25)
                assert ok_to is False
                assert "timeout" in reason_to.lower() or "unavailable" in reason_to.lower()
                assert app._remote_reply_active is False
            finally:
                app._stop_event.set()
                watcher_thread.join(timeout=2.0)
                os.close(r_fd)
                os.close(w_fd)
        finally:
            app.notes_timers.shutdown()
            if app.telegram_bridge is not None:
                app.telegram_bridge.stop()


class TestTelegramChatHistoryAndDashboard:
    def test_persistent_history_redaction_trim_and_0600_perms(self, tmp_path: Path):
        # Verify conftest.py isolated default paths away from real ~/.perla/
        assert str(tmp_path) in str(telegram_mod.DEFAULT_TELEGRAM_CHAT_PATH)
        assert str(tmp_path) in str(brain_session.DEFAULT_SESSIONS_DIR)

        chat_file = tmp_path / "telegram_chat.jsonl"
        fake_groq = "gsk_supersecretkeyvalue12345678901234567890"
        fake_tg = "123456789:AaBbCcDdEeFfGgHhIiJjKkLlMmNnOoPpQqRr"

        entry = append_telegram_chat_message(
            chat_file,
            direction="in",
            text=f"My key is {fake_groq} and bot {fake_tg}",
            is_voice=True,
            route="brain",
        )
        assert fake_groq not in entry["text"]
        assert fake_tg not in entry["text"]
        assert entry["is_voice"] is True
        assert entry["route"] == "brain"

        raw_on_disk = chat_file.read_text(encoding="utf-8")
        assert fake_groq not in raw_on_disk
        assert fake_tg not in raw_on_disk

        if os.name == "posix":
            mode = stat.S_IMODE(chat_file.stat().st_mode)
            assert mode == 0o600

        # Test >500-line atomic trim (using max_lines=500 with 515 writes)
        for idx in range(515):
            append_telegram_chat_message(
                chat_file,
                direction="out",
                text=f"message-{idx}",
                is_voice=False,
                route="agy",
                max_lines=500,
            )

        lines = [ln for ln in chat_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 500
        loaded = load_telegram_chat_history(chat_file, limit=500)
        assert len(loaded) == 500
        assert loaded[-1]["text"] == "message-514"
        assert loaded[0]["text"] == "message-15"

        if os.name == "posix":
            assert stat.S_IMODE(chat_file.stat().st_mode) == 0o600

        assert clear_telegram_chat_history(chat_file) is True
        assert load_telegram_chat_history(chat_file) == []
        assert clear_telegram_chat_history(chat_file) is False

    def test_dashboard_telegram_chat_endpoints_csrf_and_html_card(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "gateway:\n  active_backend: agy\n"
            "bridge:\n  telegram:\n    enabled: true\n    route_to_agy: true\n    agy_timeout_seconds: 60\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        chat_path = tmp_path / "telegram_chat.jsonl"
        secrets_path = tmp_path / "secrets.env"
        secret_tok = "987654321:ZzYyXxWwVvUuTtSsRrQqPpOoNnMmLlKkJjIi"
        secrets_path.write_text(
            f"TELEGRAM_BOT_TOKEN={secret_tok}\nTELEGRAM_ALLOWED_CHAT_ID=444555666\n",
            encoding="utf-8",
        )

        append_telegram_chat_message(
            chat_path,
            direction="in",
            text="<script>alert('xss')</script> status check",
            is_voice=True,
            route="agy",
        )
        append_telegram_chat_message(
            chat_path,
            direction="out",
            text="All systems green via agy",
            is_voice=True,
            route="agy",
        )

        paths = DashboardPaths(
            config_path=cfg_path,
            memory_dir=tmp_path / "memory",
            tasks_state_path=tmp_path / "tasks_state.json",
            mcp_config_path=tmp_path / "mcp_servers.json",
            meetings_dir=tmp_path / "meetings",
            secrets_path=secrets_path,
            voiceprint_path=tmp_path / "voiceprint.npy",
            routines_path=tmp_path / "routines.yaml",
            latency_path=tmp_path / "latency.jsonl",
            telegram_chat_path=chat_path,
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
            def _req(method: str, path: str, *, csrf: str | None = None):
                conn = http.client.HTTPConnection(server.host, server.port, timeout=5)
                hdrs = {"X-Perla-CSRF": csrf} if csrf is not None else {}
                conn.request(method, path, headers=hdrs)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", errors="replace")
                conn.close()
                return resp.status, raw

            # 1. HTML includes Telegram Chat card, stays 100% offline, uses textContent
            st_html, html_body = _req("GET", "/")
            assert st_html == 200
            assert "telegram-chat-card" in html_body
            assert "Telegram Chat" in html_body
            assert "loadTelegramChat" in html_body
            assert "clearTelegramChat" in html_body
            assert "https://" not in html_body
            assert "http://" not in html_body

            # 2. GET /api/telegram/chat returns messages + status without leaking secrets
            st_get, raw_get = _req("GET", "/api/telegram/chat")
            assert st_get == 200
            assert secret_tok not in raw_get
            assert "444555666" not in raw_get
            payload = json.loads(raw_get)
            assert payload["status"]["enabled"] is True
            assert payload["status"]["configured"] is True
            assert payload["status"]["route_to_agy"] is True
            assert payload["count"] == 2
            assert payload["messages"][0]["direction"] == "in"
            assert payload["messages"][0]["is_voice"] is True
            assert payload["messages"][1]["route"] == "agy"

            # 3. DELETE /api/telegram/chat MUST require valid CSRF token
            st_no_csrf, _ = _req("DELETE", "/api/telegram/chat")
            assert st_no_csrf == 403

            st_bad_csrf, _ = _req("DELETE", "/api/telegram/chat", csrf="wrong")
            assert st_bad_csrf == 403

            st_ok_del, raw_del = _req("DELETE", "/api/telegram/chat", csrf=server.csrf_token)
            assert st_ok_del == 200
            assert json.loads(raw_del)["cleared"] is True

            # 4. Subsequent GET returns empty list
            st_after, raw_after = _req("GET", "/api/telegram/chat")
            assert st_after == 200
            assert json.loads(raw_after)["messages"] == []
        finally:
            server.stop()
