"""Regression tests for Option 6C: Zero-Port Single-User Telegram Phone Bridge."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from perla.bridge import (
    TelegramBridge,
    check_remote_safety,
    is_authorized_chat,
    resolve_telegram_credentials,
)
from perla.config import load_config
from perla.memory import PersonalMemoryManager
from perla.utils.logging_manager import SecretRedactionFilter, redact_secrets
from perla.utils.notes_timers import NotesAndTimersManager


class _MockTelegramAPI:
    def __init__(self, updates: list[dict] | None = None) -> None:
        self._updates = list(updates or [])
        self.sent_messages: list[tuple[str, str]] = []
        self.sent_voices: list[tuple[str, str]] = []
        self.downloaded_files: list[str] = []
        self.poll_calls = 0
        self._polled_event = threading.Event()

    def get_updates(self, *, offset: int = 0, timeout: int = 25) -> list[dict]:
        self.poll_calls += 1
        self._polled_event.set()
        if self._updates:
            batch = [u for u in self._updates if int(u.get("update_id", 0)) >= offset]
            self._updates = []
            return batch
        time.sleep(0.05)
        return []

    def send_message(self, chat_id, text: str) -> dict:
        self.sent_messages.append((str(chat_id), text))
        return {"ok": True}

    def get_file(self, file_id: str) -> dict:
        return {"file_id": file_id, "file_path": f"voice/{file_id}.ogg"}

    def download_file(self, remote_file_path: str, dest_path: Path, *, timeout: float = 20.0) -> Path:
        self.downloaded_files.append(remote_file_path)
        dest_path.write_bytes(b"OggS-mock-opus-voice-bytes")
        return dest_path

    def send_voice(self, chat_id, ogg_path: Path, *, caption: str = "") -> dict:
        self.sent_voices.append((str(chat_id), str(ogg_path)))
        assert ogg_path.is_file()
        return {"ok": True}


class TestTelegramSecurityAndRedaction:
    def test_whitelist_and_secrets_env_resolution(self, tmp_path: Path):
        assert is_authorized_chat(123456, "123456") is True
        assert is_authorized_chat("123456", "123456") is True
        assert is_authorized_chat(999999, "123456") is False
        assert is_authorized_chat(123456, "") is False
        assert is_authorized_chat(None, "123456") is False

        sec = tmp_path / "secrets.env"
        fake_tok = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890"
        sec.write_text(
            f'TELEGRAM_BOT_TOKEN="{fake_tok}"\nTELEGRAM_ALLOWED_CHAT_ID="55512345"\n',
            encoding="utf-8",
        )
        tok, cid = resolve_telegram_credentials(secrets_path=sec, environ={})
        assert tok == fake_tok
        assert cid == "55512345"

        # Default config has bridge.telegram.enabled=False and never stores secrets
        cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
        assert cfg.bridge.telegram.enabled is False

    def test_telegram_token_redaction_in_logging_manager(self):
        fake_tok = "987654321:AaBbCcDdEeFfGgHhIiJjKkLlMmNnOoPpQqRr"
        raw_msg = f"GET https://api.telegram.org/bot{fake_tok}/getUpdates failed"
        redacted = redact_secrets(raw_msg)
        assert fake_tok not in redacted
        assert "AaBbCcDd" not in redacted
        assert "[REDACTED_BOT_TOKEN]" in redacted

        kv_redacted = redact_secrets(f"TELEGRAM_BOT_TOKEN={fake_tok}")
        assert fake_tok not in kv_redacted

        # SecretRedactionFilter scrubs logging.LogRecord messages & args
        flt = SecretRedactionFilter()
        rec = logging.LogRecord(
            name="test",
            level=logging.WARNING,
            pathname=__file__,
            lineno=1,
            msg="Error contacting %s",
            args=(f"https://api.telegram.org/bot{fake_tok}/sendMessage",),
            exc_info=None,
        )
        assert flt.filter(rec) is True
        assert fake_tok not in str(rec.msg)
        assert "[REDACTED_BOT_TOKEN]" in str(rec.msg)

    def test_remote_safety_gate_blocks_destructive_and_allows_safe(self):
        blocked_inputs = (
            "sudo rm -rf /tmp/test",
            "lock my screen right now",
            "shutdown my mac",
            "delete all files in Documents",
            "click at 500 300",
            "run shell whoami",
        )
        for cmd in blocked_inputs:
            ok, reason = check_remote_safety(cmd)
            assert ok is False, f"Should have blocked remote command: {cmd!r}"
            assert "Remote SafetyGate blocked" in reason

        safe_inputs = (
            "todo add karo buy milk",
            "mere pending tasks batao",
            "weather batao",
            "yaad rakhna mujhe black coffee pasand hai",
            "aaj ki meetings batao",
            "Explain Python generators concisely",
        )
        for cmd in safe_inputs:
            ok, reason = check_remote_safety(cmd)
            assert ok is True, f"Should have allowed safe query: {cmd!r}"
            assert reason == ""


class TestTelegramBridgePipelines:
    def test_text_roundtrip_whitelist_rejection_and_brain_fallback(self, tmp_path: Path):
        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        )
        mock_api = _MockTelegramAPI()

        class MockBrain:
            def respond(self, text: str, **kwargs):
                return SimpleNamespace(text=f"Brain reply for: {text}", error="")

        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="777001",
            memory=mem,
            notes_timers=nt,
            brain=MockBrain(),  # type: ignore[arg-type]
            api_client=mock_api,  # type: ignore[arg-type]
        )
        try:
            # Unauthorized chat ID -> silently dropped, zero reply sent
            unauth = {
                "update_id": 1,
                "message": {"chat": {"id": 999999}, "text": "todo add karo hack"},
            }
            assert bridge.handle_update(unauth) is None
            assert mock_api.sent_messages == []
            assert nt.pending_todo_count() == 0

            # Authorized destructive command -> blocked by Remote SafetyGate
            blocked = {
                "update_id": 2,
                "message": {"chat": {"id": 777001}, "text": "lock screen"},
            }
            reply_blk = bridge.handle_update(blocked)
            assert reply_blk is not None and "Remote SafetyGate blocked" in reply_blk

            # Authorized local reflex (todo + memory)
            todo_upd = {
                "update_id": 3,
                "message": {"chat": {"id": 777001}, "text": "todo add karo deploy Perla 6C"},
            }
            reply_todo = bridge.handle_update(todo_upd)
            assert reply_todo is not None and "deploy Perla 6C" in reply_todo
            assert nt.pending_todo_count() == 1

            # Authorized general query -> routed to StandaloneBrain
            qa_upd = {
                "update_id": 4,
                "message": {"chat": {"id": 777001}, "text": "What is RRF in search?"},
            }
            reply_qa = bridge.handle_update(qa_upd)
            assert reply_qa == "Brain reply for: What is RRF in search?"
            assert mock_api.sent_messages[-1] == ("777001", "Brain reply for: What is RRF in search?")
        finally:
            nt.shutdown()

    def test_voice_note_pipeline_and_temp_cleanup_plus_clean_poll_shutdown(self, tmp_path: Path):
        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        )
        voice_update = {
            "update_id": 10,
            "message": {
                "chat": {"id": 888002},
                "voice": {"file_id": "voice_abc123", "duration": 3},
            },
        }
        mock_api = _MockTelegramAPI(updates=[voice_update])
        seen_in_paths: list[Path] = []
        created_out_paths: list[Path] = []

        def fake_decode(ogg_path: Path) -> np.ndarray:
            seen_in_paths.append(ogg_path)
            assert ogg_path.is_file()
            return np.ones(1600, dtype=np.float32) * 0.05

        def fake_stt(pcm: np.ndarray) -> str:
            assert pcm.dtype == np.float32
            assert pcm.size == 1600
            return "yaad rakhna mujhe evening walk pasand hai"

        def fake_synth(reply: str) -> Path:
            p = tmp_path / "reply_voice.ogg"
            p.write_bytes(b"OggS-mock-reply")
            created_out_paths.append(p)
            return p

        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="888002",
            memory=mem,
            notes_timers=nt,
            transcriber=fake_stt,
            voice_replies=True,
            api_client=mock_api,  # type: ignore[arg-type]
            ogg_decoder=fake_decode,
            voice_synthesizer=fake_synth,
            poll_timeout=1,
        )
        try:
            assert bridge.start() is True
            assert mock_api._polled_event.wait(timeout=2.0) is True

            # Wait briefly for the update to be processed
            deadline = time.monotonic() + 2.0
            while not mock_api.sent_voices and time.monotonic() < deadline:
                time.sleep(0.02)

            assert len(mock_api.sent_messages) == 1
            assert "evening walk" in mock_api.sent_messages[0][1]
            assert len(mock_api.sent_voices) == 1
            assert mem.count_facts() == 1

            # Both downloaded input .ogg and synthesized output .ogg must be auto-deleted!
            assert len(seen_in_paths) == 1 and not seen_in_paths[0].exists()
            assert len(created_out_paths) == 1 and not created_out_paths[0].exists()
        finally:
            bridge.stop(timeout=2.0)
            assert bridge.is_running is False
            nt.shutdown()
