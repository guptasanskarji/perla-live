"""Comprehensive unmocked tests for V4-2: Travel Voice-Note PKM Triage & Obsidian Vault Filing."""

from __future__ import annotations

import os
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from perla.bridge import TelegramBridge
from perla.memory import (
    PersonalMemoryManager,
    VoiceCaptureTriage,
    is_capture_intent,
    parse_relative_due,
)
from perla.rag import SecondBrainIndex
from perla.utils.notes_timers import NotesAndTimersManager


class _RecordingTelegramAPI:
    def __init__(self) -> None:
        self.sent_messages: list[dict[str, Any]] = []
        self.answered_callbacks: list[dict[str, Any]] = []
        self.edited_markups: list[dict[str, Any]] = []
        self._next_msg_id = 500

    def send_message(
        self,
        chat_id: str | int,
        text: str,
        *,
        reply_markup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._next_msg_id += 1
        entry = {
            "message_id": self._next_msg_id,
            "chat_id": str(chat_id),
            "text": text,
            "reply_markup": reply_markup,
        }
        self.sent_messages.append(entry)
        return entry

    def answer_callback_query(
        self,
        callback_query_id: str,
        text: str = "",
        show_alert: bool = False,
    ) -> bool:
        self.answered_callbacks.append(
            {"id": callback_query_id, "text": text, "show_alert": show_alert}
        )
        return True

    def edit_message_reply_markup(
        self,
        chat_id: str | int,
        message_id: int,
        reply_markup: dict[str, Any] | None = None,
    ) -> bool:
        self.edited_markups.append(
            {"chat_id": str(chat_id), "message_id": message_id, "reply_markup": reply_markup}
        )
        return True

    def get_file(self, file_id: str) -> dict[str, Any]:
        return {"file_id": file_id, "file_path": f"voice/{file_id}.ogg"}

    def download_file(self, remote_file_path: str, dest_path: Path, **_kw: Any) -> Path:
        dest_path.write_bytes(b"OggS-test-voice-note")
        return dest_path


class TestVoiceCaptureClassificationAndTimeParsing:
    def test_capture_intent_detection_english_and_hinglish(self):
        positives = [
            "/capture Buy groceries tomorrow 5pm",
            "Capture: Perla V4 mein remote MCP add karna hai",
            "capture idea about voice shortcuts",
            "Note: Architecture review notes for Q4",
            "pkm: local obsidian sync design",
            "vault: book recommendation atomic habits",
            "Brain dump: call mom tomorrow, also fix bridge tests",
            "save note meeting takeaways from standup",
            "note banao kal subah flight check-in karna hai",
            "yaad rakhna mujhe oolong tea pasand hai aur kal shaam 6 baje dentist appointment yaad dilana",
        ]
        for text in positives:
            assert is_capture_intent(text) is True, f"Expected capture intent for {text!r}"

        negatives = [
            "weather batao",
            "sessions batao",
            "yaad rakhna mujhe black coffee pasand hai",
            "Explain Python dataclasses",
        ]
        for text in negatives:
            assert is_capture_intent(text) is False, f"Did not expect capture intent for {text!r}"

    def test_hinglish_and_english_relative_time_parsing(self):
        ref = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)

        due_kal, label_kal = parse_relative_due("kal shaam 6 baje dentist appointment yaad dilana", now=ref)
        assert due_kal is not None
        assert due_kal.year == 2026 and due_kal.month == 12 and due_kal.day == 24
        assert due_kal.hour == 18 and due_kal.minute == 0
        assert label_kal == "2026-12-24 18:00"

        due_tom, label_tom = parse_relative_due("tomorrow 5pm call plumber", now=ref)
        assert due_tom is not None
        assert due_tom.day == 24 and due_tom.hour == 17 and due_tom.minute == 0
        assert label_tom == "2026-12-24 17:00"

        due_aaj, label_aaj = parse_relative_due("aaj raat 9 baje medicine leni hai", now=ref)
        assert due_aaj is not None
        assert due_aaj.day == 23 and due_aaj.hour == 21 and due_aaj.minute == 0
        assert label_aaj == "2026-12-23 21:00"

    def test_multi_intent_hinglish_voice_note_split_and_classify(self, tmp_path: Path):
        ref = datetime(2026, 12, 23, 10, 30, tzinfo=timezone.utc)
        triage = VoiceCaptureTriage(vault_dir=tmp_path / "vault")

        sample = (
            "Capture: Perla V4 mein remote MCP add karna hai, "
            "also kal shaam 6 baje dentist appointment yaad dilana, "
            "aur perla-live mein test verify karna hai"
        )
        items = triage.split_and_classify(sample, now=ref)
        assert len(items) == 3

        kinds = [it.kind for it in items]
        assert kinds == ["code_task", "todo", "code_task"]
        assert "MCP" in items[0].text
        assert "dentist appointment" in items[1].text
        assert items[1].due_at is not None and items[1].due_at.hour == 18 and items[1].due_at.day == 24
        assert "test verify" in items[2].text

    def test_optional_llm_refinement_and_safe_fallback(self, tmp_path: Path):
        triage = VoiceCaptureTriage(vault_dir=tmp_path / "vault")
        ref = datetime(2026, 12, 23, 10, 30, tzinfo=timezone.utc)

        # Valid LLM JSON refinement
        def good_llm(_text: str) -> str:
            return '[{"kind": "fact", "text": "User prefers Neovim for Python"}, {"kind": "todo", "text": "Book flight tomorrow 5pm"}]'

        items = triage.split_and_classify("Capture: messy note", llm_fn=good_llm, now=ref)
        assert len(items) == 2
        assert items[0].kind == "fact"
        assert items[1].kind == "todo" and items[1].due_label == "2026-12-24 17:00"

        # Broken LLM callback safely falls back to deterministic offline splitter
        def bad_llm(_text: str) -> str:
            raise RuntimeError("LLM provider timeout")

        fallback_items = triage.split_and_classify(
            "Capture: perla-live mein test verify karna hai, also kal shaam 6 baje dentist yaad dilana",
            llm_fn=bad_llm,
            now=ref,
        )
        assert len(fallback_items) == 2
        assert fallback_items[0].kind == "code_task"
        assert fallback_items[1].kind == "todo"


class TestVaultFilingDedupeUndoAndIntegration:
    def test_obsidian_daily_vault_frontmatter_permissions_wiring_and_undo(self, tmp_path: Path):
        vault_dir = tmp_path / "vault"
        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        )
        triage = VoiceCaptureTriage(
            vault_dir=vault_dir,
            notes_manager=nt,
            personal_memory=mem,
        )
        ref = datetime(2026, 12, 23, 11, 15, tzinfo=timezone.utc)

        try:
            receipt = triage.triage_and_file(
                "Capture: yaad rakhna mujhe matcha latte pasand hai, "
                "also kal shaam 6 baje dentist appointment yaad dilana, "
                "also perla-live mein voice capture tests add karna hai, "
                "also travel reading list idea on distributed consensus",
                now=ref,
            )

            assert len(receipt.facts) == 1
            assert len(receipt.todos) == 1
            assert len(receipt.code_tasks) == 1
            assert len(receipt.notes) == 1
            assert len(receipt.created_todo_ids) == 1
            assert len(receipt.created_fact_ids) == 1

            # Verify Obsidian YAML frontmatter & POSIX permissions (0700 dir / 0600 file)
            daily_file = vault_dir / "daily" / "2026-12-23.md"
            assert daily_file.is_file()
            content = daily_file.read_text(encoding="utf-8")
            assert content.startswith("---\ndate: 2026-12-23\ntags: [perla-capture]\n---")
            assert "dentist appointment" in content
            assert "(due: 2026-12-24 18:00)" in content
            assert "matcha latte" in content
            assert "voice capture tests" in content
            assert "distributed consensus" in content

            if os.name == "posix":
                assert stat.S_IMODE(vault_dir.stat().st_mode) == 0o700
                assert stat.S_IMODE((vault_dir / "daily").stat().st_mode) == 0o700
                assert stat.S_IMODE(daily_file.stat().st_mode) == 0o600

            # Verify NotesAndTimersManager & PersonalMemoryManager wiring
            assert nt.pending_todo_count() == 1
            assert "dentist appointment" in nt.get_pending_todos()[0]
            assert mem.count_facts() == 1
            assert "matcha latte" in mem.list_facts()[0].fact

            # Verify receipt formatting
            formatted = triage.format_receipt(receipt)
            assert "daily/2026-12-23.md" in formatted
            assert "Todos (1)" in formatted
            assert "Facts (1)" in formatted
            assert "Code Tasks (1)" in formatted
            assert "Notes (1)" in formatted

            # Verify single-step undo removes vault block, todo, AND personal memory fact cleanly
            ok_undo, undo_msg = triage.undo_filing(receipt.filing_id)
            assert ok_undo is True
            assert "removed 4 vault item(s)" in undo_msg
            assert nt.pending_todo_count() == 0
            assert mem.count_facts() == 0

            after_undo = daily_file.read_text(encoding="utf-8")
            assert "dentist appointment" not in after_undo
            assert "matcha latte" not in after_undo
            assert f"perla-filing:{receipt.filing_id}" not in after_undo
            # Frontmatter remains clean and intact
            assert "tags: [perla-capture]" in after_undo

            # Second undo rejects cleanly
            ok_again, _msg_again = triage.undo_filing(receipt.filing_id)
            assert ok_again is False
        finally:
            nt.shutdown()

    def test_brain_first_deduplication_daily_vault_and_second_brain_rag(self, tmp_path: Path):
        # Index a real Markdown doc in SecondBrainIndex
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "architecture.md").write_text(
            "# Architecture Notes\n\nPerla V4 remote MCP integration uses pure stdlib stdio bridge.\n",
            encoding="utf-8",
        )
        sb = SecondBrainIndex(db_path=tmp_path / "sb.db")
        stats = sb.index_folders([docs_dir])
        assert stats.indexed_files == 1

        triage = VoiceCaptureTriage(
            vault_dir=tmp_path / "vault",
            second_brain=sb,
        )
        ref = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

        # First filing writes one fresh note and deduplicates the item already in SecondBrainRAG
        r1 = triage.triage_and_file(
            "Capture: Perla V4 remote MCP integration uses pure stdlib stdio bridge, "
            "also buy filter coffee beans from local roaster",
            now=ref,
        )
        assert len(r1.deduped_items) == 1
        assert r1.deduped_items[0].dedupe_source == "second_brain"
        assert len(r1.filed_items) == 1
        assert "filter coffee beans" in r1.filed_items[0].text

        # Second filing repeating the coffee item deduplicates against today's daily vault!
        r2 = triage.triage_and_file(
            "Capture: buy filter coffee beans from local roaster",
            now=ref,
        )
        assert len(r2.filed_items) == 0
        assert len(r2.deduped_items) == 1
        assert r2.deduped_items[0].dedupe_source == "daily_vault"
        assert "Skipped 1 duplicate(s)" in triage.format_receipt(r2)

    def test_secret_redaction_in_vault_and_memory_refusal(self, tmp_path: Path):
        vault_dir = tmp_path / "vault"
        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        triage = VoiceCaptureTriage(vault_dir=vault_dir, personal_memory=mem)
        ref = datetime(2026, 12, 23, 14, 0, tzinfo=timezone.utc)

        fake_sk = "sk-proj-supersecret1234567890abcdef"
        fake_gh = "ghp_1234567890abcdef1234567890"
        receipt = triage.triage_and_file(
            f"Capture: check token {fake_sk} for staging, also yaad rakhna my api_key={fake_gh}",
            now=ref,
        )
        daily_text = receipt.vault_file.read_text(encoding="utf-8")
        assert fake_sk not in daily_text
        assert fake_gh not in daily_text
        assert "[REDACTED]" in daily_text
        # Sensitive secret fact must never be stored in PersonalMemoryManager
        assert mem.count_facts() == 0

    def test_telegram_capture_command_and_voice_note_receipt_buttons(self, tmp_path: Path):
        api = _RecordingTelegramAPI()
        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        )
        agy_prompts: list[str] = []

        def fake_agy(prompt: str, timeout: float = 10.0) -> tuple[bool, str]:
            agy_prompts.append(prompt)
            return (True, "agy queued task successfully")

        def fake_decode(_path: Path) -> np.ndarray:
            return np.ones(1600, dtype=np.float32) * 0.05

        def fake_stt(_pcm: np.ndarray) -> str:
            return (
                "Capture: perla-live mein telegram callback test add karna hai, "
                "also tomorrow 5pm dentist appointment yaad dilana"
            )

        bridge = TelegramBridge(
            bot_token="123456789:TEST_TOKEN_FOR_LOOPBACK_ONLY_123456789",
            allowed_chat_id="777888",
            memory=mem,
            notes_timers=nt,
            vault_dir=tmp_path / "vault",
            agy_responder=fake_agy,
            transcriber=fake_stt,
            ogg_decoder=fake_decode,
            voice_replies=False,
            api_client=api,  # type: ignore[arg-type]
            chat_log_path=tmp_path / "tg.jsonl",
        )
        try:
            # 1. Travel voice note -> Filed Receipt with [Undo Last Filing ↩️] & [Send Task to agy 🚀]
            reply = bridge.handle_update(
                {
                    "update_id": 1,
                    "message": {
                        "chat": {"id": 777888},
                        "voice": {"file_id": "vn_travel_01"},
                    },
                }
            )
            assert reply is not None and "Filed to Vault" in reply
            assert nt.pending_todo_count() == 1

            sent_card = api.sent_messages[-1]
            buttons = sent_card["reply_markup"]["inline_keyboard"][0]
            btn_map = {b["text"]: b["callback_data"] for b in buttons}
            assert "Undo Last Filing ↩️" in btn_map
            assert "Send Task to agy 🚀" in btn_map

            # 2. Tap [Send Task to agy 🚀] -> async non-blocking dispatch + keeps sibling Undo button intact (P0-4, P3-4)
            agy_cb_res = bridge.handle_update(
                {
                    "update_id": 2,
                    "callback_query": {
                        "id": "cb_send_agy",
                        "from": {"id": 777888},
                        "message": {
                            "message_id": sent_card["message_id"],
                            "chat": {"id": 777888},
                            "reply_markup": sent_card["reply_markup"],
                        },
                        "data": btn_map["Send Task to agy 🚀"],
                    },
                }
            )
            assert agy_cb_res == "Working..."
            import time as _t

            _deadline = _t.monotonic() + 2.0
            while _t.monotonic() < _deadline and not any(
                m["text"] == "agy queued task successfully" for m in api.sent_messages
            ):
                _t.sleep(0.02)
            assert any(m["text"] == "agy queued task successfully" for m in api.sent_messages)
            assert agy_prompts and "telegram callback test" in agy_prompts[0]
            # P3-4: Sibling [Undo Last Filing ↩️] button must STILL remain in the edited keyboard!
            assert api.edited_markups
            remaining_btns = [
                b["text"]
                for row in api.edited_markups[-1]["reply_markup"]["inline_keyboard"]
                for b in row
            ]
            assert "Undo Last Filing ↩️" in remaining_btns
            assert "Send Task to agy 🚀" not in remaining_btns

            # 3. Tap [Undo Last Filing ↩️] -> rolls back vault block & todo, clears buttons
            undo_cb_res = bridge.handle_update(
                {
                    "update_id": 3,
                    "callback_query": {
                        "id": "cb_undo",
                        "from": {"id": 777888},
                        "message": {"message_id": sent_card["message_id"], "chat": {"id": 777888}},
                        "data": btn_map["Undo Last Filing ↩️"],
                    },
                }
            )
            assert undo_cb_res is not None and "Undone filing" in undo_cb_res
            assert nt.pending_todo_count() == 0
            assert len(api.edited_markups) >= 2

            # 4. Direct `/capture` text command works identically
            cap_reply = bridge.handle_update(
                {
                    "update_id": 4,
                    "message": {
                        "chat": {"id": 777888},
                        "text": "/capture book train ticket tomorrow 5pm",
                    },
                }
            )
            assert cap_reply is not None and "Todos (1)" in cap_reply
            assert nt.pending_todo_count() == 1
        finally:
            bridge.stop()
            nt.shutdown()

    def test_p1_6_refuses_otp_pin_password_before_vault_todos_memory_and_direct_created_id(self, tmp_path: Path):
        vault_dir = tmp_path / "vault"
        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        nt = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=tmp_path / "tasks.json")
        triage = VoiceCaptureTriage(vault_dir=vault_dir, notes_manager=nt, personal_memory=mem)
        ref = datetime(2026, 12, 23, 15, 0, tzinfo=timezone.utc)
        try:
            # Sensitive OTP, PIN, and password must NEVER land in vault, todos, or personal memory!
            receipt = triage.triage_and_file(
                "Capture: my OTP is 839201, also remind me tomorrow 5pm my bank pin is 9876, "
                "also yaad rakhna my password is hunter2",
                now=ref,
            )
            assert len(receipt.filed_items) == 0
            assert len(receipt.blocked_secret_items) == 3
            assert not receipt.vault_file.exists()
            assert nt.pending_todo_count() == 0
            assert mem.count_facts() == 0
            assert "Privacy Protected" in triage.format_receipt(receipt)

            # Direct created_id returned on MemoryResult
            mem_res = mem.remember("I prefer dark roast espresso")
            assert isinstance(mem_res.created_id, int)
            dup_res = mem.remember("I prefer dark roast espresso")
            assert dup_res.created_id is None
        finally:
            nt.shutdown()

    def test_p2_5_undo_reports_absent_block_and_p3_3_preserves_and_connector(self, tmp_path: Path):
        triage = VoiceCaptureTriage(vault_dir=tmp_path / "vault")
        # P3-3: preserves original "and" connector (never rewrites to "aur")
        clauses = triage._split_clauses_offline("buy bread and butter")
        assert clauses == ["buy bread and butter"]
        clauses_hi = triage._split_clauses_offline("chai aur samosa")
        assert clauses_hi == ["chai aur samosa"]

        # P2-5: undo accurately reports when vault block was already removed
        ref = datetime(2026, 12, 23, 16, 0, tzinfo=timezone.utc)
        receipt = triage.triage_and_file("Capture: design notes on local caching", now=ref)
        assert receipt.vault_file.is_file()
        receipt.vault_file.write_text("# Manually cleared\n", encoding="utf-8")
        ok, msg = triage.undo_filing(receipt.filing_id)
        assert ok is True
        assert "already absent" in msg.lower()
