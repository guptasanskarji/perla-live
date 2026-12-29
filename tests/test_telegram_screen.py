"""Telegram `/screen`: laptop screenshot sent to the allowed chat only, then deleted."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from perla.bridge import TelegramBridge
from perla.bridge import telegram as telegram_mod
from perla.memory import PersonalMemoryManager
from perla.proactive import PersonalAutomationManager
from perla.utils.notes_timers import NotesAndTimersManager


class _FakeAPI:
    def __init__(self) -> None:
        self.sent_messages: list[tuple[str, str]] = []
        self.sent_documents: list[tuple[str, Path, str, bool]] = []

    def send_message(self, chat_id: Any, text: str, **_: Any) -> dict[str, Any]:
        self.sent_messages.append((str(chat_id), text))
        return {"ok": True}

    def send_document(self, chat_id: Any, file_path: Path, caption: str = "") -> dict[str, Any]:
        self.sent_documents.append((str(chat_id), Path(file_path), caption, Path(file_path).exists()))
        return {"ok": True}


def _bridge(tmp_path: Path, api: _FakeAPI) -> TelegramBridge:
    return TelegramBridge(
        bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
        allowed_chat_id="777001",
        memory=PersonalMemoryManager(memory_dir=tmp_path / "mem"),
        notes_timers=NotesAndTimersManager(notes_path=tmp_path / "n.md", state_path=tmp_path / "t.json"),
        chat_log_path=tmp_path / "chat.jsonl",
        api_client=api,  # type: ignore[arg-type]
        automations=PersonalAutomationManager(path=tmp_path / "auto.json"),
    )


def _msg(text: str, chat_id: int = 777001) -> dict[str, Any]:
    return {"update_id": 1, "message": {"chat": {"id": chat_id}, "text": text}}


@pytest.mark.parametrize(
    "text",
    ["/screen", "screen dikhao", "Perla screen dikha do", "screenshot bhejo", "send me a screenshot", "show my screen"],
)
def test_screen_command_sends_and_deletes_screenshot(tmp_path, monkeypatch, text):
    shot = tmp_path / "screen_1.png"

    def fake_capture(*_a: Any, **_k: Any):
        shot.write_bytes(b"\x89PNG fake")
        return shot, None

    monkeypatch.setattr(telegram_mod, "capture_screen", fake_capture)
    api = _FakeAPI()
    bridge = _bridge(tmp_path, api)
    reply = bridge.handle_update(_msg(text))
    assert reply == "Screenshot bhej diya."
    assert len(api.sent_documents) == 1
    chat, path, caption, existed = api.sent_documents[0]
    assert chat == "777001" and path == shot and existed and caption.startswith("Laptop screen")
    assert not shot.exists()  # never left on disk after sending


def test_screen_command_reports_capture_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(telegram_mod, "capture_screen", lambda *a, **k: (None, "permission off"))
    api = _FakeAPI()
    bridge = _bridge(tmp_path, api)
    reply = bridge.handle_update(_msg("/screen"))
    assert "permission off" in reply
    assert api.sent_documents == []


def test_unauthorized_chat_never_gets_screenshot(tmp_path, monkeypatch):
    called: list[bool] = []
    monkeypatch.setattr(telegram_mod, "capture_screen", lambda *a, **k: called.append(True) or (None, "x"))
    api = _FakeAPI()
    bridge = _bridge(tmp_path, api)
    bridge.handle_update(_msg("/screen", chat_id=999))
    assert called == [] and api.sent_documents == []


def test_regular_text_mentioning_screen_is_not_a_screenshot_request():
    assert not telegram_mod._SCREEN_SHOT_RE.match("screen pe ye error kya hai")
    assert not telegram_mod._SCREEN_SHOT_RE.match("lock screen")
