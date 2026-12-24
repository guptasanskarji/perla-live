"""Sliding-window conversation session and persona/memory prompt assembler for Perla's Brain."""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from perla.memory.store import PersonalMemoryManager, parse_user_profile_markdown
from perla.utils.modes import detect_app_persona

DEFAULT_SESSIONS_DIR = Path.home() / ".perla" / "sessions"

_BASE_PERSONA_PROMPT = (
    "You are Perla, a warm, sharp, hands-free voice assistant running on the user's computer.\n"
    "- You are the user's helpful Personal AI Assistant. Focus directly on helping with the user's "
    "actual request — NEVER proactively ask to upgrade, edit, or modify Perla's own codebase unless "
    "the user explicitly asks you to upgrade or change Perla.\n"
    "- Match the user's language naturally: reply in natural Roman-Hinglish (Latin script, not Devanagari) "
    "if the user speaks Hinglish/Hindi, or clear English if they speak English.\n"
    "- Lead with a crisp 1-2 sentence key takeaway first (spoken aloud in Normal/Brief modes), and put any "
    "detailed structured breakdown cleanly below for chat/text.\n"
    "- In Study Mode, give a full detailed spoken explanation of the concept before asking a check question.\n"
    "- Avoid verbose markdown tables, raw URLs, commit hashes, or noisy bullet formatting when speaking aloud.\n"
    "- Use your available local tools whenever the user asks about personal memory, todos, timers, weather, "
    "local files, clipboard, or a webpage/YouTube link.\n"
    "- Never invent facts about local files, timers, or memories; check via tools when unsure."
)


def read_user_profile_summary(
    memory: Optional[PersonalMemoryManager] = None,
    max_chars: int = 200,
) -> str:
    """Read non-empty customized lines from ~/.perla/memory/USER.md for system prompt context."""
    if memory is not None:
        return memory.get_user_profile_summary(max_chars=max_chars)
    user_path = Path.home() / ".perla" / "memory" / "USER.md"
    if not user_path.is_file():
        return ""
    try:
        raw = user_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return parse_user_profile_markdown(raw, max_chars=max_chars)


def build_system_prompt(
    *,
    user_query: str = "",
    memory: Optional[PersonalMemoryManager] = None,
    memory_enabled: bool = True,
    mode_prefix: str = "",
    mentor_context: str = "",
    app_name: str = "",
    auto_persona: bool = True,
    max_memory_items: int = 3,
    max_memory_chars: int = 320,
) -> str:
    """Assemble Perla's system prompt with USER.md profile, FTS5 memory recall, mentor context, and app persona."""
    parts = [_BASE_PERSONA_PROMPT]

    if memory_enabled:
        profile = read_user_profile_summary(memory=memory)
        if profile:
            parts.append(f"User Profile (USER.md): {profile}")
        if memory is not None and user_query:
            mem_ctx = memory.relevant_context(
                user_query,
                max_items=max_memory_items,
                max_chars=max_memory_chars,
            )
            if mem_ctx:
                parts.append(f"Relevant Personal Memory: {mem_ctx}")

    if mentor_context and mentor_context.strip():
        parts.append(f"Senior SWE Mentor Context: {mentor_context.strip()}")

    if mode_prefix:
        parts.append(f"Active Voice Mode Instruction: {mode_prefix.strip()}")
    elif auto_persona and app_name:
        persona = detect_app_persona(app_name)
        if persona is not None:
            parts.append(f"Active App Persona ({app_name}): {persona[1].strip()}")

    return "\n\n".join(parts)


class BrainSession:
    """Lightweight JSONL-backed sliding-window chat session saved under `~/.perla/sessions/`."""

    def __init__(
        self,
        *,
        sessions_dir: Optional[str | Path] = None,
        session_id: Optional[str] = None,
        max_history_turns: int = 12,
    ) -> None:
        if sessions_dir is None or str(sessions_dir).strip() == "~/.perla/sessions":
            self.sessions_dir = Path(DEFAULT_SESSIONS_DIR).expanduser()
        else:
            self.sessions_dir = Path(sessions_dir).expanduser()
        self.session_id = session_id or datetime.now().strftime("session-%Y%m%d-%H%M%S")
        self.max_history_turns = max(1, int(max_history_turns))
        self.session_path = self.sessions_dir / f"{self.session_id}.jsonl"
        self._lock = threading.Lock()
        self._history: list[dict[str, str]] = []
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.session_path.is_file():
            return
        try:
            loaded: list[dict[str, str]] = []
            for line in self.session_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                role = item.get("role")
                content = item.get("content")
                if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                    loaded.append({"role": role, "content": content})
            max_msgs = self.max_history_turns * 2
            self._history = loaded[-max_msgs:]
        except OSError:
            pass

    def _persist_locked(self) -> None:
        try:
            self.sessions_dir.mkdir(parents=True, exist_ok=True)
            ts = round(time.time(), 3)
            lines = [
                json.dumps({"ts": ts, "role": m["role"], "content": m["content"]}, ensure_ascii=False)
                for m in self._history
            ]
            tmp = self.session_path.with_name(f".{self.session_path.name}.tmp.{os.getpid()}")
            tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            os.replace(tmp, self.session_path)
        except OSError:
            pass

    def build_messages(self, system_prompt: str, user_text: str) -> list[dict[str, Any]]:
        """Return OpenAI `messages` list combining system prompt, sliding window, and new user message."""
        with self._lock:
            max_msgs = self.max_history_turns * 2
            window = [dict(m) for m in self._history[-max_msgs:]]
        msgs: list[dict[str, Any]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.extend(window)
        msgs.append({"role": "user", "content": user_text})
        return msgs

    def append_turn(self, user_text: str, assistant_text: str) -> None:
        """Append a completed user/assistant turn and trim to the configured sliding window."""
        u = (user_text or "").strip()
        a = (assistant_text or "").strip()
        if not u or not a:
            return
        with self._lock:
            self._history.append({"role": "user", "content": u})
            self._history.append({"role": "assistant", "content": a})
            max_msgs = self.max_history_turns * 2
            if len(self._history) > max_msgs:
                self._history = self._history[-max_msgs:]
            self._persist_locked()

    def clear(self) -> None:
        with self._lock:
            self._history.clear()
            self._persist_locked()

    @property
    def turn_count(self) -> int:
        with self._lock:
            return len(self._history) // 2
