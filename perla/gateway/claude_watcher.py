"""Claude Code native session JSONL transcript watcher (~/.claude/projects/**/*.jsonl)."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import deque
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_CLAUDE_PROJECTS_DIR = Path.home() / ".claude" / "projects"


def extract_claude_assistant_text(entry: dict[str, Any]) -> tuple[str, str]:
    """
    Extract `(dedupe_id, assistant_text)` from a single Claude Code JSONL record.

    Returns `("", "")` for non-assistant records, sidechains, thinking blocks, or tool_use-only records.
    """
    if not isinstance(entry, dict):
        return "", ""
    if entry.get("isSidechain") is True:
        return "", ""

    rec_type = str(entry.get("type") or "").lower()
    message = entry.get("message")
    msg_role = ""
    content: Any = None
    msg_id = ""

    if isinstance(message, dict):
        msg_role = str(message.get("role") or "").lower()
        content = message.get("content")
        msg_id = str(message.get("id") or "")
    else:
        msg_role = str(entry.get("role") or "").lower()
        content = entry.get("content")

    is_assistant = rec_type == "assistant" or msg_role == "assistant"
    if not is_assistant or rec_type in ("user", "system", "summary", "progress"):
        return "", ""

    texts: list[str] = []
    if isinstance(content, str):
        clean = content.strip()
        if clean:
            texts.append(clean)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                clean = block.strip()
                if clean:
                    texts.append(clean)
            elif isinstance(block, dict):
                btype = str(block.get("type") or "").lower()
                if btype == "text":
                    txt = str(block.get("text") or "").strip()
                    if txt:
                        texts.append(txt)

    if not texts:
        return "", ""

    combined = "\n".join(texts).strip()
    if not combined:
        return "", ""

    uuid_val = str(entry.get("uuid") or entry.get("id") or "")
    text_digest = hashlib.sha1(combined.encode("utf-8")).hexdigest()[:16]
    # Combine message/uuid identity with content hash so multi-block messages
    # (thinking first, text second) aren't dropped while duplicate replays are blocked.
    if msg_id:
        dedupe_id = f"msg:{msg_id}:{text_digest}"
    elif uuid_val:
        dedupe_id = f"uuid:{uuid_val}:{text_digest}"
    else:
        dedupe_id = f"hash:{text_digest}"
    return dedupe_id, combined


def extract_claude_user_prompt(entry: dict[str, Any]) -> str:
    """Return the raw human prompt text of a Claude Code `user` record (`""` for tool results/meta/sidechains)."""
    if not isinstance(entry, dict) or str(entry.get("type") or "").lower() != "user":
        return ""
    if entry.get("isSidechain") is True or entry.get("isMeta") is True:
        return ""
    message = entry.get("message")
    content = message.get("content") if isinstance(message, dict) else entry.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        texts = [
            str(block.get("text") or "").strip()
            for block in content
            if isinstance(block, dict) and str(block.get("type") or "").lower() == "text"
        ]
        return "\n".join(t for t in texts if t).strip()
    return ""


def is_claude_turn_end(entry: dict[str, Any]) -> bool:
    """True for records that close a Claude Code turn (final assistant text or `turn_duration` marker)."""
    if not isinstance(entry, dict):
        return False
    rec_type = str(entry.get("type") or "").lower()
    if rec_type == "system":
        return str(entry.get("subtype") or "") == "turn_duration"
    message = entry.get("message")
    if rec_type == "assistant" and isinstance(message, dict):
        return message.get("stop_reason") in ("end_turn", "stop_sequence")
    return False


class ClaudeTranscriptWatcher:
    """
    Tails `~/.claude/projects/**/*.jsonl` from EOF and emits new assistant replies cleanly
    without replaying pre-existing history or duplicating repeated lines.
    """

    def __init__(
        self,
        projects_dir: Optional[str | Path] = None,
        *,
        max_seen_ids: int = 1000,
        session_id: Optional[str] = None,
        new_sessions_only: bool = False,
    ) -> None:
        self.projects_dir = (
            Path(projects_dir).expanduser()
            if projects_dir is not None
            else DEFAULT_CLAUDE_PROJECTS_DIR
        )
        self._offsets: dict[Path, int] = {}
        self._seen_order: deque[str] = deque()
        self._seen_set: set[str] = set()
        self._max_seen = max(50, int(max_seen_ids))
        # Scope: a pinned `--resume <id>` session file, or (new_sessions_only) the first
        # top-level session file created after startup. Neither set = every session file.
        self.session_id = (session_id or "").strip() or None
        self.new_sessions_only = bool(new_sessions_only)
        self._locked_file: Optional[Path] = None
        self.seed_existing()
        self._preexisting: frozenset[Path] = frozenset(self._offsets)

    def seed_existing(self) -> None:
        """Record EOF offsets for all existing JSONL files so old conversation history is skipped."""
        if not self.projects_dir.is_dir():
            return
        try:
            for fp in self.projects_dir.rglob("*.jsonl"):
                if fp.is_file():
                    try:
                        self._offsets[fp] = fp.stat().st_size
                    except OSError:
                        pass
        except OSError:
            pass

    def _accepts(self, fp: Path) -> bool:
        """Return True if `fp` belongs to the session(s) this watcher is scoped to."""
        if self.session_id is None and not self.new_sessions_only:
            return True
        # Only top-level `<project>/<session>.jsonl` files; skip subagent transcripts
        if fp.parent.parent != self.projects_dir:
            return False
        if self.session_id is not None:
            return fp.stem == self.session_id
        if self._locked_file is not None:
            return fp == self._locked_file
        if fp in self._preexisting:
            return False
        self._locked_file = fp
        return True

    def _remember_seen(self, key: str) -> bool:
        """Return True if `key` is new (and record it), False if already seen."""
        if key in self._seen_set:
            return False
        self._seen_set.add(key)
        self._seen_order.append(key)
        while len(self._seen_order) > self._max_seen:
            evicted = self._seen_order.popleft()
            self._seen_set.discard(evicted)
        return True

    def poll(self) -> list[str]:
        """Check all project JSONL files for newly appended assistant text responses."""
        return [text for _fp, _entry, text in self.poll_records() if text]

    def poll_records(self) -> list[tuple[Path, dict[str, Any], str]]:
        """
        Return every newly appended `(session_file, record, assistant_text)` triple.

        `assistant_text` is `""` for non-assistant records and already-seen duplicates, so callers
        can track user turns / `turn_duration` markers per session while still getting deduped replies.
        """
        if not self.projects_dir.is_dir():
            return []

        results: list[tuple[Path, dict[str, Any], str]] = []
        try:
            candidates = list(self.projects_dir.rglob("*.jsonl"))
        except OSError:
            return []

        candidates = [fp for fp in candidates if self._accepts(fp)]
        candidates_set = {fp for fp in candidates if fp.is_file()}
        # Prune deleted session files so _offsets never grows unboundedly over long uptime
        for stale in [p for p in self._offsets if p not in candidates_set]:
            self._offsets.pop(stale, None)

        for fp in candidates:
            if fp not in candidates_set:
                continue
            try:
                size = fp.stat().st_size
            except OSError:
                continue

            # Brand-new session files created after startup start from byte 0
            pos = self._offsets.get(fp, 0)
            if size < pos:
                pos = 0
            if size <= pos:
                self._offsets[fp] = size
                continue

            try:
                with open(fp, "rb") as f:
                    f.seek(pos)
                    while True:
                        raw_line = f.readline()
                        if not raw_line:
                            break
                        if not raw_line.endswith(b"\n"):
                            # Partial write in progress — leave offset before this line for next poll
                            break
                        pos = f.tell()
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(entry, dict):
                            continue
                        dedupe_id, text = extract_claude_assistant_text(entry)
                        if not (text and dedupe_id and self._remember_seen(dedupe_id)):
                            text = ""
                        results.append((fp, entry, text))
                    self._offsets[fp] = pos
            except OSError as exc:
                logger.debug("Claude JSONL read error (%s): %s", fp, exc)

        return results
