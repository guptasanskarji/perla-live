"""Multi-Session Watcher & Prompt Router for `agy` and `claude` sessions.

Capabilities:
- Discovers recent `agy` (`~/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript.jsonl`)
  and `claude` (`~/.claude/projects/**/*.jsonl`, excluding internal `subagents/`) sessions without
  reading multi-MB transcripts into memory.
- Resolves sessions by 1-based list index, exact/prefix session ID, or case-insensitive title substring.
- Summarizes any session via bounded tail read (~64 KB) with automatic `redact_secrets()`.
- Watches a selected session in a single clean background daemon thread from EOF, reading only
  complete `\\n`-terminated JSONL lines and firing `on_update(session_info, summary)` on new replies.
- Routes prompts safely to the live `agy` PTY (when matching the active live conversation), headless
  `agy --conversation <id> --print`, or non-interactive `claude --resume <id> --print`, always
  enforcing `check_remote_safety(prompt)` when `remote=True` (Telegram).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import deque
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any, Callable, Optional

from perla.gateway.claude_watcher import (
    DEFAULT_CLAUDE_PROJECTS_DIR,
    extract_claude_assistant_text,
)
from perla.tts.text_cleaner import clean_for_speech, condense_for_speech
from perla.utils.logging_manager import log_event, redact_secrets
from perla.utils.subprocess_utils import win_no_window_kwargs

logger = logging.getLogger(__name__)

DEFAULT_AGY_BRAIN_DIR = Path.home() / ".gemini" / "antigravity-cli" / "brain"
DEFAULT_PINNED_SESSIONS_PATH = Path.home() / ".perla" / "pinned_sessions.json"
HEAD_READ_BYTES = 32 * 1024
TAIL_READ_BYTES = 64 * 1024
ACTIVE_RECENTLY_SECONDS = 600.0
_MAX_SEEN_IDS = 500

_PINNED_FILE_LOCKS_GUARD = threading.Lock()
_PINNED_FILE_LOCKS: dict[str, threading.RLock] = {}


def _get_pinned_file_lock(path: Path) -> threading.RLock:
    """Return a canonical process-wide RLock keyed by resolved pinned_sessions.json path."""
    try:
        key = str(Path(path).expanduser().resolve(strict=False))
    except OSError:
        key = str(Path(path).expanduser())
    with _PINNED_FILE_LOCKS_GUARD:
        lock = _PINNED_FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PINNED_FILE_LOCKS[key] = lock
        return lock


def _stat_mtime_ns(path: Path) -> Optional[int]:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _chmod_private(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _normalize_session_ref(text: str) -> str:
    """Normalize underscores, hyphens, and whitespace to single lowercase spaces."""
    return re.sub(r"[_\-\s]+", " ", (text or "").strip().lower()).strip()


def _compact_session_ref(text: str) -> str:
    """Collapse underscores, hyphens, and whitespace for compact fuzzy matching."""
    return re.sub(r"[_\-\s]+", "", (text or "").strip().lower())


def _is_agy_subagent(meta: Optional[dict[str, Any]]) -> bool:
    """Return True when `conversation_summaries.db` marks a session as a subagent."""
    if not meta:
        return False
    try:
        if int(meta.get("nesting_depth") or 0) > 0:
            return True
    except (TypeError, ValueError):
        pass
    if str(meta.get("parent_conversation_id") or "").strip():
        return True
    return False

_USER_REQUEST_BLOCK_RE = re.compile(
    r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>",
    re.DOTALL | re.IGNORECASE,
)
_ADDITIONAL_META_RE = re.compile(
    r"<ADDITIONAL_METADATA>.*?</ADDITIONAL_METADATA>",
    re.DOTALL | re.IGNORECASE,
)
_SYSTEM_MSG_TAG_RE = re.compile(
    r"<SYSTEM_MESSAGE>.*?</SYSTEM_MESSAGE>",
    re.DOTALL | re.IGNORECASE,
)
_VOICE_MODE_PREFIX_RE = re.compile(r"^\[Voice Mode:[^\]]*\]\s*", re.IGNORECASE)
_TELEGRAM_TAG_RE = re.compile(r"^\[Telegram\]\s*", re.IGNORECASE)
_SAFE_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_UUID_SESSION_ID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_MAX_CATEGORY_LEN = 24


def _is_valid_session_id(session_id: str) -> bool:
    if not isinstance(session_id, str) or not session_id or ".." in session_id:
        return False
    return bool(_SAFE_SESSION_ID_RE.fullmatch(session_id))


def normalize_category(category: Optional[str]) -> str:
    """Normalize a session category to a lowercase `[a-z0-9_-]` slug (max 24 chars, '' when unset)."""
    if not category:
        return ""
    raw = str(category).strip().lower()
    if not raw:
        return ""
    slug = re.sub(r"\s+", "-", raw)
    slug = re.sub(r"[^a-z0-9_-]+", "", slug)
    slug = slug.strip("-_")
    return slug[:_MAX_CATEGORY_LEN]


def format_resume_command(kind: str, session_id: str) -> str:
    """Return exact CLI open/resume command (`agy --resume <id>` or `claude --resume <id>`)."""
    sid = str(session_id or "").strip()
    if not _is_valid_session_id(sid):
        return ""
    clean_kind = str(kind or "").strip().lower()
    if clean_kind == "agy":
        return f"agy --resume {sid}"
    if clean_kind == "claude":
        return f"claude --resume {sid}"
    return ""

# Natural English & Hinglish command patterns
_LIST_PINNED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?"
        r"(?:(?:mere|my|all|show|list)\s+)?(?:pinned|important)\s+sessions?"
        r"(?:\s+(?:batao|bata\s+do|dikhao|list(?:\s+karo)?|show(?:\s+karo)?|kaun(?:\s*se|\s*sa)?\s+hai[n]?))?$",
        re.IGNORECASE,
    ),
)

_LIST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?"
        r"(?:sessions?\s+(?:batao|dikhao|list(?:\s+karo)?)|"
        r"(?:list|show)\s+(?:all\s+|my\s+|active\s+|recent\s+)?sessions?|"
        r"(?:active|recent|mere|my)\s+sessions?(?:\s+(?:batao|dikhao))?|"
        r"(?:kaun\s*sa|kaunsa|konsa|kaun\s*se|kaunse)\s+sessions?\s+chal\s+rah[ae](?:\s+hai[n]?)?|"
        r"(?:which|what)\s+sessions?\s+(?:is|are)\s+running)$",
        re.IGNORECASE,
    ),
)

_PIN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?remember\s+(?:the\s+)?session\s+(?P<ref>.+?)\s+(?:and|aur)\s+pin(?:\s+it|\s+karo|\s+kar\s+do)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?remember\s+(?:and|aur)\s+pin\s+(?:the\s+)?session\s+(?P<ref>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?pin\s+(?:the\s+)?session\s+(?P<ref>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?session\s+(?P<ref>.+?)\s+(?:ko\s+)?pin\s+(?:karo|kar\s+do)$",
        re.IGNORECASE,
    ),
)

_UNPIN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:unpin|remove\s+pinned)\s+(?:the\s+)?session\s+(?P<ref>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?session\s+(?P<ref>.+?)\s+(?:ko\s+)?unpin\s+(?:karo|kar\s+do)$",
        re.IGNORECASE,
    ),
)

_UNWATCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?"
        r"(?:unwatch(?:\s+the)?\s+session|"
        r"stop\s+watching(?:\s+the)?\s+session|"
        r"session\s+watch\s+(?:band|stop)\s+karo|"
        r"watch\s+session\s+(?:band|stop)\s+karo|"
        r"session\s+unwatch(?:\s+karo)?)$",
        re.IGNORECASE,
    ),
)

_UNWATCH_ALL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?"
        r"(?:unwatch\s+all(?:\s+sessions?)?|"
        r"stop\s+watching\s+all(?:\s+sessions?)?|"
        r"(?:sabhi|saare|all)\s+sessions?\s+(?:ko\s+)?(?:unwatch|watch\s+(?:band|stop))(?:\s+karo)?)$",
        re.IGNORECASE,
    ),
)

_UNWATCH_TARGETED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:unwatch|stop\s+watching)\s+(?:the\s+)?session\s+(?P<ref>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?session\s+(?P<ref>.+?)\s+(?:ko\s+)?unwatch(?:\s+karo|\s+kar\s+do)?$",
        re.IGNORECASE,
    ),
)

_LIST_WATCHED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?"
        r"(?:(?:list|show|mere|my|all)\s+)?watched\s+sessions?"
        r"(?:\s+(?:batao|bata\s+do|dikhao|list(?:\s+karo)?|show(?:\s+karo)?))?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?"
        r"(?:kaun\s*se|kaunse|kaun\s*sa|kaunsa|konsa)\s+sessions?\s+watch\s+ho\s+rah[ae](?:\s+hai[n]?)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:which|what)\s+sessions?\s+(?:is|are)\s+(?:being\s+)?watched$",
        re.IGNORECASE,
    ),
)

_WATCH_ADD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?watch\s+add\s+(?:session\s+)?(?P<ref>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?also\s+watch\s+(?:session\s+)?(?P<ref>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?session\s+(?P<ref>.+?)\s+(?:ko\s+)?bhi\s+watch\s+karo$",
        re.IGNORECASE,
    ),
)

_RELAY_EXPLICIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?relay\s+(?:session\s+)?(?P<src>.+?)\s+to\s+"
        r"(?:session\s+)?(?P<dst>[^:]+?)(?:\s*:\s*(?P<instr>.+))?$",
        re.IGNORECASE | re.DOTALL,
    ),
)

_RELAY_IMPLICIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:session\s+)?(?P<src>.+?)\s+ka\s+(?:prompt|output|reply)\s+"
        r"(?:session\s+)?(?P<dst>.+?)\s+(?:me|mein)\s+bhejo(?:\s*[:,-]\s*(?P<instr>.+))?$",
        re.IGNORECASE | re.DOTALL,
    ),
)

_AUTO_RESUME_CUE_RE = re.compile(
    r"\b(?:run\s+and\s+wait|auto[\s-]?resume)\b",
    re.IGNORECASE,
)

_AUTO_RESUME_PROMPT = (
    "The previous command hit print-timeout while a background task was still running. "
    "Please check progress, finish any remaining steps, and report the final status."
)

_SEND_WATCHED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?watched\s+session\s+(?:ko\s+)?(?:bolo|bol|bhejo|send\s+karo)\s*[:,-]?\s*(?P<prompt>.+)$",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?ask\s+watched\s+session\s*[:,-]?\s*(?P<prompt>.+)$",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?send\s+to\s+(?:watched\s+)?session\s*[:,-]?\s*(?P<prompt>.+)$",
        re.IGNORECASE | re.DOTALL,
    ),
)

_SEND_TARGETED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?session\s+(?P<ref>[^\s:]+(?:\s+[^\s:]+){0,3}?)\s+"
        r"(?:ko|se)\s+(?:bolo|bol|batao|bhejo|send\s+karo|poocho|pucho)\s*[:,-]?\s*(?P<prompt>.+)$",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:prompt|ask)\s+session\s+(?P<ref>#?\S+?)\s*:\s*(?P<prompt>.+)$",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:prompt|ask)\s+session\s+(?P<ref>#?\S+)\s+(?P<prompt>.+)$",
        re.IGNORECASE | re.DOTALL,
    ),
)

_WATCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?watch\s+session\s+(?P<ref>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?session\s+(?P<ref>.+?)\s+(?:ko\s+)?watch\s+karo$",
        re.IGNORECASE,
    ),
)

_STATUS_WATCHED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?"
        r"(?:(?:watched\s+)?session\s+(?:last\s+)?status|"
        r"(?:watched\s+)?session\s+ka\s+(?:last\s+)?status(?:\s+batao)?|"
        r"summarize\s+watched\s+session)$",
        re.IGNORECASE,
    ),
)

_STATUS_TARGETED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?session\s+(?:last\s+)?status\s+(?P<ref>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?session\s+(?P<ref>.+?)\s+(?:ka\s+)?(?:last\s+)?status(?:\s+batao)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?summarize\s+session\s+(?P<ref>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?session\s+(?P<ref>.+?)\s+(?:ko\s+)?summarize\s+karo$",
        re.IGNORECASE,
    ),
)

# Implicit session status (without leading "session"): only matches if `resolve_session(ref)` succeeds
_STATUS_IMPLICIT_REF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?(?P<ref>.+?)(?:\s+session)?\s+ka\s+(?:last\s+)?status(?:\s+batao|\s+bata\s+do)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?(?P<ref>.+?)(?:\s+session)?\s+"
        r"(?:me|mein)\s+(?:dekho|dekhna|check\s+karo|kya\s+chal\s+raha\s+hai|kya\s+hua)(?:\s+batao|\s+bata\s+do)?$",
        re.IGNORECASE,
    ),
)


# Implicit session prompt (e.g. "study me dekho explain CAP theorem"): only claims match if `ref` resolves
_SEND_IMPLICIT_REF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?(?P<ref>[^\s:]+(?:\s+[^\s:]+){0,2}?)(?:\s+session)?\s+"
        r"(?:me|mein)\s+(?:dekho|check\s+karo|poocho|pucho)\s*[:,-]?\s+(?P<prompt>.+)$",
        re.IGNORECASE | re.DOTALL,
    ),
)


@dataclass
class PinnedSession:
    """Persistent pinned session entry stored in `~/.perla/pinned_sessions.json`."""

    kind: str  # "agy" | "claude"
    session_id: str
    title: str = ""
    category: str = ""

    def __post_init__(self) -> None:
        clean_kind = str(self.kind or "agy").strip().lower()
        self.kind = clean_kind if clean_kind in ("agy", "claude") else "agy"
        self.session_id = str(self.session_id or "").strip()
        self.title = redact_secrets(str(self.title or "").strip())
        self.category = normalize_category(self.category)

    @property
    def resume_command(self) -> str:
        return format_resume_command(self.kind, self.session_id)

    def to_json_dict(self) -> dict[str, str]:
        out: dict[str, str] = {
            "kind": self.kind,
            "session_id": self.session_id,
            "title": self.title,
        }
        if self.category:
            out["category"] = self.category
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "session_id": self.session_id,
            "title": self.title,
            "category": self.category,
            "resume_command": self.resume_command,
        }


@dataclass
class SessionInfo:
    """Metadata describing a discovered `agy` or `claude` transcript session."""

    index: int
    kind: str  # "agy" | "claude"
    session_id: str
    title: str
    transcript_path: Path
    updated_epoch: float
    active_recently: bool
    pinned: bool = False
    category: str = ""

    @property
    def resume_command(self) -> str:
        return format_resume_command(self.kind, self.session_id)

    def to_dict(self, *, watched: bool = False, now: Optional[float] = None) -> dict[str, Any]:
        return {
            "index": self.index,
            "kind": self.kind,
            "session_id": self.session_id,
            "title": redact_secrets(self.title),
            "updated_epoch": round(float(self.updated_epoch), 3),
            "age": format_age(self.updated_epoch, now=now),
            "active_recently": bool(self.active_recently),
            "watched": bool(watched),
            "pinned": bool(self.pinned),
            "category": self.category,
            "resume_command": self.resume_command,
        }


@dataclass
class _WatchedSessionHandle:
    """Internal handle tracking one simultaneously watched session thread."""

    info: SessionInfo
    stop_event: threading.Event
    thread: threading.Thread
    last_summary: str = ""


def _sqlite_readonly_uri(db_path: Path | PurePath | str) -> str:
    """Build a cross-platform SQLite read-only URI (`?mode=ro`) safe on POSIX and Windows."""
    if isinstance(db_path, Path):
        return f"{db_path.resolve().as_uri()}?mode=ro"
    if isinstance(db_path, PurePath):
        if db_path.is_absolute():
            return f"{db_path.as_uri()}?mode=ro"
        quoted = urllib.parse.quote(db_path.as_posix(), safe="/:")
        return f"file:{quoted}?mode=ro"
    return f"{Path(str(db_path)).resolve().as_uri()}?mode=ro"


def _is_agy_print_timeout(returncode: int, stdout: str, stderr: str) -> bool:
    """Detect `agy --print` print-timeout exit code or stderr/short-stdout markers."""
    rc = int(returncode)
    if rc == 3:
        return True
    if rc == 0:
        return False
    err_low = (stderr or "").lower()
    out_str = (stdout or "").strip()
    short_out_low = out_str.lower() if len(out_str) <= 600 else ""
    combined = f"{err_low}\n{short_out_low}"
    return (
        "deadline_exceeded" in combined
        or "print_timeout" in combined
        or "print timeout" in combined
    )


def _terminate_process_tree(proc_p: subprocess.Popen[str]) -> None:
    """Terminate ``proc_p`` and any spawned child/grandchild processes cleanly."""
    if proc_p.poll() is not None:
        return

    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc_p.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
                check=False,
                **win_no_window_kwargs(),
            )
            proc_p.wait(timeout=1.5)
            return
        except Exception:
            try:
                proc_p.kill()
                proc_p.wait(timeout=1.0)
            except Exception:
                pass
            return

    if os.name == "posix":
        try:
            os.killpg(proc_p.pid, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            try:
                proc_p.terminate()
            except Exception:
                pass
        try:
            proc_p.wait(timeout=1.5)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc_p.pid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            try:
                proc_p.kill()
            except Exception:
                pass
        try:
            proc_p.wait(timeout=1.0)
        except Exception:
            pass
        return

    try:
        proc_p.terminate()
        proc_p.wait(timeout=1.5)
    except Exception:
        try:
            proc_p.kill()
            proc_p.wait(timeout=1.0)
        except Exception:
            pass


def _run_subprocess_cancellable(
    cmd: list[str],
    *,
    timeout: float,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[bool, bool, int, str, str]:
    """Run a CLI subprocess with optional cooperative cancellation.

    Returns `(timed_out, cancelled, returncode, stdout, stderr)`.
    """
    if cancel_event is None:
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
                **win_no_window_kwargs(),
            )
            return (False, False, proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip())
        except subprocess.TimeoutExpired:
            return (True, False, -1, "", "")

    if cancel_event.is_set():
        return (False, True, -1, "", "")

    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        **win_no_window_kwargs(),
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True

    proc_p = subprocess.Popen(cmd, **popen_kwargs)
    deadline = time.monotonic() + max(0.5, float(timeout))
    try:
        while True:
            if cancel_event.is_set():
                _terminate_process_tree(proc_p)
                return (False, True, -1, "", "")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _terminate_process_tree(proc_p)
                return (True, False, -1, "", "")
            try:
                out, err = proc_p.communicate(timeout=min(0.15, remaining))
                return (False, False, proc_p.returncode, (out or "").strip(), (err or "").strip())
            except subprocess.TimeoutExpired:
                continue
    finally:
        for stream in (proc_p.stdout, proc_p.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


@dataclass
class SessionCommandResult:
    """Result returned by `MultiSessionManager.handle()`."""

    matched: bool
    message: str = ""
    speak: bool = True
    action: str = ""
    spoken_summary: str = ""


def format_age(updated_epoch: float, *, now: Optional[float] = None) -> str:
    """Format an epoch timestamp as a concise relative age string."""
    if float(updated_epoch) <= 0.0:
        return "idle"
    ref_now = time.time() if now is None else float(now)
    delta = max(0.0, ref_now - float(updated_epoch))
    if delta < 45.0:
        return "just now"
    if delta < 3600.0:
        return f"{max(1, int(delta // 60))}m ago"
    if delta < 86400.0:
        return f"{max(1, int(delta // 3600))}h ago"
    return f"{max(1, int(delta // 86400))}d ago"


def _collapse_and_clip(text: str, max_len: int) -> str:
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    clean = redact_secrets(clean)
    if len(clean) <= max_len:
        return clean
    return clean[: max(1, max_len - 1)].rstrip() + "…"


def _format_structured_clip(text: str, max_len: int = 1200) -> str:
    """Preserve clean multi-line structured formatting for written Chat/Telegram/Study output."""
    raw = redact_secrets((text or "").replace("\r\n", "\n").replace("\r", "\n").strip())
    if not raw:
        return ""
    if "\n" not in raw:
        return _collapse_and_clip(raw, max_len)
    cleaned_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
    compact: list[str] = []
    prev_blank = False
    for ln in cleaned_lines:
        if not ln:
            if not prev_blank and compact:
                compact.append("")
            prev_blank = True
        else:
            compact.append(ln)
            prev_blank = False
    joined = "\n".join(compact).strip()
    if len(joined) <= max_len:
        return joined
    return joined[: max(1, max_len - 1)].rstrip() + "…"


def _clean_user_prompt_text(raw: str, *, max_len: int = 120) -> str:
    """Extract clean human prompt text from agy/claude user message wrappers."""
    text = (raw or "").strip()
    if not text:
        return ""
    m_req = _USER_REQUEST_BLOCK_RE.search(text)
    if m_req:
        text = m_req.group(1).strip()
    else:
        text = _ADDITIONAL_META_RE.sub("", text).strip()
        text = _SYSTEM_MSG_TAG_RE.sub("", text).strip()
    text = _VOICE_MODE_PREFIX_RE.sub("", text).strip()
    text = _TELEGRAM_TAG_RE.sub("", text).strip()
    return _collapse_and_clip(text, max_len)


def _extract_agy_user_text(entry: dict[str, Any]) -> str:
    if not isinstance(entry, dict):
        return ""
    rec_type = str(entry.get("type") or "").upper()
    role = str(entry.get("role") or "").lower()
    if rec_type == "USER_INPUT" or role == "user":
        content = entry.get("content")
        if isinstance(content, str):
            return _clean_user_prompt_text(content, max_len=200)
    return ""


def _extract_agy_assistant_text(entry: dict[str, Any]) -> tuple[str, str]:
    """Extract `(dedupe_id, text)` from an `agy` transcript.jsonl line."""
    if not isinstance(entry, dict):
        return "", ""
    rec_type = str(entry.get("type") or "").upper()
    role = str(entry.get("role") or "").lower()
    if rec_type != "PLANNER_RESPONSE" and role != "assistant":
        return "", ""
    raw = entry.get("content")
    if not isinstance(raw, str):
        return "", ""
    clean = raw.strip()
    if not clean:
        return "", ""
    digest = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:16]
    step_idx = entry.get("step_index")
    if step_idx is not None:
        return f"agy:{step_idx}:{digest}", clean
    return f"agy:{digest}", clean


def _extract_claude_user_text(entry: dict[str, Any]) -> str:
    """Extract user prompt text from a Claude Code JSONL record (ignoring tool_result/sidechain)."""
    if not isinstance(entry, dict):
        return ""
    if entry.get("isSidechain") is True or entry.get("isMeta") is True:
        return ""
    rec_type = str(entry.get("type") or "").lower()
    message = entry.get("message")
    msg_role = ""
    content: Any = None
    if isinstance(message, dict):
        msg_role = str(message.get("role") or "").lower()
        content = message.get("content")
    else:
        msg_role = str(entry.get("role") or "").lower()
        content = entry.get("content")

    if rec_type != "user" and msg_role != "user":
        return ""
    if rec_type in ("assistant", "system", "summary", "progress"):
        return ""

    parts: list[str] = []
    if isinstance(content, str):
        if content.strip():
            parts.append(content.strip())
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str) and block.strip():
                parts.append(block.strip())
            elif isinstance(block, dict):
                btype = str(block.get("type") or "").lower()
                if btype == "text":
                    txt = str(block.get("text") or "").strip()
                    if txt:
                        parts.append(txt)
    if not parts:
        return ""
    return _clean_user_prompt_text(" ".join(parts), max_len=200)


def _read_head_lines(path: Path, max_bytes: int = HEAD_READ_BYTES) -> list[str]:
    """Safely read at most `max_bytes` from the start of a JSONL file."""
    try:
        with open(path, "rb") as fh:
            chunk = fh.read(max(1024, int(max_bytes)))
    except OSError:
        return []
    if not chunk:
        return []
    return chunk.decode("utf-8", errors="replace").splitlines()


def _read_tail_lines(path: Path, max_bytes: int = TAIL_READ_BYTES) -> list[str]:
    """Safely seek to the last `max_bytes` of a file and return complete JSONL lines."""
    try:
        size = path.stat().st_size
        if size <= 0:
            return []
        start = max(0, size - max(1024, int(max_bytes)))
        with open(path, "rb") as fh:
            fh.seek(start)
            chunk = fh.read(max(1024, int(max_bytes)))
    except OSError:
        return []
    if not chunk:
        return []
    if start > 0:
        nl = chunk.find(b"\n")
        if nl != -1:
            chunk = chunk[nl + 1 :]
        else:
            # Single line larger than tail window — try decoding anyway
            pass
    return chunk.decode("utf-8", errors="replace").splitlines()


def _humanize_project_folder(fp: Path, cwd_hint: str = "") -> str:
    """Turn a Claude project path or encoded folder slug into a concise project label."""
    if cwd_hint:
        name = Path(cwd_hint).name.strip()
        if name:
            return name
    raw = fp.parent.name.strip()
    if not raw:
        return ""
    if raw.startswith("-"):
        # Claude encodes `/Users/user/projects/foo` as `-Users-user-projects-foo`
        trimmed = raw.lstrip("-")
        parts = [p for p in trimmed.split("-") if p]
        if len(parts) >= 2:
            # Prefer last two segments if the last one is very short, else last segment
            if len(parts[-1]) <= 3 and len(parts) >= 3:
                return f"{parts[-2]}-{parts[-1]}"
            return parts[-1]
        return trimmed
    return raw


def _resolve_cli_binary(binary: str) -> Optional[str]:
    found = shutil.which(binary)
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / binary
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


class MultiSessionManager:
    """Discover, summarize, watch, and route prompts across `agy` and `claude` sessions."""

    def __init__(
        self,
        agy_brain_dir: Optional[str | Path] = None,
        claude_projects_dir: Optional[str | Path] = None,
        on_update: Optional[Callable[[SessionInfo, str], None]] = None,
        live_agy_conversation_id: Optional[str] = None,
        live_agy_responder: Optional[Callable[..., tuple[bool, str]]] = None,
        poll_interval: float = 1.5,
        *,
        agy_binary: str = "agy",
        claude_binary: str = "claude",
        pinned_sessions_path: Optional[str | Path] = None,
        max_watched: int = 5,
    ) -> None:
        self.agy_brain_dir = (
            Path(agy_brain_dir).expanduser()
            if agy_brain_dir is not None
            else DEFAULT_AGY_BRAIN_DIR
        )
        self.claude_projects_dir = (
            Path(claude_projects_dir).expanduser()
            if claude_projects_dir is not None
            else DEFAULT_CLAUDE_PROJECTS_DIR
        )
        self.pinned_sessions_path = (
            Path(pinned_sessions_path).expanduser()
            if pinned_sessions_path is not None
            else DEFAULT_PINNED_SESSIONS_PATH
        )
        self.on_update = on_update
        self._live_agy_conversation_id: Optional[str] = (
            str(live_agy_conversation_id).strip() if live_agy_conversation_id else None
        )
        self._live_agy_responder = live_agy_responder
        self.poll_interval = max(0.05, float(poll_interval))
        self._agy_binary = str(agy_binary or "agy")
        self._claude_binary = str(claude_binary or "claude")
        self.max_watched: int = max(1, int(max_watched))

        self._lock = threading.RLock()
        self._watch_lifecycle_lock = threading.Lock()
        self._last_sessions: list[SessionInfo] = []
        self._watched_handles: dict[Path, _WatchedSessionHandle] = {}
        self._watched_session: Optional[SessionInfo] = None
        self._last_summary: str = ""
        self._watch_stop_event: Optional[threading.Event] = None
        self._watch_thread: Optional[threading.Thread] = None
        self._pinned_cache: list[dict[str, str]] = []
        self._pinned_mtime_ns: Optional[int] = None
        self._pinned_loaded: bool = False

    def _sync_primary_watch_fields_locked(self) -> None:
        """Keep legacy single-watch attributes synced to the most-recently-added watched handle."""
        if not self._watched_handles:
            self._watched_session = None
            self._watch_stop_event = None
            self._watch_thread = None
            return
        latest = list(self._watched_handles.values())[-1]
        self._watched_session = latest.info
        self._watch_stop_event = latest.stop_event
        self._watch_thread = latest.thread

    @property
    def live_agy_conversation_id(self) -> Optional[str]:
        with self._lock:
            return self._live_agy_conversation_id

    def set_live_agy_conversation_id(self, conversation_id: Optional[str]) -> None:
        with self._lock:
            self._live_agy_conversation_id = (
                str(conversation_id).strip() if conversation_id else None
            )

    @property
    def watched_sessions(self) -> list[SessionInfo]:
        with self._lock:
            return [h.info for h in self._watched_handles.values()]

    @property
    def watched_session(self) -> Optional[SessionInfo]:
        with self._lock:
            return self._watched_session

    @property
    def last_summary(self) -> str:
        with self._lock:
            return self._last_summary

    def _load_agy_summaries_meta(self) -> dict[str, dict[str, Any]]:
        """Read real `agy` session titles & subagent metadata strictly read-only from `conversation_summaries.db`."""
        db_path = self.agy_brain_dir.parent / "conversation_summaries.db"
        if not db_path.is_file():
            return {}
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(_sqlite_readonly_uri(db_path), uri=True, timeout=0.5)
            cur = conn.execute(
                "SELECT conversation_id, title, parent_conversation_id, nesting_depth, status "
                "FROM conversation_summaries"
            )
            meta: dict[str, dict[str, Any]] = {}
            for row in cur.fetchall():
                cid = str(row[0] or "").strip()
                if not cid:
                    continue
                try:
                    depth = int(row[3] or 0)
                except (TypeError, ValueError):
                    depth = 0
                meta[cid] = {
                    "title": str(row[1] or "").strip(),
                    "parent_conversation_id": str(row[2] or "").strip(),
                    "nesting_depth": depth,
                    "status": str(row[4] or "").strip(),
                }
            return meta
        except (sqlite3.Error, OSError, ValueError) as exc:
            logger.debug("conversation_summaries.db read-only lookup skipped: %s", exc)
            return {}
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _load_pinned_entries(self) -> list[dict[str, str]]:
        """Load pinned sessions from `pinned_sessions.json` with `mtime_ns` live reload & per-path lock."""
        path = self.pinned_sessions_path
        with _get_pinned_file_lock(path):
            cur_mtime = _stat_mtime_ns(path)
            if self._pinned_loaded and cur_mtime == self._pinned_mtime_ns:
                return [dict(e) for e in self._pinned_cache]
            if cur_mtime is None:
                self._pinned_cache = []
                self._pinned_mtime_ns = None
                self._pinned_loaded = True
                return []
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.debug("pinned_sessions.json load failed (%s): %s", path, exc)
                self._pinned_mtime_ns = cur_mtime
                self._pinned_loaded = True
                return [dict(e) for e in self._pinned_cache]

            items_raw = raw.get("pinned") if isinstance(raw, dict) else None
            entries: list[dict[str, str]] = []
            seen: set[tuple[str, str]] = set()
            if isinstance(items_raw, list):
                for item in items_raw:
                    if not isinstance(item, dict):
                        continue
                    sid = str(item.get("session_id") or "").strip()
                    if not sid:
                        continue
                    kind = str(item.get("kind") or "agy").strip().lower()
                    if kind not in ("agy", "claude"):
                        kind = "agy"
                    key = (kind, sid)
                    if key in seen:
                        continue
                    seen.add(key)
                    cat = normalize_category(item.get("category"))
                    entry_dict: dict[str, str] = {
                        "kind": kind,
                        "session_id": sid,
                        "title": redact_secrets(str(item.get("title") or "").strip()),
                    }
                    if cat:
                        entry_dict["category"] = cat
                    entries.append(entry_dict)
            self._pinned_cache = [dict(e) for e in entries]
            self._pinned_mtime_ns = cur_mtime
            self._pinned_loaded = True
            return entries

    def _save_pinned_entries(self, entries: list[dict[str, str]]) -> None:
        """Atomically persist `pinned_sessions.json` with `0600` permissions (caller holds per-path lock)."""
        path = self.pinned_sessions_path
        clean_entries: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for item in entries:
            sid = str(item.get("session_id") or "").strip()
            if not sid:
                continue
            kind = str(item.get("kind") or "agy").strip().lower()
            if kind not in ("agy", "claude"):
                kind = "agy"
            key = (kind, sid)
            if key in seen:
                continue
            seen.add(key)
            cat = normalize_category(item.get("category"))
            clean_item: dict[str, str] = {
                "kind": kind,
                "session_id": sid,
                "title": redact_secrets(str(item.get("title") or "").strip()),
            }
            if cat:
                clean_item["category"] = cat
            clean_entries.append(clean_item)
        payload = {"version": 1, "pinned": clean_entries}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _chmod_private(tmp)
        os.replace(tmp, path)
        _chmod_private(path)
        self._pinned_cache = [dict(e) for e in clean_entries]
        self._pinned_mtime_ns = _stat_mtime_ns(path)
        self._pinned_loaded = True

    def _synthetic_session_info_for_pinned(
        self,
        entry: dict[str, str],
        *,
        index: int = 0,
        agy_meta: Optional[dict[str, dict[str, Any]]] = None,
    ) -> SessionInfo:
        """Build a `SessionInfo` for a pinned session whose transcript has not been written yet (idle)."""
        kind = str(entry.get("kind") or "agy").strip().lower()
        if kind not in ("agy", "claude"):
            kind = "agy"
        sid = str(entry.get("session_id") or "").strip()
        cat = normalize_category(entry.get("category"))
        title = str(entry.get("title") or "").strip()
        if not title and kind == "agy" and agy_meta:
            title = str((agy_meta.get(sid) or {}).get("title") or "").strip()
        if not title:
            title = f"{kind}-{sid[:8]}"
        if kind == "agy":
            transcript_path = self.agy_brain_dir / sid / ".system_generated" / "logs" / "transcript.jsonl"
        else:
            transcript_path = self.claude_projects_dir / f"{sid}.jsonl"
        return SessionInfo(
            index=index,
            kind=kind,
            session_id=sid,
            title=redact_secrets(title),
            transcript_path=transcript_path,
            updated_epoch=0.0,
            active_recently=False,
            pinned=True,
            category=cat,
        )

    def get_pinned_by_category(self, category: str) -> Optional[PinnedSession]:
        """Look up the primary pinned session for `category` (exact category first, then title token fallback)."""
        cat = normalize_category(category)
        if not cat:
            return None
        entries = self._load_pinned_entries()
        # 1. Exact normalized category match
        for e in entries:
            if normalize_category(e.get("category")) == cat:
                return PinnedSession(
                    kind=e["kind"],
                    session_id=e["session_id"],
                    title=e.get("title", ""),
                    category=e.get("category", ""),
                )
        # 2. Fallback: pinned session whose normalized title equals or contains the normalized category token
        cat_norm = _normalize_session_ref(cat)
        for e in entries:
            title_norm = _normalize_session_ref(e.get("title", ""))
            if not title_norm:
                continue
            tokens = title_norm.split()
            if title_norm == cat_norm or cat_norm in tokens:
                return PinnedSession(
                    kind=e["kind"],
                    session_id=e["session_id"],
                    title=e.get("title", ""),
                    category=e.get("category", ""),
                )
        for e in entries:
            title_norm = _normalize_session_ref(e.get("title", ""))
            if title_norm and cat_norm in title_norm:
                return PinnedSession(
                    kind=e["kind"],
                    session_id=e["session_id"],
                    title=e.get("title", ""),
                    category=e.get("category", ""),
                )
        return None

    def list_category_sessions(self) -> dict[str, PinnedSession]:
        """Return a mapping of `category -> PinnedSession` for all category-pinned sessions."""
        entries = self._load_pinned_entries()
        out: dict[str, PinnedSession] = {}
        for e in entries:
            cat = normalize_category(e.get("category"))
            if cat and cat not in out:
                out[cat] = PinnedSession(
                    kind=e["kind"],
                    session_id=e["session_id"],
                    title=e.get("title", ""),
                    category=cat,
                )
        return out

    def _pinned_lookup_sets(self) -> tuple[set[tuple[str, str]], set[str], dict[str, dict[str, str]]]:
        entries = self._load_pinned_entries()
        keys = {(e["kind"], e["session_id"]) for e in entries}
        ids = {e["session_id"] for e in entries}
        by_id = {e["session_id"]: e for e in entries}
        return keys, ids, by_id

    @staticmethod
    def _is_pinned(
        kind: str,
        session_id: str,
        pinned_keys: set[tuple[str, str]],
        pinned_ids: set[str],
    ) -> bool:
        return (kind, session_id) in pinned_keys or session_id in pinned_ids

    def _extract_agy_title(self, path: Path, session_id: str, *, db_title: str = "") -> str:
        clean_db_title = (db_title or "").strip()
        if clean_db_title:
            return _collapse_and_clip(clean_db_title, 72)
        for line in _read_head_lines(path, HEAD_READ_BYTES):
            clean = line.strip()
            if not clean:
                continue
            try:
                entry = json.loads(clean)
            except json.JSONDecodeError:
                continue
            user_txt = _extract_agy_user_text(entry)
            if user_txt:
                return _collapse_and_clip(user_txt, 72)
        return f"agy-{session_id[:8]}"

    def _extract_claude_meta(self, path: Path) -> tuple[str, str]:
        """Return `(session_id, concise_title)` using a bounded head read."""
        session_id = path.stem
        cwd_hint = ""
        first_prompt = ""
        for line in _read_head_lines(path, HEAD_READ_BYTES):
            clean = line.strip()
            if not clean:
                continue
            try:
                entry = json.loads(clean)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue
            if entry.get("sessionId") and session_id == path.stem:
                sid = str(entry.get("sessionId") or "").strip()
                if sid and _is_valid_session_id(sid):
                    session_id = sid
            if not cwd_hint and entry.get("cwd"):
                cwd_hint = str(entry.get("cwd") or "").strip()
            if not first_prompt:
                prompt_txt = _extract_claude_user_text(entry)
                if prompt_txt:
                    first_prompt = prompt_txt
            if cwd_hint and first_prompt:
                break

        proj = _humanize_project_folder(path, cwd_hint=cwd_hint)
        if proj and first_prompt:
            title = f"{proj}: {_collapse_and_clip(first_prompt, 56)}"
        elif first_prompt:
            title = _collapse_and_clip(first_prompt, 72)
        elif proj:
            title = f"{proj} ({session_id[:8]})"
        else:
            title = f"claude-{session_id[:8]}"
        return session_id, redact_secrets(title)

    def _collect_candidates(
        self,
        *,
        agy_meta: Optional[dict[str, dict[str, Any]]] = None,
        include_subagents: bool = False,
    ) -> list[tuple[float, str, Path, str]]:
        """Gather `(mtime, kind, transcript_path, raw_id)` without reading file contents."""
        candidates: list[tuple[float, str, Path, str]] = []
        meta_map = self._load_agy_summaries_meta() if agy_meta is None else agy_meta

        # 1. Discover agy sessions (filter out subagent noise by default)
        if self.agy_brain_dir.is_dir():
            try:
                for child in self.agy_brain_dir.iterdir():
                    if not child.is_dir():
                        continue
                    if not include_subagents and _is_agy_subagent(meta_map.get(child.name)):
                        continue
                    transcript = child / ".system_generated" / "logs" / "transcript.jsonl"
                    try:
                        st = transcript.stat()
                    except OSError:
                        continue
                    if st.st_size <= 0:
                        continue
                    candidates.append((st.st_mtime, "agy", transcript, child.name))
            except OSError as exc:
                logger.debug("agy session scan failed: %s", exc)

        # 2. Discover claude sessions (prune internal `subagents/` folders for speed & signal)
        if self.claude_projects_dir.is_dir():
            try:
                for dirpath, dirnames, filenames in os.walk(self.claude_projects_dir):
                    dirnames[:] = [
                        d for d in dirnames if d != "subagents" and not d.startswith(".")
                    ]
                    cur = Path(dirpath)
                    for fname in filenames:
                        if not fname.endswith(".jsonl"):
                            continue
                        fp = cur / fname
                        try:
                            st = fp.stat()
                        except OSError:
                            continue
                        if st.st_size <= 0:
                            continue
                        candidates.append((st.st_mtime, "claude", fp, fp.stem))
            except OSError as exc:
                logger.debug("claude session scan failed: %s", exc)

        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates

    def _build_session_info(
        self,
        index: int,
        mtime: float,
        kind: str,
        path: Path,
        raw_id: str,
        *,
        now: float,
        agy_meta: dict[str, dict[str, Any]],
        pinned_keys: set[tuple[str, str]],
        pinned_ids: set[str],
        pinned_by_id: Optional[dict[str, dict[str, Any]]] = None,
    ) -> SessionInfo:
        if kind == "agy":
            session_id = raw_id
            db_title = str((agy_meta.get(session_id) or {}).get("title") or "").strip()
            title = self._extract_agy_title(path, session_id, db_title=db_title)
        else:
            session_id, title = self._extract_claude_meta(path)
        is_pinned = self._is_pinned(kind, session_id, pinned_keys, pinned_ids) or self._is_pinned(
            kind, raw_id, pinned_keys, pinned_ids
        )
        category = ""
        if is_pinned and pinned_by_id:
            pin_meta = pinned_by_id.get(session_id) or pinned_by_id.get(raw_id) or {}
            pin_title = str(pin_meta.get("title") or "").strip()
            if pin_title and pin_title.lower() not in (session_id.lower(), raw_id.lower()):
                title = pin_title
            category = normalize_category(pin_meta.get("category"))
        return SessionInfo(
            index=index,
            kind=kind,
            session_id=session_id,
            title=redact_secrets(title),
            transcript_path=path,
            updated_epoch=mtime,
            active_recently=(now - mtime) <= ACTIVE_RECENTLY_SECONDS,
            pinned=is_pinned,
            category=category,
        )

    def list_sessions(self, limit: int = 10, *, include_subagents: bool = False) -> list[SessionInfo]:
        """Discover recent `agy` and `claude` sessions (pinned first, then newest-first) with 1-based indexes."""
        cap = max(1, int(limit))
        now = time.time()
        agy_meta = self._load_agy_summaries_meta()
        pinned_keys, pinned_ids, pinned_by_id = self._pinned_lookup_sets()
        all_candidates = self._collect_candidates(
            agy_meta=agy_meta,
            include_subagents=include_subagents,
        )

        pinned_cands = [
            c for c in all_candidates if self._is_pinned(c[1], c[3], pinned_keys, pinned_ids)
        ]
        unpinned_cands = [
            c for c in all_candidates if not self._is_pinned(c[1], c[3], pinned_keys, pinned_ids)
        ]
        candidates = (pinned_cands + unpinned_cands)[:cap]

        sessions: list[SessionInfo] = [
            self._build_session_info(
                idx,
                mtime,
                kind,
                path,
                raw_id,
                now=now,
                agy_meta=agy_meta,
                pinned_keys=pinned_keys,
                pinned_ids=pinned_ids,
                pinned_by_id=pinned_by_id,
            )
            for idx, (mtime, kind, path, raw_id) in enumerate(candidates, start=1)
        ]
        # Include any brand-new idle pinned sessions whose transcript.jsonl is not on disk yet
        discovered_ids = {s.session_id for s in sessions}
        for entry in self._load_pinned_entries():
            sid = entry["session_id"]
            if sid not in discovered_ids and _is_valid_session_id(sid):
                sessions.append(
                    self._synthetic_session_info_for_pinned(
                        entry,
                        index=len(sessions) + 1,
                        agy_meta=agy_meta,
                    )
                )
                discovered_ids.add(sid)

        sessions.sort(key=lambda s: (0 if s.pinned else 1, -s.updated_epoch))
        sessions = sessions[:cap]
        for idx, s in enumerate(sessions, start=1):
            s.index = idx

        with self._lock:
            self._last_sessions = list(sessions)
        return sessions

    def list_pinned_sessions(self) -> list[SessionInfo]:
        """Return all discovered (and idle) pinned/important sessions sorted newest-first."""
        now = time.time()
        pinned_keys, pinned_ids, pinned_by_id = self._pinned_lookup_sets()
        if not pinned_ids:
            return []
        agy_meta = self._load_agy_summaries_meta()
        all_candidates = self._collect_candidates(agy_meta=agy_meta, include_subagents=False)

        matched: list[SessionInfo] = []
        seen_paths: set[Path] = set()
        seen_ids: set[str] = set()
        for mtime, kind, path, raw_id in all_candidates:
            if not self._is_pinned(kind, raw_id, pinned_keys, pinned_ids):
                continue
            info = self._build_session_info(
                len(matched) + 1,
                mtime,
                kind,
                path,
                raw_id,
                now=now,
                agy_meta=agy_meta,
                pinned_keys=pinned_keys,
                pinned_ids=pinned_ids,
                pinned_by_id=pinned_by_id,
            )
            info.pinned = True
            matched.append(info)
            seen_paths.add(path)
            seen_ids.add(info.session_id)

        # Fallback for Claude transcripts whose internal sessionId differs from filename stem
        if len(matched) < len(pinned_ids):
            for mtime, kind, path, raw_id in all_candidates:
                if kind != "claude" or path in seen_paths:
                    continue
                session_id, title = self._extract_claude_meta(path)
                if self._is_pinned(kind, session_id, pinned_keys, pinned_ids):
                    pin_meta = pinned_by_id.get(session_id) or {}
                    pin_title = str(pin_meta.get("title") or "").strip()
                    if pin_title and pin_title.lower() != session_id.lower():
                        title = pin_title
                    matched.append(
                        SessionInfo(
                            index=len(matched) + 1,
                            kind=kind,
                            session_id=session_id,
                            title=redact_secrets(title),
                            transcript_path=path,
                            updated_epoch=mtime,
                            active_recently=(now - mtime) <= ACTIVE_RECENTLY_SECONDS,
                            pinned=True,
                            category=normalize_category(pin_meta.get("category")),
                        )
                    )
                    seen_paths.add(path)
                    seen_ids.add(session_id)

        # Include idle pinned sessions whose transcript file has not been created yet
        for entry in self._load_pinned_entries():
            sid = entry["session_id"]
            if sid not in seen_ids and _is_valid_session_id(sid):
                matched.append(
                    self._synthetic_session_info_for_pinned(
                        entry,
                        index=len(matched) + 1,
                        agy_meta=agy_meta,
                    )
                )
                seen_ids.add(sid)

        matched.sort(key=lambda s: -s.updated_epoch)
        for idx, s in enumerate(matched, start=1):
            s.index = idx
        return matched

    @staticmethod
    def _match_session_exact_in_pool(pool: list[SessionInfo], clean: str) -> Optional[SessionInfo]:
        """Match exact/prefix session_id or exact (case/separator-insensitive) title in `pool`."""
        low = clean.lower()
        norm = _normalize_session_ref(clean)

        # 1. Exact session_id match
        for s in pool:
            if s.session_id.lower() == low:
                return s
        # 2. Prefix session_id match
        for s in pool:
            if s.session_id.lower().startswith(low):
                return s
        # 3. Exact case-insensitive title match
        for s in pool:
            if s.title.lower() == low:
                return s
        # 4. Exact normalized (space/underscore/hyphen-insensitive) title match
        if norm:
            for s in pool:
                if _normalize_session_ref(s.title) == norm:
                    return s
        return None

    @staticmethod
    def _match_session_fuzzy_in_pool(pool: list[SessionInfo], clean: str) -> Optional[SessionInfo]:
        """Match fuzzy substring or compact alphanumeric title in `pool`."""
        low = clean.lower()
        norm = _normalize_session_ref(clean)
        compact = _compact_session_ref(clean)

        # 5. Case-insensitive title substring match
        for s in pool:
            if low in s.title.lower():
                return s
        # 6. Normalized title substring match (e.g. "project alpha guide" -> "project_alpha_guide")
        if norm:
            for s in pool:
                if norm in _normalize_session_ref(s.title):
                    return s
        # 7. Compact alphanumeric match (e.g. "projectalpha" -> "project_alpha_guide")
        if len(compact) >= 3:
            for s in pool:
                if compact in _compact_session_ref(s.title):
                    return s
        return None

    @classmethod
    def _match_session_in_pool(cls, pool: list[SessionInfo], clean: str) -> Optional[SessionInfo]:
        exact = cls._match_session_exact_in_pool(pool, clean)
        if exact is not None:
            return exact
        return cls._match_session_fuzzy_in_pool(pool, clean)

    def _resolve_pinned_entry_to_info(
        self,
        entry: dict[str, str],
        *,
        pool: list[SessionInfo],
        agy_meta: Optional[dict[str, dict[str, Any]]] = None,
        all_candidates: Optional[list[tuple[float, str, Path, str]]] = None,
        pinned_keys: Optional[set[tuple[str, str]]] = None,
        pinned_ids: Optional[set[str]] = None,
        pinned_by_id: Optional[dict[str, dict[str, str]]] = None,
        now: Optional[float] = None,
    ) -> Optional[SessionInfo]:
        sid = str(entry.get("session_id") or "").strip()
        if not sid:
            return None
        for item in pool:
            if item.session_id == sid:
                return item
        eff_meta = self._load_agy_summaries_meta() if agy_meta is None else agy_meta
        eff_cands = (
            self._collect_candidates(agy_meta=eff_meta, include_subagents=False)
            if all_candidates is None
            else all_candidates
        )
        if pinned_keys is None or pinned_ids is None or pinned_by_id is None:
            pinned_keys, pinned_ids, pinned_by_id = self._pinned_lookup_sets()
        eff_now = time.time() if now is None else now
        for idx, (mtime, kind, path, raw_id) in enumerate(eff_cands, start=1):
            if raw_id == sid:
                return self._build_session_info(
                    idx,
                    mtime,
                    kind,
                    path,
                    raw_id,
                    now=eff_now,
                    agy_meta=eff_meta,
                    pinned_keys=pinned_keys,
                    pinned_ids=pinned_ids,
                    pinned_by_id=pinned_by_id,
                )
        if _is_valid_session_id(sid):
            return self._synthetic_session_info_for_pinned(
                entry,
                index=0,
                agy_meta=eff_meta,
            )
        return None

    def resolve_session(self, ref: str) -> Optional[SessionInfo]:
        """Match a session by 1-based index, exact/prefix ID, exact title, exact category, or fuzzy title."""
        clean = (ref or "").strip().strip("\"'.,!?")
        if clean.startswith("#"):
            clean = clean[1:].strip()
        if not clean:
            return None

        with self._lock:
            cached = list(self._last_sessions)

        # Numeric 1-based lookup: preserve cached numbering if available and file still exists (or idle pinned)
        if clean.isdigit():
            target_idx = int(clean)
            if 1 <= target_idx <= 500:
                for s in cached:
                    if s.index == target_idx and (s.transcript_path.is_file() or s.pinned):
                        return s
                fresh = self.list_sessions(limit=max(30, target_idx))
                for s in fresh:
                    if s.index == target_idx:
                        return s
            # Fall through to exact/prefix session_id & title lookup (e.g. all-digit UUID prefix)

        # Combine cached + fresh (up to 50, pinned first) deduplicated by transcript_path
        pool: list[SessionInfo] = []
        seen_paths: set[Path] = set()
        for item in cached + self.list_sessions(limit=50):
            if item.transcript_path not in seen_paths:
                seen_paths.add(item.transcript_path)
                pool.append(item)

        # 1. Exact/prefix session_id or exact title match in pool
        found_exact = self._match_session_exact_in_pool(pool, clean)
        if found_exact is not None:
            return found_exact

        # 2. Direct exact session_id lookup in pinned_sessions.json (works even with >50 sessions / idle pins)
        low = clean.lower()
        pinned_entries = self._load_pinned_entries()
        for entry in pinned_entries:
            if entry["session_id"].lower() == low:
                resolved_pin = self._resolve_pinned_entry_to_info(entry, pool=pool)
                if resolved_pin is not None:
                    return resolved_pin

        # 3. Exact normalized category match on pinned entries BEFORE fuzzy title-substring matching
        norm_cat = normalize_category(clean)
        if norm_cat:
            for entry in pinned_entries:
                if normalize_category(entry.get("category")) == norm_cat:
                    resolved_cat = self._resolve_pinned_entry_to_info(entry, pool=pool)
                    if resolved_cat is not None:
                        return resolved_cat

        # 4. Fuzzy title-substring / compact match in pool
        found_fuzzy = self._match_session_fuzzy_in_pool(pool, clean)
        if found_fuzzy is not None:
            return found_fuzzy

        # 5. Fallback: scan older agy/claude sessions using conversation_summaries.db & pinned titles
        norm = _normalize_session_ref(clean)
        compact = _compact_session_ref(clean)
        agy_meta = self._load_agy_summaries_meta()
        pinned_keys, pinned_ids, pinned_by_id = self._pinned_lookup_sets()
        all_candidates = self._collect_candidates(agy_meta=agy_meta, include_subagents=False)
        now = time.time()
        extra_pool: list[SessionInfo] = []
        for idx, (mtime, kind, path, raw_id) in enumerate(all_candidates, start=1):
            if path in seen_paths:
                continue
            pin_title = str((pinned_by_id.get(raw_id) or {}).get("title") or "").strip()
            pin_title_match = bool(
                pin_title
                and (
                    low in pin_title.lower()
                    or (norm and norm in _normalize_session_ref(pin_title))
                    or (len(compact) >= 3 and compact in _compact_session_ref(pin_title))
                )
            )
            if kind == "agy":
                db_title = str((agy_meta.get(raw_id) or {}).get("title") or "").strip()
                id_match = raw_id.lower() == low or raw_id.lower().startswith(low)
                title_match = bool(
                    pin_title_match
                    or (
                        db_title
                        and (
                            low in db_title.lower()
                            or (norm and norm in _normalize_session_ref(db_title))
                            or (len(compact) >= 3 and compact in _compact_session_ref(db_title))
                        )
                    )
                )
                if id_match or title_match:
                    extra_pool.append(
                        self._build_session_info(
                            idx,
                            mtime,
                            kind,
                            path,
                            raw_id,
                            now=now,
                            agy_meta=agy_meta,
                            pinned_keys=pinned_keys,
                            pinned_ids=pinned_ids,
                            pinned_by_id=pinned_by_id,
                        )
                    )
            elif raw_id.lower() == low or raw_id.lower().startswith(low) or pin_title_match:
                extra_pool.append(
                    self._build_session_info(
                        idx,
                        mtime,
                        kind,
                        path,
                        raw_id,
                        now=now,
                        agy_meta=agy_meta,
                        pinned_keys=pinned_keys,
                        pinned_ids=pinned_ids,
                        pinned_by_id=pinned_by_id,
                    )
                )
        if extra_pool:
            matched_extra = self._match_session_in_pool(extra_pool, clean)
            if matched_extra is not None:
                return matched_extra

        # 6. Final fallback: category title-token fallback (e.g. legacy pinned "perla-study" for "study")
        cat_pin = self.get_pinned_by_category(clean)
        if cat_pin is not None:
            return self._resolve_pinned_entry_to_info(
                cat_pin.to_json_dict(),
                pool=pool,
                agy_meta=agy_meta,
                all_candidates=all_candidates,
                pinned_keys=pinned_keys,
                pinned_ids=pinned_ids,
                pinned_by_id=pinned_by_id,
                now=now,
            )
        return None

    def _sync_watched_pin_state(
        self,
        *,
        kind: str,
        session_id: str,
        pinned: bool,
        category: str = "",
        cleared_category: str = "",
    ) -> None:
        with self._lock:
            for handle in self._watched_handles.values():
                if handle.info.session_id == session_id and handle.info.kind == kind:
                    handle.info.pinned = pinned
                    handle.info.category = category if pinned else ""
                elif cleared_category and handle.info.category == cleared_category:
                    handle.info.category = ""

    def pin_session_by_id(
        self,
        kind: str,
        session_id: str,
        title: str = "",
        *,
        category: Optional[str] = None,
    ) -> tuple[bool, str]:
        """Pin any valid `agy` or `claude` session_id directly (even if idle with no transcript yet)."""
        sid = str(session_id or "").strip()
        if not _is_valid_session_id(sid):
            return (False, f"Invalid session ID '{redact_secrets(sid)}'.")
        clean_kind = str(kind or "agy").strip().lower()
        if clean_kind not in ("agy", "claude"):
            return (False, f"Invalid session kind '{clean_kind}'. Expected 'agy' or 'claude'.")

        norm_cat: Optional[str] = None
        if category is not None:
            raw_cat = str(category).strip()
            norm_cat = normalize_category(raw_cat)
            if raw_cat and not norm_cat:
                return (
                    False,
                    f"Invalid category '{redact_secrets(raw_cat)}'. Letters, numbers, '-' ya '_' use karo.",
                )

        agy_meta = self._load_agy_summaries_meta() if clean_kind == "agy" else {}
        db_title = str((agy_meta.get(sid) or {}).get("title") or "").strip()

        with _get_pinned_file_lock(self.pinned_sessions_path):
            entries = self._load_pinned_entries()
            existing: Optional[dict[str, str]] = None
            for item in entries:
                if item["session_id"] == sid and item["kind"] == clean_kind:
                    existing = item
                    break
            if existing is None:
                for item in entries:
                    if item["session_id"] == sid:
                        existing = item
                        break

            clean_title = redact_secrets(
                str(title or "").strip()
                or db_title
                or (existing.get("title") if existing else "")
                or (f"perla-{norm_cat}" if norm_cat else f"{clean_kind}-{sid[:8]}")
            )

            if norm_cat:
                for item in entries:
                    if item is not existing and normalize_category(item.get("category")) == norm_cat:
                        item.pop("category", None)

            if existing is not None:
                existing["kind"] = clean_kind
                existing["title"] = clean_title
                if norm_cat is not None:
                    if norm_cat:
                        existing["category"] = norm_cat
                    else:
                        existing.pop("category", None)
                final_cat = normalize_category(existing.get("category"))
            else:
                new_entry: dict[str, str] = {
                    "kind": clean_kind,
                    "session_id": sid,
                    "title": clean_title,
                }
                if norm_cat:
                    new_entry["category"] = norm_cat
                entries.append(new_entry)
                final_cat = norm_cat or ""

            self._save_pinned_entries(entries)

        self._sync_watched_pin_state(
            kind=clean_kind,
            session_id=sid,
            pinned=True,
            category=final_cat,
            cleared_category=norm_cat or "",
        )
        log_event(
            "session_pinned",
            kind=clean_kind,
            session_id=sid[:16],
            category=final_cat,
        )
        resume_cmd = format_resume_command(clean_kind, sid)
        if final_cat:
            msg = f"★ Pinned [{clean_kind}] {clean_title} [{final_cat}]."
        else:
            msg = f"★ Pinned [{clean_kind}] {clean_title}."
        if resume_cmd:
            msg = f"{msg}\nOpen: {resume_cmd}"
        return (True, redact_secrets(msg))

    def pin_session(
        self,
        ref: str,
        *,
        category: Optional[str] = None,
        kind: str = "agy",
        title: str = "",
    ) -> tuple[bool, str]:
        """Resolve and persistently pin a session in `~/.perla/pinned_sessions.json` (with optional category)."""
        norm_cat: Optional[str] = None
        if category is not None:
            raw_cat = str(category).strip()
            norm_cat = normalize_category(raw_cat)
            if raw_cat and not norm_cat:
                return (
                    False,
                    f"Invalid category '{redact_secrets(raw_cat)}'. Letters, numbers, '-' ya '_' use karo.",
                )

        clean_ref = (ref or "").strip().strip("\"'.,!?")
        info = self.resolve_session(clean_ref)
        if info is None:
            # Support pinning a brand-new idle conversation ID (UUID, in conversation_summaries.db,
            # or a structured session ID containing a hyphen + digit; never bare numeric indexes)
            if _is_valid_session_id(clean_ref) and not clean_ref.isdigit():
                agy_meta = self._load_agy_summaries_meta()
                looks_like_structured_id = (
                    len(clean_ref) >= 8
                    and "-" in clean_ref
                    and any(ch.isdigit() for ch in clean_ref)
                )
                if (
                    _UUID_SESSION_ID_RE.fullmatch(clean_ref)
                    or clean_ref in agy_meta
                    or looks_like_structured_id
                ):
                    return self.pin_session_by_id(
                        kind,
                        clean_ref,
                        title=title,
                        category=category,
                    )
            safe_ref = redact_secrets(str(ref or ""))[:120]
            return (
                False,
                f"Session '{safe_ref}' nahi mila. 'sessions batao' bolkar available sessions dekho.",
            )

        with _get_pinned_file_lock(self.pinned_sessions_path):
            entries = self._load_pinned_entries()
            clean_title = redact_secrets(title.strip() if title.strip() else info.title)
            for existing in entries:
                if existing["session_id"] == info.session_id and existing["kind"] == info.kind:
                    changed = False
                    if existing.get("title") != clean_title:
                        existing["title"] = clean_title
                        changed = True
                    if norm_cat is not None:
                        if norm_cat:
                            for other in entries:
                                if (
                                    other is not existing
                                    and normalize_category(other.get("category")) == norm_cat
                                ):
                                    other.pop("category", None)
                                    changed = True
                            if normalize_category(existing.get("category")) != norm_cat:
                                existing["category"] = norm_cat
                                changed = True
                        else:
                            if existing.pop("category", None):
                                changed = True
                    if changed:
                        self._save_pinned_entries(entries)
                    final_cat = normalize_category(existing.get("category"))
                    info.pinned = True
                    info.category = final_cat
                    self._sync_watched_pin_state(
                        kind=info.kind,
                        session_id=info.session_id,
                        pinned=True,
                        category=final_cat,
                        cleared_category=norm_cat or "",
                    )
                    if norm_cat:
                        resume_cmd = format_resume_command(info.kind, info.session_id)
                        msg = f"★ Pinned [{info.kind}] {clean_title} [{final_cat}]."
                        if resume_cmd:
                            msg = f"{msg}\nOpen: {resume_cmd}"
                        log_event(
                            "session_pinned",
                            kind=info.kind,
                            session_id=info.session_id[:16],
                            category=final_cat,
                        )
                        return (True, redact_secrets(msg))
                    return (
                        True,
                        redact_secrets(f"★ Session [{info.kind}] {info.title} pehle se pinned hai."),
                    )

            if norm_cat:
                for other in entries:
                    if normalize_category(other.get("category")) == norm_cat:
                        other.pop("category", None)

            new_entry: dict[str, str] = {
                "kind": info.kind,
                "session_id": info.session_id,
                "title": clean_title,
            }
            if norm_cat:
                new_entry["category"] = norm_cat
            entries.append(new_entry)
            self._save_pinned_entries(entries)

        final_cat = norm_cat or ""
        info.pinned = True
        info.category = final_cat
        self._sync_watched_pin_state(
            kind=info.kind,
            session_id=info.session_id,
            pinned=True,
            category=final_cat,
            cleared_category=norm_cat or "",
        )
        log_event(
            "session_pinned",
            kind=info.kind,
            session_id=info.session_id[:16],
            category=final_cat,
        )
        if final_cat:
            resume_cmd = format_resume_command(info.kind, info.session_id)
            msg = f"★ Pinned [{info.kind}] {clean_title} [{final_cat}]."
            if resume_cmd:
                msg = f"{msg}\nOpen: {resume_cmd}"
            return (True, redact_secrets(msg))
        return (True, redact_secrets(f"★ Pinned [{info.kind}] {info.title}."))

    def set_session_category(self, ref: str, category: str) -> tuple[bool, str]:
        """Assign or update `category` on a session (pinning it if not already pinned)."""
        return self.pin_session(ref, category=category)

    def unpin_session(self, ref: str) -> tuple[bool, str]:
        """Unpin a session from `~/.perla/pinned_sessions.json` by ref, ID, or fuzzy title."""
        clean = (ref or "").strip().strip("\"'.,!?")
        if clean.startswith("#"):
            clean = clean[1:].strip()
        if not clean:
            return (False, "Unpin karne ke liye session name ya number batao.")

        resolved = self.resolve_session(clean)
        low = clean.lower()
        norm = _normalize_session_ref(clean)
        compact = _compact_session_ref(clean)

        with _get_pinned_file_lock(self.pinned_sessions_path):
            entries = self._load_pinned_entries()
            target_idx: Optional[int] = None

            if resolved is not None:
                for i, e in enumerate(entries):
                    if e["session_id"] == resolved.session_id and e["kind"] == resolved.kind:
                        target_idx = i
                        break
                if target_idx is None:
                    for i, e in enumerate(entries):
                        if e["session_id"] == resolved.session_id:
                            target_idx = i
                            break

            # Fallback: match directly against saved pinned entries (e.g. if transcript was deleted)
            if target_idx is None:
                for i, e in enumerate(entries):
                    sid = e["session_id"].lower()
                    ttl = e.get("title", "")
                    ecat = normalize_category(e.get("category"))
                    if (
                        sid == low
                        or sid.startswith(low)
                        or (ecat and ecat == normalize_category(clean))
                        or ttl.lower() == low
                        or (norm and _normalize_session_ref(ttl) == norm)
                        or low in ttl.lower()
                        or (norm and norm in _normalize_session_ref(ttl))
                        or (len(compact) >= 3 and compact in _compact_session_ref(ttl))
                    ):
                        target_idx = i
                        break

            if target_idx is None:
                if resolved is not None:
                    return (
                        False,
                        redact_secrets(f"Session [{resolved.kind}] {resolved.title} pinned nahi hai."),
                    )
                return (False, f"Pinned session '{ref}' nahi mila.")

            removed = entries.pop(target_idx)
            self._save_pinned_entries(entries)

        if resolved is not None:
            resolved.pinned = False
            resolved.category = ""
        with self._lock:
            for handle in self._watched_handles.values():
                if handle.info.session_id == removed["session_id"]:
                    handle.info.pinned = False
                    handle.info.category = ""
        log_event("session_unpinned", kind=removed["kind"], session_id=removed["session_id"][:16])
        label = removed.get("title") or removed["session_id"]
        return (True, redact_secrets(f"Unpinned [{removed['kind']}] {label}."))

    @staticmethod
    def _spoken_title(title: str) -> str:
        """Return a clean, redacted, UUID-free session title suitable for spoken summaries."""
        redacted = redact_secrets((title or "").strip())
        cleaned = condense_for_speech(redacted, mode="normal", max_sentences=1, max_chars=72)
        if not cleaned:
            cleaned = clean_for_speech(redacted)[:72].strip()
        return cleaned.rstrip(".!? ") or "session"

    @classmethod
    def _format_sessions_spoken_summary(
        cls,
        sessions: list[SessionInfo],
        *,
        pinned_only: bool = False,
    ) -> str:
        """Build an ultra-crisp spoken headline: count + top 2-3 titles only (no UUIDs/bullets)."""
        if not sessions:
            return (
                "Abhi koi pinned session nahi hai."
                if pinned_only
                else "Koi recent agy ya claude session nahi mila."
            )
        top_titles = [cls._spoken_title(s.title) for s in sessions[:3]]
        if len(top_titles) == 1:
            joined = top_titles[0]
        elif len(top_titles) == 2:
            joined = f"{top_titles[0]} aur {top_titles[1]}"
        else:
            joined = f"{top_titles[0]}, {top_titles[1]}, aur {top_titles[2]}"

        label = "pinned" if pinned_only else "recent"
        count = len(sessions)
        if count == 1:
            return redact_secrets(f"1 {label} session hai: {joined}.")
        if count <= 3:
            return redact_secrets(f"{count} {label} sessions hain: {joined}.")
        return redact_secrets(f"{count} {label} sessions hain. Top 3: {joined}.")

    def _summarize_session_detailed(
        self,
        ref_or_info: str | SessionInfo,
    ) -> tuple[bool, str, str]:
        """Return `(ok, written_structured_summary, crisp_spoken_summary)` using bounded ~64 KB tail read."""
        if isinstance(ref_or_info, SessionInfo):
            info: Optional[SessionInfo] = ref_or_info
        else:
            info = self.resolve_session(str(ref_or_info))
        if info is None:
            err = f"Session '{ref_or_info}' nahi mila. 'sessions batao' bolkar available sessions dekho."
            return (False, err, err)
        if not info.transcript_path.is_file():
            if info.pinned:
                cat_badge = f" [{info.category}]" if info.category else ""
                header = f"[{info.kind}] #{info.index} {redact_secrets(info.title)}{cat_badge} (idle)"
                summary = redact_secrets(
                    f"{header}\nStatus: No messages yet — ready for your first prompt."
                )
                spoken = redact_secrets(
                    f"{self._spoken_title(info.title)} ready hai, abhi tak koi message nahi hai."
                )
                return (True, summary, spoken)
            err = f"Session #{info.index} ka transcript file ab exist nahi karta."
            return (False, err, err)

        try:
            mtime = info.transcript_path.stat().st_mtime
        except OSError:
            mtime = info.updated_epoch

        lines = _read_tail_lines(info.transcript_path, TAIL_READ_BYTES)
        last_user = ""
        last_assistant = ""

        for raw_line in lines:
            clean = raw_line.strip()
            if not clean:
                continue
            try:
                entry = json.loads(clean)
            except json.JSONDecodeError:
                continue
            if info.kind == "agy":
                u = _extract_agy_user_text(entry)
                if u:
                    last_user = u
                _did, a = _extract_agy_assistant_text(entry)
                if a:
                    last_assistant = a
            else:
                u = _extract_claude_user_text(entry)
                if u:
                    last_user = u
                _did, a = extract_claude_assistant_text(entry)
                if a:
                    last_assistant = a

        now = time.time()
        age = format_age(mtime, now=now)
        is_active = (now - mtime) <= ACTIVE_RECENTLY_SECONDS
        state_word = "active" if is_active else "idle"

        header = f"[{info.kind}] #{info.index} {redact_secrets(info.title)} ({age})"
        body_lines = [header]
        if last_user:
            body_lines.append(f"Last prompt: {_collapse_and_clip(last_user, 160)}")
        if last_assistant:
            body_lines.append(f"Last reply: {_format_structured_clip(last_assistant, 1200)}")
        elif not last_user:
            body_lines.append("Status: No recent text messages found in tail.")
        else:
            body_lines.append("Last reply: (waiting for reply...)")

        summary = redact_secrets("\n".join(body_lines))

        spoken_title = self._spoken_title(info.title)
        if last_assistant:
            redacted_reply = redact_secrets(last_assistant)
            distilled = condense_for_speech(
                redacted_reply,
                mode="normal",
                max_sentences=2,
                max_chars=210,
            )
            if distilled:
                title_norm = _normalize_session_ref(spoken_title)
                distilled_norm = _normalize_session_ref(distilled)
                if title_norm and title_norm in distilled_norm:
                    spoken = condense_for_speech(
                        f"{spoken_title} {state_word} hai. {distilled}"
                        if len(distilled) <= 180 and distilled.count(".") <= 1
                        else distilled,
                        mode="normal",
                        max_sentences=2,
                        max_chars=260,
                    )
                else:
                    spoken = condense_for_speech(
                        f"{spoken_title} {state_word} hai: {distilled}",
                        mode="normal",
                        max_sentences=2,
                        max_chars=260,
                    )
            else:
                spoken = f"{spoken_title} {state_word} hai."
        elif last_user:
            spoken = f"{spoken_title} {state_word} hai aur abhi reply ka wait chal raha hai."
        else:
            spoken = f"{spoken_title} {state_word} hai, par koi recent message nahi mila."

        return (True, summary, redact_secrets(spoken))

    def summarize_session(self, ref_or_info: str | SessionInfo) -> tuple[bool, str]:
        """Return `(ok, concise_redacted_summary)` using a bounded ~64 KB tail read."""
        ok, summary, _spoken = self._summarize_session_detailed(ref_or_info)
        return (ok, summary)

    def _stop_handles(
        self,
        handles: list[_WatchedSessionHandle],
        timeout: float = 2.0,
    ) -> None:
        """Signal all given watcher handles concurrently and join their threads cleanly."""
        if not handles:
            return
        for handle in handles:
            handle.stop_event.set()
        deadline = time.monotonic() + max(0.1, float(timeout))
        cur = threading.current_thread()
        for handle in handles:
            if handle.thread.is_alive() and handle.thread is not cur:
                rem = max(0.05, deadline - time.monotonic())
                handle.thread.join(timeout=rem)

    def _stop_watcher_thread(self, timeout: float = 2.0) -> None:
        with self._lock:
            handles = list(self._watched_handles.values())
            self._watched_handles.clear()
            self._sync_primary_watch_fields_locked()
        self._stop_handles(handles, timeout=timeout)

    def _tail_loop(
        self,
        info: SessionInfo,
        initial_offset: int,
        stop_event: threading.Event,
    ) -> None:
        pos = max(0, int(initial_offset))
        seen_order: deque[str] = deque()
        seen_set: set[str] = set()

        def _remember(key: str) -> bool:
            if key in seen_set:
                return False
            seen_set.add(key)
            seen_order.append(key)
            while len(seen_order) > _MAX_SEEN_IDS:
                seen_set.discard(seen_order.popleft())
            return True

        while not stop_event.is_set():
            try:
                if info.transcript_path.is_file():
                    size = info.transcript_path.stat().st_size
                    if size < pos:
                        pos = 0
                    if size > pos:
                        new_replies: list[str] = []
                        with open(info.transcript_path, "rb") as fh:
                            fh.seek(pos)
                            while not stop_event.is_set():
                                raw_line = fh.readline()
                                if not raw_line:
                                    break
                                if not raw_line.endswith(b"\n"):
                                    # Partial write in progress — wait until `\n` terminates line
                                    break
                                pos = fh.tell()
                                line = raw_line.decode("utf-8", errors="replace").strip()
                                if not line:
                                    continue
                                try:
                                    entry = json.loads(line)
                                except json.JSONDecodeError:
                                    continue
                                if info.kind == "agy":
                                    dedupe_id, reply = _extract_agy_assistant_text(entry)
                                else:
                                    dedupe_id, reply = extract_claude_assistant_text(entry)
                                if reply and dedupe_id and _remember(dedupe_id):
                                    new_replies.append(reply)

                        for reply in new_replies:
                            if stop_event.is_set():
                                break
                            clipped = _collapse_and_clip(reply, 360)
                            update_text = redact_secrets(
                                f"[{info.kind}] #{info.index} {info.title} update:\n{clipped}"
                            )
                            now_ts = time.time()
                            with self._lock:
                                handle = self._watched_handles.get(info.transcript_path)
                                if (
                                    stop_event.is_set()
                                    or handle is None
                                    or handle.stop_event is not stop_event
                                ):
                                    break
                                info.updated_epoch = now_ts
                                info.active_recently = True
                                handle.last_summary = update_text
                                self._last_summary = update_text
                            cb = self.on_update
                            if cb is not None:
                                try:
                                    cb(info, update_text)
                                except Exception as exc:
                                    log_event(
                                        "session_watcher_callback_error",
                                        level="WARNING",
                                        error=redact_secrets(str(exc)),
                                    )
            except OSError as exc:
                logger.debug("Session watcher read error (%s): %s", info.transcript_path, exc)

            stop_event.wait(timeout=self.poll_interval)

    def _watch_session_detailed(
        self,
        ref: str,
        *,
        add: bool = False,
    ) -> tuple[bool, str, str]:
        """Resolve a session, start/switch (or add when `add=True`) a background tailer from EOF."""
        with self._watch_lifecycle_lock:
            info = self.resolve_session(ref)
            if info is None:
                err = f"Session '{ref}' nahi mila. 'sessions batao' bolkar list check karo."
                return (False, err, err)
            if not info.transcript_path.is_file():
                err = f"Session #{info.index} ka transcript file nahi mila."
                return (False, err, err)

            if add:
                with self._lock:
                    existing = self._watched_handles.get(info.transcript_path)
                    if existing is not None:
                        count = len(self._watched_handles)
                        msg_dup = redact_secrets(
                            f"Already watching [{existing.info.kind}] #{existing.info.index} "
                            f"({existing.info.title}) ({count}/{self.max_watched} watched)."
                        )
                        spoken_dup = redact_secrets(
                            f"{self._spoken_title(existing.info.title)} pehle se watch ho raha hai."
                        )
                        return (True, msg_dup, spoken_dup)
                    if len(self._watched_handles) >= self.max_watched:
                        err = (
                            f"Maximum {self.max_watched} sessions already being watched. "
                            "Pehle kisi session ko unwatch karo ('unwatch session <ref>' ya 'unwatch all')."
                        )
                        return (False, err, err)
            else:
                # Default single-watch switch: stop all previous watchers cleanly before starting new one
                self._stop_watcher_thread(timeout=2.0)

            try:
                initial_offset = info.transcript_path.stat().st_size
            except OSError:
                initial_offset = 0

            ok, summary, status_spoken = self._summarize_session_detailed(info)
            last_summary = summary if ok else ""

            stop_ev = threading.Event()
            thread = threading.Thread(
                target=self._tail_loop,
                args=(info, initial_offset, stop_ev),
                name=f"perla-session-watch-{info.kind}-{info.session_id[:8]}",
                daemon=True,
            )
            handle = _WatchedSessionHandle(
                info=info,
                stop_event=stop_ev,
                thread=thread,
                last_summary=last_summary,
            )
            with self._lock:
                self._watched_handles[info.transcript_path] = handle
                self._last_summary = last_summary
                self._sync_primary_watch_fields_locked()
                watched_count = len(self._watched_handles)
            thread.start()

            log_event(
                "session_watcher_started",
                kind=info.kind,
                session_id=info.session_id[:16],
                index=info.index,
                add=bool(add),
                watched_count=watched_count,
            )
            if add and watched_count > 1:
                msg = (
                    f"Watching [{info.kind}] #{info.index} ({redact_secrets(info.title)}) "
                    f"[{watched_count}/{self.max_watched} watched]."
                )
            else:
                msg = f"Watching [{info.kind}] #{info.index} ({redact_secrets(info.title)})."
            if last_summary:
                msg = f"{msg}\n{last_summary}"

            spoken_title = self._spoken_title(info.title)
            if ok and status_spoken:
                spoken_msg = condense_for_speech(
                    f"Ab {spoken_title} watch kar rahi hoon. {status_spoken}",
                    mode="normal",
                    max_sentences=2,
                    max_chars=260,
                )
            else:
                spoken_msg = f"Ab {spoken_title} watch kar rahi hoon."
            return (True, redact_secrets(msg), redact_secrets(spoken_msg))

    def watch_session(self, ref: str, *, add: bool = False) -> tuple[bool, str]:
        """Resolve a session, start/switch (or add when `add=True`) a background tailer from EOF."""
        ok, msg, _spoken = self._watch_session_detailed(ref, add=add)
        return (ok, msg)

    def _find_watched_handle_locked(self, clean_ref: str) -> Optional[_WatchedSessionHandle]:
        """Match a reference against currently watched handles (index, id, prefix, or title)."""
        if not self._watched_handles:
            return None
        trimmed = clean_ref.lstrip("#").strip()
        handles = list(self._watched_handles.values())
        if trimmed.isdigit():
            target_idx = int(trimmed)
            for h in handles:
                if h.info.index == target_idx:
                    return h
        matched_info = self._match_session_in_pool([h.info for h in handles], trimmed)
        if matched_info is not None:
            return self._watched_handles.get(matched_info.transcript_path)
        return None

    def unwatch_session(self, ref: Optional[str] = None) -> str:
        """Stop watching all sessions (`ref` is None or `'all'`) or a single watched session."""
        with self._watch_lifecycle_lock:
            clean_ref = (ref or "").strip().strip("\"'.,!?")
            if not clean_ref or clean_ref.lower() == "all":
                with self._lock:
                    handles = list(self._watched_handles.values())
                    self._watched_handles.clear()
                    self._last_summary = ""
                    self._sync_primary_watch_fields_locked()
                self._stop_handles(handles, timeout=2.0)
                if not handles:
                    return "Abhi koi session watch nahi ho raha hai."
                for h in handles:
                    log_event(
                        "session_watcher_stopped",
                        kind=h.info.kind,
                        session_id=h.info.session_id[:16],
                    )
                if len(handles) == 1:
                    prev = handles[0].info
                    return redact_secrets(
                        f"Stopped watching [{prev.kind}] #{prev.index} ({prev.title})."
                    )
                return redact_secrets(f"Stopped watching all {len(handles)} sessions.")

            with self._lock:
                target_handle = self._find_watched_handle_locked(clean_ref)
            if target_handle is None:
                resolved = self.resolve_session(clean_ref)
                if resolved is not None:
                    with self._lock:
                        target_handle = self._watched_handles.get(resolved.transcript_path)
                        if target_handle is None:
                            for h in self._watched_handles.values():
                                if (
                                    h.info.session_id == resolved.session_id
                                    and h.info.kind == resolved.kind
                                ):
                                    target_handle = h
                                    break
            if target_handle is None:
                return redact_secrets(f"Session '{ref}' abhi watch nahi ho raha hai.")

            with self._lock:
                removed = self._watched_handles.pop(target_handle.info.transcript_path, None)
                remaining_handles = list(self._watched_handles.values())
                self._last_summary = (
                    remaining_handles[-1].last_summary if remaining_handles else ""
                )
                self._sync_primary_watch_fields_locked()

            if removed is not None:
                self._stop_handles([removed], timeout=2.0)
                prev = removed.info
                log_event(
                    "session_watcher_stopped",
                    kind=prev.kind,
                    session_id=prev.session_id[:16],
                )
                rem_count = len(remaining_handles)
                if rem_count > 0:
                    return redact_secrets(
                        f"Stopped watching [{prev.kind}] #{prev.index} ({prev.title}). "
                        f"({rem_count} still watched)"
                    )
                return redact_secrets(
                    f"Stopped watching [{prev.kind}] #{prev.index} ({prev.title})."
                )
            return redact_secrets(f"Session '{ref}' abhi watch nahi ho raha hai.")

    def stop(self, timeout: float = 2.0) -> None:
        """Stop all running watcher threads cleanly with zero leaks."""
        with self._watch_lifecycle_lock:
            self._stop_watcher_thread(timeout=timeout)

    def _extract_latest_assistant_reply(self, info: SessionInfo, max_chars: int = 1800) -> str:
        """Extract the latest bounded, redacted assistant reply from a session's transcript tail."""
        if not info.transcript_path.is_file():
            return ""
        lines = _read_tail_lines(info.transcript_path, TAIL_READ_BYTES)
        last_assistant = ""
        for raw_line in lines:
            clean = raw_line.strip()
            if not clean:
                continue
            try:
                entry = json.loads(clean)
            except json.JSONDecodeError:
                continue
            if info.kind == "agy":
                _did, a = _extract_agy_assistant_text(entry)
            else:
                _did, a = extract_claude_assistant_text(entry)
            if a:
                last_assistant = a
        if not last_assistant:
            return ""
        return _format_structured_clip(last_assistant, max_len=max_chars)

    def relay_prompt(
        self,
        source_ref: str,
        target_ref: str,
        *,
        instruction: str = "",
        remote: bool = False,
        timeout: float = 90.0,
        auto_resume: bool = False,
        cancel_event: Optional[threading.Event] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> tuple[bool, str]:
        """Relay the latest redacted assistant output from `source_ref` into `target_ref`."""
        source = self.resolve_session(source_ref)
        if source is None:
            return (
                False,
                f"Source session '{source_ref}' nahi mila. 'sessions batao' bolkar list check karo.",
            )
        target = self.resolve_session(target_ref)
        if target is None:
            return (
                False,
                f"Target session '{target_ref}' nahi mila. 'sessions batao' bolkar list check karo.",
            )
        if source.transcript_path == target.transcript_path:
            return (False, "Source aur target session same hain; alag target session choose karo.")

        clean_instr = (instruction or "").strip()
        if remote and clean_instr:
            from perla.bridge.telegram import check_remote_safety

            safe_instr, block_reason = check_remote_safety(clean_instr)
            if not safe_instr:
                log_event(
                    "session_relay_remote_blocked",
                    level="WARNING",
                    reason=redact_secrets(block_reason),
                )
                return (False, block_reason)

        latest_reply = self._extract_latest_assistant_reply(source, max_chars=1800)
        if not latest_reply:
            return (
                False,
                redact_secrets(
                    f"Source session [{source.kind}] #{source.index} ({source.title}) "
                    "mein koi recent assistant reply nahi mila."
                ),
            )

        header = f"[Relayed from {source.kind} session '{redact_secrets(source.title)}']"
        if clean_instr:
            relayed = f"{header}\nInstruction: {redact_secrets(clean_instr)}\n\nContext:\n{latest_reply}"
        else:
            relayed = f"{header}\n{latest_reply}"
        relayed = redact_secrets(relayed)[:2400]

        if remote:
            from perla.bridge.telegram import check_remote_safety

            safe_relayed, block_reason = check_remote_safety(relayed)
            if not safe_relayed:
                log_event(
                    "session_relay_remote_blocked",
                    level="WARNING",
                    reason=redact_secrets(block_reason),
                )
                return (False, block_reason)

        if on_progress is not None:
            try:
                on_progress(
                    redact_secrets(
                        f"Relaying [{source.kind}] #{source.index} ({source.title}) -> "
                        f"[{target.kind}] #{target.index} ({target.title})..."
                    )
                )
            except Exception:
                pass

        return self.send_prompt(
            relayed,
            ref=target.session_id,
            remote=remote,
            timeout=timeout,
            auto_resume=auto_resume,
            cancel_event=cancel_event,
            on_progress=on_progress,
        )

    def send_prompt_to_session(
        self,
        session_id: str,
        prompt: str,
        *,
        remote: bool = False,
        timeout: float = 90.0,
        auto_resume: bool = False,
        max_resumes: int = 2,
        cancel_event: Optional[threading.Event] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> tuple[bool, str]:
        """Send a prompt directly to a target `session_id` (or session ref)."""
        return self.send_prompt(
            prompt,
            ref=session_id,
            remote=remote,
            timeout=timeout,
            auto_resume=auto_resume,
            max_resumes=max_resumes,
            cancel_event=cancel_event,
            on_progress=on_progress,
        )

    def send_prompt(
        self,
        prompt: str,
        ref: Optional[str] = None,
        *,
        remote: bool = False,
        timeout: float = 90.0,
        auto_resume: bool = False,
        max_resumes: int = 2,
        cancel_event: Optional[threading.Event] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> tuple[bool, str]:
        """Send a prompt to a target session (or the currently watched session).

        Enforces `check_remote_safety(prompt)` first whenever `remote=True`.
        Supports cooperative cancellation (`cancel_event`), progress callbacks (`on_progress`),
        and automatic resume on `agy --print` timeout when `auto_resume=True`.
        """
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return (False, "Prompt empty hai.")

        if cancel_event is not None and cancel_event.is_set():
            return (False, "Session prompt cancelled.")

        if remote:
            from perla.bridge.telegram import check_remote_safety

            safe, block_reason = check_remote_safety(clean_prompt)
            if not safe:
                log_event(
                    "session_prompt_remote_blocked",
                    level="WARNING",
                    reason=redact_secrets(block_reason),
                )
                return (False, block_reason)

        if ref is not None and str(ref).strip():
            target = self.resolve_session(str(ref))
            if target is None:
                return (
                    False,
                    f"Session '{ref}' nahi mila. 'sessions batao' bolkar list check karo.",
                )
        else:
            target = self.watched_session
            if target is None:
                return (
                    False,
                    "Abhi koi session watch nahi ho raha hai. Pehle 'watch session 1' bolo ya 'session 1 ko bolo ...' use karo.",
                )

        eff_timeout = max(5.0, float(timeout))

        # 1. Own live `agy` PTY session -> route via live responder
        if target.kind == "agy":
            with self._lock:
                live_id = self._live_agy_conversation_id
                live_fn = self._live_agy_responder
            if live_id and target.session_id == live_id and live_fn is not None:
                try:
                    if cancel_event is not None:
                        try:
                            ok, reply = live_fn(
                                clean_prompt,
                                timeout=eff_timeout,
                                cancel_event=cancel_event,
                            )
                        except TypeError:
                            try:
                                ok, reply = live_fn(clean_prompt, timeout=eff_timeout)
                            except TypeError:
                                try:
                                    ok, reply = live_fn(clean_prompt, eff_timeout)
                                except TypeError:
                                    ok, reply = live_fn(clean_prompt)
                    else:
                        try:
                            ok, reply = live_fn(clean_prompt, timeout=eff_timeout)
                        except TypeError:
                            try:
                                ok, reply = live_fn(clean_prompt, eff_timeout)
                            except TypeError:
                                ok, reply = live_fn(clean_prompt)
                    if cancel_event is not None and cancel_event.is_set():
                        return (False, "Session prompt cancelled.")
                    clean_reply = redact_secrets(str(reply or "").strip())
                    if ok and clean_reply:
                        return (True, clean_reply)
                    return (False, clean_reply or "Live agy session did not return a reply.")
                except Exception as exc:
                    return (False, redact_secrets(f"Live agy dispatch failed: {exc}"))

            # 2. Other `agy` session -> headless `agy --conversation <id> --output-format text ... --print=<prompt>`
            if not _is_valid_session_id(target.session_id):
                return (False, "Blocked invalid agy session_id.")
            agy_bin = _resolve_cli_binary(self._agy_binary)
            if not agy_bin:
                return (False, "agy CLI not found.")

            resumes_allowed = max(0, int(max_resumes)) if auto_resume else 0
            current_prompt = clean_prompt
            from perla.bridge.telegram import is_agy_failure_response

            for attempt in range(resumes_allowed + 1):
                if cancel_event is not None and cancel_event.is_set():
                    return (False, "Session prompt cancelled.")

                cmd = [
                    agy_bin,
                    "--conversation",
                    target.session_id,
                    "--output-format",
                    "text",
                    "--disable-slash-commands",
                    "--print-timeout",
                    f"{int(eff_timeout)}s",
                    f"--print={current_prompt}",
                ]
                try:
                    timed_out, cancelled, rc, stdout, stderr = _run_subprocess_cancellable(
                        cmd,
                        timeout=eff_timeout + 5.0,
                        cancel_event=cancel_event,
                    )
                except Exception as exc:
                    return (False, redact_secrets(f"agy session prompt failed: {exc}"))

                if cancelled:
                    return (False, "Session prompt cancelled.")

                hit_print_timeout = timed_out or _is_agy_print_timeout(rc, stdout, stderr)
                if hit_print_timeout:
                    if auto_resume and attempt < resumes_allowed:
                        if cancel_event is not None and cancel_event.is_set():
                            return (False, "Session prompt cancelled.")
                        resume_num = attempt + 1
                        log_event(
                            "session_prompt_auto_resume",
                            kind="agy",
                            session_id=target.session_id[:16],
                            attempt=resume_num,
                            max_resumes=resumes_allowed,
                        )
                        if on_progress is not None:
                            try:
                                on_progress(
                                    redact_secrets(
                                        f"Session [agy] #{target.index} ({target.title}) hit print-timeout — "
                                        f"auto-resuming ({resume_num}/{resumes_allowed})..."
                                    )
                                )
                            except Exception:
                                pass
                        current_prompt = _AUTO_RESUME_PROMPT
                        continue
                    if timed_out:
                        return (False, f"agy session #{target.index} timed out after {int(eff_timeout)}s.")
                    reason = redact_secrets(stderr or stdout or f"agy exited with code {rc}")
                    return (False, reason)

                if rc != 0:
                    reason = redact_secrets(stderr or stdout or f"agy exited with code {rc}")
                    return (False, reason)
                if not stdout or is_agy_failure_response(stdout):
                    return (False, redact_secrets(stdout or stderr or "agy returned empty/error response."))
                return (True, redact_secrets(stdout))

            return (False, f"agy session #{target.index} timed out after {resumes_allowed} auto-resumes.")

        # 3. `claude` session -> verified `claude --resume <id> --print --output-format text --disable-slash-commands`
        if not _is_valid_session_id(target.session_id):
            return (False, "Blocked invalid claude session_id.")
        claude_bin = _resolve_cli_binary(self._claude_binary)
        if not claude_bin:
            return (False, "claude CLI not found.")
        cmd = [
            claude_bin,
            "--resume",
            target.session_id,
            "--print",
            "--output-format",
            "text",
            "--disable-slash-commands",
            "--",
            clean_prompt,
        ]
        try:
            timed_out, cancelled, rc, stdout, stderr = _run_subprocess_cancellable(
                cmd,
                timeout=eff_timeout + 5.0,
                cancel_event=cancel_event,
            )
        except Exception as exc:
            return (False, redact_secrets(f"claude session prompt failed: {exc}"))

        if cancelled:
            return (False, "Session prompt cancelled.")
        if timed_out:
            return (False, f"claude session #{target.index} timed out after {int(eff_timeout)}s.")
        if rc != 0:
            reason = redact_secrets(stderr or stdout or f"claude exited with code {rc}")
            return (False, reason)
        if not stdout:
            return (False, redact_secrets(stderr or "claude returned an empty response."))
        return (True, redact_secrets(stdout))

    def get_state(self, limit: int = 10) -> dict[str, Any]:
        """Return Dashboard-friendly redacted snapshot of sessions and active watchers."""
        now = time.time()
        sessions = self.list_sessions(limit=limit)
        watched_list = self.watched_sessions
        watched_paths = {w.transcript_path for w in watched_list}
        sessions_by_path: dict[Path, dict[str, Any]] = {}
        sessions_out: list[dict[str, Any]] = []
        for s in sessions:
            is_w = s.transcript_path in watched_paths
            item = s.to_dict(watched=is_w, now=now)
            sessions_out.append(item)
            sessions_by_path[s.transcript_path] = item

        pinned_keys, pinned_ids, _ = self._pinned_lookup_sets()
        watched_dicts: list[dict[str, Any]] = []
        for w in watched_list:
            existing_item = sessions_by_path.get(w.transcript_path)
            if existing_item is not None:
                watched_dicts.append(existing_item)
            else:
                w.pinned = self._is_pinned(w.kind, w.session_id, pinned_keys, pinned_ids)
                watched_dicts.append(w.to_dict(watched=True, now=now))

        watched_dict: Optional[dict[str, Any]] = watched_dicts[-1] if watched_dicts else None
        return {
            "count": len(sessions_out),
            "pinned_count": sum(1 for item in sessions_out if item.get("pinned")),
            "sessions": sessions_out,
            "watched": watched_dict,
            "watched_sessions": watched_dicts,
            "watched_count": len(watched_dicts),
            "max_watched": self.max_watched,
            "last_summary": redact_secrets(self.last_summary),
        }

    def _format_sessions_list_from(self, sessions: list[SessionInfo]) -> str:
        """Format an already-discovered session list into a clean numbered text block."""
        now = time.time()
        if not sessions:
            return "Koi recent agy ya claude session nahi mila."
        watched_paths = {w.transcript_path for w in self.watched_sessions}
        lines = [f"Recent sessions ({len(sessions)}):"]
        for s in sessions:
            star = "★ " if s.pinned else ""
            cat_badge = f" [{s.category}]" if s.category else ""
            mark = " [watching]" if s.transcript_path in watched_paths else ""
            active = " • active" if s.active_recently else ""
            age = format_age(s.updated_epoch, now=now)
            line = (
                f"{s.index}. {star}[{s.kind}] {redact_secrets(s.title)}{cat_badge} ({age}{active}){mark}"
            )
            if s.pinned:
                resume_cmd = format_resume_command(s.kind, s.session_id)
                if resume_cmd:
                    line = f"{line}\n   Open: {resume_cmd}"
            lines.append(line)
        return redact_secrets("\n".join(lines))

    def format_sessions_list(self, limit: int = 10) -> str:
        """Build a concise numbered list of recent `agy` and `claude` sessions (marking pinned with `★`)."""
        return self._format_sessions_list_from(self.list_sessions(limit=limit))

    def _format_pinned_list_from(self, pinned: list[SessionInfo]) -> str:
        """Format an already-discovered pinned session list into a clean numbered text block."""
        now = time.time()
        if not pinned:
            return (
                "Abhi koi pinned/important session nahi hai. "
                "'pin session <name>' bolkar kisi bhi session ko pin karo."
            )
        watched_paths = {w.transcript_path for w in self.watched_sessions}
        lines = [f"Pinned / Important sessions ({len(pinned)}):"]
        for s in pinned:
            cat_badge = f" [{s.category}]" if s.category else ""
            mark = " [watching]" if s.transcript_path in watched_paths else ""
            active = " • active" if s.active_recently else ""
            age = format_age(s.updated_epoch, now=now)
            line = (
                f"{s.index}. ★ [{s.kind}] {redact_secrets(s.title)}{cat_badge} ({age}{active}){mark}"
            )
            resume_cmd = format_resume_command(s.kind, s.session_id)
            if resume_cmd:
                line = f"{line}\n   Open: {resume_cmd}"
            lines.append(line)
        return redact_secrets("\n".join(lines))

    def format_pinned_sessions_list(self) -> str:
        """Build a concise numbered list of pinned / important sessions."""
        return self._format_pinned_list_from(self.list_pinned_sessions())

    def format_watched_sessions_list(self) -> str:
        """Build a concise numbered list of all currently watched sessions."""
        watched = self.watched_sessions
        if not watched:
            return "Abhi koi session watch nahi ho raha hai."
        now = time.time()
        lines = [f"Watched sessions ({len(watched)}/{self.max_watched}):"]
        for idx, s in enumerate(watched, start=1):
            star = "★ " if s.pinned else ""
            age = format_age(s.updated_epoch, now=now)
            lines.append(
                f"{idx}. {star}[{s.kind}] #{s.index} {redact_secrets(s.title)} ({age})"
            )
        return redact_secrets("\n".join(lines))

    def handle(
        self,
        text: str,
        *,
        source: str = "voice",
        auto_resume: bool = False,
        cancel_event: Optional[threading.Event] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> SessionCommandResult:
        """Parse & execute natural English and Hinglish session watcher/router commands."""
        raw = (text or "").strip()
        if not raw:
            return SessionCommandResult(matched=False)
        clean = raw.strip(" .,!?")
        is_remote = str(source or "").lower() == "telegram"

        # 1a. List watched sessions
        for pat in _LIST_WATCHED_PATTERNS:
            if pat.match(clean):
                watched = self.watched_sessions
                spoken = (
                    "Abhi koi session watch nahi ho raha hai."
                    if not watched
                    else redact_secrets(
                        f"{len(watched)} session(s) watch ho rahe hain: "
                        + ", ".join(self._spoken_title(s.title) for s in watched[:3])
                        + "."
                    )
                )
                return SessionCommandResult(
                    matched=True,
                    message=self.format_watched_sessions_list(),
                    speak=True,
                    action="list_watched",
                    spoken_summary=spoken,
                )

        # 1b. List pinned / important sessions
        for pat in _LIST_PINNED_PATTERNS:
            if pat.match(clean):
                pinned = self.list_pinned_sessions()
                return SessionCommandResult(
                    matched=True,
                    message=self._format_pinned_list_from(pinned),
                    speak=True,
                    action="list_pinned",
                    spoken_summary=self._format_sessions_spoken_summary(pinned, pinned_only=True),
                )

        # 1c. List sessions
        for pat in _LIST_PATTERNS:
            if pat.match(clean):
                sessions = self.list_sessions(limit=10)
                return SessionCommandResult(
                    matched=True,
                    message=self._format_sessions_list_from(sessions),
                    speak=True,
                    action="list",
                    spoken_summary=self._format_sessions_spoken_summary(sessions, pinned_only=False),
                )

        # 1d. Pin session
        for pat in _PIN_PATTERNS:
            m = pat.match(clean)
            if m:
                ref = (m.group("ref") or "").strip()
                ok, msg = self.pin_session(ref)
                return SessionCommandResult(
                    matched=True,
                    message=msg,
                    speak=True,
                    action="pin" if ok else "pin_error",
                )

        # 1e. Unpin session
        for pat in _UNPIN_PATTERNS:
            m = pat.match(clean)
            if m:
                ref = (m.group("ref") or "").strip()
                ok, msg = self.unpin_session(ref)
                return SessionCommandResult(
                    matched=True,
                    message=msg,
                    speak=True,
                    action="unpin" if ok else "unpin_error",
                )

        # 2a. Unwatch all sessions
        for pat in _UNWATCH_ALL_PATTERNS:
            if pat.match(clean):
                return SessionCommandResult(
                    matched=True,
                    message=self.unwatch_session("all"),
                    speak=True,
                    action="unwatch",
                )

        # 2b. Unwatch session (generic / all)
        for pat in _UNWATCH_PATTERNS:
            if pat.match(clean):
                return SessionCommandResult(
                    matched=True,
                    message=self.unwatch_session(None),
                    speak=True,
                    action="unwatch",
                )

        # 2c. Unwatch specific watched session
        for pat in _UNWATCH_TARGETED_PATTERNS:
            m = pat.match(clean)
            if m:
                ref = (m.group("ref") or "").strip()
                return SessionCommandResult(
                    matched=True,
                    message=self.unwatch_session(ref),
                    speak=True,
                    action="unwatch",
                )

        # 2d. Direct session-to-session relay (explicit "relay ..." keyword)
        for pat in _RELAY_EXPLICIT_PATTERNS:
            m = pat.match(raw)
            if m:
                src = (m.group("src") or "").strip().strip(" .,!?")
                dst = (m.group("dst") or "").strip().strip(" .,!?")
                instr = (m.group("instr") or "").strip()
                eff_resume = bool(auto_resume or _AUTO_RESUME_CUE_RE.search(instr))
                ok, reply = self.relay_prompt(
                    src,
                    dst,
                    instruction=instr,
                    remote=is_remote,
                    auto_resume=eff_resume,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                )
                return SessionCommandResult(
                    matched=True,
                    message=reply,
                    speak=True,
                    action="relay" if ok else "relay_error",
                    spoken_summary=condense_for_speech(reply, mode="normal") if ok else "",
                )

        # 2e. Implicit Hinglish relay ("<src> ka prompt <dst> me bhejo"): only claims match if BOTH resolve!
        for pat in _RELAY_IMPLICIT_PATTERNS:
            m = pat.match(raw)
            if m:
                src = (m.group("src") or "").strip().strip(" .,!?")
                dst = (m.group("dst") or "").strip().strip(" .,!?")
                instr = (m.group("instr") or "").strip()
                if self.resolve_session(src) is not None and self.resolve_session(dst) is not None:
                    eff_resume = bool(auto_resume or _AUTO_RESUME_CUE_RE.search(instr))
                    ok, reply = self.relay_prompt(
                        src,
                        dst,
                        instruction=instr,
                        remote=is_remote,
                        auto_resume=eff_resume,
                        cancel_event=cancel_event,
                        on_progress=on_progress,
                    )
                    return SessionCommandResult(
                        matched=True,
                        message=reply,
                        speak=True,
                        action="relay" if ok else "relay_error",
                        spoken_summary=condense_for_speech(reply, mode="normal") if ok else "",
                    )

        # 3. Send prompt to watched session
        for pat in _SEND_WATCHED_PATTERNS:
            m = pat.match(raw)
            if m:
                prompt = (m.group("prompt") or "").strip()
                eff_resume = bool(auto_resume or _AUTO_RESUME_CUE_RE.search(prompt))
                # Handle "send to session 2: <prompt>" or "send to session #2: <prompt>"
                m_target = re.match(r"^(#?\d+)\s*:\s*(.+)$", prompt, re.DOTALL)
                if m_target:
                    ok, reply = self.send_prompt(
                        m_target.group(2).strip(),
                        ref=m_target.group(1),
                        remote=is_remote,
                        auto_resume=eff_resume,
                        cancel_event=cancel_event,
                        on_progress=on_progress,
                    )
                else:
                    ok, reply = self.send_prompt(
                        prompt,
                        ref=None,
                        remote=is_remote,
                        auto_resume=eff_resume,
                        cancel_event=cancel_event,
                        on_progress=on_progress,
                    )
                return SessionCommandResult(
                    matched=True,
                    message=reply,
                    speak=True,
                    action="send_prompt" if ok else "send_prompt_error",
                    spoken_summary=condense_for_speech(reply, mode="normal") if ok else "",
                )

        # 4. Send prompt to targeted session
        for pat in _SEND_TARGETED_PATTERNS:
            m = pat.match(raw)
            if m:
                ref = (m.group("ref") or "").strip()
                prompt = (m.group("prompt") or "").strip()
                eff_resume = bool(auto_resume or _AUTO_RESUME_CUE_RE.search(prompt))
                ok, reply = self.send_prompt(
                    prompt,
                    ref=ref,
                    remote=is_remote,
                    auto_resume=eff_resume,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                )
                return SessionCommandResult(
                    matched=True,
                    message=reply,
                    speak=True,
                    action="send_prompt" if ok else "send_prompt_error",
                    spoken_summary=condense_for_speech(reply, mode="normal") if ok else "",
                )

        # 5a. Add session to multi-watch
        for pat in _WATCH_ADD_PATTERNS:
            m = pat.match(clean)
            if m:
                ref = (m.group("ref") or "").strip()
                ok, msg, spoken = self._watch_session_detailed(ref, add=True)
                return SessionCommandResult(
                    matched=True,
                    message=msg,
                    speak=True,
                    action="watch_add" if ok else "watch_error",
                    spoken_summary=spoken,
                )

        # 5b. Watch session (single-watch switch)
        for pat in _WATCH_PATTERNS:
            m = pat.match(clean)
            if m:
                ref = (m.group("ref") or "").strip()
                ok, msg, spoken = self._watch_session_detailed(ref, add=False)
                return SessionCommandResult(
                    matched=True,
                    message=msg,
                    speak=True,
                    action="watch" if ok else "watch_error",
                    spoken_summary=spoken,
                )

        # 6. Watched session status
        for pat in _STATUS_WATCHED_PATTERNS:
            if pat.match(clean):
                watched = self.watched_session
                if watched is None:
                    msg = (
                        "Abhi koi session watch nahi ho raha hai. "
                        "'sessions batao' ya 'watch session 1' bolo."
                    )
                    return SessionCommandResult(
                        matched=True,
                        message=msg,
                        speak=True,
                        action="status",
                        spoken_summary="Abhi koi session watch nahi ho raha hai.",
                    )
                _ok, summary, spoken = self._summarize_session_detailed(watched)
                return SessionCommandResult(
                    matched=True,
                    message=summary,
                    speak=True,
                    action="status",
                    spoken_summary=spoken,
                )

        # 7. Targeted session status / summary (explicit "session ..." keyword)
        for pat in _STATUS_TARGETED_PATTERNS:
            m = pat.match(clean)
            if m:
                ref = (m.group("ref") or "").strip()
                _ok, summary, spoken = self._summarize_session_detailed(ref)
                return SessionCommandResult(
                    matched=True,
                    message=summary,
                    speak=True,
                    action="status",
                    spoken_summary=spoken,
                )

        # 8. Implicit named session status (e.g. "project alpha guide ka last status batao", "study me dekho")
        # Only claims match when `ref` actually resolves to an existing or category-pinned session.
        for pat in _STATUS_IMPLICIT_REF_PATTERNS:
            m = pat.match(clean)
            if m:
                ref = (m.group("ref") or "").strip()
                resolved = self.resolve_session(ref)
                if resolved is not None:
                    _ok, summary, spoken = self._summarize_session_detailed(resolved)
                    return SessionCommandResult(
                        matched=True,
                        message=summary,
                        speak=True,
                        action="status",
                        spoken_summary=spoken,
                    )

        # 9. Implicit named/category session prompt (e.g. "study me dekho explain CAP theorem")
        # Only claims match when `ref` resolves to a session.
        for pat in _SEND_IMPLICIT_REF_PATTERNS:
            m = pat.match(raw)
            if m:
                ref = (m.group("ref") or "").strip()
                prompt = (m.group("prompt") or "").strip()
                if prompt and self.resolve_session(ref) is not None:
                    eff_resume = bool(auto_resume or _AUTO_RESUME_CUE_RE.search(prompt))
                    ok, reply = self.send_prompt(
                        prompt,
                        ref=ref,
                        remote=is_remote,
                        auto_resume=eff_resume,
                        cancel_event=cancel_event,
                        on_progress=on_progress,
                    )
                    return SessionCommandResult(
                        matched=True,
                        message=reply,
                        speak=True,
                        action="send_prompt" if ok else "send_prompt_error",
                        spoken_summary=condense_for_speech(reply, mode="normal") if ok else "",
                    )

        return SessionCommandResult(matched=False)
