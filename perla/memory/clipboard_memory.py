"""24-hour Privacy-Filtered Rolling Clipboard & Context Memory for Perla.

Persists sanitized clipboard snapshots atomically to `~/.perla/clipboard_history.json`
(`0600` perms, rolling 24h TTL, max 60 entries, max 2000 chars per entry, per-path
`RLock`, `mtime_ns` live reload).

Strict privacy guarantees:
  - Reuses `perla.vision.privacy.check_vision_privacy()` to block password managers
    (1Password, Keychain Access, Bitwarden, Passwords, etc.), banking apps, and
    Incognito/InPrivate/Private Browsing/OTP window titles.
  - Refuses to store entries containing API keys/tokens (`sk-...`, `ghp_...`,
    `AIza...`, `xoxb-...`, `gsk_...`, `nvapi-...`, `AKIA...`), private key PEM
    blocks (`BEGIN ... PRIVATE KEY`), JWTs (`eyJ...`), pure 4-8 digit OTP codes,
    or single-line high-entropy password-like strings.
  - Passes all surviving text through `redact_secrets()` before writing to disk.
  - Strict `http://`/`https://` URL validation via `urllib.parse.urlparse()` before
    opening any copied link locally; blocked completely when invoked over Telegram.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from perla.utils.context import (
    get_active_browser_tab,
    get_frontmost_app,
    get_frontmost_window_title,
    is_browser_app,
)
from perla.utils.logging_manager import SECRET_PATTERNS, redact_secrets
from perla.utils.subprocess_utils import win_no_window_kwargs
from perla.vision.privacy import check_vision_privacy

logger = logging.getLogger(__name__)

DEFAULT_CLIPBOARD_HISTORY_PATH = Path.home() / ".perla" / "clipboard_history.json"
DEFAULT_MAX_ENTRIES = 60
DEFAULT_TTL_HOURS = 24.0
DEFAULT_MAX_CHARS = 2000
DEFAULT_POLL_INTERVAL = 3.0

# Secret & sensitive clipboard content detectors (cause complete skip, never stored)
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN(?:\s+[A-Z0-9]+)*\s+PRIVATE\s+KEY-----",
    re.IGNORECASE,
)
_JWT_RE = re.compile(
    r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{6,}\b"
)
_BEARER_TOKEN_RE = re.compile(
    r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}\b",
    re.IGNORECASE,
)
_PURE_OTP_RE = re.compile(
    r"^\s*(?:(?:otp|code|pin)\s*[:=-]?\s*)?(?:\d{4,8}|\d{3}[\s-]\d{3}|\d{4}[\s-]\d{4})\s*$",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
_ANY_SCHEME_URL_RE = re.compile(
    r"\b(?:https?|file|javascript|data|vbscript|ftp|ssh)://[^\s<>\"'`]+|\bjavascript:[^\s<>\"'`]+",
    re.IGNORECASE,
)

# Classification patterns
_ERROR_RE = re.compile(
    r"(?:traceback\s*\(most\s+recent\s+call\s+last\)"
    r"|\b(?:syntax|type|value|key|index|attribute|name|runtime|import|module\s*not\s*found|"
    r"assertion|connection|timeout|permission|file\s*not\s*found|null\s*pointer|reference|"
    r"segmentation|os|io)error\b"
    r"|\b(?:exception|fatal|panic|segfault|unhandled\s+rejection)\b"
    r"|\berror\s*[:\[!]"
    r"|\bexit\s+code\s+[1-9]\d*\b"
    r"|\bFAILED\b)",
    re.IGNORECASE,
)
_CODE_RE = re.compile(
    r"(?:^\s*(?:def|class|async\s+def|import|from\s+\S+\s+import|function|const|let|var|export|"
    r"return|SELECT\s+.+\s+FROM|CREATE\s+TABLE|#!/)\b)",
    re.MULTILINE,
)

# Voice & Telegram command matchers (deliberately do NOT clash with context.py's
# "clipboard padho" / "read my clipboard" / "explain my clipboard")
_CLEAR_HISTORY_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"(?:clear|delete|remove|reset|empty)\s+(?:my\s+|the\s+)?clipboard\s+history"
    r"|clipboard\s+history\s+(?:clear|delete|remove|saaf|hatao|hata\s+do|reset)(?:\s+karo|\s+kar\s+do)?"
    r")$",
    re.IGNORECASE,
)

_OPEN_LINK_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"(?:open|launch)\s+(?:my\s+|the\s+)?(?:last|latest|recent|previous)\s+copied\s+(?:link|url)"
    r"|(?:last|latest|recent|previous|pichla|pichli)\s+(?:copied\s+)?(?:link|url)\s+(?:open|khol|kholo)(?:\s+karo|\s+kar\s+do)?"
    r"|copied\s+(?:link|url)\s+(?:open|khol|kholo)(?:\s+karo|\s+kar\s+do)?"
    r")$",
    re.IGNORECASE,
)

_LAST_LINK_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"(?:show\s+|get\s+|tell\s+me\s+)?(?:my\s+|the\s+)?(?:last|latest|recent|previous)\s+copied\s+(?:link|links|url|urls)"
    r"|(?:pichla|pichli|last)\s+copied\s+(?:link|url)(?:\s+(?:batao|bata\s+do|dikhao|kya\s+tha))?"
    r"|copied\s+(?:link|url)\s+(?:batao|bata\s+do|dikhao|kya\s+tha)"
    r"|what\s+(?:link|url)\s+did\s+i\s+copy"
    r")$",
    re.IGNORECASE,
)

_LAST_ERROR_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"(?:show\s+|get\s+|tell\s+me\s+)?(?:my\s+|the\s+)?(?:last|latest|recent|previous)\s+copied\s+(?:error|errors|traceback|exception)"
    r"|(?:pichla|last)\s+copied\s+(?:error|traceback)(?:\s+(?:batao|bata\s+do|dikhao|kya\s+tha))?"
    r"|copied\s+(?:error|traceback)\s+(?:batao|bata\s+do|dikhao|kya\s+tha)"
    r"|what\s+(?:error|traceback)\s+did\s+i\s+copy"
    r")$",
    re.IGNORECASE,
)

_SEARCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?clipboard\s+(?:history\s+)?me(?:in)?\s+(?P<q>.+?)\s+(?:dhundo|dhoondo|search(?:\s+karo|\s+kar\s+do)?|find(?:\s+karo)?)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:search|find)\s+clipboard(?:\s+history)?\s+(?:for\s+)?(?P<q>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:find|search)\s+(?P<q>.+?)\s+in\s+(?:my\s+|the\s+)?clipboard(?:\s+history)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?clipboard\s+search\s+(?P<q>.+)$",
        re.IGNORECASE,
    ),
)

_TIME_WINDOW_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?(?P<n>\d+)\s*(?P<unit>minutes?|mins?|ghante|ghanta|hours?|hrs?)\s+"
        r"(?:pehle|pahle|ago)\s+(?:maine\s+)?(?:kya\s+copy\s+kiya(?:\s+tha)?|what\s+did\s+i\s+copy)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:what\s+did\s+i\s+copy|(?:maine\s+)?kya\s+copy\s+kiya(?:\s+tha)?)\s+"
        r"(?P<n>\d+)\s*(?P<unit>minutes?|mins?|ghante|ghanta|hours?|hrs?)\s+(?:ago|pehle|pahle)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:last|past|pichle)\s+(?P<n>\d+)\s*(?P<unit>minutes?|mins?|ghante|ghanta|hours?|hrs?)\s+"
        r"(?:ka\s+|ke\s+)?(?:clipboard(?:\s+history)?|copies)$",
        re.IGNORECASE,
    ),
)

_LIST_HISTORY_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"(?:show\s+|list\s+|tell\s+me\s+)?(?:my\s+|the\s+)?clipboard\s+history(?:\s+(?:batao|bata\s+do|dikhao|dikha\s+do))?"
    r"|(?:pichle|pichli|recent|last)\s+copies(?:\s+(?:batao|bata\s+do|dikhao|dikha\s+do))?"
    r"|what\s+did\s+i\s+copy(?:\s+recently)?"
    r"|(?:maine\s+)?(?:abhi\s+|recently\s+)?kya\s+copy\s+kiya(?:\s+tha)?"
    r")$",
    re.IGNORECASE,
)


def _chmod_private(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    length = len(text)
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _looks_like_password_string(text: str) -> bool:
    """Detect single-line high-entropy password-like tokens without false-positiving URLs/paths/code."""
    stripped = text.strip()
    if not stripped or "\n" in stripped or "\r" in stripped or any(ch.isspace() for ch in stripped):
        return False
    if len(stripped) < 10 or len(stripped) > 128:
        return False
    low = stripped.lower()
    if low.startswith(("http://", "https://", "ftp://", "file://", "mailto:", "www.")):
        return False
    if stripped.startswith(("/", "~/", "./", "../")) or (len(stripped) >= 3 and stripped[1:3] in (":\\", ":/")):
        return False
    # Ignore plain file paths with multiple slashes or common file extensions
    if stripped.count("/") >= 2 or stripped.count("\\") >= 2:
        return False
    # Ignore normal snake_case or kebab-case identifiers (no special password symbols)
    if re.fullmatch(r"[A-Za-z0-9._-]+", stripped):
        has_upper = any(c.isupper() for c in stripped)
        has_lower = any(c.islower() for c in stripped)
        has_digit = any(c.isdigit() for c in stripped)
        if not (has_upper and has_lower and has_digit):
            return False
        # Require high length + very high entropy for pure alnum random tokens (e.g. generated secrets)
        return len(stripped) >= 16 and _shannon_entropy(stripped) >= 3.85

    has_upper = any(c.isupper() for c in stripped)
    has_lower = any(c.islower() for c in stripped)
    has_digit = any(c.isdigit() for c in stripped)
    has_symbol = any(not c.isalnum() for c in stripped)
    classes = int(has_upper) + int(has_lower) + int(has_digit) + int(has_symbol)
    if classes >= 3 and has_symbol:
        ent = _shannon_entropy(stripped)
        threshold = 3.1 if len(stripped) < 14 else 3.4
        if ent >= threshold:
            return True
    return False


def should_skip_clipboard_entry(
    text: str,
    app_name: str = "",
    window_title: str = "",
    tab_url: str = "",
) -> tuple[bool, str]:
    """Return `(True, reason)` if clipboard content or context is sensitive and MUST NOT be stored."""
    cleaned = (text or "").strip()
    if not cleaned:
        return (True, "empty")

    # 1. Reuse Vision Privacy Guard for blocked apps, banking/incognito titles & sensitive URLs
    privacy = check_vision_privacy(
        app_name=app_name,
        window_title=window_title,
        tab_url=tab_url,
    )
    if not privacy.allowed:
        return (True, f"privacy:{privacy.blocked_category or 'blocked'}")

    # 2. Private keys, JWTs, Bearer tokens, and canonical API key/token patterns
    if _PRIVATE_KEY_RE.search(cleaned):
        return (True, "private_key")
    if _JWT_RE.search(cleaned):
        return (True, "jwt")
    if _BEARER_TOKEN_RE.search(cleaned):
        return (True, "bearer_token")
    for pat in SECRET_PATTERNS:
        if pat.search(cleaned):
            return (True, "secret_token")

    # 3. Standalone 4-8 digit OTP codes
    if _PURE_OTP_RE.match(cleaned):
        return (True, "otp_code")

    # 4. Single-line high-entropy password-like strings
    if _looks_like_password_string(cleaned):
        return (True, "high_entropy_password")

    return (False, "")


def is_safe_open_url(url: str) -> bool:
    """Strictly validate that `url` uses `http://` or `https://` with a valid host and no control chars."""
    if not isinstance(url, str) or not url:
        return False
    if any(ord(ch) < 32 or 0x7F <= ord(ch) <= 0x9F or ch.isspace() for ch in url):
        return False
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    if not parsed.netloc or not parsed.hostname:
        return False
    return True


def _extract_safe_urls(text: str) -> list[str]:
    urls: list[str] = []
    for match in _URL_RE.finditer(text or ""):
        cand = match.group(0).rstrip(".,;:!?)>]}")
        if is_safe_open_url(cand) and cand not in urls:
            urls.append(cand)
    return urls


def classify_clipboard_kind(text: str) -> tuple[str, list[str]]:
    """Classify clipboard text into `url`, `error`, `code`, or `text`, plus extracted http(s) URLs."""
    cleaned = (text or "").strip()
    urls = _extract_safe_urls(cleaned)
    if urls:
        # Entire clipboard is just a URL (or a URL with minimal surrounding whitespace)
        if len(urls) == 1 and cleaned.rstrip(".,;:!?)>]}") == urls[0]:
            return ("url", urls)
    if _ERROR_RE.search(cleaned):
        return ("error", urls)
    if _CODE_RE.search(cleaned):
        return ("code", urls)
    if urls and len(cleaned) <= len(urls[0]) + 40:
        return ("url", urls)
    return ("text", urls)


def _read_system_clipboard(timeout: float = 1.5) -> str:
    """Cross-platform plain-text clipboard reader (macOS pbpaste, Windows PowerShell, Linux fallback)."""
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["pbpaste"],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode == 0:
                return proc.stdout or ""
        except Exception as exc:
            logger.debug("pbpaste failed: %s", exc)
        return ""

    if sys.platform == "win32":
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", "Get-Clipboard"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                **win_no_window_kwargs(),
            )
            if proc.returncode == 0:
                return (proc.stdout or "").rstrip("\r\n")
        except Exception as exc:
            logger.debug("PowerShell Get-Clipboard failed: %s", exc)
        return ""

    # Best-effort Linux fallback (never fails if unavailable)
    for cmd in (["wl-paste", "--no-newline"], ["xclip", "-o", "-selection", "clipboard"], ["xsel", "-ob"]):
        if shutil.which(cmd[0]) is None:
            continue
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            if proc.returncode == 0:
                return proc.stdout or ""
        except Exception:
            continue
    return ""


def _read_active_context() -> tuple[str, str, str]:
    """Return `(app_name, window_title, tab_url)` for the current frontmost window."""
    try:
        app_name = get_frontmost_app() or ""
        window_title = get_frontmost_window_title() or ""
        tab_url = ""
        if is_browser_app(app_name):
            browser, tab_title, tab_url = get_active_browser_tab(
                frontmost_app=app_name,
                only_if_frontmost=True,
            )
            if browser:
                app_name = browser
            if tab_title and tab_title not in window_title:
                window_title = f"{tab_title} | {window_title}" if window_title else tab_title
        return (app_name, window_title, tab_url)
    except Exception:
        return ("", "", "")


@dataclass
class ClipboardEntry:
    """Single privacy-filtered clipboard snapshot."""

    id: int
    text: str
    sha256: str
    kind: str = "text"
    app_name: str = ""
    window_title: str = ""
    copied_at: float = 0.0
    urls: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Optional["ClipboardEntry"]:
        try:
            text = str(raw.get("text") or "")
            if not text.strip():
                return None
            sha = str(raw.get("sha256") or hashlib.sha256(text.encode("utf-8")).hexdigest())
            urls_raw = raw.get("urls")
            urls = [str(u) for u in urls_raw if isinstance(u, str) and u.strip()] if isinstance(urls_raw, list) else []
            return cls(
                id=int(raw.get("id") or 0),
                text=text,
                sha256=sha,
                kind=str(raw.get("kind") or "text"),
                app_name=str(raw.get("app_name") or ""),
                window_title=str(raw.get("window_title") or ""),
                copied_at=float(raw.get("copied_at") or 0.0),
                urls=urls,
            )
        except (TypeError, ValueError):
            return None


@dataclass(frozen=True)
class ClipboardCommandResult:
    """Outcome of parsing & handling a clipboard memory voice/Telegram command."""

    matched: bool
    message: str = ""
    title: str = "Perla · Clipboard"
    speak: bool = True
    action: str = ""
    opened_url: str = ""
    entries: tuple[ClipboardEntry, ...] = ()


_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.RLock] = {}


def _get_path_lock(path: Path) -> threading.RLock:
    try:
        key = path.expanduser().resolve(strict=False)
    except OSError:
        key = path.expanduser()
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock


def _format_age(age_seconds: float) -> str:
    sec = max(0, int(round(age_seconds)))
    if sec < 60:
        return "just now"
    mins = sec // 60
    if mins < 60:
        return f"{mins}m ago"
    hours = mins // 60
    rem_mins = mins % 60
    if rem_mins == 0:
        return f"{hours}h ago"
    return f"{hours}h {rem_mins}m ago"


def _preview(text: str, max_len: int = 120) -> str:
    compact = " ".join((text or "").split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rstrip() + "…"


class ClipboardMemoryManager:
    """24-hour privacy-filtered rolling clipboard memory with lightweight poller & voice/Telegram commands."""

    def __init__(
        self,
        path: Optional[str | Path] = None,
        *,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        ttl_hours: float = DEFAULT_TTL_HOURS,
        max_chars: int = DEFAULT_MAX_CHARS,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        reader_fn: Optional[Callable[[], str]] = None,
        context_fn: Optional[Callable[[], tuple[str, ...]]] = None,
        opener_fn: Optional[Callable[[str], Any]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self._explicit_path = Path(path).expanduser() if path is not None else None
        self.max_entries = max(1, int(max_entries))
        self.ttl_hours = max(0.01, float(ttl_hours))
        self.max_chars = max(64, int(max_chars))
        self.poll_interval = max(0.05, float(poll_interval))
        self._reader_fn = reader_fn or _read_system_clipboard
        self._context_fn = context_fn or _read_active_context
        self._opener_fn = opener_fn or webbrowser.open
        self._clock_fn = clock_fn or time.time

        self._entries: list[ClipboardEntry] = []
        self._next_id: int = 1
        self._last_mtime_ns: int = -1
        self._last_seen_sha256: Optional[str] = None
        self._disk_writes: int = 0

        self._stop_event = threading.Event()
        self._thread_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._suppress_lock = threading.Lock()
        self._suppress_depth: int = 0
        self._suppress_until: float = 0.0

        with self._lock:
            self._load_locked(force=True)
            if self._entries:
                self._last_seen_sha256 = self._entries[0].sha256

    @property
    def path(self) -> Path:
        return self._explicit_path if self._explicit_path is not None else DEFAULT_CLIPBOARD_HISTORY_PATH

    @property
    def _lock(self) -> threading.RLock:
        return _get_path_lock(self.path)

    @property
    def thread(self) -> Optional[threading.Thread]:
        with self._thread_lock:
            return self._thread

    @property
    def is_running(self) -> bool:
        with self._thread_lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def is_suppressed(self) -> bool:
        """Return True while transient clipboard mutations (e.g. Perla Flow dictation) are suppressed."""
        with self._suppress_lock:
            return self._suppress_depth > 0 or time.monotonic() < self._suppress_until

    def begin_suppress(self) -> None:
        """Temporarily pause background clipboard polling during synthetic paste operations."""
        with self._suppress_lock:
            self._suppress_depth += 1

    def end_suppress(self, *, grace_seconds: float = 0.5) -> None:
        """Resume clipboard polling after a short grace period so restored clipboard settles."""
        with self._suppress_lock:
            self._suppress_depth = max(0, self._suppress_depth - 1)
            if grace_seconds > 0:
                self._suppress_until = max(
                    self._suppress_until,
                    time.monotonic() + float(grace_seconds),
                )

    @contextlib.contextmanager
    def suppress(self, grace_seconds: float = 0.5) -> Iterator[None]:
        """Context manager suppressing clipboard polling during transient dictation paste/restore."""
        self.begin_suppress()
        try:
            yield
        finally:
            self.end_suppress(grace_seconds=grace_seconds)

    def _now(self) -> float:
        return float(self._clock_fn())

    def _stat_mtime_ns(self) -> int:
        try:
            return self.path.stat().st_mtime_ns
        except OSError:
            return -1

    def _prune_locked(self, now: Optional[float] = None) -> bool:
        cutoff = (now if now is not None else self._now()) - (self.ttl_hours * 3600.0)
        before = len(self._entries)
        kept = [e for e in self._entries if e.copied_at >= cutoff]
        if len(kept) > self.max_entries:
            kept = kept[: self.max_entries]
        changed = len(kept) != before
        self._entries = kept
        return changed

    def _load_locked(self, *, force: bool = False) -> None:
        mtime = self._stat_mtime_ns()
        if not force and mtime == self._last_mtime_ns:
            return
        self._last_mtime_ns = mtime
        if mtime < 0 or not self.path.is_file():
            self._entries = []
            self._next_id = 1
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            items = raw.get("entries") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            loaded: list[ClipboardEntry] = []
            max_id = 0
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        entry = ClipboardEntry.from_dict(item)
                        if entry is not None:
                            loaded.append(entry)
                            if entry.id > max_id:
                                max_id = entry.id
            # Newest first
            loaded.sort(key=lambda e: e.copied_at, reverse=True)
            self._entries = loaded
            next_from_file = int(raw.get("next_id", max_id + 1)) if isinstance(raw, dict) else (max_id + 1)
            self._next_id = max(next_from_file, max_id + 1)
            if self._prune_locked():
                self._save_locked()
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.debug("Could not load clipboard history %s: %s", self.path, exc)
            self._entries = []
            self._next_id = 1

    def _save_locked(self) -> None:
        target = self.path
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "next_id": self._next_id,
            "entries": [e.to_dict() for e in self._entries],
        }
        content = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            if os.name == "posix":
                fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    os.fchmod(fd, 0o600)
                except OSError:
                    pass
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(content)
            else:
                tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, target)
            _chmod_private(target)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self._last_mtime_ns = self._stat_mtime_ns()
        self._disk_writes += 1

    def _unpack_context(self) -> tuple[str, str, str]:
        try:
            ctx = self._context_fn()
            if isinstance(ctx, tuple):
                if len(ctx) >= 3:
                    return (str(ctx[0] or ""), str(ctx[1] or ""), str(ctx[2] or ""))
                if len(ctx) == 2:
                    return (str(ctx[0] or ""), str(ctx[1] or ""), "")
                if len(ctx) == 1:
                    return (str(ctx[0] or ""), "", "")
        except Exception as exc:
            logger.debug("clipboard context_fn failed: %s", exc)
        return ("", "", "")

    def record(
        self,
        text: str,
        *,
        app_name: str = "",
        window_title: str = "",
        tab_url: str = "",
        copied_at: Optional[float] = None,
    ) -> Optional[ClipboardEntry]:
        """Privacy-filter, deduplicate, and persist a clipboard snapshot. Returns entry or None."""
        raw_clean = (text or "").strip()
        if not raw_clean:
            return None

        raw_hash = hashlib.sha256(raw_clean.encode("utf-8")).hexdigest()

        # Fast-path in-memory dedup before touching disk or privacy regexes
        if raw_hash == self._last_seen_sha256:
            return None

        skip, reason = should_skip_clipboard_entry(
            raw_clean,
            app_name=app_name,
            window_title=window_title,
            tab_url=tab_url,
        )
        if skip:
            # Remember hash so poller does not re-evaluate the same blocked secret every 3s
            self._last_seen_sha256 = raw_hash
            logger.debug("Skipped clipboard entry (%s)", reason)
            return None

        sanitized = redact_secrets(raw_clean)
        if len(sanitized) > self.max_chars:
            sanitized = sanitized[: self.max_chars]
        kind, urls = classify_clipboard_kind(sanitized)
        now = float(copied_at) if copied_at is not None else self._now()

        with self._lock:
            self._load_locked()
            self._prune_locked(now)

            # Deduplicate against latest persisted entry as well
            if self._entries and self._entries[0].sha256 == raw_hash:
                self._last_seen_sha256 = raw_hash
                return None

            entry = ClipboardEntry(
                id=self._next_id,
                text=sanitized,
                sha256=raw_hash,
                kind=kind,
                app_name=redact_secrets((app_name or "").strip()),
                window_title=redact_secrets((window_title or "").strip())[:160],
                copied_at=now,
                urls=urls,
            )
            self._next_id += 1
            self._entries.insert(0, entry)
            if len(self._entries) > self.max_entries:
                self._entries = self._entries[: self.max_entries]
            self._save_locked()
            self._last_seen_sha256 = raw_hash
            return ClipboardEntry(**entry.to_dict())

    def poll_once(self) -> Optional[ClipboardEntry]:
        """Read current clipboard once; does zero disk I/O if unchanged (SHA-256 dedup)."""
        if self.is_suppressed:
            return None
        try:
            text = self._reader_fn() or ""
        except Exception as exc:
            logger.debug("clipboard reader_fn failed: %s", exc)
            return None

        cleaned = text.strip()
        if not cleaned:
            return None

        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        if digest == self._last_seen_sha256:
            return None

        app_name, window_title, tab_url = self._unpack_context()
        return self.record(
            cleaned,
            app_name=app_name,
            window_title=window_title,
            tab_url=tab_url,
        )

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception as exc:
                logger.debug("clipboard poller iteration failed: %s", exc)
            if self._stop_event.wait(timeout=self.poll_interval):
                break

    def start(self) -> Optional[threading.Thread]:
        """Start the lightweight background clipboard poller thread (idempotent)."""
        with self._thread_lock:
            if self._thread is not None and self._thread.is_alive():
                return self._thread
            self._stop_event.clear()
            t = threading.Thread(target=self._poll_loop, name="perla-clipboard", daemon=True)
            self._thread = t
            t.start()
            return t

    def stop(self, timeout: float = 2.0) -> None:
        """Stop and join the background clipboard poller thread cleanly."""
        self._stop_event.set()
        with self._thread_lock:
            t = self._thread
            self._thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout)

    def list_entries(
        self,
        *,
        limit: Optional[int] = None,
        kind: Optional[str] = None,
        within_seconds: Optional[float] = None,
    ) -> list[ClipboardEntry]:
        """Return rolling clipboard entries (newest first), auto-pruning expired >24h entries."""
        now = self._now()
        with self._lock:
            self._load_locked()
            if self._prune_locked(now):
                self._save_locked()
            items = list(self._entries)

        if kind:
            k_low = kind.strip().lower()
            if k_low in ("link", "url"):
                items = [e for e in items if e.kind == "url" or bool(e.urls)]
            else:
                items = [e for e in items if e.kind == k_low]

        if within_seconds is not None:
            min_ts = now - max(0.0, float(within_seconds))
            items = [e for e in items if e.copied_at >= min_ts]

        if limit is not None:
            items = items[: max(1, int(limit))]
        return [ClipboardEntry(**e.to_dict()) for e in items]

    def search(self, query: str, *, limit: int = 5) -> list[ClipboardEntry]:
        """Case-insensitive substring search across text, URLs, app name, and window title."""
        q = (query or "").strip().lower()
        if not q:
            return []
        entries = self.list_entries()
        matches = [
            e
            for e in entries
            if (
                q in e.text.lower()
                or q in e.app_name.lower()
                or q in e.window_title.lower()
                or any(q in u.lower() for u in e.urls)
            )
        ]
        return matches[: max(1, int(limit))]

    def get_last_link(self) -> Optional[str]:
        """Return the most recent safe `http://`/`https://` URL copied within 24h, else None."""
        for entry in self.list_entries(kind="url"):
            for u in entry.urls:
                if is_safe_open_url(u):
                    return u
            if is_safe_open_url(entry.text.strip()):
                return entry.text.strip()
        return None

    def open_last_link(self, *, source: str = "voice") -> ClipboardCommandResult:
        """Open the most recent copied http(s) link locally; strictly blocked for Telegram/remote."""
        src = (source or "voice").strip().lower()
        if src == "telegram" or src not in ("voice", "local"):
            return ClipboardCommandResult(
                matched=True,
                action="blocked",
                message=(
                    "Remote SafetyGate: Telegram se laptop browser mein clipboard link open nahi kar sakte. "
                    "Sirf recall, search, ya clear kar sakte ho."
                ),
            )

        # Look at all entries to distinguish between "no link" vs "unsafe non-http(s) link"
        entries = self.list_entries()
        safe_url = self.get_last_link()
        if safe_url is not None and is_safe_open_url(safe_url):
            try:
                self._opener_fn(safe_url)
            except Exception as exc:
                return ClipboardCommandResult(
                    matched=True,
                    action="open",
                    message=f"Link open karne mein error aaya: {exc}",
                )
            return ClipboardCommandResult(
                matched=True,
                action="open",
                opened_url=safe_url,
                message=f"Last copied link open kar diya hai: {safe_url}",
            )

        # Check if an unsafe scheme (e.g., file:// or javascript:) was present
        for entry in entries:
            m = _ANY_SCHEME_URL_RE.search(entry.text)
            if m and not is_safe_open_url(m.group(0)):
                return ClipboardCommandResult(
                    matched=True,
                    action="blocked",
                    message=(
                        "Security ke liye sirf http:// ya https:// links hi open kar sakti hoon; "
                        "unsafe URL scheme block kar diya gaya hai."
                    ),
                )

        return ClipboardCommandResult(
            matched=True,
            action="open",
            message="Pichle 24 ghante ki clipboard history mein koi safe http/https link nahi mila.",
        )

    def clear(self) -> int:
        """Clear all stored clipboard history entries atomically and return removed count."""
        with self._lock:
            self._load_locked()
            count = len(self._entries)
            self._entries = []
            self._last_seen_sha256 = None
            self._save_locked()
            return count

    def _format_entries(self, entries: list[ClipboardEntry], *, heading: str) -> str:
        now = self._now()
        lines = [heading]
        for idx, e in enumerate(entries, start=1):
            age = _format_age(now - e.copied_at)
            app_part = f" [{e.app_name}]" if e.app_name else ""
            lines.append(f"{idx}. ({e.kind}, {age}{app_part}) {_preview(e.text)}")
        return "\n".join(lines)

    def handle(self, text: str, *, source: str = "voice") -> ClipboardCommandResult:
        """Parse and execute voice or Telegram clipboard memory commands."""
        clean = (text or "").strip().strip(" ?!.,")
        if not clean:
            return ClipboardCommandResult(matched=False)

        # 1. Clear clipboard history
        if _CLEAR_HISTORY_RE.match(clean):
            removed = self.clear()
            if removed == 0:
                return ClipboardCommandResult(
                    matched=True,
                    action="clear",
                    message="Clipboard history pehle se hi khaali hai.",
                )
            return ClipboardCommandResult(
                matched=True,
                action="clear",
                message=f"Clipboard history clear kar di hai ({removed} items delete hue).",
            )

        # 2. Safe open last copied link
        if _OPEN_LINK_RE.match(clean):
            return self.open_last_link(source=source)

        # 3. Last copied link / URL
        if _LAST_LINK_RE.match(clean):
            links = self.list_entries(kind="url", limit=3)
            if not links:
                return ClipboardCommandResult(
                    matched=True,
                    action="filter",
                    message="Pichle 24 ghante mein koi copied link nahi mila.",
                )
            top = links[0]
            url_str = top.urls[0] if top.urls else _preview(top.text)
            age = _format_age(self._now() - top.copied_at)
            return ClipboardCommandResult(
                matched=True,
                action="filter",
                entries=tuple(links),
                message=f"Last copied link ({age}): {url_str}",
            )

        # 4. Last copied error / traceback
        if _LAST_ERROR_RE.match(clean):
            errs = self.list_entries(kind="error", limit=3)
            if not errs:
                return ClipboardCommandResult(
                    matched=True,
                    action="filter",
                    message="Pichle 24 ghante mein koi copied error ya traceback nahi mila.",
                )
            top = errs[0]
            age = _format_age(self._now() - top.copied_at)
            return ClipboardCommandResult(
                matched=True,
                action="filter",
                entries=tuple(errs),
                message=f"Last copied error ({age}): {_preview(top.text, max_len=180)}",
            )

        # 5. Keyword search
        for pat in _SEARCH_PATTERNS:
            m = pat.match(clean)
            if m:
                query = (m.group("q") or "").strip(" '\"?.,")
                if not query:
                    return ClipboardCommandResult(
                        matched=True,
                        action="search",
                        message="Clipboard mein kya search karna hai? Keyword batao.",
                    )
                matches = self.search(query, limit=5)
                if not matches:
                    return ClipboardCommandResult(
                        matched=True,
                        action="search",
                        message=f"Clipboard history mein '{query}' se match karta koi item nahi mila.",
                    )
                return ClipboardCommandResult(
                    matched=True,
                    action="search",
                    entries=tuple(matches),
                    message=self._format_entries(
                        matches,
                        heading=f"Clipboard search '{query}' ({len(matches)} match):",
                    ),
                )

        # 6. Time-windowed recall ("10 minute pehle kya copy kiya tha" / "what did i copy 2 hours ago")
        for pat in _TIME_WINDOW_PATTERNS:
            m = pat.match(clean)
            if m:
                num = max(1, int(m.group("n")))
                unit = m.group("unit").lower()
                is_hours = unit.startswith(("ghant", "hour", "hr"))
                base_sec = num * (3600.0 if is_hours else 60.0)
                # Small grace window (+2m for minutes, +10m for hours) so exact boundary phrasing matches cleanly
                grace_sec = 600.0 if is_hours else 120.0
                label = f"{num} {'hour' if is_hours else 'minute'}{'s' if num != 1 else ''}"
                entries = self.list_entries(within_seconds=base_sec + grace_sec, limit=5)
                if not entries:
                    return ClipboardCommandResult(
                        matched=True,
                        action="list",
                        message=f"Pichle {label} mein koi clipboard entry save nahi hui.",
                    )
                return ClipboardCommandResult(
                    matched=True,
                    action="list",
                    entries=tuple(entries),
                    message=self._format_entries(
                        entries,
                        heading=f"Last {label} clipboard copies ({len(entries)}):",
                    ),
                )

        # 7. General clipboard history recall
        if _LIST_HISTORY_RE.match(clean):
            entries = self.list_entries(limit=5)
            if not entries:
                return ClipboardCommandResult(
                    matched=True,
                    action="list",
                    message="Abhi clipboard history khaali hai.",
                )
            return ClipboardCommandResult(
                matched=True,
                action="list",
                entries=tuple(entries),
                message=self._format_entries(
                    entries,
                    heading=f"Recent clipboard history ({len(entries)}):",
                ),
            )

        return ClipboardCommandResult(matched=False)
