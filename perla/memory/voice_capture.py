"""Travel Voice-Note Multi-Intent Capture & PKM Filing Engine ("Perla Anywhere 2.0").

Turns messy English/Hinglish travel voice dumps (or `/capture <text>`) into structured,
deduplicated, Obsidian-compatible local Markdown vault entries plus actionable todos & personal
memory facts — with single-step atomic Undo!

Design Guarantees:
- 100% pure Python stdlib (0 new pip dependencies, macOS + Windows parity).
- Brain-First Deduplication: checks `SecondBrainRAG` (if provided) AND today's daily vault file
  using normalized token overlap / Jaccard similarity before writing.
- Privacy & Permissions: applies `redact_secrets()` to every written line, enforces `0700` on
  vault directories and `0600` on daily Markdown files, and uses atomic temp-file replacement.
- Single-step `undo_filing(filing_id)`: removes the exact HTML-comment-delimited vault block,
  deletes created todo IDs from `NotesAndTimersManager`, and rolls back newly stored facts from
  `PersonalMemoryManager`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

from perla.memory.store import contains_sensitive_secret
from perla.utils.logging_manager import log_event, redact_secrets
from perla.utils.notes_timers import parse_clock_time_seconds, parse_duration_seconds

logger = logging.getLogger(__name__)

DEFAULT_VAULT_DIR = Path.home() / ".perla" / "vault"
VALID_CAPTURE_KINDS: frozenset[str] = frozenset({"note", "todo", "fact", "code_task"})

_EXPLICIT_CAPTURE_PREFIX_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"/capture(?:\s+|$)|"
    r"(?:capture|pkm|vault|brain\s+dump)\s*[:,-]|"
    r"capture\s+|"
    r"note\s*:|"
    r"(?:save\s+note|note\s+banao)\b"
    r")",
    re.IGNORECASE,
)

_STRIP_CAPTURE_PREFIX_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"/capture\s*|"
    r"(?:capture|note|pkm|vault|brain\s+dump)\s*[:,-]\s*|"
    r"capture\s+|"
    r"(?:save\s+note|note\s+banao)\s*[:,-]?\s*"
    r")",
    re.IGNORECASE,
)

_MULTI_INTENT_YAAD_RE = re.compile(
    r"^(?:please\s+|perla\s+)?(?:yeh\s+|ye\s+)?yaad\s+(?:rakhna|rakho)\b",
    re.IGNORECASE,
)
_MULTI_INTENT_CONNECTOR_RE = re.compile(
    r"(?:,|\s)\s*(?:aur|also|plus|and\s+also)\s+",
    re.IGNORECASE,
)
_SECOND_INTENT_CUE_RE = re.compile(
    r"\b(?:yaad\s+dilana|yaad\s+dila\s+dena|yaad\s+dila\s+do|remind|todo|task|"
    r"appointment|meeting|dentist|doctor|verify|test|fix|add\s+karna|implement|"
    r"baje|tomorrow|kal\s+(?:subah|shaam|sham|raat|dopahar)?|am|pm)\b",
    re.IGNORECASE,
)

# Clause splitters (preserve acronyms, decimals, file extensions like test_foo.py)
_CLAUSE_CONJUNCTION_SPLIT_RE = re.compile(
    r"(?:,\s*(?:also|plus|aur\s+bhi|aur|and\s+also|phir|fir|next)\b\s*|"
    r"\s+\b(?:also|plus|and\s+also|aur\s+bhi)\b\s*|"
    r"\s*;\s*|"
    r"\r?\n+)",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Za-z0-9/])")
_SOFT_AUR_SPLIT_RE = re.compile(r"\s+\b(aur|and)\b\s+", re.IGNORECASE)

# Classification patterns
_EXPLICIT_KIND_PREFIX_RE = re.compile(
    r"^(?P<kind>code[_\s-]?task|code|dev|agy|todo|task|reminder|fact|memory|note)\s*:\s*(?P<body>.+)$",
    re.IGNORECASE,
)
_CODE_DOMAIN_RE = re.compile(
    r"\b(?:code|repo|repository|git|github|pr|pull\s+request|branch|commit|diff|"
    r"bug|fix|hotfix|refactor|test|tests|pytest|ruff|lint|mypy|build|deploy|ci|cd|"
    r"mcp|api|cli|sdk|endpoint|schema|migration|docker|kubernetes|sql|sqlite|fts5|"
    r"python|typescript|javascript|swift|rust|golang|module|function|class|script|"
    r"perla[-\s]?live|perla\s+v\d+|agy|claude|bridge|daemon|webhook|oauth|token)\b|"
    r"\b[A-Za-z0-9_-]+\.(?:py|ts|js|swift|md|yaml|yml|json|sh|rs|go)\b",
    re.IGNORECASE,
)
_CODE_ACTION_RE = re.compile(
    r"\b(?:add|fix|verify|implement|refactor|update|write|run|check|debug|build|"
    r"ship|test|wire|integrate|migrate|remove|clean|optimize|review|patch|merge|"
    r"karna\s+hai|karo|kar\s+do|banao|banana\s+hai|likhna\s+hai|check\s+karna)\b",
    re.IGNORECASE,
)
_TODO_CUE_RE = re.compile(
    r"\b(?:yaad\s+dilana|yaad\s+dila\s+dena|yaad\s+dila\s+do|remind(?:\s+me)?|reminder|"
    r"todo|to-do|appointment|dentist|doctor|meeting|call\s+\w+|buy\s+\w+|pay\s+\w+|"
    r"book\s+\w+|submit\s+\w+|schedule\s+\w+|send\s+\w+|finish\s+\w+|follow\s+up|"
    r"deadline|bill|groceries|flight|train|ticket|renew|"
    r"jana\s+hai|lena\s+hai|bhejna\s+hai|karna\s+hai|milna\s+hai|phone\s+karna|"
    r"need\s+to|have\s+to|must\s+\w+|don'?t\s+forget)\b",
    re.IGNORECASE,
)
_FACT_CUE_RE = re.compile(
    r"\b(?:yaad\s+rakhna|yaad\s+rakho|remember\s+that|i\s+prefer|i\s+like|i\s+love|"
    r"i\s+hate|i\s+avoid|i\s+use|i\s+work|i\s+live|my\s+name\s+is|my\s+favorite|"
    r"my\s+favourite|pasand\s+hai|allergic\s+to|birthday\s+is|anniversary\s+is|"
    r"mera\s+(?:naam|favorite|favourite|office|home|city|email|stack)|"
    r"meri\s+(?:pasand|habit|team|city)|mujhe\s+.+\s+pasand\s+hai|"
    r"always\s+prefer|never\s+drink|never\s+eat)\b",
    re.IGNORECASE,
)

# Standalone day/period fallback when no explicit hour is given
_STANDALONE_DAY_RE = re.compile(
    r"\b(?P<day>kal|tomorrow|parso|day\s+after\s+tomorrow|aaj|today|tonight)\b",
    re.IGNORECASE,
)
_STANDALONE_PERIOD_RE = re.compile(
    r"\b(?P<period>subah|savere|morning|dopahar|afternoon|shaam|sham|evening|raat|night)\b",
    re.IGNORECASE,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_DEDUPE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "with", "also",
        "aur", "hai", "hain", "ho", "ka", "ke", "ki", "ko", "me", "mein", "par", "pe",
        "se", "karna", "karo", "kar", "do", "dena", "yaad", "dilana", "rakhna", "note",
        "todo", "fact", "code", "task", "due",
    }
)


def _chmod_dir_private(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass


def _chmod_file_private(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _ensure_vault_dirs(vault_dir: Path) -> Path:
    daily_dir = vault_dir / "daily"
    vault_dir.mkdir(parents=True, exist_ok=True)
    _chmod_dir_private(vault_dir)
    daily_dir.mkdir(parents=True, exist_ok=True)
    _chmod_dir_private(daily_dir)
    return daily_dir


def _atomic_write_private(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _chmod_dir_private(path.parent)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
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
        os.replace(tmp, path)
        _chmod_file_private(path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _normalize_tokens(text: str) -> set[str]:
    clean = re.sub(r"\(due:[^)]+\)", " ", (text or "").lower())
    clean = re.sub(r"^\[[^\]]+\]\s*", "", clean)
    tokens = {
        tok
        for tok in _TOKEN_RE.findall(clean)
        if len(tok) >= 2 and tok not in _DEDUPE_STOPWORDS
    }
    return tokens


def _normalize_exact(text: str) -> str:
    clean = re.sub(r"\(due:[^)]+\)", " ", (text or "").lower())
    clean = re.sub(r"^-\s*(?:\[[ xX]\]\s*)?(?:\[[^\]]+\]\s*)?", "", clean.strip())
    return re.sub(r"[^a-z0-9]+", " ", clean).strip()


def _text_similarity(a: str, b: str) -> float:
    """Compute normalized token overlap score combining exact match, Jaccard, and containment."""
    ea = _normalize_exact(a)
    eb = _normalize_exact(b)
    if not ea or not eb:
        return 0.0
    if ea == eb:
        return 1.0
    ta = _normalize_tokens(a)
    tb = _normalize_tokens(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    if inter == 0:
        return 0.0
    union = len(ta | tb)
    jaccard = inter / union
    smaller = min(len(ta), len(tb))
    if smaller >= 3 and (inter / smaller) >= 0.85:
        return max(jaccard, 0.85)
    return jaccard


def is_capture_intent(text: str) -> bool:
    """Detect explicit English/Hinglish travel voice-note capture triggers."""
    clean = (text or "").strip()
    if not clean:
        return False
    if _EXPLICIT_CAPTURE_PREFIX_RE.match(clean):
        return True
    if _MULTI_INTENT_YAAD_RE.match(clean):
        if _MULTI_INTENT_CONNECTOR_RE.search(clean) and _SECOND_INTENT_CUE_RE.search(clean):
            return True
    return False


def parse_relative_due(
    text: str,
    *,
    now: Optional[datetime] = None,
) -> tuple[Optional[datetime], str]:
    """Parse English & Hinglish relative/clock time phrases into `(due_datetime, due_label)`."""
    clean = (text or "").strip()
    if not clean:
        return (None, "")

    ref = now if now is not None else datetime.now().astimezone()
    if ref.tzinfo is None:
        ref = ref.astimezone()

    # 1. Explicit clock time (e.g., "kal shaam 6 baje", "tomorrow 5pm", "aaj raat 9 baje")
    clock_secs, _cleaned = parse_clock_time_seconds(clean, now=ref)
    if clock_secs is not None and clock_secs > 0:
        due = (ref + timedelta(seconds=clock_secs)).replace(second=0, microsecond=0)
        return (due, due.strftime("%Y-%m-%d %H:%M"))

    # 2. Relative duration (e.g., "in 2 hours", "30 minutes baad")
    dur_secs, _cleaned_dur = parse_duration_seconds(clean)
    if dur_secs is not None and dur_secs > 0:
        due = (ref + timedelta(seconds=dur_secs)).replace(second=0, microsecond=0)
        return (due, due.strftime("%Y-%m-%d %H:%M"))

    # 3. Standalone day/period fallback (e.g., "kal shaam", "tomorrow", "tonight")
    m_day = _STANDALONE_DAY_RE.search(clean)
    if m_day:
        day_word = m_day.group("day").lower()
        m_per = _STANDALONE_PERIOD_RE.search(clean)
        period = m_per.group("period").lower() if m_per else ""

        day_offset = 0
        if day_word in ("kal", "tomorrow"):
            day_offset = 1
        elif day_word in ("parso", "day after tomorrow"):
            day_offset = 2

        if day_word == "tonight" or period in ("raat", "night"):
            hour = 21
        elif period in ("shaam", "sham", "evening"):
            hour = 18
        elif period in ("dopahar", "afternoon"):
            hour = 14
        else:
            hour = 9

        base_date = ref.date() + timedelta(days=day_offset)
        due = datetime(
            year=base_date.year,
            month=base_date.month,
            day=base_date.day,
            hour=hour,
            minute=0,
            second=0,
            microsecond=0,
            tzinfo=ref.tzinfo,
        )
        if due <= ref:
            due = due + timedelta(days=1)
        return (due, due.strftime("%Y-%m-%d %H:%M"))

    return (None, "")


@dataclass
class CaptureItem:
    """A single classified item extracted from a travel voice note or capture command."""

    kind: str  # "note" | "todo" | "fact" | "code_task"
    text: str
    due_at: Optional[datetime] = None
    due_label: str = ""
    topic: str = ""
    deduped: bool = False
    dedupe_source: str = ""  # "daily_vault" | "second_brain" | ""
    blocked_secret: bool = False


@dataclass
class FilingReceipt:
    """Atomic filing receipt enabling clean single-step undo."""

    filing_id: str
    vault_file: Path
    block_marker: str
    items: list[CaptureItem] = field(default_factory=list)
    created_todo_ids: list[int] = field(default_factory=list)
    created_fact_ids: list[int] = field(default_factory=list)
    undone: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now().astimezone())

    @property
    def filed_items(self) -> list[CaptureItem]:
        return [it for it in self.items if not it.deduped and not it.blocked_secret]

    @property
    def deduped_items(self) -> list[CaptureItem]:
        return [it for it in self.items if it.deduped]

    @property
    def blocked_secret_items(self) -> list[CaptureItem]:
        return [it for it in self.items if it.blocked_secret]

    @property
    def notes(self) -> list[CaptureItem]:
        return [it for it in self.items if it.kind == "note" and not it.deduped and not it.blocked_secret]

    @property
    def todos(self) -> list[CaptureItem]:
        return [it for it in self.items if it.kind == "todo" and not it.deduped and not it.blocked_secret]

    @property
    def facts(self) -> list[CaptureItem]:
        return [it for it in self.items if it.kind == "fact" and not it.deduped and not it.blocked_secret]

    @property
    def code_tasks(self) -> list[CaptureItem]:
        return [it for it in self.items if it.kind == "code_task" and not it.deduped and not it.blocked_secret]


class VoiceCaptureTriage:
    """Multi-intent Hinglish/English voice-note splitter, brain-first deduplicator & Obsidian PKM filer."""

    def __init__(
        self,
        vault_dir: Optional[str | Path] = None,
        *,
        notes_manager: Optional[Any] = None,
        personal_memory: Optional[Any] = None,
        second_brain: Optional[Any] = None,
        dedupe_threshold: float = 0.72,
        max_receipts: int = 50,
    ) -> None:
        self.vault_dir = (
            Path(vault_dir).expanduser() if vault_dir is not None else DEFAULT_VAULT_DIR
        )
        self.notes_manager = notes_manager
        self.personal_memory = personal_memory
        self.second_brain = second_brain
        self.dedupe_threshold = max(0.3, min(0.99, float(dedupe_threshold)))
        self.max_receipts = max(5, int(max_receipts))

        self._lock = threading.RLock()
        self._receipts: dict[str, FilingReceipt] = {}
        self._last_filing_id: Optional[str] = None

    @staticmethod
    def is_capture_intent(text: str) -> bool:
        return is_capture_intent(text)

    @property
    def last_filing_id(self) -> Optional[str]:
        with self._lock:
            return self._last_filing_id

    def get_receipt(self, filing_id: str) -> Optional[FilingReceipt]:
        with self._lock:
            return self._receipts.get((filing_id or "").strip())

    # ------------------------------------------------------------------
    # Splitting & Classification (Offline deterministic + optional LLM)
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_trigger(text: str) -> str:
        raw = (text or "").strip()
        if not raw:
            return ""
        # Keep `yaad rakhna ...` intact so fact classification sees it
        if _MULTI_INTENT_YAAD_RE.match(raw):
            return raw
        stripped = _STRIP_CAPTURE_PREFIX_RE.sub("", raw, count=1).strip()
        return stripped

    @staticmethod
    def _split_clauses_offline(text: str) -> list[str]:
        """Split a multi-intent Hinglish/English voice note into clean standalone clauses."""
        if not text:
            return []
        primary = _CLAUSE_CONJUNCTION_SPLIT_RE.split(text)
        stage2: list[str] = []
        for chunk in primary:
            chunk = chunk.strip(" ,;-\t\r\n")
            if not chunk:
                continue
            for sent in _SENTENCE_SPLIT_RE.split(chunk):
                sent = sent.strip(" ,;-\t\r\n")
                if sent:
                    stage2.append(sent)

        # Secondary split on bare `aur` / `and` ONLY when both halves are substantial clauses (>=3 words)
        # and at least one half carries an intent/time cue (avoids splitting "bread and butter").
        final: list[str] = []
        for clause in stage2:
            parts = _SOFT_AUR_SPLIT_RE.split(clause)
            if len(parts) > 1:
                rebuilt: list[str] = [parts[0].strip()]
                # Capturing split produces [seg0, conn0, seg1, conn1, seg2, ...]
                for idx in range(1, len(parts), 2):
                    conn = parts[idx]
                    nxt_clean = parts[idx + 1].strip() if idx + 1 < len(parts) else ""
                    if not nxt_clean:
                        continue
                    prev = rebuilt[-1]
                    prev_words = len(prev.split())
                    nxt_words = len(nxt_clean.split())
                    has_cue = bool(
                        _SECOND_INTENT_CUE_RE.search(nxt_clean)
                        or _CODE_DOMAIN_RE.search(nxt_clean)
                        or _TODO_CUE_RE.search(nxt_clean)
                        or _FACT_CUE_RE.search(nxt_clean)
                    )
                    if prev_words >= 3 and nxt_words >= 3 and has_cue:
                        rebuilt.append(nxt_clean)
                    else:
                        rebuilt[-1] = f"{prev} {conn} {nxt_clean}"
                final.extend(p.strip(" ,;.") for p in rebuilt if p.strip(" ,;."))
            else:
                cleaned = clause.strip(" ,;")
                if cleaned:
                    final.append(cleaned)
        return final

    @staticmethod
    def _classify_clause(clause: str, *, now: Optional[datetime] = None) -> CaptureItem:
        raw_clean = re.sub(r"\s+", " ", (clause or "")).strip()
        redacted = redact_secrets(raw_clean)

        # Explicit prefix override (e.g., "todo: ...", "code: ...", "fact: ...", "note: ...")
        m_pref = _EXPLICIT_KIND_PREFIX_RE.match(redacted)
        if m_pref:
            raw_kind = m_pref.group("kind").lower().replace("-", "_").replace(" ", "_")
            body = m_pref.group("body").strip()
            if raw_kind in ("code_task", "code", "dev", "agy"):
                kind = "code_task"
            elif raw_kind in ("todo", "task", "reminder"):
                kind = "todo"
            elif raw_kind in ("fact", "memory"):
                kind = "fact"
            else:
                kind = "note"
            due_at, due_label = parse_relative_due(body, now=now) if kind == "todo" else (None, "")
            return CaptureItem(kind=kind, text=body, due_at=due_at, due_label=due_label)

        due_at, due_label = parse_relative_due(redacted, now=now)
        is_code = bool(_CODE_DOMAIN_RE.search(redacted) and _CODE_ACTION_RE.search(redacted))
        is_fact = bool(_FACT_CUE_RE.search(redacted)) and not bool(
            re.search(r"\b(?:yaad\s+dilana|yaad\s+dila\s+dena|yaad\s+dila\s+do|remind)\b", redacted, re.IGNORECASE)
        )
        is_todo = bool(_TODO_CUE_RE.search(redacted)) or (due_at is not None)

        if is_code and not (due_at is not None and re.search(r"\b(?:remind|yaad\s+dilana)\b", redacted, re.IGNORECASE)):
            return CaptureItem(kind="code_task", text=redacted)
        if is_fact and due_at is None:
            cleaned_fact = re.sub(
                r"^(?:yeh\s+|ye\s+)?(?:yaad\s+(?:rakhna|rakho)|remember\s+that)(?:\s+(?:ki|that))?\s*[:,-]?\s*",
                "",
                redacted,
                flags=re.IGNORECASE,
            ).strip()
            return CaptureItem(kind="fact", text=cleaned_fact or redacted)
        if is_todo:
            return CaptureItem(kind="todo", text=redacted, due_at=due_at, due_label=due_label)
        return CaptureItem(kind="note", text=redacted)

    def _try_llm_split(
        self,
        cleaned_text: str,
        llm_fn: Callable[[str], Any],
        *,
        now: Optional[datetime] = None,
    ) -> Optional[list[CaptureItem]]:
        try:
            raw = llm_fn(cleaned_text)
        except Exception as exc:
            logger.debug("VoiceCaptureTriage LLM refinement failed, falling back offline: %s", exc)
            return None

        parsed: Any = raw
        if isinstance(raw, str):
            s = raw.strip()
            # Extract JSON array even if wrapped in markdown code fences
            m_arr = re.search(r"\[.*\]", s, re.DOTALL)
            if not m_arr:
                return None
            try:
                parsed = json.loads(m_arr.group(0))
            except json.JSONDecodeError:
                return None

        if not isinstance(parsed, list) or not parsed:
            return None

        items: list[CaptureItem] = []
        for entry in parsed:
            if not isinstance(entry, dict):
                continue
            kind = str(entry.get("kind") or "note").strip().lower()
            if kind not in VALID_CAPTURE_KINDS:
                kind = "note"
            text = redact_secrets(re.sub(r"\s+", " ", str(entry.get("text") or "")).strip())
            if not text:
                continue
            due_at: Optional[datetime] = None
            due_label = str(entry.get("due_label") or "").strip()
            if kind == "todo":
                parsed_due, parsed_label = parse_relative_due(text, now=now)
                due_at = parsed_due
                if not due_label and parsed_label:
                    due_label = parsed_label
            items.append(
                CaptureItem(
                    kind=kind,
                    text=text,
                    due_at=due_at,
                    due_label=due_label,
                    topic=str(entry.get("topic") or "").strip()[:48],
                )
            )
        return items if items else None

    def split_and_classify(
        self,
        text: str,
        *,
        llm_fn: Optional[Callable[[str], Any]] = None,
        now: Optional[datetime] = None,
    ) -> list[CaptureItem]:
        """Split a Hinglish/English voice note into typed `CaptureItem`s."""
        cleaned = self._strip_trigger(text)
        if not cleaned:
            return []

        if llm_fn is not None:
            llm_items = self._try_llm_split(cleaned, llm_fn, now=now)
            if llm_items:
                return llm_items

        clauses = self._split_clauses_offline(cleaned)
        items: list[CaptureItem] = []
        for clause in clauses:
            item = self._classify_clause(clause, now=now)
            if item.text:
                items.append(item)
        return items

    # ------------------------------------------------------------------
    # Brain-First Deduplication (Daily Vault + SecondBrainRAG)
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_vault_bullets(daily_path: Path) -> list[str]:
        if not daily_path.is_file():
            return []
        try:
            lines = daily_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        bullets: list[str] = []
        for ln in lines:
            s = ln.strip()
            if s.startswith("- "):
                bullets.append(s)
        return bullets

    def _is_duplicate_in_daily(self, item_text: str, existing_bullets: list[str]) -> bool:
        for bullet in existing_bullets:
            if _text_similarity(item_text, bullet) >= self.dedupe_threshold:
                return True
        return False

    def _is_duplicate_in_second_brain(self, item_text: str) -> bool:
        sb = self.second_brain
        if sb is None or not hasattr(sb, "search"):
            return False
        try:
            hits = sb.search(item_text, top_k=3)
        except Exception as exc:
            logger.debug("SecondBrain dedupe lookup failed: %s", exc)
            return False
        if not hits:
            return False

        item_tokens = _normalize_tokens(item_text)
        for hit in hits:
            snippet = str(getattr(hit, "snippet", "") or getattr(hit, "text", "") or "")
            heading = str(getattr(hit, "heading", "") or "")
            combined = f"{heading} {snippet}".strip()
            if not combined:
                continue
            # Direct normalized substring match inside snippet
            norm_item = _normalize_exact(item_text)
            norm_hit = _normalize_exact(combined)
            if norm_item and len(norm_item) >= 12 and norm_item in norm_hit:
                return True
            if _text_similarity(item_text, combined) >= self.dedupe_threshold:
                return True
            # High token containment against longer RAG chunks
            if len(item_tokens) >= 4:
                hit_tokens = _normalize_tokens(combined)
                if hit_tokens and (len(item_tokens & hit_tokens) / len(item_tokens)) >= 0.85:
                    return True
        return False

    # ------------------------------------------------------------------
    # Vault Filing & Single-Step Undo
    # ------------------------------------------------------------------

    def _daily_vault_path(self, now: datetime) -> Path:
        daily_dir = _ensure_vault_dirs(self.vault_dir)
        return daily_dir / f"{now.strftime('%Y-%m-%d')}.md"

    @staticmethod
    def _format_vault_bullet(item: CaptureItem) -> str:
        safe_text = redact_secrets(item.text)
        if item.kind == "todo":
            due_part = f" (due: {item.due_label})" if item.due_label else ""
            return f"- [ ] {safe_text}{due_part}"
        if item.kind == "fact":
            return f"- [Fact] {safe_text}"
        if item.kind == "code_task":
            return f"- [Code Task] {safe_text}"
        return f"- [Note] {safe_text}"

    @staticmethod
    def _build_daily_header(date_str: str) -> str:
        return (
            "---\n"
            f"date: {date_str}\n"
            "tags: [perla-capture]\n"
            "---\n\n"
            f"# Daily Capture — {date_str}\n"
        )

    def triage_and_file(
        self,
        text: str,
        *,
        llm_fn: Optional[Callable[[str], Any]] = None,
        now: Optional[datetime] = None,
    ) -> FilingReceipt:
        """Split, classify, deduplicate against brain/vault, file to Obsidian vault, and wire stores."""
        ts = now if now is not None else datetime.now().astimezone()
        if ts.tzinfo is None:
            ts = ts.astimezone()
        date_str = ts.strftime("%Y-%m-%d")
        time_str = ts.strftime("%H:%M")

        items = self.split_and_classify(text, llm_fn=llm_fn, now=ts)

        with self._lock:
            daily_path = self._daily_vault_path(ts)
            existing_bullets = self._extract_vault_bullets(daily_path)
            seen_in_batch: list[str] = []

            for item in items:
                # Privacy guard BEFORE writing to daily Markdown vault, todos, or personal memory!
                if contains_sensitive_secret(item.text):
                    item.blocked_secret = True
                    continue
                if self._is_duplicate_in_daily(item.text, existing_bullets) or self._is_duplicate_in_daily(
                    item.text, seen_in_batch
                ):
                    item.deduped = True
                    item.dedupe_source = "daily_vault"
                elif self._is_duplicate_in_second_brain(item.text):
                    item.deduped = True
                    item.dedupe_source = "second_brain"
                else:
                    seen_in_batch.append(item.text)

            filing_id = secrets.token_hex(4)
            start_marker = f"<!-- perla-filing:{filing_id}:start -->"
            end_marker = f"<!-- perla-filing:{filing_id}:end -->"

            to_file = [it for it in items if not it.deduped and not it.blocked_secret]
            created_todo_ids: list[int] = []
            created_fact_ids: list[int] = []

            if to_file:
                existing_content = ""
                if daily_path.is_file():
                    try:
                        existing_content = daily_path.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        existing_content = ""
                if not existing_content.strip():
                    existing_content = self._build_daily_header(date_str)

                block_lines = [
                    "",
                    start_marker,
                    f"## Capture {time_str} (`{filing_id}`)",
                    *[self._format_vault_bullet(it) for it in to_file],
                    end_marker,
                    "",
                ]
                new_content = existing_content.rstrip("\n") + "\n" + "\n".join(block_lines)
                _atomic_write_private(daily_path, new_content)

                # Wire todos -> NotesAndTimersManager (re-checked for secrets)
                if self.notes_manager is not None:
                    for it in to_file:
                        if it.kind != "todo" or contains_sensitive_secret(it.text):
                            continue
                        todo_label = (
                            f"{it.text} (due: {it.due_label})" if it.due_label else it.text
                        )
                        try:
                            if hasattr(self.notes_manager, "add_todo_item"):
                                created = self.notes_manager.add_todo_item(todo_label)
                                if isinstance(created, dict) and isinstance(created.get("id"), int):
                                    created_todo_ids.append(int(created["id"]))
                            elif hasattr(self.notes_manager, "add_todo"):
                                self.notes_manager.add_todo(todo_label)
                        except Exception as exc:
                            logger.debug("VoiceCaptureTriage todo wiring failed: %s", exc)

                # Wire facts -> PersonalMemoryManager using direct created_id (race-free)
                if self.personal_memory is not None:
                    for it in to_file:
                        if it.kind != "fact" or contains_sensitive_secret(it.text):
                            continue
                        try:
                            res = self.personal_memory.remember(it.text)
                            created_id = getattr(res, "created_id", None)
                            if isinstance(created_id, int):
                                created_fact_ids.append(created_id)
                        except Exception as exc:
                            logger.debug("VoiceCaptureTriage memory wiring failed: %s", exc)

            receipt = FilingReceipt(
                filing_id=filing_id,
                vault_file=daily_path,
                block_marker=start_marker,
                items=items,
                created_todo_ids=created_todo_ids,
                created_fact_ids=created_fact_ids,
                created_at=ts,
            )
            self._receipts[filing_id] = receipt
            if to_file:
                self._last_filing_id = filing_id
            while len(self._receipts) > self.max_receipts:
                oldest_key = next(iter(self._receipts))
                self._receipts.pop(oldest_key, None)

        log_event(
            "voice_capture_filed",
            filing_id=filing_id,
            filed=len(to_file),
            deduped=len(receipt.deduped_items),
            todos=len(receipt.todos),
            facts=len(receipt.facts),
            code_tasks=len(receipt.code_tasks),
        )
        return receipt

    def undo_filing(self, filing_id: Optional[str] = None) -> tuple[bool, str]:
        """Atomically roll back a filed capture block, its created todos, and created facts."""
        with self._lock:
            target_id = (filing_id or "").strip() or (self._last_filing_id or "")
            if not target_id:
                return (False, "Undo ke liye koi recent filing nahi mili.")
            receipt = self._receipts.get(target_id)
            if receipt is None:
                return (False, f"Filing '{target_id}' nahi mili.")
            if receipt.undone:
                return (False, f"Filing '{target_id}' already undo ho chuki hai.")

            # 1. Remove exact marker block from vault Markdown file
            start_marker = f"<!-- perla-filing:{receipt.filing_id}:start -->"
            end_marker = f"<!-- perla-filing:{receipt.filing_id}:end -->"
            vault_block_removed = False
            if receipt.vault_file.is_file():
                try:
                    raw = receipt.vault_file.read_text(encoding="utf-8", errors="replace")
                    pattern = re.compile(
                        r"\n?" + re.escape(start_marker) + r".*?" + re.escape(end_marker) + r"\n?",
                        re.DOTALL,
                    )
                    updated, sub_count = pattern.subn("\n", raw)
                    if sub_count > 0:
                        vault_block_removed = True
                        updated = re.sub(r"\n{3,}", "\n\n", updated).rstrip("\n") + "\n"
                        _atomic_write_private(receipt.vault_file, updated)
                except OSError as exc:
                    return (False, redact_secrets(f"Vault rollback failed: {exc}"))

            # 2. Delete created todo IDs
            removed_todos = 0
            if self.notes_manager is not None and hasattr(self.notes_manager, "delete_todo_item"):
                for tid in receipt.created_todo_ids:
                    try:
                        if self.notes_manager.delete_todo_item(tid):
                            removed_todos += 1
                    except Exception as exc:
                        logger.debug("Undo todo %s failed: %s", tid, exc)

            # 3. Delete created fact IDs
            removed_facts = 0
            if self.personal_memory is not None and hasattr(self.personal_memory, "delete_fact_by_id"):
                for fid in receipt.created_fact_ids:
                    try:
                        if self.personal_memory.delete_fact_by_id(fid):
                            removed_facts += 1
                    except Exception as exc:
                        logger.debug("Undo fact %s failed: %s", fid, exc)

            receipt.undone = True
            if self._last_filing_id == target_id:
                remaining = [k for k, r in self._receipts.items() if not r.undone and r.filed_items]
                self._last_filing_id = remaining[-1] if remaining else None

        log_event(
            "voice_capture_undone",
            filing_id=receipt.filing_id,
            vault_block_removed=vault_block_removed,
            removed_items=len(receipt.filed_items) if vault_block_removed else 0,
            removed_todos=removed_todos,
            removed_facts=removed_facts,
        )
        vault_part = (
            f"removed {len(receipt.filed_items)} vault item(s)"
            if vault_block_removed
            else "vault block already absent"
        )
        return (
            True,
            f"Undone filing `{receipt.filing_id}`: {vault_part}"
            + (f", {removed_todos} todo(s)" if removed_todos else "")
            + (f", {removed_facts} memory fact(s)" if removed_facts else "")
            + ".",
        )

    @staticmethod
    def format_receipt(filing: FilingReceipt) -> str:
        """Render a concise structured Telegram/voice receipt for a `FilingReceipt`."""
        filed = filing.filed_items
        deduped = filing.deduped_items
        blocked = filing.blocked_secret_items
        date_str = filing.created_at.strftime("%Y-%m-%d")

        if not filing.items:
            return "Capture mein koi actionable item nahi mila."

        if not filed and blocked and not deduped:
            return (
                f"🔒 Privacy Protected ({date_str})\n"
                f"• Refused {len(blocked)} sensitive item(s) — passwords, OTPs, PINs ya API keys vault/todos/memory mein save nahi kiye jaate."
            )

        if not filed and deduped:
            msg = (
                f"📥 Vault Checked ({date_str})\n"
                f"• Skipped {len(deduped)} duplicate(s) already in brain/vault — kuch naya file nahi kiya."
            )
            if blocked:
                msg += f"\n• Privacy: refused {len(blocked)} sensitive item(s)."
            return msg

        lines: list[str] = [f"📥 Filed to Vault (`daily/{date_str}.md` · `{filing.filing_id}`):"]
        if filing.notes:
            lines.append(f"• Notes ({len(filing.notes)}): " + "; ".join(it.text for it in filing.notes))
        if filing.todos:
            todo_strs = [
                f"{it.text} [{it.due_label}]" if it.due_label else it.text
                for it in filing.todos
            ]
            lines.append(f"• Todos ({len(filing.todos)}): " + "; ".join(todo_strs))
        if filing.facts:
            lines.append(f"• Facts ({len(filing.facts)}): " + "; ".join(it.text for it in filing.facts))
        if filing.code_tasks:
            lines.append(
                f"• Code Tasks ({len(filing.code_tasks)}): "
                + "; ".join(it.text for it in filing.code_tasks)
            )
        if deduped:
            lines.append(f"• Deduped: skipped {len(deduped)} duplicate(s) already in brain/vault.")
        if blocked:
            lines.append(
                f"• Privacy: refused {len(blocked)} sensitive item(s) (passwords/OTPs/PINs/API keys)."
            )

        return redact_secrets("\n".join(lines))
