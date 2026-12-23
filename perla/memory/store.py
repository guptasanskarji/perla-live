"""Local persistent Personal Memory store backed by Markdown files + SQLite FTS5.

Storage layout (default ``~/.perla/memory/``):
- ``USER.md``            Editable user profile template (created on first write).
- ``MEMORY.md``          Bullet list of long-term facts (``- [YYYY-MM-DD] <fact>``).
- ``daily/YYYY-MM-DD.md`` Append-only daily activity/memory log.
- ``memory.db``          Stdlib ``sqlite3`` index + FTS5 virtual table (with ``LIKE`` fallback).
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from perla.memory.semantic import (
    SemanticMemoryIndex,
    compute_bilingual_sparse_vector,
    reciprocal_rank_fusion,
)
from perla.utils.logging_manager import SECRET_PATTERNS

logger = logging.getLogger(__name__)

DEFAULT_MEMORY_DIR = Path.home() / ".perla" / "memory"

SECRET_REFUSAL_MESSAGE = (
    "Security ke liye main passwords, OTP ya API keys memory mein save nahi karti."
)

_USER_PROFILE_TEMPLATE = (
    "# Perla User Profile\n\n"
    "<!-- Edit this file anytime to customize what Perla knows about you. -->\n\n"
    "- **Name**:\n"
    "- **Preferred Language**: Hinglish / English\n"
    "- **Primary Tools**:\n"
)

_SENSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    *SECRET_PATTERNS,
    re.compile(r"\b(?:password|passwd|passcode)\b", re.IGNORECASE),
    re.compile(r"\botp\b", re.IGNORECASE),
    re.compile(r"\b(?:api|secret|private)[\s_-]*key\b", re.IGNORECASE),
    re.compile(r"\baccess[\s_-]*token\b", re.IGNORECASE),
    re.compile(r"\b(?:credit|debit)[\s_-]*card\b", re.IGNORECASE),
    re.compile(r"\bcvv\b", re.IGNORECASE),
    re.compile(r"\bpin\s+is\b", re.IGNORECASE),
    re.compile(r"\b(?:my|mera|meri|atm|bank|upi|card)\s+pin\b", re.IGNORECASE),
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        # English
        "a", "about", "also", "an", "and", "any", "are", "as", "at", "back", "be",
        "been", "being", "but", "by", "can", "could", "did", "do", "does", "doing",
        "done", "for", "from", "get", "give", "got", "had", "has", "have", "having",
        "he", "help", "her", "here", "hers", "him", "his", "how", "i", "if", "in",
        "into", "is", "it", "its", "just", "know", "let", "like", "make", "may",
        "me", "might", "more", "most", "must", "my", "need", "no", "not", "now",
        "of", "off", "on", "one", "only", "or", "other", "our", "out", "over",
        "please", "really", "right", "said", "same", "say", "see", "she", "should",
        "so", "some", "still", "such", "take", "tell", "than", "that", "the",
        "their", "them", "then", "there", "these", "they", "thing", "think", "this",
        "those", "to", "too", "try", "up", "us", "use", "very", "want", "was",
        "way", "we", "well", "were", "what", "when", "where", "which", "while",
        "who", "why", "will", "with", "would", "yes", "yet", "you", "your", "yours",
        # Hinglish
        "aap", "aapko", "ab", "abhi", "aur", "baare", "bare", "bata", "batao",
        "bhi", "de", "dena", "ek", "haan", "hai", "hain", "ham", "han", "hey", "hi",
        "ho", "hum", "isko", "ka", "kab", "kahan", "kaise", "kar", "kardo", "karke",
        "karna", "karo", "kaun", "ke", "ki", "ko", "koi", "kuch", "kya", "kyun",
        "liye", "main", "me", "mein", "mera", "mere", "meri", "mujhe", "mujhko",
        "na", "nahi", "ne", "nhi", "par", "pe", "perla", "saath", "sab", "se",
        "tha", "the", "thi", "toh", "tum", "tumhe", "usko", "wala", "wale", "wali",
        "wo", "woh", "ya", "ye", "yeh",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

# Voice command patterns (ordered from most specific to most general)
_RECALL_ALL_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"(?:tumhe\s+|aapko\s+|tujhe\s+)?mere\s+ba+re\s+me(?:in)?\s+kya(?:\s+kya)?\s+yaad\s+hai"
    r"|kya(?:\s+kya)?\s+yaad\s+hai\s+mere\s+ba+re\s+me(?:in)?"
    r"|what(?:\s+all)?\s+do\s+you\s+(?:remember|know)\s+about\s+me"
    r"|what(?:\s+all)?\s+do\s+you\s+remember"
    r"|(?:show|list|read|tell\s+me)\s+(?:all\s+)?(?:my\s+)?memor(?:y|ies)"
    r"|(?:meri\s+)?(?:saari\s+|sari\s+|all\s+)?memor(?:y|ies)\s+(?:batao|bata\s+do|dikhao|dikha\s+do|padho|sunao)"
    r")$",
    re.IGNORECASE,
)

_RECALL_TOPIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:tumhe\s+|aapko\s+)?(?P<topic>.+?)\s+ke\s+ba+re\s+me(?:in)?\s+kya(?:\s+kya)?\s+yaad\s+hai$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?kya(?:\s+kya)?\s+yaad\s+hai\s+(?P<topic>.+?)\s+ke\s+ba+re\s+me(?:in)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:what(?:\s+all)?\s+do\s+you\s+remember|do\s+you\s+remember\s+anything)\s+about\s+(?P<topic>.+)$",
        re.IGNORECASE,
    ),
)

_FORGET_LAST_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"forget\s+(?:that|this|the\s+last(?:\s+(?:one|thing|fact|memory))?|my\s+last\s+memory|last\s+memory)"
    r"|(?:pichh?li\s+baat|last\s+memory|woh|wo|use|yeh|ye)\s+(?:ko\s+)?bhool\s+jao"
    r"|bhool\s+jao\s+(?:pichh?li\s+baat|last\s+memory|woh|wo|use|yeh|ye)"
    r")$",
    re.IGNORECASE,
)

_FORGET_TOPIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?bhool\s+jao(?:\s+(?:ki|about|ke\s+ba+re\s+me(?:in)?))?(?:\s+(?P<topic>.*))?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?(?P<topic>.+?)\s+(?:ke\s+ba+re\s+me(?:in)?\s+|ko\s+)?bhool\s+jao$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?forget(?:\s+(?:about|that))?(?:\s+(?P<topic>.*))?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:delete|remove)\s+(?:my\s+)?memory\s+(?:about|of|for)\s+(?P<topic>.+)$",
        re.IGNORECASE,
    ),
)

_REMEMBER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "explicit",
        re.compile(
            r"^(?:please\s+|perla\s+)?(?:yeh\s+|ye\s+)?yaad\s+(?:rakhna|rakho)(?:\s+(?:ki|that))?\s*[:,-]?\s*(?P<fact>.*)$",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit",
        re.compile(
            r"^(?:please\s+|perla\s+)?remember\s+(?:that|ki)\s*[:,-]?\s*(?P<fact>.*)$",
            re.IGNORECASE,
        ),
    ),
    (
        "bare_remember",
        re.compile(
            r"^(?:please\s+|perla\s+)?remember\s*[:,-]?\s*(?P<fact>.*)$",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit",
        re.compile(
            r"^(?:please\s+|perla\s+)?save\s+(?:this\s+|that\s+)?(?:to|in)\s+(?:my\s+)?memory(?:\s+(?:that|ki))?\s*[:,-]?\s*(?P<fact>.*)$",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit",
        re.compile(
            r"^(?:please\s+|perla\s+)?(?:yeh\s+|ye\s+)?memory\s+me(?:in)?\s+save\s+(?:karo|kar\s+do|kar\s+lo)(?:\s+(?:ki|that))?\s*[:,-]?\s*(?P<fact>.*)$",
            re.IGNORECASE,
        ),
    ),
)

_QUESTION_STARTER_RE = re.compile(
    r"^(?:how|what|why|when|where|who|which|whether)\b",
    re.IGNORECASE,
)


_USER_KEY_VALUE_RE = re.compile(r"^[-*•]?\s*(?:\*\*)?([^:*]+?)(?:\*\*)?\s*:\s*(.*)$")
_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {"", "-", "n/a", "na", "none", "tbd", "todo", "<none>", "<name>", "<your name>"}
)
_DEFAULT_PROFILE_TEMPLATE_LINES: frozenset[str] = frozenset(
    {
        "- **preferred language**: hinglish / english",
        "preferred language: hinglish / english",
    }
)
_DISTILL_FACT_CUE_RE = re.compile(
    r"\b(?:i prefer|i like|i dislike|i hate|i avoid|i use|i work|my name is|my stack|my project|"
    r"always|never|don't like|dont like|pasand|nahi pasand|mera|meri|mere|mujhe|subah|shaam|yaad)\b",
    re.IGNORECASE,
)


def parse_user_profile_markdown(raw: str, max_chars: int = 200) -> str:
    """Parse customized fields from USER.md, ignoring unfilled template placeholders."""
    if not raw or max_chars <= 0:
        return ""
    if raw.strip() == _USER_PROFILE_TEMPLATE.strip():
        return ""

    kept: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("<!--"):
            continue
        if s.lower() in _DEFAULT_PROFILE_TEMPLATE_LINES:
            continue
        m = _USER_KEY_VALUE_RE.match(s)
        if m:
            key = m.group(1).strip(" *-_")
            val = m.group(2).strip(" *")
            if not key or val.lower() in _PLACEHOLDER_VALUES:
                continue
            if contains_sensitive_secret(val):
                continue
            kept.append(f"{key}: {val}")
        else:
            clean = s.lstrip("-*• ").strip()
            if not clean or clean.endswith(":") or clean.endswith(":**"):
                continue
            if contains_sensitive_secret(clean):
                continue
            kept.append(clean)

    if not kept:
        return ""
    joined = " | ".join(kept)
    if len(joined) > max_chars:
        joined = joined[: max(1, max_chars - 3)].rstrip(" |,;-:") + "..."
    return joined


def contains_sensitive_secret(text: str) -> bool:
    """Return True if text appears to contain a password, OTP, API key, card, CVV, or PIN."""
    if not text:
        return False
    return any(pat.search(text) for pat in _SENSITIVE_PATTERNS)


def _normalize_fact_key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip(" .,!?-—\t\r\n")).lower()


def _extract_keywords(query: str, max_keywords: int = 8) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in _TOKEN_RE.findall((query or "").lower()):
        if len(raw) < 2 or raw in _STOPWORDS or raw in seen:
            continue
        seen.add(raw)
        out.append(raw)
        if len(out) >= max_keywords:
            break
    return out


@dataclass(frozen=True)
class MemoryEntry:
    id: int
    created_at: str
    fact: str


@dataclass
class MemoryResult:
    matched: bool
    action: str = ""
    title: str = ""
    message: str = ""
    speak: bool = True
    created_id: Optional[int] = None


def _is_missing_fts5_error(exc: sqlite3.OperationalError) -> bool:
    """Return True only when FTS5 module/table is genuinely absent (NOT on transient lock errors)."""
    msg = str(exc).lower()
    return (
        "no such module: fts5" in msg
        or "no such table: memories_fts" in msg
        or "fts5" in msg and "unavailable" in msg
    )


class PersonalMemoryManager:
    """
    Persistent local personal memory stored as human-editable Markdown + SQLite FTS5 index.
    All voice commands execute locally in ~1 ms without hitting an LLM.
    """

    def __init__(self, memory_dir: Optional[Path] = None) -> None:
        self.memory_dir = Path(memory_dir) if memory_dir is not None else DEFAULT_MEMORY_DIR
        self.user_path = self.memory_dir / "USER.md"
        self.memory_path = self.memory_dir / "MEMORY.md"
        self.daily_dir = self.memory_dir / "daily"
        self.db_path = self.memory_dir / "memory.db"
        self._lock = threading.RLock()
        self._fts5_available: Optional[bool] = None
        self._semantic = SemanticMemoryIndex()

    # ------------------------------------------------------------------
    # SQLite & Markdown storage helpers
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
        except sqlite3.OperationalError:
            pass
        return conn

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                fact TEXT NOT NULL
            )
            """
        )
        if self._fts5_available is not False:
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                        fact,
                        tokenize='porter unicode61'
                    )
                    """
                )
                self._fts5_available = True
            except sqlite3.OperationalError as exc:
                if _is_missing_fts5_error(exc):
                    self._fts5_available = False
        self._semantic.ensure_schema(conn)
        conn.commit()

    def _ensure_store(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.daily_dir.mkdir(parents=True, exist_ok=True)
        if not self.user_path.exists():
            self.user_path.write_text(_USER_PROFILE_TEMPLATE, encoding="utf-8")
        if not self.memory_path.exists():
            self.memory_path.write_text("# Perla Personal Memory\n\n", encoding="utf-8")
        with closing(self._connect()) as conn:
            self._init_schema(conn)

    def _rewrite_memory_markdown(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            "SELECT created_at, fact FROM memories ORDER BY id ASC"
        ).fetchall()
        lines = ["# Perla Personal Memory", ""]
        for row in rows:
            date_part = str(row["created_at"])[:10]
            lines.append(f"- [{date_part}] {row['fact']}")
        content = "\n".join(lines) + "\n"
        tmp_path = self.memory_path.with_name(
            f".{self.memory_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, self.memory_path)

    def _append_daily_log(self, verb: str, fact: str, now: Optional[datetime] = None) -> None:
        ts = now or datetime.now()
        date_str = ts.strftime("%Y-%m-%d")
        time_str = ts.strftime("%H:%M")
        self.daily_dir.mkdir(parents=True, exist_ok=True)
        daily_path = self.daily_dir / f"{date_str}.md"
        if not daily_path.exists():
            daily_path.write_text(f"# Perla Daily Log — {date_str}\n\n", encoding="utf-8")
        with open(daily_path, "a", encoding="utf-8") as f:
            f.write(f"- [{time_str}] {verb}: {fact}\n")

    def _has_fts5_table(self, conn: sqlite3.Connection) -> bool:
        if self._fts5_available is False:
            return False
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memories_fts'"
        ).fetchone()
        return row is not None

    # ------------------------------------------------------------------
    # Core CRUD & Search API
    # ------------------------------------------------------------------

    def count_facts(self) -> int:
        """Return total number of stored long-term facts (fast, read-only)."""
        with self._lock:
            if not self.db_path.is_file():
                return 0
            try:
                with closing(self._connect()) as conn:
                    row = conn.execute("SELECT COUNT(*) AS cnt FROM memories").fetchone()
                    return int(row["cnt"]) if row is not None else 0
            except sqlite3.Error as exc:
                logger.debug("Memory count_facts failed: %s", exc)
                return 0

    def list_facts(self, limit: Optional[int] = None) -> list[MemoryEntry]:
        """Return stored memories ordered newest-first (or all if limit is None)."""
        with self._lock:
            if not self.db_path.is_file():
                return []
            try:
                with closing(self._connect()) as conn:
                    if limit is not None:
                        rows = conn.execute(
                            "SELECT id, created_at, fact FROM memories ORDER BY id DESC LIMIT ?",
                            (max(0, int(limit)),),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT id, created_at, fact FROM memories ORDER BY id DESC"
                        ).fetchall()
                    return [
                        MemoryEntry(
                            id=int(r["id"]),
                            created_at=str(r["created_at"]),
                            fact=str(r["fact"]),
                        )
                        for r in rows
                    ]
            except sqlite3.Error as exc:
                logger.debug("Memory list_facts failed: %s", exc)
                return []

    def get_user_profile_summary(self, max_chars: int = 200) -> str:
        """Read customized fields from USER.md, ignoring default unfilled template lines."""
        if not self.user_path.is_file():
            return ""
        try:
            raw = self.user_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return parse_user_profile_markdown(raw, max_chars=max_chars)

    def _lexical_search_ids(
        self,
        conn: sqlite3.Connection,
        query: str,
        limit: int,
    ) -> list[int]:
        keywords = _extract_keywords(query)
        clean_raw = re.sub(r"\s+", " ", (query or "")).strip().lower()
        if not keywords and not clean_raw:
            return []

        if keywords and self._has_fts5_table(conn):
            fts_query = " OR ".join(f'"{tok}"' for tok in keywords)
            try:
                rows = conn.execute(
                    """
                    SELECT m.id
                    FROM memories_fts f
                    JOIN memories m ON m.id = f.rowid
                    WHERE memories_fts MATCH ?
                    ORDER BY bm25(memories_fts) ASC, m.id DESC
                    LIMIT ?
                    """,
                    (fts_query, max(1, int(limit))),
                ).fetchall()
                if rows:
                    return [int(r["id"]) for r in rows]
            except sqlite3.OperationalError as exc:
                if _is_missing_fts5_error(exc):
                    self._fts5_available = False

        # LIKE fallback (when FTS5 unavailable or substring-only topic match)
        search_terms = keywords or ([clean_raw] if len(clean_raw) >= 2 else [])
        if not search_terms:
            return []
        clauses = " OR ".join("LOWER(fact) LIKE ?" for _ in search_terms)
        params = [f"%{term}%" for term in search_terms]
        rows = conn.execute(
            f"SELECT id, fact FROM memories WHERE {clauses} ORDER BY id DESC",
            params,
        ).fetchall()
        if not rows:
            return []

        scored: list[tuple[int, int]] = []
        for r in rows:
            fact_low = str(r["fact"]).lower()
            hits = sum(1 for term in search_terms if term in fact_low)
            scored.append((hits, int(r["id"])))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[1] for item in scored[: max(1, int(limit))]]

    def search_facts(
        self,
        query: str,
        limit: int = 5,
        *,
        semantic: bool = True,
    ) -> list[MemoryEntry]:
        """Hybrid search combining SQLite FTS5 BM25 + semantic cosine via Reciprocal Rank Fusion."""
        keywords = _extract_keywords(query)
        clean_raw = re.sub(r"\s+", " ", (query or "")).strip().lower()
        if not keywords and not clean_raw:
            return []

        eff_limit = max(1, int(limit))
        fetch_k = max(eff_limit * 3, 12)

        with self._lock:
            if not self.db_path.is_file():
                return []
            try:
                with closing(self._connect()) as conn:
                    fts_ids = self._lexical_search_ids(conn, query, limit=fetch_k)
                    vec_ids: list[int] = []
                    if semantic:
                        sem_hits = self._semantic.search_semantic(
                            conn,
                            query,
                            limit=fetch_k,
                        )
                        vec_ids = [mid for mid, _score in sem_hits]

                    if semantic and (fts_ids or vec_ids):
                        fused = reciprocal_rank_fusion(fts_ids, vec_ids, k=60, limit=eff_limit)
                        ordered_ids = [mid for mid, _score in fused]
                    else:
                        ordered_ids = fts_ids[:eff_limit]

                    if not ordered_ids:
                        return []

                    placeholders = ",".join("?" for _ in ordered_ids)
                    rows = conn.execute(
                        f"SELECT id, created_at, fact FROM memories WHERE id IN ({placeholders})",
                        ordered_ids,
                    ).fetchall()
                    by_id = {
                        int(r["id"]): MemoryEntry(
                            id=int(r["id"]),
                            created_at=str(r["created_at"]),
                            fact=str(r["fact"]),
                        )
                        for r in rows
                    }
                    return [by_id[mid] for mid in ordered_ids if mid in by_id]
            except sqlite3.Error as exc:
                logger.debug("Memory search_facts failed: %s", exc)
                return []

    def relevant_context(
        self,
        query: str,
        max_items: int = 3,
        max_chars: int = 320,
    ) -> str:
        """
        Return a compact single-line memory prefix ``[Perla Memory: fact1; fact2]``
        when genuine matches exist for ``query``, or ``""`` when nothing matches.
        """
        if max_items <= 0 or max_chars <= 0:
            return ""
        keywords = _extract_keywords(query)
        if not keywords and not compute_bilingual_sparse_vector(query):
            return ""

        matches = self.search_facts(query, limit=max_items, semantic=True)
        if not matches:
            return ""

        prefix = "[Perla Memory: "
        suffix = "]"
        min_frame = len(prefix) + len(suffix) + 4
        if max_chars < min_frame:
            return ""

        budget = max_chars - len(prefix) - len(suffix)
        chosen: list[str] = []
        used = 0
        for entry in matches[:max_items]:
            clean_fact = " ".join(entry.fact.split())
            if not clean_fact:
                continue
            sep = "; " if chosen else ""
            needed = len(sep) + len(clean_fact)
            if used + needed <= budget:
                chosen.append(clean_fact)
                used += needed
            elif not chosen:
                trimmed = clean_fact[: max(1, budget - 3)].rstrip(" ,;:-") + "..."
                chosen.append(trimmed)
                break
            else:
                break

        if not chosen:
            return ""
        return f"{prefix}{'; '.join(chosen)}{suffix}"

    def format_memory_context(
        self,
        query: str,
        max_items: int = 3,
        max_chars: int = 320,
        *,
        user_profile_max_chars: int = 200,
    ) -> str:
        """Combine customized USER.md profile summary + relevant personal memory facts."""
        parts: list[str] = []
        profile = self.get_user_profile_summary(max_chars=user_profile_max_chars)
        if profile:
            parts.append(f"[Perla User: {profile}]")
        mem_ctx = self.relevant_context(query, max_items=max_items, max_chars=max_chars)
        if mem_ctx:
            parts.append(mem_ctx)
        return " ".join(parts)

    def distill_daily_summary(
        self,
        turns: list[Any],
        *,
        save_to_daily: bool = True,
        save_facts: bool = False,
        max_bullets: int = 6,
    ) -> dict[str, Any]:
        """Opt-in daily session distillation strictly guarded by ``contains_sensitive_secret()``."""
        bullets: list[str] = []
        candidate_facts: list[str] = []
        seen_keys: set[str] = set()
        skipped_secrets = 0

        for item in turns or []:
            if isinstance(item, dict):
                role = str(item.get("role") or "user").strip().lower()
                text = str(item.get("content") or "").strip()
                pairs = [(role, text)]
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                pairs = [("user", str(item[0] or "").strip()), ("assistant", str(item[1] or "").strip())]
            else:
                pairs = [("user", str(item or "").strip())]

            for role, text in pairs:
                clean = re.sub(r"\s+", " ", text).strip()
                if not clean:
                    continue
                if contains_sensitive_secret(clean):
                    skipped_secrets += 1
                    continue
                if role != "user":
                    continue
                key = _normalize_fact_key(clean)
                if not key or key in seen_keys:
                    continue
                seen_keys.add(key)
                clipped = clean if len(clean) <= 180 else clean[:177].rstrip() + "..."
                if len(bullets) < max(1, int(max_bullets)):
                    bullets.append(clipped)
                if _DISTILL_FACT_CUE_RE.search(clean) and len(clean) >= 12:
                    candidate_facts.append(clipped)

        summary = "; ".join(bullets)
        daily_path_str = ""
        if save_to_daily and bullets:
            with self._lock:
                self._ensure_store()
                now = datetime.now()
                self._append_daily_log("Distilled", summary, now=now)
                daily_path_str = str(self.daily_dir / f"{now.strftime('%Y-%m-%d')}.md")

        saved_facts: list[str] = []
        if save_facts:
            for fact in candidate_facts[:3]:
                if contains_sensitive_secret(fact):
                    skipped_secrets += 1
                    continue
                res = self.remember(fact)
                if res.action == "remember":
                    saved_facts.append(fact)

        return {
            "summary": summary,
            "bullets": bullets,
            "saved_facts": saved_facts,
            "skipped_secrets": skipped_secrets,
            "daily_path": daily_path_str,
        }

    # ------------------------------------------------------------------
    # High-level Memory Operations
    # ------------------------------------------------------------------

    def remember(self, raw_fact: str) -> MemoryResult:
        fact = re.sub(r"\s+", " ", (raw_fact or "")).strip(" \t\r\n")
        if not fact:
            return MemoryResult(
                matched=True,
                action="remember",
                title="Perla · Memory",
                message="Kya yaad rakhna hai? Jaise bolo: yaad rakhna mujhe black coffee pasand hai.",
            )

        if contains_sensitive_secret(fact):
            return MemoryResult(
                matched=True,
                action="blocked",
                title="Perla · Memory",
                message=SECRET_REFUSAL_MESSAGE,
            )

        norm_key = _normalize_fact_key(fact)
        if not norm_key:
            return MemoryResult(
                matched=True,
                action="remember",
                title="Perla · Memory",
                message="Kya yaad rakhna hai? Jaise bolo: yaad rakhna mujhe black coffee pasand hai.",
            )

        created_id: Optional[int] = None
        with self._lock:
            try:
                self._ensure_store()
                now = datetime.now()
                created_at = now.strftime("%Y-%m-%d %H:%M:%S")
                with closing(self._connect()) as conn:
                    self._init_schema(conn)
                    existing_rows = conn.execute("SELECT id, fact FROM memories").fetchall()
                    for row in existing_rows:
                        if _normalize_fact_key(str(row["fact"])) == norm_key:
                            return MemoryResult(
                                matched=True,
                                action="remember",
                                title="Perla · Remembered",
                                message=f"Yeh mujhe pehle se yaad hai: {row['fact']}",
                            )

                    cur = conn.execute(
                        "INSERT INTO memories (created_at, fact) VALUES (?, ?)",
                        (created_at, fact),
                    )
                    row_id = cur.lastrowid
                    if row_id is not None:
                        created_id = int(row_id)
                    if self._has_fts5_table(conn) and row_id is not None:
                        try:
                            conn.execute(
                                "INSERT INTO memories_fts (rowid, fact) VALUES (?, ?)",
                                (row_id, fact),
                            )
                        except sqlite3.OperationalError as exc:
                            if _is_missing_fts5_error(exc):
                                self._fts5_available = False
                    if row_id is not None:
                        self._semantic.upsert_vector(conn, int(row_id), fact)
                    conn.commit()
                    self._rewrite_memory_markdown(conn)
                self._append_daily_log("Remembered", fact, now=now)
            except (OSError, sqlite3.Error) as exc:
                logger.warning("Failed to save personal memory: %s", exc)
                return MemoryResult(
                    matched=True,
                    action="remember",
                    title="Perla · Memory",
                    message="Memory save karne mein error aa gaya.",
                )

        return MemoryResult(
            matched=True,
            action="remember",
            title="Perla · Remembered",
            message=f"Yaad rakh liya: {fact}",
            created_id=created_id,
        )

    def import_memory_markdown(self, markdown_text: str) -> dict[str, Any]:
        """
        Reconcile human-edited `MEMORY.md` back into SQLite `memory.db`, FTS5, and semantic vectors.

        Guarded by `contains_sensitive_secret()` so secrets are never persisted.
        """
        raw = markdown_text or ""
        if contains_sensitive_secret(raw):
            return {"ok": False, "error": SECRET_REFUSAL_MESSAGE, "count": 0}

        bullet_dated_re = re.compile(r"^[-*•]\s*\[(\d{4}-\d{2}-\d{2})\]\s*(.+)$")
        parsed: list[tuple[Optional[str], str]] = []
        seen_keys: set[str] = set()

        for raw_line in raw.splitlines():
            s = raw_line.strip()
            if not s or s.startswith("#") or s.startswith("<!--") or s.startswith("---"):
                continue
            date_prefix: Optional[str] = None
            m = bullet_dated_re.match(s)
            if m:
                date_prefix = m.group(1)
                fact = re.sub(r"\s+", " ", m.group(2)).strip()
            else:
                fact = re.sub(r"\s+", " ", s.lstrip("-*• ").strip())
            if not fact:
                continue
            if contains_sensitive_secret(fact):
                return {"ok": False, "error": SECRET_REFUSAL_MESSAGE, "count": 0}
            norm = _normalize_fact_key(fact)
            if not norm or norm in seen_keys:
                continue
            seen_keys.add(norm)
            parsed.append((date_prefix, fact))

        with self._lock:
            self._ensure_store()
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with closing(self._connect()) as conn:
                self._init_schema(conn)
                existing_rows = conn.execute("SELECT created_at, fact FROM memories").fetchall()
                existing_dates = {
                    _normalize_fact_key(str(r["fact"])): str(r["created_at"])
                    for r in existing_rows
                }

                conn.execute("DELETE FROM memories")
                if self._has_fts5_table(conn):
                    try:
                        conn.execute("DELETE FROM memories_fts")
                    except sqlite3.OperationalError as exc:
                        if _is_missing_fts5_error(exc):
                            self._fts5_available = False
                try:
                    conn.execute("DELETE FROM memory_vectors")
                except sqlite3.OperationalError:
                    pass

                for date_prefix, fact in parsed:
                    norm = _normalize_fact_key(fact)
                    if norm in existing_dates:
                        created_at = existing_dates[norm]
                    elif date_prefix:
                        created_at = f"{date_prefix} 00:00:00"
                    else:
                        created_at = now_str
                    cur = conn.execute(
                        "INSERT INTO memories (created_at, fact) VALUES (?, ?)",
                        (created_at, fact),
                    )
                    row_id = cur.lastrowid
                    if self._has_fts5_table(conn) and row_id is not None:
                        try:
                            conn.execute(
                                "INSERT INTO memories_fts (rowid, fact) VALUES (?, ?)",
                                (row_id, fact),
                            )
                        except sqlite3.OperationalError as exc:
                            if _is_missing_fts5_error(exc):
                                self._fts5_available = False
                    if row_id is not None:
                        self._semantic.upsert_vector(conn, int(row_id), fact)

                conn.commit()
                self._rewrite_memory_markdown(conn)

        return {"ok": True, "count": len(parsed)}

    def recall_all(self, limit: int = 5) -> MemoryResult:
        entries = self.list_facts(limit=limit)
        if not entries:
            return MemoryResult(
                matched=True,
                action="recall",
                title="Perla · Memory",
                message="Abhi meri memory mein kuch saved nahi hai. Kuch save karne ke liye bolo: yaad rakhna ...",
            )
        items = [f"{idx}. {e.fact}" for idx, e in enumerate(entries, 1)]
        return MemoryResult(
            matched=True,
            action="recall",
            title="Perla · Memory",
            message=f"Mujhe yeh yaad hai: {' '.join(items)}",
        )

    def recall_topic(self, topic: str, limit: int = 4) -> MemoryResult:
        clean_topic = re.sub(r"\s+", " ", (topic or "")).strip(" .,!?-—")
        if not clean_topic or clean_topic.lower() in ("me", "myself", "mere", "mujh", "mujhe"):
            return self.recall_all()

        matches = self.search_facts(clean_topic, limit=limit)
        if not matches:
            return MemoryResult(
                matched=True,
                action="recall",
                title="Perla · Memory",
                message=f"{clean_topic} ke baare mein abhi meri memory mein kuch saved nahi hai.",
            )
        items = [f"{idx}. {e.fact}" for idx, e in enumerate(matches, 1)]
        return MemoryResult(
            matched=True,
            action="recall",
            title="Perla · Memory",
            message=f"{clean_topic} ke baare mein mujhe yeh yaad hai: {' '.join(items)}",
        )

    def forget_last(self) -> MemoryResult:
        with self._lock:
            if not self.db_path.is_file():
                return MemoryResult(
                    matched=True,
                    action="forget",
                    title="Perla · Memory",
                    message="Meri memory abhi khali hai, bhoolne ke liye kuch nahi hai.",
                )
            try:
                now = datetime.now()
                with closing(self._connect()) as conn:
                    self._init_schema(conn)
                    row = conn.execute(
                        "SELECT id, fact FROM memories ORDER BY id DESC LIMIT 1"
                    ).fetchone()
                    if row is None:
                        return MemoryResult(
                            matched=True,
                            action="forget",
                            title="Perla · Memory",
                            message="Meri memory abhi khali hai, bhoolne ke liye kuch nahi hai.",
                        )
                    row_id = int(row["id"])
                    fact = str(row["fact"])
                    conn.execute("DELETE FROM memories WHERE id = ?", (row_id,))
                    if self._has_fts5_table(conn):
                        try:
                            conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (row_id,))
                        except sqlite3.OperationalError as exc:
                            if _is_missing_fts5_error(exc):
                                self._fts5_available = False
                    self._semantic.delete_vectors(conn, [row_id])
                    conn.commit()
                    self._rewrite_memory_markdown(conn)
                self._append_daily_log("Forgot", fact, now=now)
                return MemoryResult(
                    matched=True,
                    action="forget",
                    title="Perla · Forgotten",
                    message=f"Bhool gayi: {fact}",
                )
            except (OSError, sqlite3.Error) as exc:
                logger.warning("Failed to forget last memory: %s", exc)
                return MemoryResult(
                    matched=True,
                    action="forget",
                    title="Perla · Memory",
                    message="Memory delete karne mein error aa gaya.",
                )

    def delete_fact_by_id(self, fact_id: int) -> bool:
        """Delete a single stored fact by its SQLite row ID (for exact filing undo)."""
        with self._lock:
            if not self.db_path.is_file():
                return False
            try:
                with closing(self._connect()) as conn:
                    self._init_schema(conn)
                    row = conn.execute(
                        "SELECT id FROM memories WHERE id = ?",
                        (int(fact_id),),
                    ).fetchone()
                    if row is None:
                        return False
                    conn.execute("DELETE FROM memories WHERE id = ?", (int(fact_id),))
                    if self._has_fts5_table(conn):
                        try:
                            conn.execute(
                                "DELETE FROM memories_fts WHERE rowid = ?",
                                (int(fact_id),),
                            )
                        except sqlite3.OperationalError as exc:
                            if _is_missing_fts5_error(exc):
                                self._fts5_available = False
                    self._semantic.delete_vectors(conn, [int(fact_id)])
                    conn.commit()
                    self._rewrite_memory_markdown(conn)
                return True
            except (OSError, sqlite3.Error) as exc:
                logger.warning("Failed to delete memory id=%s: %s", fact_id, exc)
                return False

    def forget_topic(self, topic: str) -> MemoryResult:
        clean_topic = re.sub(r"\s+", " ", (topic or "")).strip(" .,!?-—")
        if not clean_topic:
            return MemoryResult(
                matched=True,
                action="forget",
                title="Perla · Memory",
                message="Kya bhoolna hai? Jaise bolo: forget coffee, ya forget that.",
            )

        matches = self.search_facts(clean_topic, limit=25, semantic=False)
        if not matches:
            return MemoryResult(
                matched=True,
                action="forget",
                title="Perla · Memory",
                message=f"{clean_topic} se related koi memory nahi mili.",
            )

        with self._lock:
            try:
                now = datetime.now()
                ids = [m.id for m in matches]
                with closing(self._connect()) as conn:
                    self._init_schema(conn)
                    placeholders = ",".join("?" for _ in ids)
                    conn.execute(f"DELETE FROM memories WHERE id IN ({placeholders})", ids)
                    if self._has_fts5_table(conn):
                        try:
                            conn.execute(
                                f"DELETE FROM memories_fts WHERE rowid IN ({placeholders})",
                                ids,
                            )
                        except sqlite3.OperationalError as exc:
                            if _is_missing_fts5_error(exc):
                                self._fts5_available = False
                    self._semantic.delete_vectors(conn, ids)
                    conn.commit()
                    self._rewrite_memory_markdown(conn)
                for m in matches:
                    self._append_daily_log("Forgot", m.fact, now=now)
            except (OSError, sqlite3.Error) as exc:
                logger.warning("Failed to forget topic %r: %s", clean_topic, exc)
                return MemoryResult(
                    matched=True,
                    action="forget",
                    title="Perla · Memory",
                    message="Memory delete karne mein error aa gaya.",
                )

        if len(matches) == 1:
            msg = f"Bhool gayi: {matches[0].fact}"
        else:
            msg = f"{clean_topic} se judi {len(matches)} memories bhool gayi."
        return MemoryResult(
            matched=True,
            action="forget",
            title="Perla · Forgotten",
            message=msg,
        )

    # ------------------------------------------------------------------
    # Unified Voice Command Router
    # ------------------------------------------------------------------

    def handle(self, text: str) -> MemoryResult:
        raw = (text or "").strip()
        cleaned = raw.strip(" .,!?-—")
        if not cleaned:
            return MemoryResult(matched=False)

        # 1. Recall all
        if _RECALL_ALL_RE.match(cleaned):
            return self.recall_all()

        # 2. Recall by topic
        for pat in _RECALL_TOPIC_PATTERNS:
            m = pat.match(cleaned)
            if m:
                return self.recall_topic(m.group("topic"))

        # 3. Forget most recent memory
        if _FORGET_LAST_RE.match(cleaned):
            return self.forget_last()

        # 4. Forget by topic
        for pat in _FORGET_TOPIC_PATTERNS:
            m = pat.match(cleaned)
            if m:
                return self.forget_topic(m.group("topic") or "")

        # 5. Remember new fact (never hijack coding questions or "do you remember...")
        for kind, pat in _REMEMBER_PATTERNS:
            m = pat.match(cleaned)
            if m:
                fact = (m.group("fact") or "").strip()
                if kind == "bare_remember" and fact and _QUESTION_STARTER_RE.match(fact):
                    return MemoryResult(matched=False)
                return self.remember(fact)

        return MemoryResult(matched=False)
