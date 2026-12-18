"""Incremental Local "Second Brain" Folder RAG Indexer & Hybrid RRF Search.

Storage & Retrieval:
- Pure-stdlib ``sqlite3`` with ``PRAGMA journal_mode=WAL`` and ``PRAGMA busy_timeout=5000``.
- ``indexed_files`` tracks ``mtime_ns``, ``size_bytes``, and ``content_hash`` for fast incremental sync.
- ``rag_chunks`` + ``rag_chunks_fts`` (FTS5 BM25 with ``LIKE`` fallback; never disables FTS5 on transient locks).
- ``rag_vectors`` stores L2-normalized bilingual Hinglish↔English sparse vectors from ``perla.memory.semantic``.
- Combines lexical FTS5 BM25 + bilingual cosine similarity via Reciprocal Rank Fusion (RRF).

Security & Privacy:
- Reuses symlink-resolving ``is_sensitive_document_path()`` from ``perla.vision.documents``.
- Never indexes ``.env``, ``secrets.env``, ``~/.ssh``, ``~/.aws``, ``~/.gnupg``, ``~/.kube``,
  ``.git-credentials``, ``.netrc``, private keys, or symlinks pointing to sensitive files.
- Skips heavy/junk directories (``.git``, ``.venv``, ``venv``, ``node_modules``, ``__pycache__``, etc.).
- Enforces ``max_file_mb`` and ``max_chunks_per_file`` caps to prevent OOM and index bloat.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import os
import re
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from perla.memory.semantic import (
    compute_bilingual_sparse_vector,
    reciprocal_rank_fusion,
    sparse_cosine,
)
from perla.utils.logging_manager import log_event
from perla.vision.documents import is_sensitive_document_path, read_local_document

logger = logging.getLogger(__name__)

DEFAULT_RAG_DB_PATH = Path.home() / ".perla" / "second_brain.db"

SUPPORTED_RAG_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".txt",
        ".rst",
        ".pdf",
        ".pptx",
        ".xlsx",
        ".csv",
        ".tsv",
        ".json",
        ".yaml",
        ".yml",
        ".py",
        ".js",
        ".ts",
        ".swift",
        ".go",
        ".rs",
    }
)

SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        "dist",
        "build",
        ".DS_Store",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".eggs",
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$")
_SLIDE_HEADING_RE = re.compile(r"^\s*(Slide\s+\d+)\s*:\s*(.*)$", re.IGNORECASE)
_SHEET_HEADING_RE = re.compile(r"^\s*(Sheet\s+[^:\n]+)\s*:", re.IGNORECASE)
_RST_UNDERLINE_RE = re.compile(r"^\s*([=\-~^\"`#+*]{3,})\s*$")
_CODE_DEF_RE = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?"
    r"(?:def|class|func|fn|struct|interface|function)\s+([A-Za-z_][A-Za-z0-9_]*)"
)

_RAG_STOPWORDS: frozenset[str] = frozenset(
    {
        # English
        "a", "about", "also", "an", "and", "any", "are", "as", "at", "be", "been",
        "being", "but", "by", "can", "could", "did", "do", "does", "for", "from",
        "get", "give", "got", "had", "has", "have", "he", "her", "here", "him",
        "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "know",
        "let", "make", "may", "me", "more", "most", "my", "need", "of", "on", "one",
        "or", "our", "out", "please", "really", "right", "say", "see", "she", "should",
        "so", "some", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "those", "to", "too", "up", "us", "use", "very", "want", "was", "we",
        "were", "what", "when", "where", "which", "who", "why", "will", "with", "would",
        "you", "your", "find", "search", "look", "show", "tell",
        # Hinglish
        "aap", "aapko", "ab", "abhi", "aur", "baare", "bare", "bata", "batao", "bhi",
        "de", "dena", "dhundo", "dhoondho", "dikhao", "ek", "haan", "hai", "hain",
        "ham", "han", "hey", "hi", "ho", "hum", "isko", "ka", "kab", "kahan", "kaise",
        "kar", "kardo", "karke", "karna", "karo", "kaun", "ke", "ki", "ko", "koi",
        "kuch", "kya", "kyun", "likha", "liye", "main", "me", "mein", "mera", "mere",
        "meri", "mujhe", "mujhko", "na", "ne", "par", "pe", "perla", "saath", "sab",
        "se", "tha", "the", "thi", "toh", "tum", "tumhe", "usko", "wala", "wale",
        "wali", "wo", "woh", "ya", "ye", "yeh",
    }
)

# Voice command patterns
_REINDEX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:second\s+brain|my\s+notes|mere\s+notes|notes)\s+"
        r"(?:ko\s+)?(?:re-?index|index|sync|refresh)\s*(?:karo|kar\s+do|kar\s+lo)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:re-?index|index|sync)\s+(?:my\s+|mere\s+)?"
        r"(?:notes|second\s+brain|files|documents)$",
        re.IGNORECASE,
    ),
)

_SEARCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|perla\s+)?(?:mere|my)\s+(?:notes|files|documents|docs)\s+me(?:in)?\s+(?P<query>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?search\s+(?:my\s+|mere\s+)?(?:notes|files|documents|docs)\s+(?:for\s+)?(?P<query>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|perla\s+)?second\s+brain\s+(?:search|me(?:in)?)\s+(?:for\s+)?(?P<query>.+)$",
        re.IGNORECASE,
    ),
)


@dataclass
class IndexStats:
    indexed_files: int = 0
    skipped_unchanged: int = 0
    skipped_ignored: int = 0
    pruned_files: int = 0
    chunks_written: int = 0
    total_files: int = 0
    total_chunks: int = 0
    errors: int = 0
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class RagHit:
    file_path: str
    filename: str
    chunk_index: int
    heading: str
    snippet: str
    score: float


def _is_missing_fts5_error(exc: sqlite3.OperationalError) -> bool:
    """Return True only when FTS5 module/table is genuinely absent (NOT on transient lock errors)."""
    msg = str(exc).lower()
    return (
        "no such module: fts5" in msg
        or "no such table: rag_chunks_fts" in msg
        or ("fts5" in msg and "unavailable" in msg)
    )


def _escape_like(term: str) -> str:
    """Escape SQLite LIKE wildcard characters (\\, %, _) for use with ESCAPE '\\'."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _extract_keywords(query: str, max_keywords: int = 10) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in _TOKEN_RE.findall((query or "").lower()):
        if len(raw) < 2 or raw in _RAG_STOPWORDS or raw in seen:
            continue
        seen.add(raw)
        out.append(raw)
        if len(out) >= max_keywords:
            break
    return out


def _detect_heading_line(line: str, next_line: str = "", file_ext: str = "") -> Optional[str]:
    stripped = line.strip()
    if not stripped:
        return None
    m_md = _MD_HEADING_RE.match(stripped)
    if m_md:
        return m_md.group(1).strip()[:120]
    m_slide = _SLIDE_HEADING_RE.match(stripped)
    if m_slide:
        return m_slide.group(1).strip()[:80]
    m_sheet = _SHEET_HEADING_RE.match(stripped)
    if m_sheet:
        return m_sheet.group(1).strip()[:80]
    if file_ext in (".rst", ".txt") and next_line and _RST_UNDERLINE_RE.match(next_line):
        if len(stripped) <= 100:
            return stripped
    if file_ext in (".py", ".js", ".ts", ".swift", ".go", ".rs"):
        m_code = _CODE_DEF_RE.match(line)
        if m_code:
            return stripped.split("{", 1)[0].split(":", 1)[0].strip()[:100]
    return None


def chunk_document_text(
    text: str,
    *,
    chunk_size: int = 700,
    overlap: int = 100,
    max_chunks: int = 40,
    file_ext: str = "",
) -> list[tuple[str, str]]:
    """Split document text into ~700-char chunks with ~100-char overlap and heading/slide/sheet tracking."""
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw or max_chunks <= 0:
        return []

    eff_size = max(150, int(chunk_size))
    eff_overlap = max(0, min(eff_size // 3, int(overlap)))
    ext = (file_ext or "").lower()

    # Step 1: Parse into ordered (heading, paragraph_text) units
    lines = raw.split("\n")
    units: list[tuple[str, str]] = []
    current_heading = "Table Summary" if ext in (".csv", ".tsv", ".xlsx") else ""
    para_lines: list[str] = []

    def _flush_para() -> None:
        if para_lines:
            joined = "\n".join(para_lines).strip()
            if joined:
                units.append((current_heading, joined))
            para_lines.clear()

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        next_line = lines[idx + 1] if idx + 1 < len(lines) else ""
        stripped = line.strip()

        if not stripped:
            _flush_para()
            idx += 1
            continue

        # PPTX slide line: each Slide N line is its own titled section
        m_slide = _SLIDE_HEADING_RE.match(stripped)
        if m_slide:
            _flush_para()
            current_heading = m_slide.group(1).strip()
            slide_body = m_slide.group(2).strip()
            units.append((current_heading, f"{current_heading}: {slide_body}" if slide_body else current_heading))
            idx += 1
            continue

        heading = _detect_heading_line(line, next_line=next_line, file_ext=ext)
        if heading is not None:
            _flush_para()
            current_heading = heading
            # RST heading consumes underline too
            if ext in (".rst", ".txt") and next_line and _RST_UNDERLINE_RE.match(next_line):
                para_lines.append(stripped)
                idx += 2
            else:
                para_lines.append(stripped)
                idx += 1
            continue

        para_lines.append(line.rstrip())
        idx += 1

    _flush_para()

    if not units:
        return []

    # Step 2: Pack units into bounded chunks with overlap
    chunks: list[tuple[str, str]] = []
    buf_heading = units[0][0]
    buf_text = ""
    buf_has_body = False

    def _unit_has_body(heading_str: str, body_str: str) -> bool:
        if not heading_str:
            return bool(body_str.strip())
        stripped = body_str.strip()
        if "\n" in stripped:
            return True
        if _MD_HEADING_RE.match(stripped):
            return False
        return stripped.lower() != heading_str.lower()

    def _emit_chunk(h: str, body: str) -> None:
        clean = body.strip()
        if clean and len(chunks) < max_chunks:
            chunks.append((h, clean))

    for u_heading, u_text in units:
        if len(chunks) >= max_chunks:
            break

        # Flush cleanly on section/slide boundary whenever current buffer already has body content
        if buf_text and u_heading != buf_heading:
            if buf_has_body:
                _emit_chunk(buf_heading, buf_text)
                buf_text = ""
                buf_has_body = False
                buf_heading = u_heading
            elif u_heading:
                # Previous buffer was only a bare document title line; adopt the subsection heading
                buf_heading = u_heading

        if not buf_text:
            buf_heading = u_heading
            buf_has_body = False

        # If a single unit is longer than eff_size, slice it with overlap
        if len(u_text) > eff_size:
            if buf_text:
                _emit_chunk(buf_heading, buf_text)
                buf_text = ""
                buf_has_body = False
            pos = 0
            text_len = len(u_text)
            step = max(1, eff_size - eff_overlap)
            while pos < text_len and len(chunks) < max_chunks:
                end = min(text_len, pos + eff_size)
                if end < text_len:
                    # Prefer breaking cleanly on a space/newline near the end
                    ws = max(u_text.rfind("\n", pos + eff_size // 2, end), u_text.rfind(" ", pos + eff_size // 2, end))
                    if ws > pos:
                        end = ws
                piece = u_text[pos:end].strip()
                if piece:
                    _emit_chunk(u_heading, piece)
                if end >= text_len:
                    break
                pos = max(pos + 1, end - eff_overlap) if end - pos > eff_overlap else pos + step
            continue

        candidate = f"{buf_text}\n\n{u_text}" if buf_text else u_text
        if len(candidate) <= eff_size:
            buf_text = candidate
            buf_has_body = buf_has_body or _unit_has_body(u_heading, u_text)
        else:
            _emit_chunk(buf_heading, buf_text)
            if len(chunks) >= max_chunks:
                buf_text = ""
                buf_has_body = False
                break
            tail = buf_text[-eff_overlap:].strip() if (eff_overlap > 0 and u_heading == buf_heading) else ""
            buf_heading = u_heading
            buf_text = f"{tail}\n{u_text}".strip() if tail and len(tail) + len(u_text) + 1 <= eff_size else u_text
            buf_has_body = _unit_has_body(u_heading, u_text)

    if buf_text and len(chunks) < max_chunks:
        _emit_chunk(buf_heading, buf_text)

    return chunks[:max_chunks]


def _make_snippet(text: str, query: str, max_chars: int = 260) -> str:
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if len(clean) <= max_chars:
        return clean
    keywords = _extract_keywords(query)
    low = clean.lower()
    best_pos = -1
    for kw in keywords:
        pos = low.find(kw)
        if pos != -1 and (best_pos == -1 or pos < best_pos):
            best_pos = pos
    if best_pos <= 40:
        return clean[: max_chars - 3].rstrip(" ,;:-") + "..."
    start = max(0, best_pos - 60)
    end = min(len(clean), start + max_chars - 6)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{clean[start:end].strip()}{suffix}"


def format_citations(hits: Sequence[RagHit], *, max_items: int = 3) -> str:
    """Format crisp deduplicated file/section citations like `resume.md (Projects), deck.pptx (Slide 2)`."""
    labels: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        label = f"{hit.filename} ({hit.heading})" if hit.heading else hit.filename
        key = label.lower()
        if key in seen:
            continue
        seen.add(key)
        labels.append(label)
        if len(labels) >= max(1, int(max_items)):
            break
    return ", ".join(labels)


def format_rag_speech(query: str, hits: Sequence[RagHit], *, max_hits: int = 2) -> str:
    """Build a concise natural spoken response with exact file & section citations."""
    if not hits:
        return f"Second Brain mein '{query}' ke liye koi matching note ya file nahi mili."
    top = list(hits[: max(1, int(max_hits))])
    parts: list[str] = []
    for h in top:
        loc = f"{h.filename} ke '{h.heading}' section mein" if h.heading else f"{h.filename} mein"
        snip = h.snippet if len(h.snippet) <= 180 else h.snippet[:177].rstrip(" ,;:-") + "..."
        parts.append(f"{loc}: {snip}")
    citations = format_citations(hits, max_items=3)
    if len(parts) == 1:
        return f"{parts[0]} (Source: {citations})"
    return f"Mere notes mein yeh mila — {parts[0]} Aur {parts[1]} (Sources: {citations})"


def parse_rag_voice_command(text: str) -> tuple[Optional[str], str]:
    """Parse spoken Second Brain voice triggers.

    Returns ``("reindex", "")``, ``("search", query)``, or ``(None, "")``.
    """
    cleaned = re.sub(r"\s+", " ", (text or "")).strip(" \t\r\n.,!?")
    if not cleaned:
        return None, ""
    for pat in _REINDEX_PATTERNS:
        if pat.match(cleaned):
            return "reindex", ""
    for pat in _SEARCH_PATTERNS:
        m = pat.match(cleaned)
        if m:
            query = re.sub(r"\s+", " ", (m.group("query") or "")).strip(" \t\r\n.,!?")
            if query:
                return "search", query
    return None, ""


class SecondBrainIndex:
    """SQLite WAL + FTS5 + Bilingual Sparse Vector RRF index for local folders."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_RAG_DB_PATH,
        *,
        max_file_mb: float = 5.0,
        max_chunks_per_file: int = 40,
        max_files: int = 5000,
        chunk_size: int = 700,
        chunk_overlap: int = 100,
    ) -> None:
        self.db_path = Path(db_path).expanduser()
        self.max_file_mb = max(0.1, float(max_file_mb))
        self.max_file_bytes = int(self.max_file_mb * 1024 * 1024)
        self.max_chunks_per_file = max(1, int(max_chunks_per_file))
        self.max_files = max(1, int(max_files))
        self.chunk_size = max(150, int(chunk_size))
        self.chunk_overlap = max(0, int(chunk_overlap))
        self._lock = threading.RLock()
        self._fts5_available: Optional[bool] = None

    # ------------------------------------------------------------------
    # SQLite connection & schema
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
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
            CREATE TABLE IF NOT EXISTS indexed_files (
                path TEXT PRIMARY KEY,
                mtime_ns INTEGER NOT NULL,
                size_bytes INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                indexed_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                heading TEXT NOT NULL DEFAULT '',
                text TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_rag_chunks_file ON rag_chunks(file_path)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_vectors (
                chunk_id INTEGER PRIMARY KEY,
                vec_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        if self._fts5_available is not False:
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS rag_chunks_fts USING fts5(
                        heading,
                        text,
                        file_path,
                        tokenize='porter unicode61'
                    )
                    """
                )
                self._fts5_available = True
            except sqlite3.OperationalError as exc:
                if _is_missing_fts5_error(exc):
                    self._fts5_available = False
        conn.commit()

    def _has_fts5_table(self, conn: sqlite3.Connection) -> bool:
        if self._fts5_available is False:
            return False
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'rag_chunks_fts'"
        ).fetchone()
        return row is not None

    def _delete_file_entries(self, conn: sqlite3.Connection, file_path: str) -> None:
        rows = conn.execute("SELECT id FROM rag_chunks WHERE file_path = ?", (file_path,)).fetchall()
        chunk_ids = [int(r["id"]) for r in rows]
        if chunk_ids:
            placeholders = ",".join("?" for _ in chunk_ids)
            conn.execute(f"DELETE FROM rag_vectors WHERE chunk_id IN ({placeholders})", chunk_ids)
            if self._has_fts5_table(conn):
                try:
                    conn.execute(f"DELETE FROM rag_chunks_fts WHERE rowid IN ({placeholders})", chunk_ids)
                except sqlite3.OperationalError as exc:
                    if _is_missing_fts5_error(exc):
                        self._fts5_available = False
            conn.execute("DELETE FROM rag_chunks WHERE file_path = ?", (file_path,))
        conn.execute("DELETE FROM indexed_files WHERE path = ?", (file_path,))

    # ------------------------------------------------------------------
    # Incremental indexing & pruning
    # ------------------------------------------------------------------

    @staticmethod
    def _should_skip_dir(dir_path: Path) -> bool:
        if dir_path.name in SKIP_DIR_NAMES:
            return True
        if dir_path.is_symlink():
            return True
        if is_sensitive_document_path(dir_path):
            return True
        return False

    def _discover_candidate_files(
        self,
        folders: Sequence[str | Path],
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[list[Path], list[str], int]:
        """Walk configured folders safely, skipping sensitive/junk/oversized/escaping/unsupported files."""
        candidates: list[Path] = []
        valid_folders: list[str] = []
        seen_resolved: set[str] = set()
        skipped_ignored = 0
        cap_reached = False

        for raw_folder in folders:
            if cancel_event is not None and cancel_event.is_set():
                break
            folder_str = str(raw_folder or "").strip()
            if not folder_str:
                continue
            raw_path = Path(folder_str).expanduser()
            if is_sensitive_document_path(raw_path):
                skipped_ignored += 1
                continue
            try:
                resolved_root = raw_path.resolve(strict=False)
            except OSError:
                skipped_ignored += 1
                continue
            if is_sensitive_document_path(resolved_root):
                skipped_ignored += 1
                continue
            valid_folders.append(str(resolved_root))
            if cap_reached or not resolved_root.is_dir():
                continue

            for dirpath_str, dirnames, filenames in os.walk(str(resolved_root), followlinks=False):
                if cancel_event is not None and cancel_event.is_set():
                    dirnames[:] = []
                    break
                dirpath = Path(dirpath_str)
                # Prune skipped/sensitive/symlink subdirectories in-place
                kept_dirs: list[str] = []
                for dname in dirnames:
                    sub = dirpath / dname
                    if self._should_skip_dir(sub):
                        skipped_ignored += 1
                        continue
                    kept_dirs.append(dname)
                dirnames[:] = kept_dirs

                for fname in filenames:
                    if cancel_event is not None and cancel_event.is_set():
                        dirnames[:] = []
                        break
                    if fname == ".DS_Store":
                        skipped_ignored += 1
                        continue
                    fpath = dirpath / fname
                    # Strict symlink-resolved privacy check BEFORE touching file metadata/content
                    if is_sensitive_document_path(fpath):
                        skipped_ignored += 1
                        continue
                    try:
                        resolved_file = fpath.resolve(strict=False)
                    except OSError:
                        skipped_ignored += 1
                        continue
                    # Enforce folder root containment for file symlinks (prevent escaping root!)
                    if fpath.is_symlink():
                        try:
                            resolved_file.relative_to(resolved_root)
                        except ValueError:
                            logger.debug(
                                "Second Brain skipped file symlink escaping folder root: %s -> %s",
                                fpath,
                                resolved_file,
                            )
                            skipped_ignored += 1
                            continue
                    if is_sensitive_document_path(resolved_file):
                        skipped_ignored += 1
                        continue
                    if not resolved_file.is_file():
                        skipped_ignored += 1
                        continue
                    if resolved_file.suffix.lower() not in SUPPORTED_RAG_EXTENSIONS:
                        skipped_ignored += 1
                        continue
                    key = str(resolved_file)
                    if key in seen_resolved:
                        continue
                    if len(candidates) >= self.max_files:
                        if not cap_reached:
                            logger.warning(
                                "Second Brain reached max_files safety cap (%d); skipping remaining files",
                                self.max_files,
                            )
                            cap_reached = True
                        skipped_ignored += 1
                        dirnames[:] = []
                        break
                    seen_resolved.add(key)
                    candidates.append(resolved_file)

                if cap_reached:
                    break

        return candidates, valid_folders, skipped_ignored

    def index_folders(
        self,
        folders: Sequence[str | Path],
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> IndexStats:
        """Incrementally index configured folders with non-blocking I/O and cooperative cancellation."""
        start_ts = time.perf_counter()
        stats = IndexStats()

        candidates, valid_folders, skipped_ignored = self._discover_candidate_files(
            folders,
            cancel_event=cancel_event,
        )
        stats.skipped_ignored += skipped_ignored

        with self._lock:
            with closing(self._connect()) as conn:
                self._init_schema(conn)
                existing_rows = conn.execute(
                    "SELECT path, mtime_ns, size_bytes, content_hash FROM indexed_files"
                ).fetchall()
                existing: dict[str, tuple[int, int, str]] = {
                    str(r["path"]): (int(r["mtime_ns"]), int(r["size_bytes"]), str(r["content_hash"]))
                    for r in existing_rows
                }

        def _prune_single_path(target_path: str) -> None:
            with self._lock:
                with closing(self._connect()) as conn:
                    self._delete_file_entries(conn, target_path)
                    conn.commit()

        seen_paths: set[str] = set()
        max_extract_chars = max(24000, self.max_chunks_per_file * self.chunk_size)
        cancelled = bool(cancel_event is not None and cancel_event.is_set())

        # All file I/O, parsing, chunking, and sparse vectorization run OUTSIDE self._lock & SQLite tx
        for file_path in candidates:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            # Re-verify privacy guard right before reading
            if is_sensitive_document_path(file_path):
                stats.skipped_ignored += 1
                continue
            try:
                st = file_path.stat()
            except OSError:
                stats.errors += 1
                continue

            path_str = str(file_path)

            if st.st_size <= 0 or st.st_size > self.max_file_bytes:
                if path_str in existing:
                    _prune_single_path(path_str)
                    existing.pop(path_str, None)
                    stats.pruned_files += 1
                stats.skipped_ignored += 1
                continue

            prev = existing.get(path_str)
            if prev is not None and prev[0] == st.st_mtime_ns and prev[1] == st.st_size:
                seen_paths.add(path_str)
                stats.skipped_unchanged += 1
                continue

            doc = read_local_document(file_path, max_chars=max_extract_chars)
            if doc.error:
                seen_paths.add(path_str)
                logger.debug("Second Brain skipped %s: %s", file_path.name, doc.error)
                stats.errors += 1
                continue

            extracted = (doc.text or "").strip()
            if not extracted:
                if path_str in existing:
                    _prune_single_path(path_str)
                    existing.pop(path_str, None)
                    stats.pruned_files += 1
                stats.skipped_ignored += 1
                continue

            content_hash = hashlib.sha256(extracted.encode("utf-8", errors="replace")).hexdigest()[:16]
            now_iso = datetime.now(timezone.utc).isoformat()

            # If mtime changed (e.g. touch) but content hash is identical, update metadata only
            if prev is not None and prev[2] == content_hash:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                with self._lock:
                    with closing(self._connect()) as conn:
                        conn.execute(
                            """
                            UPDATE indexed_files
                            SET mtime_ns = ?, size_bytes = ?, indexed_at = ?
                            WHERE path = ?
                            """,
                            (int(st.st_mtime_ns), int(st.st_size), now_iso, path_str),
                        )
                        conn.commit()
                seen_paths.add(path_str)
                stats.skipped_unchanged += 1
                continue

            chunks = chunk_document_text(
                extracted,
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
                max_chunks=self.max_chunks_per_file,
                file_ext=file_path.suffix.lower(),
            )
            if not chunks:
                if path_str in existing:
                    _prune_single_path(path_str)
                    existing.pop(path_str, None)
                    stats.pruned_files += 1
                stats.skipped_ignored += 1
                continue

            file_stem_words = re.sub(r"[_\-\.]+", " ", file_path.stem).strip()
            prepared_chunks: list[tuple[int, str, str, str]] = []
            for chunk_idx, (heading, chunk_text) in enumerate(chunks):
                vec_source = f"{file_stem_words} {heading} {chunk_text}".strip()
                vec = compute_bilingual_sparse_vector(vec_source)
                prepared_chunks.append(
                    (chunk_idx, heading, chunk_text, json.dumps(vec, separators=(",", ":")))
                )

            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break

            # Short locked per-file SQLite transaction for upsert + commit
            with self._lock:
                with closing(self._connect()) as conn:
                    self._delete_file_entries(conn, path_str)
                    has_fts = self._has_fts5_table(conn)
                    for chunk_idx, heading, chunk_text, vec_json in prepared_chunks:
                        cur = conn.execute(
                            """
                            INSERT INTO rag_chunks (file_path, chunk_index, heading, text)
                            VALUES (?, ?, ?, ?)
                            """,
                            (path_str, chunk_idx, heading, chunk_text),
                        )
                        chunk_id = int(cur.lastrowid) if cur.lastrowid is not None else 0
                        if has_fts and chunk_id:
                            try:
                                conn.execute(
                                    """
                                    INSERT INTO rag_chunks_fts (rowid, heading, text, file_path)
                                    VALUES (?, ?, ?, ?)
                                    """,
                                    (chunk_id, heading, chunk_text, f"{file_path.name} {file_stem_words}"),
                                )
                            except sqlite3.OperationalError as exc:
                                if _is_missing_fts5_error(exc):
                                    self._fts5_available = False
                                    has_fts = False

                        conn.execute(
                            "INSERT OR REPLACE INTO rag_vectors (chunk_id, vec_json) VALUES (?, ?)",
                            (chunk_id, vec_json),
                        )
                        stats.chunks_written += 1

                    conn.execute(
                        """
                        INSERT OR REPLACE INTO indexed_files (path, mtime_ns, size_bytes, content_hash, indexed_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (path_str, int(st.st_mtime_ns), int(st.st_size), content_hash, now_iso),
                    )
                    conn.commit()
            seen_paths.add(path_str)
            stats.indexed_files += 1

        if cancel_event is not None and cancel_event.is_set():
            cancelled = True

        # Final short locked transaction for stale-path pruning (only if completed) + counts
        with self._lock:
            with closing(self._connect()) as conn:
                if not cancelled:
                    stale_paths = [p for p in existing if p not in seen_paths]
                    for stale in stale_paths:
                        self._delete_file_entries(conn, stale)
                        stats.pruned_files += 1

                    now_iso = datetime.now(timezone.utc).isoformat()
                    conn.execute(
                        "INSERT OR REPLACE INTO rag_meta (key, value) VALUES (?, ?)",
                        ("indexed_folders", json.dumps(valid_folders, ensure_ascii=False)),
                    )
                    conn.execute(
                        "INSERT OR REPLACE INTO rag_meta (key, value) VALUES (?, ?)",
                        ("last_indexed_at", now_iso),
                    )
                    conn.commit()

                row_f = conn.execute("SELECT COUNT(*) AS cnt FROM indexed_files").fetchone()
                row_c = conn.execute("SELECT COUNT(*) AS cnt FROM rag_chunks").fetchone()
                stats.total_files = int(row_f["cnt"]) if row_f is not None else 0
                stats.total_chunks = int(row_c["cnt"]) if row_c is not None else 0

        stats.elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
        log_event(
            "rag_index_sync",
            indexed_files=stats.indexed_files,
            skipped_unchanged=stats.skipped_unchanged,
            skipped_ignored=stats.skipped_ignored,
            pruned_files=stats.pruned_files,
            total_files=stats.total_files,
            total_chunks=stats.total_chunks,
            cancelled=cancelled,
            elapsed_ms=stats.elapsed_ms,
        )
        return stats

    # ------------------------------------------------------------------
    # Hybrid RRF Search (FTS5 BM25 + Bilingual Sparse Cosine)
    # ------------------------------------------------------------------

    def _fts_search_ids(self, conn: sqlite3.Connection, query: str, limit: int) -> list[int]:
        keywords = _extract_keywords(query)
        clean_raw = re.sub(r"\s+", " ", (query or "")).strip().lower()
        if not keywords and not clean_raw:
            return []

        if keywords and self._has_fts5_table(conn):
            fts_query = " OR ".join(f'"{tok}"' for tok in keywords)
            try:
                rows = conn.execute(
                    """
                    SELECT c.id
                    FROM rag_chunks_fts f
                    JOIN rag_chunks c ON c.id = f.rowid
                    WHERE rag_chunks_fts MATCH ?
                    ORDER BY bm25(rag_chunks_fts) ASC, c.id ASC
                    LIMIT ?
                    """,
                    (fts_query, max(1, int(limit))),
                ).fetchall()
                if rows:
                    return [int(r["id"]) for r in rows]
            except sqlite3.OperationalError as exc:
                if _is_missing_fts5_error(exc):
                    self._fts5_available = False

        # LIKE fallback when FTS5 unavailable or substring-only match
        search_terms = keywords or ([clean_raw] if len(clean_raw) >= 2 else [])
        if not search_terms:
            return []
        clauses = " OR ".join(
            "(LOWER(text) LIKE ? ESCAPE '\\' OR LOWER(heading) LIKE ? ESCAPE '\\' OR LOWER(file_path) LIKE ? ESCAPE '\\')"
            for _ in search_terms
        )
        params: list[str] = []
        for term in search_terms:
            like = f"%{_escape_like(term)}%"
            params.extend([like, like, like])
        rows = conn.execute(
            f"SELECT id, file_path, heading, text FROM rag_chunks WHERE {clauses}",
            params,
        ).fetchall()
        if not rows:
            return []

        scored: list[tuple[int, int]] = []
        for r in rows:
            hay = f"{r['file_path']} {r['heading']} {r['text']}".lower()
            hits = sum(1 for term in search_terms if term in hay)
            scored.append((hits, -int(r["id"])))
        scored.sort(reverse=True)
        return [-item[1] for item in scored[: max(1, int(limit))]]

    def _vector_search_ids(
        self,
        conn: sqlite3.Connection,
        query: str,
        *,
        limit: int,
        min_score: float = 0.08,
    ) -> list[int]:
        q_vec = compute_bilingual_sparse_vector(query)
        if not q_vec:
            return []

        eff_limit = max(1, int(limit))
        top_heap: list[tuple[float, int]] = []
        for r in conn.execute("SELECT chunk_id, vec_json FROM rag_vectors"):
            try:
                stored = json.loads(str(r["vec_json"]))
            except json.JSONDecodeError:
                continue
            if not isinstance(stored, dict):
                continue
            sim = sparse_cosine(q_vec, stored)
            if sim < min_score:
                continue
            entry = (sim, -int(r["chunk_id"]))
            if len(top_heap) < eff_limit:
                heapq.heappush(top_heap, entry)
            elif entry > top_heap[0]:
                heapq.heapreplace(top_heap, entry)

        if not top_heap:
            return []
        return [-neg_cid for _sim, neg_cid in heapq.nlargest(eff_limit, top_heap)]

    def search(self, query: str, top_k: int = 5) -> list[RagHit]:
        """Hybrid search combining SQLite FTS5 BM25 + bilingual Hinglish↔English cosine via RRF."""
        clean_query = re.sub(r"\s+", " ", (query or "")).strip()
        if not clean_query:
            return []

        eff_k = max(1, min(20, int(top_k)))
        fetch_k = max(eff_k * 4, 16)

        with self._lock:
            if not self.db_path.is_file():
                return []
            try:
                with closing(self._connect()) as conn:
                    self._init_schema(conn)
                    fts_ids = self._fts_search_ids(conn, clean_query, limit=fetch_k)
                    vec_ids = self._vector_search_ids(conn, clean_query, limit=fetch_k)
                    if not fts_ids and not vec_ids:
                        return []

                    fused = reciprocal_rank_fusion(fts_ids, vec_ids, k=60, limit=eff_k)
                    ordered_ids = [cid for cid, _score in fused]
                    score_map = {cid: float(sc) for cid, sc in fused}

                    placeholders = ",".join("?" for _ in ordered_ids)
                    rows = conn.execute(
                        f"SELECT id, file_path, chunk_index, heading, text FROM rag_chunks WHERE id IN ({placeholders})",
                        ordered_ids,
                    ).fetchall()
                    by_id = {int(r["id"]): r for r in rows}

                    hits: list[RagHit] = []
                    for cid in ordered_ids:
                        r = by_id.get(cid)
                        if r is None:
                            continue
                        fp = str(r["file_path"])
                        hits.append(
                            RagHit(
                                file_path=fp,
                                filename=Path(fp).name,
                                chunk_index=int(r["chunk_index"]),
                                heading=str(r["heading"] or ""),
                                snippet=_make_snippet(str(r["text"]), clean_query),
                                score=round(score_map.get(cid, 0.0), 6),
                            )
                        )
                    return hits
            except sqlite3.Error as exc:
                logger.debug("Second Brain search failed: %s", exc)
                return []

    # ------------------------------------------------------------------
    # Metadata & Stats
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """Return lightweight read-only metadata (file count, chunk count, DB size MB, indexed folders)."""
        with self._lock:
            if not self.db_path.is_file():
                return {
                    "db_path": str(self.db_path),
                    "db_exists": False,
                    "db_size_mb": 0.0,
                    "file_count": 0,
                    "chunk_count": 0,
                    "indexed_folders": [],
                    "last_indexed_at": "",
                    "max_file_mb": self.max_file_mb,
                    "max_chunks_per_file": self.max_chunks_per_file,
                    "max_files": self.max_files,
                }
            try:
                size_bytes = self.db_path.stat().st_size
            except OSError:
                size_bytes = 0

            file_count = 0
            chunk_count = 0
            indexed_folders: list[str] = []
            last_indexed_at = ""
            try:
                with closing(self._connect()) as conn:
                    row_f = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM indexed_files"
                    ).fetchone()
                    row_c = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM rag_chunks"
                    ).fetchone()
                    file_count = int(row_f["cnt"]) if row_f is not None else 0
                    chunk_count = int(row_c["cnt"]) if row_c is not None else 0
                    meta_rows = conn.execute("SELECT key, value FROM rag_meta").fetchall()
                    for mr in meta_rows:
                        if mr["key"] == "indexed_folders":
                            try:
                                parsed = json.loads(str(mr["value"]))
                                if isinstance(parsed, list):
                                    indexed_folders = [str(x) for x in parsed]
                            except json.JSONDecodeError:
                                pass
                        elif mr["key"] == "last_indexed_at":
                            last_indexed_at = str(mr["value"] or "")
            except sqlite3.Error as exc:
                logger.debug("Second Brain get_stats failed: %s", exc)

            return {
                "db_path": str(self.db_path),
                "db_exists": True,
                "db_size_mb": round(size_bytes / (1024 * 1024), 3),
                "file_count": file_count,
                "chunk_count": chunk_count,
                "indexed_folders": indexed_folders,
                "last_indexed_at": last_indexed_at,
                "max_file_mb": self.max_file_mb,
                "max_chunks_per_file": self.max_chunks_per_file,
                "max_files": self.max_files,
            }
