"""Hybrid Semantic + Keyword Memory index with Hinglish-English bilingual vectors and RRF.

Combines SQLite FTS5 BM25 lexical recall with cosine semantic similarity using
Reciprocal Rank Fusion (``1/(60 + rank_fts) + 1/(60 + rank_vec)``).

Backends:
- Optional dense fast path when ``fastembed`` is installed and enabled.
- Built-in zero-dependency bilingual Hinglish↔English concept + token + character-trigram
  sparse cosine vector index persisted in SQLite's ``memory_vectors`` table.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sqlite3
from datetime import datetime
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_MORNING_HOUR_RE = re.compile(r"\b(?:([5-9]|1[01])\s*(?:am|a\.m\.|baje))\b", re.IGNORECASE)
_EARLY_HOUR_RE = re.compile(r"\b(?:([5-9]|10)\s*(?:am|a\.m\.|baje))\b", re.IGNORECASE)
_EVENING_HOUR_RE = re.compile(r"\b(?:([4-8])\s*(?:pm|p\.m\.))\b", re.IGNORECASE)
_NIGHT_HOUR_RE = re.compile(r"\b(?:(9|10|11)\s*(?:pm|p\.m\.))\b", re.IGNORECASE)

_SEMANTIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "also", "an", "and", "any", "are", "as", "at", "be", "been",
        "being", "but", "by", "can", "could", "did", "do", "does", "for", "from",
        "get", "give", "got", "had", "has", "have", "he", "her", "here", "him",
        "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "know",
        "let", "make", "may", "me", "more", "most", "my", "need", "of", "on", "one",
        "or", "our", "out", "please", "really", "right", "say", "see", "she", "should",
        "so", "some", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "those", "to", "too", "up", "us", "use", "very", "want", "was", "we",
        "were", "what", "when", "where", "which", "who", "why", "will", "with", "would",
        "you", "your",
        # Hinglish filler words
        "aap", "aapko", "ab", "abhi", "aur", "baare", "bare", "bata", "batao", "bhi",
        "de", "dena", "ek", "haan", "hai", "hain", "ham", "han", "hey", "hi", "ho",
        "hum", "isko", "ka", "kab", "kahan", "kaise", "kar", "kardo", "karke", "karna",
        "karo", "kaun", "ke", "ki", "ko", "koi", "kuch", "kya", "kyun", "liye", "main",
        "mein", "mera", "mere", "meri", "mujhe", "mujhko", "na", "ne", "par", "pe",
        "perla", "saath", "sab", "se", "tha", "the", "thi", "toh", "tum", "tumhe",
        "usko", "wala", "wale", "wali", "wo", "woh", "ya", "ye", "yeh",
    }
)

# Curated Hinglish <-> English semantic concept groups.
# Entries may be single words or multi-word phrases (matched with word boundaries).
BILINGUAL_CONCEPT_GROUPS: dict[str, tuple[str, ...]] = {
    "morning": (
        "subah", "subha", "savere", "morning", "early", "am", "sunrise",
        "breakfast", "nashta", "before 10", "before 11", "se pehle", "pehle",
    ),
    "afternoon": (
        "dopahar", "afternoon", "noon", "midday", "lunchtime", "12pm", "1pm", "2pm", "3pm",
    ),
    "evening": (
        "shaam", "sham", "evening", "sunset", "dusk", "5pm", "6pm", "7pm", "8pm", "pm",
    ),
    "night": (
        "raat", "rat", "night", "midnight", "bedtime", "sleep", "neend", "sona", "soya",
        "late night", "10pm", "11pm",
    ),
    "meeting": (
        "meeting", "meetings", "call", "calls", "standup", "sync", "schedule",
        "calendar", "zoom", "teams", "meet", "appointment", "slot", "invite",
        "huddle", "baithak", "discussion", "session", "book a call", "schedule a",
    ),
    "dislike": (
        "pasand nahi", "nahi pasand", "na pasand", "nhi pasand", "dislike", "hate",
        "avoid", "prefer not", "dont like", "don't like", "no meetings", "mat rakho",
        "mat karo", "mana", "skip", "not interested", "allergic",
    ),
    "like": (
        "pasand", "like", "love", "prefer", "favorite", "favourite", "achha",
        "accha", "badhiya", "enjoy", "best", "fan",
    ),
    "work": (
        "kaam", "kam", "work", "office", "job", "project", "client", "deadline",
        "sprint", "boss", "manager", "colleague", "company", "startup", "shift",
    ),
    "study": (
        "padhai", "padhna", "study", "exam", "exams", "test", "lecture", "notes",
        "homework", "assignment", "college", "school", "course", "revision", "class",
    ),
    "food": (
        "khana", "khaana", "food", "diet", "meal", "veg", "vegetarian", "vegan",
        "nonveg", "spicy", "sweet", "meetha", "dinner", "breakfast", "lunch",
        "restaurant", "cook", "cooking", "khane",
    ),
    "drink": (
        "chai", "tea", "coffee", "black coffee", "espresso", "latte", "paani",
        "pani", "water", "milk", "doodh", "juice", "caffeine",
    ),
    "home": (
        "ghar", "home", "family", "parivar", "mom", "maa", "mummy", "dad",
        "papa", "brother", "bhai", "sister", "behen", "wife", "husband", "parents",
    ),
    "money": (
        "paisa", "paise", "money", "budget", "expense", "expenses", "salary",
        "rent", "bill", "bills", "emi", "invest", "savings", "kharcha", "rupee",
        "rupees", "price", "cost", "finance",
    ),
    "health": (
        "dawai", "dawa", "medicine", "health", "doctor", "gym", "workout",
        "exercise", "walk", "walking", "run", "running", "yoga", "allergy",
        "headache", "fitness", "vitamin", "checkup",
    ),
    "travel": (
        "safar", "travel", "trip", "flight", "train", "ticket", "hotel",
        "vacation", "holiday", "chhutti", "commute", "drive", "cab", "uber", "metro",
    ),
    "coding": (
        "code", "coding", "programming", "python", "javascript", "typescript",
        "react", "nextjs", "fastapi", "postgres", "postgresql", "sql", "docker",
        "git", "github", "deploy", "api", "bug", "debug", "frontend", "backend",
        "server", "database", "tailwind", "swift", "rust", "golang", "container",
    ),
    "music": (
        "gaana", "gana", "music", "song", "songs", "playlist", "spotify",
        "podcast", "lofi", "sunna", "listen",
    ),
    "reminder": (
        "yaad", "remind", "reminder", "alarm", "timer", "todo", "task",
        "follow up", "followup", "bhoolna",
    ),
    "language": (
        "hinglish", "hindi", "english", "language", "bhasha", "reply", "tone", "concise",
    ),
}

# Precompile phrase patterns for fast matching
_CONCEPT_WORD_LOOKUP: dict[str, list[str]] = {}
_CONCEPT_PHRASE_PATTERNS: list[tuple[str, re.Pattern[str]]] = []

for _concept, _terms in BILINGUAL_CONCEPT_GROUPS.items():
    for _term in _terms:
        _t = _term.strip().lower()
        if " " in _t or "'" in _t:
            _CONCEPT_PHRASE_PATTERNS.append(
                (_concept, re.compile(r"(?<!\w)" + re.escape(_t) + r"(?!\w)", re.IGNORECASE))
            )
        else:
            _CONCEPT_WORD_LOOKUP.setdefault(_t, []).append(_concept)


def has_fastembed() -> bool:
    """Return True if optional `fastembed` package is importable."""
    return importlib.util.find_spec("fastembed") is not None


def has_sqlite_vec() -> bool:
    """Return True if optional `sqlite_vec` package is importable."""
    return importlib.util.find_spec("sqlite_vec") is not None


def _stem_token(tok: str) -> str:
    """Tiny lightweight suffix normalizer for English/Hinglish word alignment."""
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("es"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def compute_bilingual_sparse_vector(text: str) -> dict[str, float]:
    """Build an L2-normalized sparse vector of bilingual concepts, tokens, and trigrams."""
    raw = (text or "").strip().lower()
    if not raw:
        return {}

    weights: dict[str, float] = {}

    def _add(key: str, w: float) -> None:
        weights[key] = weights.get(key, 0.0) + w

    tokens = _TOKEN_RE.findall(raw)
    matched_concepts: set[str] = set()

    # 1. Phrase-level bilingual concept cues (checked first for negations like "pasand nahi")
    for concept, pat in _CONCEPT_PHRASE_PATTERNS:
        if pat.search(raw):
            matched_concepts.add(concept)

    # 2. Time-of-day regex cues ("9am", "10 baje", "6pm")
    if _MORNING_HOUR_RE.search(raw):
        matched_concepts.add("morning")
    if _EARLY_HOUR_RE.search(raw):
        matched_concepts.add("early_morning")
    if _EVENING_HOUR_RE.search(raw):
        matched_concepts.add("evening")
    if _NIGHT_HOUR_RE.search(raw):
        matched_concepts.add("night")

    # 3. Single-token concept cues + content tokens + char trigrams
    for tok in tokens:
        stem = _stem_token(tok)
        for cand in (tok, stem):
            for concept in _CONCEPT_WORD_LOOKUP.get(cand, ()):
                # Avoid activating "like" when "dislike" ("pasand nahi") is already detected
                if concept == "like" and "dislike" in matched_concepts and cand == "pasand":
                    continue
                matched_concepts.add(concept)

        if len(tok) < 2 or tok in _SEMANTIC_STOPWORDS:
            continue
        _add(f"t:{stem}", 1.5)
        if len(stem) >= 4:
            padded = f"^{stem}$"
            for i in range(len(padded) - 2):
                _add(f"g:{padded[i : i + 3]}", 0.30)

    for concept in matched_concepts:
        _add(f"c:{concept}", 2.6)

    if not weights:
        return {}

    norm = math.sqrt(sum(v * v for v in weights.values()))
    if norm <= 0.0:
        return {}
    return {k: round(v / norm, 6) for k, v in weights.items()}


def sparse_cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """Compute cosine similarity between two L2-normalized sparse vectors."""
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = 0.0
    for k, va in vec_a.items():
        vb = vec_b.get(k)
        if vb is not None:
            dot += va * vb
    return float(dot)


def dense_cosine(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two dense float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(dot / (na * nb))


def reciprocal_rank_fusion(
    fts_ids: list[int],
    vec_ids: list[int],
    *,
    k: int = 60,
    limit: int = 5,
) -> list[tuple[int, float]]:
    """Fuse two ranked memory ID lists with Reciprocal Rank Fusion (RRF).

    Score: ``1 / (k + rank_fts) + 1 / (k + rank_vec)`` (1-based ranks).
    """
    scores: dict[int, float] = {}
    for rank, doc_id in enumerate(fts_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))
    for rank, doc_id in enumerate(vec_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))

    # Deterministic tie-break: higher RRF score, then newer memory id
    ranked = sorted(scores.items(), key=lambda item: (item[1], item[0]), reverse=True)
    return ranked[: max(1, int(limit))]


class SemanticMemoryIndex:
    """SQLite-persisted semantic index with optional fastembed and zero-dep bilingual fallback."""

    MODEL_BILINGUAL = "bilingual-hinglish-v1"

    def __init__(self, *, use_fastembed: bool = False) -> None:
        self._use_fastembed = bool(use_fastembed and has_fastembed())
        self._fastembed_model: Any = None
        self._active_model = self.MODEL_BILINGUAL

    def ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_vectors (
                memory_id INTEGER PRIMARY KEY,
                model TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

    def _embed_text(self, text: str) -> tuple[str, Any]:
        if self._use_fastembed:
            try:
                if self._fastembed_model is None:
                    from fastembed import TextEmbedding  # type: ignore[import-not-found]

                    self._fastembed_model = TextEmbedding()
                vec = next(self._fastembed_model.embed([text]))
                return ("fastembed-dense", [round(float(x), 6) for x in vec.tolist()])
            except Exception:
                self._use_fastembed = False

        return (self.MODEL_BILINGUAL, compute_bilingual_sparse_vector(text))

    def upsert_vector(
        self,
        conn: sqlite3.Connection,
        memory_id: int,
        fact: str,
    ) -> None:
        """Compute and persist the semantic vector for a single memory row."""
        self.ensure_schema(conn)
        model_name, vec = self._embed_text(fact)
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            """
            INSERT INTO memory_vectors (memory_id, model, vector_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(memory_id) DO UPDATE SET
                model = excluded.model,
                vector_json = excluded.vector_json,
                updated_at = excluded.updated_at
            """,
            (int(memory_id), model_name, json.dumps(vec, separators=(",", ":")), now_str),
        )

    def delete_vectors(self, conn: sqlite3.Connection, memory_ids: list[int]) -> None:
        if not memory_ids:
            return
        self.ensure_schema(conn)
        placeholders = ",".join("?" for _ in memory_ids)
        conn.execute(
            f"DELETE FROM memory_vectors WHERE memory_id IN ({placeholders})",
            [int(i) for i in memory_ids],
        )

    def backfill_missing(self, conn: sqlite3.Connection) -> int:
        """Lazily index any `memories` rows missing a `memory_vectors` entry."""
        self.ensure_schema(conn)
        rows = conn.execute(
            """
            SELECT m.id, m.fact
            FROM memories m
            LEFT JOIN memory_vectors v ON v.memory_id = m.id
            WHERE v.memory_id IS NULL
            """
        ).fetchall()
        for r in rows:
            self.upsert_vector(conn, int(r["id"]), str(r["fact"]))
        if rows:
            conn.commit()
        return len(rows)

    def search_semantic(
        self,
        conn: sqlite3.Connection,
        query: str,
        *,
        limit: int = 10,
        min_score: float = 0.22,
    ) -> list[tuple[int, float]]:
        """Rank memories by cosine similarity to `query` above `min_score`."""
        q_model, q_vec = self._embed_text(query)
        if not q_vec:
            return []

        self.backfill_missing(conn)
        rows = conn.execute(
            "SELECT memory_id, model, vector_json FROM memory_vectors"
        ).fetchall()
        if not rows:
            return []

        scored: list[tuple[int, float]] = []
        for r in rows:
            mid = int(r["memory_id"])
            row_model = str(r["model"])
            try:
                stored = json.loads(str(r["vector_json"]))
            except json.JSONDecodeError:
                continue

            if row_model == q_model and isinstance(q_vec, dict) and isinstance(stored, dict):
                sim = sparse_cosine(q_vec, stored)
            elif row_model == q_model and isinstance(q_vec, list) and isinstance(stored, list):
                sim = dense_cosine(q_vec, stored)
            else:
                continue

            if sim >= min_score:
                scored.append((mid, sim))

        scored.sort(key=lambda item: (item[1], item[0]), reverse=True)
        return scored[: max(1, int(limit))]
