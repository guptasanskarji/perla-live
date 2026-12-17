"""Persistent local Personal Memory for Perla (Markdown + SQLite FTS5 + Hybrid Semantic RRF)."""

from perla.memory.semantic import (
    SemanticMemoryIndex,
    compute_bilingual_sparse_vector,
    reciprocal_rank_fusion,
)
from perla.memory.store import (
    DEFAULT_MEMORY_DIR,
    SECRET_REFUSAL_MESSAGE,
    MemoryEntry,
    MemoryResult,
    PersonalMemoryManager,
    contains_sensitive_secret,
    parse_user_profile_markdown,
)

__all__ = [
    "DEFAULT_MEMORY_DIR",
    "SECRET_REFUSAL_MESSAGE",
    "MemoryEntry",
    "MemoryResult",
    "PersonalMemoryManager",
    "SemanticMemoryIndex",
    "compute_bilingual_sparse_vector",
    "contains_sensitive_secret",
    "parse_user_profile_markdown",
    "reciprocal_rank_fusion",
]
