"""Local "Second Brain" Folder RAG — SQLite WAL + FTS5 + bilingual Hinglish↔English RRF."""

from __future__ import annotations

from perla.rag.indexer import (
    DEFAULT_RAG_DB_PATH,
    SKIP_DIR_NAMES,
    SUPPORTED_RAG_EXTENSIONS,
    IndexStats,
    RagHit,
    SecondBrainIndex,
    chunk_document_text,
    format_citations,
    format_rag_speech,
    parse_rag_voice_command,
)
from perla.rag.watcher import SecondBrainWatcher

__all__ = [
    "DEFAULT_RAG_DB_PATH",
    "SKIP_DIR_NAMES",
    "SUPPORTED_RAG_EXTENSIONS",
    "IndexStats",
    "RagHit",
    "SecondBrainIndex",
    "SecondBrainWatcher",
    "chunk_document_text",
    "format_citations",
    "format_rag_speech",
    "parse_rag_voice_command",
]
