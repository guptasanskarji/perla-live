"""Markdown-to-speech cleaner and pipelined sentence splitter for Perla TTS."""

from __future__ import annotations

import re

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```", flags=re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", flags=re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[-*•+]\s+", flags=re.MULTILINE)
_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?", flags=re.MULTILINE)
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:-]+\|[\s|:-]*$", flags=re.MULTILINE)
_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|_|~~)")
_WHITESPACE_RE = re.compile(r"\s+")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")


def clean_for_speech(text: str) -> str:
    """Strip markdown formatting, code blocks, and URLs so TTS reads cleanly."""
    if not text:
        return ""

    out = _FENCED_CODE_RE.sub(" ", text)
    out = _MD_IMAGE_RE.sub(r"\1", out)
    out = _MD_LINK_RE.sub(r"\1", out)
    out = _INLINE_CODE_RE.sub(r"\1", out)
    out = _URL_RE.sub("", out)
    out = _HTML_TAG_RE.sub(" ", out)
    out = _TABLE_SEP_RE.sub(" ", out)
    out = _HEADING_RE.sub("", out)
    out = _BULLET_RE.sub("", out)
    out = _BLOCKQUOTE_RE.sub("", out)
    out = out.replace("|", ", ")
    out = _EMPHASIS_RE.sub("", out)
    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def split_sentences(text: str, max_chars: int = 220) -> list[str]:
    """Split cleaned text into natural spoken chunks for low-latency pipelined TTS."""
    cleaned = _WHITESPACE_RE.sub(" ", (text or "")).strip()
    if not cleaned:
        return []

    raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    chunks: list[str] = []

    for part in raw_parts:
        if len(part) <= max_chars:
            chunks.append(part)
            continue

        # Subdivide very long sentences along clause boundaries for snappy first-audio playback
        clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", part) if c.strip()]
        buf = ""
        for clause in clauses:
            if not buf:
                buf = clause
            elif len(buf) + 1 + len(clause) <= max_chars:
                buf = f"{buf} {clause}"
            else:
                chunks.append(buf)
                buf = clause
        if buf:
            chunks.append(buf)

    return chunks
