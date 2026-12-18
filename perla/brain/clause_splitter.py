"""Incremental clause splitter for LLM token streams -> ultra-low-TTFA spoken clauses."""

from __future__ import annotations

import re

from perla.tts.text_cleaner import clean_for_speech

_FIRST_CLAUSE_BREAK_RE = re.compile(r"([,:;—–.!?।]\s+|\n+)")
_SENTENCE_BREAK_RE = re.compile(r"((?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bProf)(?<!\d)[.!?।](?:\s+|$)|\n+)")
_SECONDARY_BREAK_RE = re.compile(r"([,:;—–]\s+)")
_CODE_CUE_SPOKEN = "Maine code terminal mein likh diya hai."


class ClauseSplitter:
    """
    Splits streaming LLM tokens into speakable clauses with aggressive first-clause flushing.

    - Strips markdown symbols (`**`, `` ` ``, `#`, links, URLs) before speaking.
    - Summarizes fenced code blocks (` ``` ... ``` `) with a brief spoken cue instead of reading syntax.
    - First clause flushes aggressively (`>= 30` chars at clause/sentence punctuation, or `>= 75` chars
      at a word boundary) for minimum time-to-first-audio (TTFA).
    - Subsequent clauses flush on natural sentence boundaries (`. ! ? । \\n`) or `<= 180` chars.
    """

    def __init__(
        self,
        *,
        first_min_chars: int = 30,
        first_max_chars: int = 75,
        max_clause_chars: int = 180,
        code_block_cue: str = _CODE_CUE_SPOKEN,
    ) -> None:
        self.first_min_chars = max(10, int(first_min_chars))
        self.first_max_chars = max(self.first_min_chars + 10, int(first_max_chars))
        self.max_clause_chars = max(60, int(max_clause_chars))
        self.code_block_cue = code_block_cue

        self._buffer: str = ""
        self._in_code_block: bool = False
        self._code_cue_emitted_for_block: bool = False
        self._code_fence_carry: str = ""
        self._first_emitted: bool = False

    def reset(self) -> None:
        self._buffer = ""
        self._in_code_block = False
        self._code_cue_emitted_for_block = False
        self._code_fence_carry = ""
        self._first_emitted = False

    @staticmethod
    def _clean_clause(raw: str) -> str:
        # Clean markdown syntax while preserving natural punctuation
        text = clean_for_speech(raw)
        # Strip stray unmatched markdown backticks or leading bullet leftovers
        text = text.replace("`", "").strip()
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _emit_ready(self, out: list[str], raw_chunk: str) -> None:
        cleaned = self._clean_clause(raw_chunk)
        if cleaned:
            out.append(cleaned)
            self._first_emitted = True

    def _consume_fences(self, token: str, out: list[str]) -> str:
        """Process ``` code fences incrementally without leaking raw code into spoken clauses."""
        remaining = token
        kept_parts: list[str] = []

        while remaining:
            if not self._in_code_block:
                idx = remaining.find("```")
                if idx == -1:
                    kept_parts.append(remaining)
                    break
                before = remaining[:idx]
                if before:
                    kept_parts.append(before)
                # Flush any spoken text accumulated before the code block
                if kept_parts:
                    self._buffer += "".join(kept_parts)
                    kept_parts.clear()
                if self._buffer.strip():
                    self._emit_ready(out, self._buffer)
                    self._buffer = ""
                self._in_code_block = True
                self._code_cue_emitted_for_block = False
                remaining = remaining[idx + 3 :]
            else:
                if self._code_fence_carry:
                    remaining = self._code_fence_carry + remaining
                    self._code_fence_carry = ""
                idx = remaining.find("```")
                if idx == -1:
                    # Carry up to 2 trailing backticks so a split closing ``` never gets lost
                    trailing = len(remaining) - len(remaining.rstrip("`"))
                    if trailing > 0:
                        self._code_fence_carry = "`" * min(2, trailing)
                    break
                if not self._code_cue_emitted_for_block and self.code_block_cue:
                    self._emit_ready(out, self.code_block_cue)
                    self._code_cue_emitted_for_block = True
                self._in_code_block = False
                self._code_fence_carry = ""
                remaining = remaining[idx + 3 :]

        return "".join(kept_parts)

    def _split_at_word_boundary(self, text: str, limit: int) -> tuple[str, str]:
        if len(text) <= limit:
            return text, ""
        cut = text.rfind(" ", 0, limit + 1)
        if cut <= 0:
            cut = limit
        return text[:cut].strip(), text[cut:].lstrip()

    def _extract_clauses(self, out: list[str]) -> None:
        # Hold back trailing incomplete fence prefix like "`" or "``"
        while self._buffer:
            if self._buffer.endswith("`") and len(self._buffer) < 4:
                break

            if not self._first_emitted:
                # Aggressive first-clause flush
                split_done = False
                for match in _FIRST_CLAUSE_BREAK_RE.finditer(self._buffer):
                    candidate = self._buffer[: match.end()]
                    cleaned = self._clean_clause(candidate)
                    # Always flush on sentence end if reasonably complete, or on clause break >= first_min_chars
                    is_sentence_end = any(ch in match.group(0) for ch in (".", "!", "?", "।", "\n"))
                    if len(cleaned) >= self.first_min_chars or (is_sentence_end and len(cleaned) >= 12):
                        self._emit_ready(out, candidate)
                        self._buffer = self._buffer[match.end() :].lstrip()
                        split_done = True
                        break
                if split_done:
                    continue

                cleaned_all = self._clean_clause(self._buffer)
                if len(cleaned_all) >= self.first_max_chars:
                    # Wait until there's a trailing space if we're mid-word right at boundary
                    head, tail = self._split_at_word_boundary(self._buffer, self.first_max_chars)
                    if head and tail:
                        self._emit_ready(out, head)
                        self._buffer = tail
                        continue
                break

            # Subsequent clauses: natural sentence boundaries first
            match = _SENTENCE_BREAK_RE.search(self._buffer)
            if match is not None:
                # If sentence-ending punctuation is at very end of buffer without trailing whitespace,
                # wait for the next token unless it's a newline or Devanagari danda (।) so we don't split "3.14"
                end_pos = match.end()
                matched_str = match.group(0)
                if end_pos == len(self._buffer) and not matched_str.endswith((" ", "\t", "\n")) and "।" not in matched_str:
                    # Only hold if it's a period (could be decimal/ellipsis); ! and ? flush immediately
                    if matched_str.endswith("."):
                        break
                candidate = self._buffer[:end_pos]
                self._emit_ready(out, candidate)
                self._buffer = self._buffer[end_pos:].lstrip()
                continue

            # If a single sentence exceeds max_clause_chars, split on secondary clause punctuation or word boundary
            cleaned_all = self._clean_clause(self._buffer)
            if len(cleaned_all) >= self.max_clause_chars:
                window = self._buffer[: self.max_clause_chars + 20]
                sec_matches = list(_SECONDARY_BREAK_RE.finditer(window))
                chosen = None
                for sm in sec_matches:
                    if sm.end() >= 40 and sm.end() <= self.max_clause_chars:
                        chosen = sm
                if chosen is not None:
                    self._emit_ready(out, self._buffer[: chosen.end()])
                    self._buffer = self._buffer[chosen.end() :].lstrip()
                    continue
                head, tail = self._split_at_word_boundary(self._buffer, self.max_clause_chars)
                if head and tail:
                    self._emit_ready(out, head)
                    self._buffer = tail
                    continue
            break

    def feed(self, token: str) -> list[str]:
        """Feed one incremental LLM token chunk; returns zero or more ready spoken clauses."""
        if not token:
            return []
        out: list[str] = []
        # Handle split ``` across token boundaries by joining with tail backticks in buffer
        combined = token
        if not self._in_code_block and self._buffer.endswith("`"):
            trailing_ticks = len(self._buffer) - len(self._buffer.rstrip("`"))
            if trailing_ticks < 3:
                combined = self._buffer[-trailing_ticks:] + token
                self._buffer = self._buffer[:-trailing_ticks]
        visible = self._consume_fences(combined, out)
        if visible:
            self._buffer += visible
            self._extract_clauses(out)
        return out

    def flush(self) -> list[str]:
        """Flush any remaining buffered text at end of LLM stream."""
        out: list[str] = []
        if self._in_code_block and not self._code_cue_emitted_for_block and self.code_block_cue:
            self._emit_ready(out, self.code_block_cue)
            self._code_cue_emitted_for_block = True
        self._in_code_block = False
        self._code_fence_carry = ""

        if self._buffer.strip():
            # Split very long trailing text cleanly if needed
            while len(self._clean_clause(self._buffer)) > self.max_clause_chars:
                head, tail = self._split_at_word_boundary(self._buffer, self.max_clause_chars)
                if not head or not tail:
                    break
                self._emit_ready(out, head)
                self._buffer = tail
            if self._buffer.strip():
                self._emit_ready(out, self._buffer)
            self._buffer = ""
        return out
