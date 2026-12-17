"""Wake phrase matching helper for hands-free voice activation (e.g., 'Hey Perla')."""

from __future__ import annotations

import re
from typing import Iterable

_PUNCT_SPACE_RE = re.compile(r"[^\w\s']+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def _clean_phrase(raw: str) -> str:
    return _MULTI_SPACE_RE.sub(" ", _PUNCT_SPACE_RE.sub(" ", raw.lower())).strip()


def match_wake_phrase(
    text: str,
    phrase: str = "hey perla",
    aliases: Iterable[str] = (),
) -> tuple[bool, str]:
    """Return ``(matched, remainder)`` when ``text`` contains the wake phrase or an alias.

    Longer phrases are tested first so ``"hey perla"`` takes priority over bare ``"perla"``.
    Punctuation between words (e.g., ``"Hey, Perla! Open Chrome"``) is accepted naturally.
    """
    if not text or not text.strip():
        return False, ""

    candidates = sorted(
        {cleaned for item in (phrase, *aliases) if (cleaned := _clean_phrase(item))},
        key=len,
        reverse=True,
    )
    if not candidates:
        return False, ""

    for candidate in candidates:
        tokens = candidate.split()
        regex = r"\b" + r"[\s,.;:!?-]+".join(re.escape(tok) for tok in tokens) + r"\b"
        hit = re.search(regex, text, flags=re.IGNORECASE)
        if hit is not None:
            tail = text[hit.end() :].lstrip(" ,.;:!?-\t\n").strip()
            return True, tail

    return False, ""
