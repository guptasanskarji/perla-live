"""Smart adaptive speech endpointing using live partial transcripts and speech duration."""

from __future__ import annotations

import re
from typing import Any, Optional

_WORD_RE = re.compile(r"[a-zA-Z0-9']+")

# Trailing tokens that strongly signal the speaker is mid-thought and about to continue.
_CONTINUATION_TAIL_WORDS: frozenset[str] = frozenset(
    {
        # Hinglish / Hindi connectives & fillers
        "aur",
        "matlab",
        "toh",
        "to",
        "ki",
        "ke",
        "ka",
        "ko",
        "mein",
        "me",
        "par",
        "pe",
        "lekin",
        "magar",
        "kyunki",
        "phir",
        "fir",
        "ya",
        "agar",
        "jab",
        "jisme",
        "jisse",
        "suno",
        "pehle",
        # English connectives, prepositions & hesitation fillers
        "and",
        "but",
        "because",
        "so",
        "like",
        "um",
        "umm",
        "uh",
        "uhh",
        "er",
        "err",
        "hmm",
        "first",
        "listen",
        "or",
        "if",
        "when",
        "while",
        "that",
        "which",
        "with",
        "for",
        "of",
        "in",
        "on",
        "at",
        "from",
        "about",
        "into",
        "the",
        "a",
        "an",
        "my",
        "your",
        "our",
        "this",
        "these",
        "those",
        "actually",
        "basically",
    }
)

# Multi-word incomplete hesitation / continuation endings (matched even with trailing '.').
_CONTINUATION_TAIL_PHRASES: tuple[tuple[str, ...], ...] = (
    ("i", "mean"),
    ("i", "mean", "to", "say"),
    ("i", "meant", "to", "say"),
    ("what", "i", "mean"),
    ("what", "i", "meant"),
    ("i", "want", "to", "say"),
    ("i", "wanted", "to", "say"),
    ("first", "listen"),
    ("first", "listen", "me"),
    ("first", "listen", "to", "me"),
    ("listen", "me"),
    ("listen", "to", "me"),
    ("listen", "people"),
    ("listen", "perla"),
    ("hear", "me", "out"),
    ("wait", "a", "second"),
    ("wait", "a", "minute"),
    ("one", "second"),
    ("one", "minute"),
    ("hold", "on"),
    ("let", "me", "think"),
    ("let", "me", "explain"),
    ("let", "me", "finish"),
    ("ek", "second"),
    ("ek", "minute"),
    ("ek", "min"),
    ("pehle", "suno"),
    ("pehle", "sun"),
    ("meri", "baat", "suno"),
    ("baat", "suno"),
    ("mera", "matlab"),
    ("mera", "matlab", "hai"),
    ("matlab", "ye", "hai"),
    ("main", "keh", "raha"),
    ("main", "bol", "raha"),
    ("actually", "wait"),
    ("so", "basically"),
)

# Single-word complete commands/replies that can end crisply after ~0.50s silence.
_COMPLETE_SINGLE_WORDS: frozenset[str] = frozenset(
    {
        "yes",
        "no",
        "ok",
        "okay",
        "haan",
        "nahi",
        "stop",
        "ruko",
        "cancel",
        "confirm",
        "mute",
        "unmute",
        "pause",
        "play",
        "louder",
        "quieter",
        "refresh",
        "reload",
        "undo",
        "redo",
        "copy",
        "paste",
        "chup",
        "done",
        "sure",
        "continue",
        "next",
        "previous",
        "hello",
        "hi",
        "thanks",
        "bye",
    }
)

# Command verbs/starters that usually form complete short commands (2..8 words).
_COMMAND_STARTERS: frozenset[str] = frozenset(
    {
        "open",
        "close",
        "switch",
        "volume",
        "mute",
        "unmute",
        "scroll",
        "go",
        "check",
        "show",
        "run",
        "start",
        "stop",
        "pause",
        "play",
        "set",
        "cancel",
        "read",
        "save",
        "list",
        "delete",
        "lock",
        "brief",
        "study",
        "focus",
        "normal",
        "take",
        "summarize",
        "explain",
    }
)

# Hinglish terminal imperative verbs that strongly signal a finished command.
_HINGLISH_COMMAND_ENDINGS: frozenset[str] = frozenset(
    {
        "karo",
        "kardo",
        "krdo",
        "kholo",
        "batao",
        "dekho",
        "samjhao",
        "lagao",
        "chalao",
        "padho",
        "likho",
        "sunao",
        "jao",
        "do",
        "hai",
        "hain",
        "kariye",
        "kijiye",
        "dijiye",
        "lijiye",
        "chaliye",
        "banao",
        "chalo",
    }
)

_QUESTION_STARTERS: frozenset[str] = frozenset(
    {
        "what",
        "whats",
        "what's",
        "how",
        "why",
        "when",
        "where",
        "who",
        "is",
        "are",
        "can",
        "could",
        "do",
        "does",
        "did",
        "will",
        "kya",
        "kitna",
        "kitni",
        "kitne",
        "kaise",
        "kab",
        "kahan",
        "kaunsa",
    }
)


def classify_linguistic_turn_cue(partial_text: str, speech_duration: float) -> str:
    """Classify a partial transcript as ``'continuation'``, ``'complete'``, or ``'neutral'``.

    Shared by both ``compute_adaptive_silence_timeout`` and ``SmartTurnDetector``.
    """
    cleaned = (partial_text or "").strip()
    if not cleaned:
        return "neutral"

    # Trailing pause punctuation strongly indicates the user is still formulating the sentence.
    if cleaned.endswith((",", "...", "…", "—", "-")):
        return "continuation"

    words = [w.lower() for w in _WORD_RE.findall(cleaned)]
    if not words:
        return "neutral"

    last_word = words[-1]
    first_word = words[0]

    # Mid-thought continuation word or hesitation phrase at the end -> give the speaker breathing room.
    if last_word in _CONTINUATION_TAIL_WORDS:
        return "continuation"
    word_count = len(words)
    for phrase in _CONTINUATION_TAIL_PHRASES:
        plen = len(phrase)
        if word_count >= plen and tuple(words[-plen:]) == phrase:
            return "continuation"

    # Complete short command / reply / question -> snap to crisp end-of-turn.
    if float(speech_duration) <= 6.0 and word_count <= 12:
        if word_count == 1 and last_word in _COMPLETE_SINGLE_WORDS:
            return "complete"

        if word_count >= 2:
            if cleaned.endswith(("?", "!", ".")):
                return "complete"
            if first_word in _COMMAND_STARTERS and word_count <= 8:
                return "complete"
            if last_word in _HINGLISH_COMMAND_ENDINGS:
                return "complete"
            if first_word in _QUESTION_STARTERS and word_count >= 3:
                return "complete"

    return "neutral"


def compute_adaptive_silence_timeout(
    partial_text: str,
    speech_duration: float,
    base_short: float = 0.80,
    base_long: float = 1.25,
    *,
    smart_turn: Optional[Any] = None,
    audio_tail: Optional[Any] = None,
    sample_rate: int = 16000,
    silence_elapsed: float = 0.0,
) -> float:
    """Compute end-of-turn silence wait (seconds) using live partials, speech duration, and optional SmartTurn."""
    short_val = max(0.35, float(base_short))
    long_val = max(short_val, float(base_long))
    baseline = short_val if float(speech_duration) < 3.5 else long_val

    if smart_turn is not None and audio_tail is not None and getattr(smart_turn, "enabled", False):
        decision = smart_turn.predict(
            audio_tail,
            sample_rate=sample_rate,
            partial_text=partial_text,
            speech_duration=speech_duration,
            silence_elapsed=silence_elapsed,
            base_short=short_val,
            base_long=long_val,
        )
        return float(decision.recommended_silence_s)

    cleaned = (partial_text or "").strip()
    if not cleaned:
        return baseline

    cue = classify_linguistic_turn_cue(cleaned, speech_duration)
    if cue == "continuation":
        return max(long_val + 0.35, 1.45)
    if cue == "complete" and float(speech_duration) <= 4.5:
        words = [w.lower() for w in _WORD_RE.findall(cleaned)]
        if len(words) <= 8:
            return min(short_val, 0.50)

    return baseline
