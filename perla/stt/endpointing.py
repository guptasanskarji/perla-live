"""Smart adaptive speech endpointing using live partial transcripts and speech duration."""

from __future__ import annotations

import re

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
        # English connectives, prepositions & hesitation fillers
        "and",
        "but",
        "because",
        "so",
        "like",
        "um",
        "uh",
        "hmm",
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


def compute_adaptive_silence_timeout(
    partial_text: str,
    speech_duration: float,
    base_short: float = 0.80,
    base_long: float = 1.25,
) -> float:
    """Compute end-of-turn silence wait (seconds) using live partial text and speech duration.

    - Extends silence wait (~1.35s) when the live partial ends mid-thought (e.g. ``"aur"``,
      ``"matlab"``, ``"toh"``, ``"ki"``, ``"and"``, ``"but"``, ``"because"``, ``"so"``,
      ``"like"``, ``"um"``, or trailing comma/ellipsis).
    - Shortens silence wait (~0.50s) when the live partial looks like a crisp complete
      command or short question.
    - Falls back cleanly to ``base_short`` / ``base_long`` when no partial is available.
    """
    short_val = max(0.35, float(base_short))
    long_val = max(short_val, float(base_long))
    baseline = short_val if float(speech_duration) < 3.5 else long_val

    cleaned = (partial_text or "").strip()
    if not cleaned:
        return baseline

    # Trailing pause punctuation strongly indicates the user is still formulating the sentence.
    if cleaned.endswith((",", "...", "…", "—", "-")):
        return max(long_val, 1.35)

    words = [w.lower() for w in _WORD_RE.findall(cleaned)]
    if not words:
        return baseline

    last_word = words[-1]
    first_word = words[0]

    # Mid-thought continuation word at the end -> give the speaker breathing room.
    if last_word in _CONTINUATION_TAIL_WORDS:
        return max(long_val, 1.35)

    # Complete short command / reply / question -> snap to crisp ~0.50s end-of-turn!
    word_count = len(words)
    if float(speech_duration) <= 4.5 and word_count <= 8:
        if word_count == 1 and last_word in _COMPLETE_SINGLE_WORDS:
            return min(short_val, 0.50)

        if word_count >= 2:
            if cleaned.endswith(("?", "!", ".")):
                return min(short_val, 0.50)
            if first_word in _COMMAND_STARTERS:
                return min(short_val, 0.50)
            if last_word in _HINGLISH_COMMAND_ENDINGS:
                return min(short_val, 0.50)
            if first_word in _QUESTION_STARTERS and word_count >= 3:
                return min(short_val, 0.50)

    return baseline
