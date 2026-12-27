"""Markdown-to-speech cleaner, mode-aware speech condenser, and pipelined sentence splitter for Perla TTS."""

from __future__ import annotations

import re

from perla.mentor.prompts import parse_and_strip_mentor_eval
from perla.utils.modes import VOICE_MODES

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```", flags=re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    flags=re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", flags=re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[-*•+]\s+", flags=re.MULTILINE)
_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?", flags=re.MULTILINE)
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:-]+\|[\s|:-]*$", flags=re.MULTILINE)
_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|~~|(?<!\w)_|_(?!\w))")
_WHITESPACE_RE = re.compile(r"\s+")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")

# Structural markdown line classifiers (evaluated BEFORE stripping markdown)
_RAW_HEADING_LINE_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$")
_RAW_NUMBERED_ITEM_RE = re.compile(r"^\s*\d+[.)]\s+(.+?)\s*$")
_RAW_BULLET_ITEM_RE = re.compile(r"^\s*[-*•+]\s+(.+?)\s*$")
_RAW_TABLE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")

# Low-level technical/metadata clutter stripped ONLY in non-study spoken modes
_PARENS_RE = re.compile(r"\([^()]*\)")
_BRACKET_TAG_RE = re.compile(r"\[[^\[\]]{1,48}\]")
_COMMIT_LABEL_RE = re.compile(
    r"(?:\b(?:in|at|on|from|via|with)\s+)?\b(?:local\s+|git\s+)?commits?\s+#?[0-9a-f]{6,40}\b",
    flags=re.IGNORECASE,
)
_HEX_HASH_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:(?=[0-9a-f]*[0-9])(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}|[0-9a-f]{32,40})(?![A-Za-z0-9_])",
    flags=re.IGNORECASE,
)
_ISO_TIMESTAMP_RE = re.compile(
    r"(?:\b(?:at|on)\s+)?\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b",
    flags=re.IGNORECASE,
)
_CLOCK_TZ_TIMESTAMP_RE = re.compile(
    r"(?:\b(?:at|on)\s+)?\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:IST|UTC|GMT|PST|PDT|EST|EDT|CST|MST|CET|BST|JST)\b",
    flags=re.IGNORECASE,
)
_RAW_PATH_RE = re.compile(
    r"(?:\b(?:in|at|on|from|to)\s+)?(?:~|/|[A-Za-z]:\\)(?:[\w.\-]+[/\\]){1,}[\w.\-]*(?:\.[A-Za-z0-9]{1,8})?"
)
_DANGLING_PREP_BEFORE_PUNCT_RE = re.compile(
    r"\s+\b(?:by|via|from|at)\s*([.!?।]|$)",
    flags=re.IGNORECASE,
)

# General-purpose item status classifiers (not domain/slot-specific)
_STATUS_NEEDS_WORK_RE = re.compile(
    r"\b(?:failed|fail|error|errors|broken|blocked|needs?\s+(?:work|fix|fixes|retry|attention)|"
    r"pending|remaining|incomplete|timeout|timed\s+out|oom|unhealthy|degraded|failing|stuck|waiting)\b",
    flags=re.IGNORECASE,
)
_STATUS_PASSED_RE = re.compile(
    r"\b(?:passed|pass|archived|done|completed|complete|ready|healthy|green|ok|succeeded|success|deployed|cleanly|merged)\b",
    flags=re.IGNORECASE,
)
_STATUS_ARCHIVED_RE = re.compile(r"\barchived\b", flags=re.IGNORECASE)
_STATUS_IN_PROGRESS_RE = re.compile(
    r"\b(?:running|in\s+progress|active|queued|building|syncing)\b",
    flags=re.IGNORECASE,
)
_GENERIC_LABEL_WORDS: frozenset[str] = frozenset(
    {
        "status",
        "summary",
        "update",
        "updates",
        "results",
        "result",
        "details",
        "overview",
        "report",
        "highlights",
        "breakdown",
        "items",
        "sessions",
        "list",
    }
)

# Expanded Roman-Hinglish phonetic respelling map (~58 common contractions & vowel-drift fixes)
# Preserves all existing mappings (`achchha`/`accha`->`achha`, `samajh`->`samujh`, `batao`->`bataao`, etc.)
_HINGLISH_TTS_RESPELL: dict[str, str] = {
    # Existing core mappings
    "achchha": "achha",
    "accha": "achha",
    "achha": "achha",
    "samajh": "samujh",
    "samjhao": "samjhaao",
    "khayal": "khayaal",
    "zyada": "zyaada",
    "jyada": "zyaada",
    "chahiye": "chaahiye",
    "khatam": "khutam",
    "thoda": "thodaa",
    "batao": "bataao",
    # Common Roman-Hinglish SMS contractions
    "nhi": "nahee",
    "nahi": "nahee",
    "nahin": "nahee",
    "krdo": "kar do",
    "kardo": "kar do",
    "krna": "karna",
    "krni": "karni",
    "krne": "karne",
    "krte": "karte",
    "krta": "karta",
    "krti": "karti",
    "kro": "karo",
    "bta": "bata",
    "btao": "bataao",
    "btana": "bataana",
    "btaya": "bataaya",
    "gyi": "gayi",
    "gya": "gaya",
    "gye": "gaye",
    "kyu": "kyun",
    "kyunki": "kyoonki",
    "kyuki": "kyoonki",
    "rha": "rahaa",
    "rhi": "rahee",
    "rhe": "rahe",
    "hn": "haan",
    "plz": "please",
    "pls": "please",
    "abt": "about",
    "hogaya": "ho gayaa",
    "hogayi": "ho gayee",
    "hojayega": "ho jaayegaa",
    "hojayegi": "ho jaayegee",
    "chlega": "chalegaa",
    "chlegi": "chalegee",
    "milgaya": "mil gayaa",
    # Natural vowel & cadence fixes for en-IN neural TTS
    "abhi": "abhee",
    "pehle": "pehlay",
    "phir": "fir",
    "bilkul": "bilkool",
    "kuch": "kuchh",
    "bahut": "bahot",
    "samjha": "samjhaa",
    "samjhi": "samjhee",
    "padhai": "padhaai",
    "dhyan": "dhyaan",
    "shuru": "shuroo",
    "jaldi": "jaldee",
    "waise": "waisay",
    "matlab": "mutlab",
    "suno": "sunno",
    "ruko": "rukko",
    "chalo": "chullo",
    "dekho": "dekhho",
    "karungi": "karoongee",
    "doongi": "doongee",
    "dungi": "doongee",
    "hoon": "hoonn",
    # Everyday Roman-Hinglish vowel & homograph fixes for en-IN neural TTS
    "maine": "mainay",
    "kya": "kyaa",
    "kaise": "kaisay",
    "kaisa": "kaisaa",
    "kaisi": "kaisee",
    "jaise": "jaisay",
    "yaar": "yaarr",
    "bhai": "bhaai",
    "baad": "baaad",
    "raha": "rahaa",
    "rahi": "rahee",
    "hoga": "hogaa",
    "hogi": "hogee",
    "honge": "hongay",
    "karenge": "karengay",
    "karunga": "karoongaa",
    "karlo": "kar lo",
    "chale": "chalay",
    "jaaye": "jaayay",
    "jaayega": "jaayegaa",
    "jaayegi": "jaayegee",
    "lekin": "laykin",
    "phirse": "fir say",
    "baaki": "baakee",
    "kaafi": "kaafee",
    "thodi": "thodee",
    "thode": "thoday",
    "pata": "pataa",
    "zaroori": "zarooree",
    "zaruri": "zarooree",
    "seedhe": "seedhay",
    "badhiya": "badhiyaa",
    "shabaash": "shaabaash",
    "dikkat": "dikkut",
    "galti": "galtee",
    "bhej": "bhayj",
    "bhejo": "bhayjo",
    "dekhlo": "dekh lo",
}

# Additional high-impact en-IN Edge-TTS pronunciation fixes applied by
# `apply_tts_pronunciation_lexicon()` (kept separate from `_HINGLISH_TTS_RESPELL`
# only so legacy `normalize_hinglish_for_indian_english_tts()` contracts stay untouched).
_HINGLISH_SPEECH_EXTRA_RESPELL: dict[str, str] = {
    "mein": "mayn",
    "toh": "tohh",
}

# Dev, CLI, and Perla voice-pipeline pronunciation lexicon (~32 terms; ~90 total with Hinglish map)
_DEV_CLI_TTS_RESPELL: dict[str, str] = {
    "agy": "A G Y",
    "tmux": "tee-mux",
    "pytest": "pie-test",
    "oauth": "oh-auth",
    "sqlite": "sequel-lite",
    "jsonl": "JSON lines",
    "mcp": "M C P",
    "kws": "K W S",
    "vad": "V A D",
    "stt": "S T T",
    "tts": "T T S",
    "onnx": "on-ix",
    "venv": "vee-env",
    "pypi": "pie-pie",
    "kubectl": "kube-control",
    "yaml": "yammel",
    "yml": "yammel",
    "mlx": "M L X",
    "pty": "P T Y",
    "cli": "C L I",
    "kwargs": "kay-wargs",
    "stdin": "standard in",
    "stdout": "standard out",
    "stderr": "standard error",
    "regex": "rej-ex",
    "nginx": "engine-x",
    "npm": "N P M",
    "sql": "sequel",
    "ssh": "S S H",
    "eof": "E O F",
    "jwt": "J W T",
    "sdk": "S D K",
    "wsl": "W S L",
    "grpc": "G R P C",
    "toml": "tom-ul",
}

_HINGLISH_LEXICON_ALL: dict[str, str] = {
    **_HINGLISH_TTS_RESPELL,
    **_HINGLISH_SPEECH_EXTRA_RESPELL,
}
_TTS_LEXICON_ALL: dict[str, str] = {**_HINGLISH_LEXICON_ALL, **_DEV_CLI_TTS_RESPELL}

_HINGLISH_UPPERCASE_KEEP: frozenset[str] = frozenset({"HN"})

_HINGLISH_TTS_RE = re.compile(
    r"(?<![\w.-])\b("
    + "|".join(sorted(_HINGLISH_TTS_RESPELL.keys(), key=len, reverse=True))
    + r")\b(?![\w-]|\.\w)",
    flags=re.IGNORECASE,
)
_HINGLISH_LEXICON_RE = re.compile(
    r"(?<![\w.-])\b("
    + "|".join(sorted(_HINGLISH_LEXICON_ALL.keys(), key=len, reverse=True))
    + r")\b(?![\w-]|\.\w)",
    flags=re.IGNORECASE,
)
_DEV_CLI_TTS_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])\b("
    + "|".join(sorted(_DEV_CLI_TTS_RESPELL.keys(), key=len, reverse=True))
    + r")\b(?![A-Za-z0-9_-]|\.[A-Za-z0-9])",
    flags=re.IGNORECASE,
)
_ABRUPT_DASH_RE = re.compile(r"\s+[—–-]\s+")
_MID_ELLIPSIS_PAUSE_RE = re.compile(r"\.{3,}(?=\s*\S)")
_TRAILING_PUNCT_ELLIPSIS_RE = re.compile(r"([!?।])\.{3,}\s*$")
_TRAILING_ELLIPSIS_RE = re.compile(r"\.{3,}\s*$")

# Context prosody classification helpers (zero-latency deterministic regexes)
_PROSODY_RATE_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*%\s*$")
_PROSODY_PITCH_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*hz\s*$", flags=re.IGNORECASE)
_PROSODY_EMPATHY_RE = re.compile(
    r"\b(?:sorry|maaf|maafi|error|errors|fail|failed|failing|failure|issue|issues|"
    r"problem|problems|galti|dikkat|warning|warn|broken|crash|crashed|timeout|blocked)\b",
    flags=re.IGNORECASE,
)
_PROSODY_QUESTION_RE = re.compile(
    r"\?|\b(?:kya|kyaa|kaise|kaisay|kaisa|kaisi|kyun|kyu|kab|kahan|kahaan|kaun|"
    r"kitna|kitne|kitni|karoon|bataoon)\b",
    flags=re.IGNORECASE,
)
_PROSODY_UPBEAT_RE = re.compile(
    r"!|\b(?:done|ho\s+gay[ai]|hogay[ai]|passed|awesome|badhiya|badiya|shabaash|"
    r"shaabaash|ready|complete|completed|congrats|congratulations|perfect)\b",
    flags=re.IGNORECASE,
)
_PROSODY_RATE_MIN = -25
_PROSODY_RATE_MAX = 35
_PROSODY_PITCH_MIN = -10
_PROSODY_PITCH_MAX = 10


def _parse_prosody_int(value: str | None, pattern: re.Pattern[str], default: int) -> int:
    if not isinstance(value, str):
        return default
    m = pattern.match(value)
    if m is None:
        return default
    try:
        return int(round(float(m.group(1))))
    except (TypeError, ValueError):
        return default


def classify_speech_prosody(
    text: str,
    base_rate: str = "+2%",
    base_pitch: str = "+0Hz",
) -> tuple[str, str]:
    """Return context-aware Edge-TTS ``(rate, pitch)`` adjustments with zero latency.

    Mood rules (evaluated in priority order so apologies/errors never sound upbeat):
    - Empathy / apology / error / warning -> calmer softer delivery (``-4%``, ``-2Hz``).
    - Question (``?`` or clear Hinglish question cues) -> warm lift (``+2%``, ``+1Hz``).
    - Upbeat ack / celebration / completion -> brighter delivery (``+4%``, ``+2Hz``).
    - Neutral -> base ``(rate, pitch)`` unchanged.

    Final values are always clamped to ``[-25%, +35%]`` and ``[-10Hz, +10Hz]``,
    and malformed base strings gracefully fall back to ``"+2%"`` / ``"+0Hz"``.
    """
    rate_val = _parse_prosody_int(base_rate, _PROSODY_RATE_RE, 2)
    pitch_val = _parse_prosody_int(base_pitch, _PROSODY_PITCH_RE, 0)

    clean = (text or "").strip()
    rate_delta = 0
    pitch_delta = 0
    if clean:
        if _PROSODY_EMPATHY_RE.search(clean):
            rate_delta = -4
            pitch_delta = -2
        elif _PROSODY_QUESTION_RE.search(clean):
            rate_delta = 2
            pitch_delta = 1
        elif _PROSODY_UPBEAT_RE.search(clean):
            rate_delta = 4
            pitch_delta = 2

    final_rate = max(_PROSODY_RATE_MIN, min(_PROSODY_RATE_MAX, rate_val + rate_delta))
    final_pitch = max(_PROSODY_PITCH_MIN, min(_PROSODY_PITCH_MAX, pitch_val + pitch_delta))
    return f"{final_rate:+d}%", f"{final_pitch:+d}Hz"


def _apply_respell_map(
    text: str,
    pattern: re.Pattern[str],
    mapping: dict[str, str],
    *,
    preserve_uppercase: frozenset[str] = frozenset(),
) -> str:
    def _replace(match: re.Match[str]) -> str:
        word = match.group(0)
        if preserve_uppercase and word in preserve_uppercase:
            return word
        target = mapping[word.lower()]
        # Preserve explicit uppercase acronyms/phrases like "A G Y", "JSON lines", "M C P"
        if any(ch.isupper() for ch in target):
            return target
        if word[0].isupper():
            return target[0].upper() + target[1:]
        return target

    return pattern.sub(_replace, text)


def normalize_hinglish_for_indian_english_tts(text: str) -> str:
    """Respell tricky Roman Hindi words & smooth abrupt dashes for natural en-IN neural TTS."""
    if not text:
        return ""

    out = _apply_respell_map(
        text,
        _HINGLISH_TTS_RE,
        _HINGLISH_TTS_RESPELL,
        preserve_uppercase=_HINGLISH_UPPERCASE_KEEP,
    )
    out = _ABRUPT_DASH_RE.sub(", ", out)
    return out


def apply_tts_pronunciation_lexicon(
    text: str,
    *,
    include_hinglish: bool = True,
    include_dev_terms: bool = True,
) -> str:
    """Apply the full Hinglish + Dev/CLI phonetic pronunciation lexicon with strict word boundaries."""
    if not text:
        return ""

    out = text
    if include_hinglish:
        out = _apply_respell_map(
            out,
            _HINGLISH_LEXICON_RE,
            _HINGLISH_LEXICON_ALL,
            preserve_uppercase=_HINGLISH_UPPERCASE_KEEP,
        )
    if include_dev_terms:
        out = _apply_respell_map(out, _DEV_CLI_TTS_RE, _DEV_CLI_TTS_RESPELL)
    out = _ABRUPT_DASH_RE.sub(", ", out)
    out = _MID_ELLIPSIS_PAUSE_RE.sub(", ", out)
    out = _TRAILING_PUNCT_ELLIPSIS_RE.sub(r"\1", out)
    out = _TRAILING_ELLIPSIS_RE.sub(".", out)
    out = re.sub(r",\s*,+", ", ", out)
    out = re.sub(r",\s*\.", ".", out)
    return _WHITESPACE_RE.sub(" ", out).strip()


# Speech entity normalizer (currency, units, 24h times, Big-O, versions, tech jargon)
_ENTITY_PROTECTED_SPAN_RE = re.compile(
    r"https?://\S+"
    r"|www\.\S+"
    r"|(?<!\S)[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|(?<![A-Za-z0-9_./])(?:~/|\.\.?/|/)[\w./-]+"
)
_ENTITY_SPACED_ARROW_RE = re.compile(r"\s+->\s+")
_ENTITY_BIG_O_RE = re.compile(r"\bO\(([^()]{1,24})\)")
_ENTITY_BIG_O_ATOM = r"(?:[A-Za-z]|\d+)"
_ENTITY_BIG_O_TERM = (
    rf"(?:log\s+){{0,2}}{_ENTITY_BIG_O_ATOM}(?:\s*\^\s*{_ENTITY_BIG_O_ATOM})?"
)
_ENTITY_BIG_O_INNER_VALID_RE = re.compile(
    rf"^{_ENTITY_BIG_O_TERM}(?:(?:\s*[+\-*/]\s*|\s+){_ENTITY_BIG_O_TERM})*$"
)
_ENTITY_NUM_PATTERN = r"(?:\d{1,3}(?:,\d{2,3})*,\d{3}|\d+)(?:\.\d+)?"
_ENTITY_RUPEE_RE = re.compile(rf"₹\s*({_ENTITY_NUM_PATTERN})\b")
_ENTITY_DOLLAR_RE = re.compile(rf"(?<![A-Za-z0-9_])\$({_ENTITY_NUM_PATTERN})\b")
_ENTITY_PERCENT_RE = re.compile(
    rf"(?<![A-Za-z0-9_.,])({_ENTITY_NUM_PATTERN})\s*%(?!\w)"
)
_ENTITY_UNIT_RE = re.compile(
    rf"(?<![A-Za-z0-9_.,])({_ENTITY_NUM_PATTERN})\s*(ms|khz|mhz|ghz|hz|kb|mb|gb|tb)\b",
    flags=re.IGNORECASE,
)
_ENTITY_UNIT_NAMES: dict[str, tuple[str, str]] = {
    "ms": ("millisecond", "milliseconds"),
    "khz": ("kilohertz", "kilohertz"),
    "mhz": ("megahertz", "megahertz"),
    "ghz": ("gigahertz", "gigahertz"),
    "hz": ("hertz", "hertz"),
    "kb": ("kilobyte", "kilobytes"),
    "mb": ("megabyte", "megabytes"),
    "gb": ("gigabyte", "gigabytes"),
    "tb": ("terabyte", "terabytes"),
}
_ENTITY_TIME_24H_RE = re.compile(
    r"(?<![0-9.:/])(\d{2}):(\d{2})(?!\s*(?:AM|PM|am|pm)\b|[:0-9]|\.\d)"
)
_ENTITY_VERSION_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])[vV](\d+(?:\.\d+)*)(?![A-Za-z0-9_-]|\.\w)"
)
_SPEECH_ENTITY_TECH_LEXICON: dict[str, str] = {
    "nginx": "engine-x",
    "kubectl": "kube-control",
    "pypi": "pie P I",
    "deque": "deck",
    "tmux": "tee-mux",
    "bf16": "B F 16",
    "fp16": "F P 16",
    "fp32": "F P 32",
}
_SPEECH_ENTITY_TECH_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])\b("
    + "|".join(sorted(_SPEECH_ENTITY_TECH_LEXICON.keys(), key=len, reverse=True))
    + r")\b(?![A-Za-z0-9_-]|\.[A-Za-z0-9])",
    flags=re.IGNORECASE,
)


def _replace_big_o(match: re.Match[str]) -> str:
    inner = _WHITESPACE_RE.sub(" ", match.group(1)).strip()
    if not inner or not _ENTITY_BIG_O_INNER_VALID_RE.fullmatch(inner):
        return match.group(0)
    spoken = re.sub(r"\s*\^\s*2\b", " squared", inner)
    spoken = re.sub(r"\s*\^\s*3\b", " cubed", spoken)
    spoken = re.sub(r"\s*\^\s*([A-Za-z0-9]+)", r" to the \1", spoken)
    spoken = re.sub(r"\s*\+\s*", " plus ", spoken)
    spoken = re.sub(r"\s*\*\s*", " times ", spoken)
    spoken = _WHITESPACE_RE.sub(" ", spoken).strip()
    return f"O of {spoken}"


def _replace_rupee(match: re.Match[str]) -> str:
    num = match.group(1).replace(",", "")
    unit = "rupee" if num == "1" else "rupees"
    return f"{num} {unit}"


def _replace_dollar(match: re.Match[str]) -> str:
    num = match.group(1).replace(",", "")
    unit = "dollar" if num == "1" else "dollars"
    return f"{num} {unit}"


def _replace_unit(match: re.Match[str]) -> str:
    num = match.group(1)
    raw_unit = match.group(2).lower()
    singular, plural = _ENTITY_UNIT_NAMES[raw_unit]
    unit = singular if num == "1" else plural
    return f"{num} {unit}"


def _replace_time_24h(match: re.Match[str]) -> str:
    hour = int(match.group(1))
    minute = int(match.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return match.group(0)
    mm = match.group(2)
    if hour == 0:
        return f"12:{mm} AM"
    if hour < 12:
        return f"{hour}:{mm} AM"
    if hour == 12:
        return f"12:{mm} PM"
    return f"{hour - 12}:{mm} PM"


def _replace_version(match: re.Match[str]) -> str:
    ver = match.group(1).replace(".", " point ")
    return f"version {ver}"


def _normalize_speech_entities_plain(segment: str) -> str:
    if not segment:
        return segment
    out = _ENTITY_SPACED_ARROW_RE.sub(" to ", segment)
    out = _ENTITY_BIG_O_RE.sub(_replace_big_o, out)
    out = _ENTITY_RUPEE_RE.sub(_replace_rupee, out)
    out = _ENTITY_DOLLAR_RE.sub(_replace_dollar, out)
    out = _ENTITY_PERCENT_RE.sub(r"\1 percent", out)
    out = _ENTITY_UNIT_RE.sub(_replace_unit, out)
    out = _ENTITY_TIME_24H_RE.sub(_replace_time_24h, out)
    out = _ENTITY_VERSION_RE.sub(_replace_version, out)
    out = _SPEECH_ENTITY_TECH_RE.sub(
        lambda m: _SPEECH_ENTITY_TECH_LEXICON[m.group(0).lower()],
        out,
    )
    return out


def normalize_speech_entities(text: str) -> str:
    """Normalize currency, units, 24h times, Big-O, versions, arrows, and tech jargon for TTS.

    Pure-Python, deterministic, and idempotent. Preserves URLs, emails, and
    filesystem paths verbatim. Intended strictly for spoken TTS input (never
    console captions).
    """
    if not text:
        return ""

    out_parts: list[str] = []
    cursor = 0
    for match in _ENTITY_PROTECTED_SPAN_RE.finditer(text):
        start, end = match.span()
        if start > cursor:
            out_parts.append(_normalize_speech_entities_plain(text[cursor:start]))
        out_parts.append(match.group(0))
        cursor = end
    if cursor < len(text):
        out_parts.append(_normalize_speech_entities_plain(text[cursor:]))
    return "".join(out_parts)


def clean_for_speech(text: str, *, apply_lexicon: bool = False) -> str:
    """Strip markdown formatting, code blocks, UUIDs, and URLs so TTS reads cleanly.

    When ``apply_lexicon=True``, also applies the expanded Hinglish + Dev/CLI phonetic
    pronunciation lexicon (normally applied right before TTS synthesis so UI captions
    keep clean canonical spelling).
    """
    if not text:
        return ""

    out, _eval = parse_and_strip_mentor_eval(text)
    if not out:
        return ""

    out = _FENCED_CODE_RE.sub(" ", out)
    out = _MD_IMAGE_RE.sub(r"\1", out)
    out = _MD_LINK_RE.sub(r"\1", out)
    out = _INLINE_CODE_RE.sub(r"\1", out)
    out = _URL_RE.sub("", out)
    out = _UUID_RE.sub("", out)
    out = _HTML_TAG_RE.sub(" ", out)
    out = _TABLE_SEP_RE.sub(" ", out)
    out = _HEADING_RE.sub("", out)
    out = _BULLET_RE.sub("", out)
    out = _BLOCKQUOTE_RE.sub("", out)
    out = out.replace("|", ", ")
    out = _EMPHASIS_RE.sub("", out)
    out = re.sub(r"\(\s*\)", " ", out)
    out = re.sub(r"\[\s*\]", " ", out)
    out = _WHITESPACE_RE.sub(" ", out).strip()
    if apply_lexicon and out:
        out = apply_tts_pronunciation_lexicon(out)
    return out


def _strip_spoken_clutter(text: str) -> str:
    """Remove low-level technical/metadata clutter for crisp non-study voice output.

    Strips parenthetical metadata/handles/stats, short/long git commit hashes,
    timestamps, bracketed tags, raw filesystem paths, UUIDs, and URLs while
    leaving natural prose clean and punctuated.
    """
    if not text:
        return ""

    out = _URL_RE.sub(" ", text)
    out = _UUID_RE.sub(" ", out)

    had_clutter = out != text

    # Strip balanced parenthetical blocks (innermost first to handle nesting cleanly)
    for _ in range(4):
        nxt = _PARENS_RE.sub(" ", out)
        if nxt == out:
            break
        had_clutter = True
        out = nxt

    for pat in (
        _BRACKET_TAG_RE,
        _COMMIT_LABEL_RE,
        _ISO_TIMESTAMP_RE,
        _CLOCK_TZ_TIMESTAMP_RE,
        _RAW_PATH_RE,
        _HEX_HASH_RE,
    ):
        nxt = pat.sub(" ", out)
        if nxt != out:
            had_clutter = True
            out = nxt

    # Clean up whitespace & punctuation scars left by stripped tokens
    out = _WHITESPACE_RE.sub(" ", out).strip()
    out = re.sub(r"\s+([,.;:!?।])", r"\1", out)
    if had_clutter:
        out = _DANGLING_PREP_BEFORE_PUNCT_RE.sub(r"\1", out)
    out = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", out)
    out = re.sub(r"[,;:\-–—]+\s*([.!?।])", r"\1", out)
    out = re.sub(r"\s*[—–-]\s*([.!?।]|$)", r"\1", out)
    out = re.sub(r"^\s*[,;:\-–—•★]+\s*", "", out)
    out = re.sub(r"\s*[,;:\-–—]+\s*$", "", out)
    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def _ensure_sentence_end(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    s = s.rstrip(",;:-–— ")
    if not s:
        return ""
    if s[-1] not in ".!?।":
        s += "."
    return s


def _trim_to_boundary(text: str, max_chars: int) -> str:
    """Trim text cleanly at sentence, clause, or word boundary without mid-word cuts."""
    clean = _WHITESPACE_RE.sub(" ", (text or "")).strip()
    if not clean or len(clean) <= max_chars:
        return clean

    # 1. Try cutting at a sentence boundary within max_chars
    window = clean[:max_chars]
    sent_ends = [m.end() for m in re.finditer(r"[.!?।](?:\s|$)", window)]
    if sent_ends and sent_ends[-1] >= max(24, max_chars // 3):
        return clean[: sent_ends[-1]].strip()

    # 2. Try cutting at a clause boundary within max_chars - 1 (leaving room for period)
    budget = max(16, max_chars - 1)
    clause_window = clean[:budget]
    clause_ends = [m.start() for m in re.finditer(r"[,;:]\s+", clause_window)]
    if clause_ends and clause_ends[-1] >= max(20, budget // 2):
        candidate = clean[: clause_ends[-1]].strip().rstrip(",;:-–— ")
        if candidate:
            return _ensure_sentence_end(candidate)

    # 3. Cut cleanly at last word boundary (never mid-word)
    cut = clean.rfind(" ", 0, budget + 1)
    if cut <= 0:
        cut = budget
    candidate = clean[:cut].strip().rstrip(",;:-–— ")
    # Drop trailing dangling connector word if left at end of cut
    candidate = re.sub(
        r"\s+\b(?:and|or|but|with|for|to|of|in|on|at|by|from|via|the|a|an|while|aur|ya|ke|ki|ka|se|mein)\s*$",
        "",
        candidate,
        flags=re.IGNORECASE,
    ).strip().rstrip(",;:-–— ")
    if not candidate:
        candidate = clean[:cut].strip()
    return _ensure_sentence_end(candidate)


def _cap_sentences_and_chars(
    sentences: list[str],
    *,
    max_sentences: int,
    max_chars: int,
) -> str:
    """Assemble up to `max_sentences` clean sentences within `max_chars`."""
    chosen: list[str] = []
    total_len = 0

    for raw in sentences:
        s = _WHITESPACE_RE.sub(" ", (raw or "")).strip()
        if not s:
            continue
        if len(chosen) >= max_sentences:
            break
        if not chosen:
            if len(s) <= max_chars:
                chosen.append(s)
                total_len = len(s)
            else:
                trimmed = _trim_to_boundary(s, max_chars)
                if trimmed:
                    chosen.append(trimmed)
                break
        else:
            sep = 1
            if total_len + sep + len(s) <= max_chars:
                chosen.append(s)
                total_len += sep + len(s)
            else:
                remaining = max_chars - total_len - sep
                if remaining >= 48:
                    trimmed = _trim_to_boundary(s, remaining)
                    if trimmed and len(trimmed) >= 18:
                        chosen.append(trimmed)
                break

    return " ".join(chosen).strip()


def _extract_item_label(item: str) -> str:
    """Extract a short readable subject label from a structured list item."""
    for sep in (":", " — ", " – ", " - "):
        if sep in item:
            head = item.split(sep, 1)[0].strip()
            if 1 <= len(head) <= 36 and len(head.split()) <= 5:
                return head
    words = item.split()
    return " ".join(words[:3]).rstrip(",;:.!?")


def _join_short_names(names: list[str], max_show: int = 3) -> str:
    unique: list[str] = []
    seen: set[str] = set()
    for n in names:
        clean = (n or "").strip()
        low = clean.lower()
        if clean and low not in seen:
            seen.add(low)
            unique.append(clean)
    if not unique:
        return ""
    if len(unique) <= max_show:
        if len(unique) == 1:
            return unique[0]
        if len(unique) == 2:
            return f"{unique[0]} and {unique[1]}"
        return f"{', '.join(unique[:-1])}, and {unique[-1]}"
    head = ", ".join(unique[:max_show])
    extra = len(unique) - max_show
    return f"{head}, and {extra} more"


def _summarize_list_items_general(clean_items: list[str]) -> str:
    """Build a crisp, general-purpose 1-sentence executive summary from cleaned list items."""
    if not clean_items:
        return ""

    passed_labels: list[str] = []
    needs_work_labels: list[str] = []
    in_progress_labels: list[str] = []
    archived_count = 0

    for item in clean_items:
        label = _extract_item_label(item)
        if _STATUS_NEEDS_WORK_RE.search(item):
            needs_work_labels.append(label)
        elif _STATUS_PASSED_RE.search(item):
            passed_labels.append(label)
            if _STATUS_ARCHIVED_RE.search(item):
                archived_count += 1
        elif _STATUS_IN_PROGRESS_RE.search(item):
            in_progress_labels.append(label)

    classified_total = len(passed_labels) + len(needs_work_labels) + len(in_progress_labels)
    if classified_total >= 2 and classified_total >= (len(clean_items) // 2 + 1):
        clauses: list[str] = []
        if passed_labels:
            verb = "passed and archived" if archived_count >= max(1, len(passed_labels) // 2) and archived_count > 0 else "passed"
            clauses.append(f"{_join_short_names(passed_labels, max_show=3)} {verb}")
        if needs_work_labels:
            verb = "still needs work" if len(needs_work_labels) == 1 else "still need work"
            clauses.append(f"{_join_short_names(needs_work_labels, max_show=3)} {verb}")
        if in_progress_labels:
            verb = "is still running" if len(in_progress_labels) == 1 else "are still running"
            clauses.append(f"{_join_short_names(in_progress_labels, max_show=2)} {verb}")
        if len(clauses) == 1:
            return _ensure_sentence_end(clauses[0])
        if len(clauses) == 2:
            return _ensure_sentence_end(f"{clauses[0]}, while {clauses[1]}")
        return _ensure_sentence_end(f"{clauses[0]}, {clauses[1]}, and {clauses[2]}")

    # General non-status list: synthesize first crisp item highlight cleanly without reading every item
    first = clean_items[0]
    first_clause = re.split(r"[.!?;]\s+", first, maxsplit=1)[0].strip()
    if len(clean_items) == 1:
        return _ensure_sentence_end(first_clause)
    return _ensure_sentence_end(first_clause)


def _is_generic_short_label(text: str) -> bool:
    """Return True when `text` is a short heading/label rather than a full informative sentence."""
    clean = (text or "").strip().rstrip(":.!?")
    if not clean:
        return True
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9_]+", clean)]
    if not words:
        return True
    if len(words) <= 4 and any(w in _GENERIC_LABEL_WORDS for w in words):
        return True
    if len(words) <= 3 and len(clean) <= 32:
        return True
    return False


def condense_for_speech(
    text: str,
    *,
    mode: str = "normal",
    max_sentences: int | None = None,
    max_chars: int | None = None,
) -> str:
    """Return mode-aware spoken text: full cleaned details in Study mode, crisp takeaway otherwise.

    - In ``mode == "study"``: returns full ``clean_for_speech(text)`` with zero condensation.
    - In non-study modes (``normal``, ``brief``, ``focus``):
      * Strips low-level technical/metadata clutter (git commit hashes, parenthetical metadata/names,
        timestamps, raw paths, bracketed tags, UUIDs, URLs).
      * Preserves short plain replies untouched.
      * Condenses structured bullet/numbered lists, tables, and long multi-sentence prose into a
        crisp 1-2 sentence spoken executive takeaway capped cleanly at sentence/word boundaries.
    """
    if not text or not text.strip():
        return ""

    mode_key = (mode or "normal").strip().lower()
    spec = VOICE_MODES.get(mode_key, VOICE_MODES["normal"])

    full_cleaned = clean_for_speech(text)
    if not full_cleaned:
        return ""

    if spec.allows_detailed_speech:
        return full_cleaned

    eff_max_sentences = max(
        1,
        int(max_sentences if max_sentences is not None else (spec.speech_max_sentences or 2)),
    )
    eff_max_chars = max(
        40,
        int(max_chars if max_chars is not None else (spec.speech_max_chars or 260)),
    )

    # 1. Analyze raw markdown structure BEFORE stripping it
    no_code = _FENCED_CODE_RE.sub("", text)
    raw_lines = [ln.strip() for ln in no_code.splitlines() if ln.strip()]

    headings: list[str] = []
    intro_lines: list[str] = []
    list_items: list[str] = []
    table_rows: list[str] = []
    outro_lines: list[str] = []
    saw_structure = False

    for ln in raw_lines:
        if _TABLE_SEP_RE.match(ln):
            saw_structure = True
            continue
        m_head = _RAW_HEADING_LINE_RE.match(ln)
        if m_head:
            if not saw_structure:
                headings.append(m_head.group(1).strip())
            continue
        m_num = _RAW_NUMBERED_ITEM_RE.match(ln)
        if m_num:
            saw_structure = True
            list_items.append(m_num.group(1).strip())
            continue
        m_bul = _RAW_BULLET_ITEM_RE.match(ln)
        if m_bul:
            saw_structure = True
            list_items.append(m_bul.group(1).strip())
            continue
        if _RAW_TABLE_ROW_RE.match(ln):
            saw_structure = True
            table_rows.append(ln)
            continue
        if saw_structure:
            outro_lines.append(ln)
        else:
            intro_lines.append(ln)

    has_structured_list = (
        len(list_items) >= 3
        or (
            len(list_items) >= 2
            and (bool(headings or intro_lines or outro_lines) or len(full_cleaned) > eff_max_chars)
        )
        or len(table_rows) >= 3
    )

    # 2. Short plain reply fast-path (after stripping non-study technical/metadata clutter)
    full_no_clutter = _strip_spoken_clutter(full_cleaned)
    if not full_no_clutter:
        full_no_clutter = full_cleaned

    plain_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(full_no_clutter) if s.strip()]
    if (
        not has_structured_list
        and len(plain_sentences) <= eff_max_sentences
        and len(full_no_clutter) <= eff_max_chars
    ):
        return full_no_clutter

    # 3. Structured list / table executive takeaway
    if has_structured_list:
        clean_heading = _strip_spoken_clutter(clean_for_speech(headings[0])) if headings else ""
        clean_intro = (
            _strip_spoken_clutter(clean_for_speech(" ".join(intro_lines)))
            if intro_lines
            else ""
        )
        clean_outro = (
            _strip_spoken_clutter(clean_for_speech(" ".join(outro_lines)))
            if outro_lines
            else ""
        )
        clean_items: list[str] = []
        for raw_item in list_items:
            ci = _strip_spoken_clutter(clean_for_speech(raw_item))
            if ci:
                clean_items.append(ci)

        lead = clean_intro or clean_heading
        list_summary = _summarize_list_items_general(clean_items)

        candidates: list[str] = []
        if lead and _is_generic_short_label(lead):
            lead_label = lead.rstrip(":.!? ")
            if list_summary:
                candidates.append(f"{lead_label}: {list_summary}")
            elif clean_outro:
                candidates.append(f"{lead_label}: {_ensure_sentence_end(clean_outro)}")
                clean_outro = ""
            else:
                candidates.append(_ensure_sentence_end(lead_label))
        elif lead:
            lead_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(lead) if s.strip()]
            first_lead = _ensure_sentence_end(lead_sents[0] if lead_sents else lead)
            candidates.append(first_lead)
            # If the intro ends with a colon (e.g. "Latest run across 4 checks:") or is short, pair with list summary
            if list_summary and (
                (intro_lines and intro_lines[-1].rstrip().endswith(":"))
                or (eff_max_sentences >= 2 and not clean_outro and len(first_lead) < 130)
            ):
                if intro_lines and intro_lines[-1].rstrip().endswith(":") and not clean_outro:
                    candidates[0] = f"{first_lead.rstrip('.')} — {list_summary}"
                elif intro_lines and intro_lines[-1].rstrip().endswith(":") and clean_outro:
                    candidates[0] = f"{first_lead.rstrip('.')}: {list_summary}"
                else:
                    candidates.append(list_summary)
        elif list_summary:
            candidates.append(list_summary)

        if clean_outro:
            outro_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean_outro) if s.strip()]
            if outro_sents:
                outro_first = _ensure_sentence_end(outro_sents[0])
                if not candidates or outro_first.lower() not in candidates[0].lower():
                    candidates.append(outro_first)

        if candidates:
            condensed = _cap_sentences_and_chars(
                candidates,
                max_sentences=eff_max_sentences,
                max_chars=eff_max_chars,
            )
            if condensed:
                return condensed

    # 4. Long prose condensation: cap cleanly at sentence/clause/word boundaries
    condensed = _cap_sentences_and_chars(
        plain_sentences or [full_no_clutter],
        max_sentences=eff_max_sentences,
        max_chars=eff_max_chars,
    )
    if condensed:
        return condensed

    # 5. Non-empty safety guarantee whenever clean_for_speech(text) is non-empty
    return _trim_to_boundary(full_cleaned, eff_max_chars) or full_cleaned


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
