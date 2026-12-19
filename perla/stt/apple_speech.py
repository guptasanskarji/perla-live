"""Native macOS 26 SpeechAnalyzer / SpeechTranscriber streaming STT engine with Whisper MLX fallback."""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from perla.stt.whisper_mlx import WhisperMLXEngine, filter_segments

logger = logging.getLogger(__name__)

_DEFAULT_BINARY = Path(__file__).resolve().parent.parent.parent / "ui" / "perla-stt"

_ASCII_WORD_RE = re.compile(r"[a-zA-Z0-9']+")
_NON_ASCII_RE = re.compile(r"[^\x00-\x7f]")
_VOWEL_RE = re.compile(r"[aeiouy]")

# Roman-Hinglish vocabulary tokens that should always escalate to Whisper large-v3-turbo.
_HINGLISH_CUE_TOKENS: frozenset[str] = frozenset(
    {
        "karo",
        "kar",
        "karna",
        "kardo",
        "krdo",
        "karne",
        "karta",
        "karti",
        "kariye",
        "kijiye",
        "lijiye",
        "chaliye",
        "sunaiye",
        "naya",
        "nayi",
        "naye",
        "chalo",
        "banao",
        "banado",
        "ne",
        "mujhe",
        "mat",
        "aage",
        "samjho",
        "roko",
        "aap",
        "aapka",
        "aapki",
        "hum",
        "ab",
        "batao",
        "bata",
        "bataiye",
        "dekho",
        "dekh",
        "samjhao",
        "samajh",
        "kholo",
        "khol",
        "band",
        "chalu",
        "chalao",
        "lagao",
        "likho",
        "padho",
        "bhejo",
        "sunao",
        "suno",
        "ruko",
        "chup",
        "yaar",
        "bhai",
        "dost",
        "kya",
        "hai",
        "hain",
        "tha",
        "thi",
        "the",
        "nahi",
        "na",
        "haan",
        "han",
        "aur",
        "toh",
        "matlab",
        "mera",
        "meri",
        "mere",
        "tera",
        "tumhara",
        "apna",
        "apne",
        "isko",
        "usko",
        "usse",
        "yeh",
        "ye",
        "woh",
        "wo",
        "mein",
        "par",
        "pe",
        "ka",
        "ki",
        "ke",
        "ko",
        "se",
        "abhi",
        "kal",
        "aaj",
        "subah",
        "shaam",
        "raat",
        "kitna",
        "kitni",
        "kitne",
        "kaise",
        "kab",
        "kahan",
        "kyun",
        "kyunki",
        "baad",
        "pehle",
        "thoda",
        "zyada",
        "bahut",
        "acha",
        "accha",
        "theek",
        "thik",
        "sahi",
        "galat",
        "chahiye",
        "hoga",
        "hogi",
        "wala",
        "wali",
        "wale",
        "dijiye",
        "dena",
        "lena",
        "jana",
        "jao",
        "aana",
        "bol",
        "bolo",
        "yaad",
        "dilana",
        "padhai",
        "bas",
        "ek",
        "teen",
        "paanch",
        "das",
        "bees",
        "aadha",
        "ghanta",
        "kaunsa",
        "kuch",
        "sab",
        "phir",
        "fir",
        "lekin",
        "magar",
        "sirf",
        "bilkul",
        "zaroor",
        "paani",
        "peena",
        "kholna",
        "bandh",
        "rakho",
        "rakhna",
        "hatao",
        "mitao",
        "dikhao",
        "nikalo",
        "dalo",
        "daalo",
    }
)

# Known Apple en_IN phonetic garbles of Hinglish phrases that must escalate to Whisper.
_SUSPICIOUS_GARBLE_PHRASES: tuple[str, ...] = (
    "scream decor",
    "screen decor",
    "cold dough",
    "some jow",
    "carol",
    "challow",
    "so joe",
    "go to select",
    "go to slip",
    "go to sleek",
)

# Single-word control/reply tokens safe to accept immediately on Apple Speech fast-path.
_SAFE_SINGLE_WORDS: frozenset[str] = frozenset(
    {
        "yes",
        "no",
        "ok",
        "okay",
        "stop",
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
        "continue",
        "done",
        "sure",
        "hello",
        "hi",
        "thanks",
        "help",
    }
)

# Clear English command / question starters safe for crisp 2+ word utterances.
_ENGLISH_COMMAND_STARTERS: frozenset[str] = frozenset(
    {
        "open",
        "close",
        "switch",
        "check",
        "show",
        "explain",
        "summarize",
        "what",
        "whats",
        "what's",
        "how",
        "why",
        "when",
        "where",
        "who",
        "can",
        "could",
        "would",
        "please",
        "set",
        "start",
        "stop",
        "run",
        "create",
        "delete",
        "list",
        "read",
        "write",
        "fix",
        "debug",
        "search",
        "find",
        "tell",
        "remind",
        "play",
        "pause",
        "scroll",
        "click",
        "volume",
        "mute",
        "unmute",
        "turn",
        "enable",
        "disable",
        "take",
        "copy",
        "paste",
        "lock",
        "sleep",
        "go",
        "brief",
        "study",
        "focus",
        "normal",
        "next",
        "previous",
        "weather",
        "battery",
        "time",
        "date",
        "git",
        "pytest",
        "python",
        "help",
        "hello",
        "hi",
        "hey",
        "thanks",
        "thank",
        "look",
        "inspect",
        "capture",
        "save",
        "cancel",
        "add",
        "remove",
        "remember",
        "forget",
        "rewrite",
        "draft",
    }
)

_ALLOWED_VOWELLESS_TOKENS: frozenset[str] = frozenset(
    {
        "npm",
        "git",
        "sql",
        "cpu",
        "gpu",
        "ram",
        "ssh",
        "cli",
        "api",
        "url",
        "pdf",
        "csv",
        "tsv",
        "xml",
        "html",
        "css",
        "js",
        "ts",
        "py",
        "md",
        "pr",
        "ui",
        "ux",
        "os",
        "io",
        "id",
        "ok",
        "tv",
        "vs",
        "db",
        "ip",
        "http",
        "https",
        "llm",
        "stt",
        "tts",
        "vad",
        "aec",
        "pty",
        "hud",
        "kws",
        "pptx",
        "xlsx",
        "docx",
        "txt",
        "sh",
        "zsh",
        "rgb",
        "led",
        "fps",
        "ms",
        "kb",
        "mb",
        "gb",
        "tb",
        "pm",
        "am",
        "mr",
        "mrs",
        "dr",
        "st",
        "nd",
        "rd",
        "th",
        "etc",
        "btw",
        "fyi",
        "wip",
        "tbd",
        "sdk",
        "jdk",
        "aws",
        "gcp",
        "k8s",
        "ci",
        "cd",
        "qa",
        "hr",
        "ml",
        "dl",
        "rl",
        "nlp",
        "cv",
        "vr",
        "mp3",
        "mp4",
        "png",
        "jpg",
        "svg",
        "gz",
        "dmg",
        "cmd",
        "pwd",
        "ls",
        "rm",
        "mv",
        "cp",
        "rg",
        "fd",
        "jq",
        "gh",
        "npx",
        "tsx",
        "jsx",
        "c",
        "r",
        "x",
        "z",
    }
)


_KNOWN_GARBLE_OOV_TOKENS: frozenset[str] = frozenset(
    {
        "figeri",
        "buan",
        "badla",
        "notaryan",
        "challow",
        "pearla",
        "parla",
    }
)

_AMBIGUOUS_FILLER_TOKENS: frozenset[str] = frozenset(
    {
        "huh",
        "mhm",
        "uh",
        "uhh",
        "um",
        "umm",
        "hmm",
        "hm",
        "ah",
        "ahh",
        "eh",
        "buan",
    }
)

# Compact cross-platform tech, assistant, and core English vocabulary supplementing /usr/share/dict/words.
_BUILTIN_TECH_AND_COMMON_WORDS: frozenset[str] = frozenset(
    {
        # Common short & function words + contractions
        "a", "an", "am", "are", "as", "at", "be", "by", "do", "go", "he", "hi", "i", "if",
        "in", "is", "it", "me", "my", "no", "of", "oh", "ok", "on", "or", "so", "to", "up",
        "us", "we", "yes", "you", "the", "and", "for", "not", "but", "all", "can", "had",
        "her", "was", "one", "our", "out", "day", "get", "has", "him", "his", "how", "man",
        "new", "now", "old", "see", "two", "way", "who", "did", "its", "let", "put", "say",
        "she", "too", "use", "what", "when", "where", "why", "will", "with", "this", "that",
        "from", "they", "have", "been", "were", "your", "more", "some", "into", "than",
        "them", "then", "only", "come", "over", "also", "back", "work", "well", "even",
        "want", "give", "most", "very", "just", "know", "take", "good", "make", "time",
        "look", "help", "here", "there", "please", "thank", "thanks", "hello", "okay",
        "about", "after", "again", "before", "check", "clean", "clear", "close", "code",
        "copy", "create", "current", "date", "debug", "delete", "done", "down", "draft",
        "email", "enable", "disable", "error", "explain", "file", "files", "find", "fix",
        "focus", "folder", "forward", "git", "google", "great", "inspect", "install",
        "last", "latest", "line", "lines", "list", "load", "local", "lock", "log", "logs",
        "louder", "mail", "meeting", "memory", "message", "minute", "minutes", "mode",
        "morning", "music", "mute", "next", "night", "note", "notes", "open", "page",
        "paste", "pause", "play", "previous", "print", "project", "python", "quick",
        "quiet", "quieter", "read", "ready", "record", "redo", "refresh", "reload",
        "remember", "remind", "reminder", "remove", "reply", "report", "reset", "restart",
        "resume", "review", "rewrite", "right", "run", "save", "screen", "scroll",
        "search", "second", "seconds", "select", "send", "server", "session", "set",
        "setting", "settings", "share", "show", "sleep", "sound", "speak", "start",
        "status", "stop", "study", "summary", "summarize", "summarise", "sure", "switch",
        "sync", "system", "tab", "tabs", "task", "tasks", "tell", "terminal", "test",
        "tests", "text", "timer", "today", "tomorrow", "turn", "undo", "unmute", "update",
        "video", "voice", "volume", "wait", "watch", "weather", "website", "window",
        "write", "wrong", "year", "yesterday", "battery", "brief", "briefing", "calendar",
        "cancel", "capture", "change", "chrome", "clipboard", "command", "commit",
        "compare", "compile", "confirm", "continue", "convert", "count", "delhi",
        "desktop", "detail", "details", "document", "download", "edit", "editor",
        "english", "enter", "event", "events", "example", "execute", "exit", "export",
        "feature", "feedback", "fetch", "filter", "finish", "format", "function",
        # Modern tech / app / developer terms absent from /usr/share/dict/words
        "github", "gitlab", "youtube", "gmail", "whatsapp", "telegram", "spotify",
        "netflix", "notion", "figma", "linear", "jira", "confluence", "obsidian",
        "vscode", "cursor", "iterm", "warp", "tmux", "bash", "powershell", "homebrew",
        "brew", "xcode", "finder", "spotlight", "safari", "firefox", "brave", "arc",
        "slack", "zoom", "discord", "webex", "skype", "facetime", "chatgpt", "openai",
        "anthropic", "claude", "gemini", "ollama", "groq", "nvidia", "perla", "agy",
        "pytest", "unittest", "numpy", "pandas", "scipy", "pytorch", "tensorflow",
        "fastapi", "django", "flask", "nextjs", "reactjs", "nodejs", "typescript",
        "javascript", "graphql", "kubernetes", "docker", "terraform", "ansible",
        "postgres", "postgresql", "mysql", "sqlite", "redis", "mongodb", "nginx",
        "webpack", "vite", "eslint", "prettier", "ruff", "mypy", "flake", "pylint",
        "pip", "uv", "cargo", "rustc", "golang", "swift", "swiftc", "kotlin",
        "macbook", "iphone", "ipad", "airpods", "macos", "windows", "linux", "ubuntu",
        "android", "ios", "wifi", "bluetooth", "screenshot", "webpage", "roadmap",
        "changelog", "codebase", "refactor", "refactoring", "endpoint", "endpoints",
        "webhook", "webhooks", "async", "await", "stdout", "stderr", "stdin", "json",
        "jsonl", "yaml", "yml", "toml", "regex", "docstring", "middleware", "frontend",
        "backend", "fullstack", "devops", "microservice", "microservices", "container",
        "repo", "repos", "rebase", "stash", "checkout", "deploy", "deployment", "config",
        "configs", "dotenv", "venv", "virtualenv", "symlink", "localhost", "oauth",
        "jwt", "token", "tokens", "prompt", "prompts", "embedding", "embeddings",
        "whisper", "kokoro", "qwen", "mlx", "onnx", "ffmpeg", "todo", "todos",
        "transcribe", "transcript", "huddle", "standup", "timezone", "countdown",
        "playlist", "podcast", "decorator", "decorators", "async", "coroutine",
        "whats", "dont", "cant", "wont", "isnt", "arent", "hasnt", "havent", "didnt",
        "doesnt", "wouldnt", "couldnt", "shouldnt", "thats", "theres", "heres", "whos",
        "lets", "im", "ive", "ill", "id", "youre", "youve", "youll", "youd", "were",
        "weve", "well", "theyre", "theyve", "theyll", "its",
    }
)


@functools.lru_cache(maxsize=1)
def _load_english_lexicon() -> tuple[frozenset[str], bool]:
    """Load English word lexicon (system dict on macOS/Linux + built-in tech/core words)."""
    words: set[str] = set(_BUILTIN_TECH_AND_COMMON_WORDS)
    has_system_dict = False
    for dict_path in ("/usr/share/dict/words", "/usr/share/dict/american-english"):
        p = Path(dict_path)
        if p.is_file():
            try:
                for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    w = line.strip().lower()
                    if w and w.isalpha():
                        words.add(w)
                has_system_dict = True
                break
            except OSError:
                continue
    words -= _KNOWN_GARBLE_OOV_TOKENS
    words -= (_HINGLISH_CUE_TOKENS - {"the"})
    return frozenset(words), has_system_dict


def _is_known_english_token(token: str, lexicon: frozenset[str]) -> bool:
    """Return True if token (or its regular English stem/contraction) is in lexicon."""
    raw = (token or "").strip().lower()
    if not raw:
        return True
    plain = raw.replace("'", "")
    if not plain or plain.isdigit() or any(ch.isdigit() for ch in plain):
        return True
    if plain in _KNOWN_GARBLE_OOV_TOKENS or raw in _KNOWN_GARBLE_OOV_TOKENS:
        return False
    if plain in _ALLOWED_VOWELLESS_TOKENS:
        return True
    if raw in lexicon or plain in lexicon:
        return True

    # Possessives and standard contractions (e.g. "today's", "user's", "don't")
    if "'" in raw:
        base, _, suffix = raw.partition("'")
        if suffix in {"s", "t", "re", "ve", "ll", "m", "d"} and (not base or base in lexicon):
            return True

    # Regular English inflections
    if len(plain) > 3:
        if plain.endswith("ies") and (plain[:-3] + "y") in lexicon:
            return True
        if plain.endswith("es") and (plain[:-2] in lexicon or plain[:-1] in lexicon):
            return True
        if plain.endswith("s") and not plain.endswith("ss") and plain[:-1] in lexicon:
            return True
        if plain.endswith("ied") and (plain[:-3] + "y") in lexicon:
            return True
        if plain.endswith("ed"):
            stem = plain[:-2]
            if stem in lexicon or (stem + "e") in lexicon:
                return True
            if len(stem) >= 3 and stem[-1] == stem[-2] and stem[:-1] in lexicon:
                return True
        if plain.endswith("ing") and len(plain) > 4:
            stem = plain[:-3]
            if stem in lexicon or (stem + "e") in lexicon:
                return True
            if len(stem) >= 3 and stem[-1] == stem[-2] and stem[:-1] in lexicon:
                return True
        if plain.endswith("ly") and len(plain) > 4:
            stem = plain[:-2]
            if stem in lexicon or (stem.endswith("i") and (stem[:-1] + "y") in lexicon):
                return True
        if plain.endswith("er") and len(plain) > 4:
            stem = plain[:-2]
            if stem in lexicon or (stem + "e") in lexicon:
                return True
            if len(stem) >= 3 and stem[-1] == stem[-2] and stem[:-1] in lexicon:
                return True
        if plain.endswith("est") and len(plain) > 5:
            stem = plain[:-3]
            if stem in lexicon or (stem + "e") in lexicon:
                return True

    return False


def is_suspicious_oov_token(token: str) -> bool:
    """Return True when an alphabetic token appears to be OOV/garbled (likely misheard Hinglish)."""
    raw = (token or "").strip().lower()
    plain = raw.replace("'", "")
    if not plain or plain.isdigit() or any(ch.isdigit() for ch in plain):
        return False
    if plain in _KNOWN_GARBLE_OOV_TOKENS or raw in _KNOWN_GARBLE_OOV_TOKENS:
        return True
    if plain in _ALLOWED_VOWELLESS_TOKENS:
        return False
    if len(plain) >= 3 and not _VOWEL_RE.search(plain):
        return True

    lexicon, has_system_dict = _load_english_lexicon()
    if _is_known_english_token(raw, lexicon):
        return False
    # When full system English dictionary is loaded (macOS), any unknown 3+ char word is OOV
    if has_system_dict:
        return len(plain) >= 3
    # Fallback without system dict: flag longer unrecognised tokens (5+ chars) that aren't common English
    return len(plain) >= 5


def should_accept_apple_final(
    text: str,
    confidence: Optional[float] = None,
    min_confidence: float = 0.72,
    volatile_churn: Optional[float] = None,
    max_volatile_churn: float = 0.35,
) -> bool:
    """Decide whether Apple SpeechAnalyzer's ~120ms final can be accepted immediately in hybrid mode.

    Returns ``True`` for clean English commands/sentences with solid confidence, low volatile
    churn, and no Hinglish code-switch cues or OOV/garble tokens; returns ``False`` to escalate
    to ``whisper-large-v3-turbo``.
    """
    cleaned = filter_segments(text or "", strict_segments=False)
    if not cleaned:
        return False

    if confidence is not None:
        try:
            if float(confidence) < float(min_confidence):
                return False
        except (TypeError, ValueError):
            return False

    if volatile_churn is not None:
        try:
            if float(volatile_churn) > float(max_volatile_churn):
                return False
        except (TypeError, ValueError):
            return False

    # Any non-ASCII / Devanagari / foreign script -> escalate to Whisper + romanizer
    if _NON_ASCII_RE.search(cleaned):
        return False

    lower = cleaned.lower()
    for bad in _SUSPICIOUS_GARBLE_PHRASES:
        if bad in lower:
            return False

    words = _ASCII_WORD_RE.findall(lower)
    if not words:
        return False

    # Pure filler/ambiguous utterances ("huh", "mhm", "buan") always escalate to Whisper
    if all(w.replace("'", "") in _AMBIGUOUS_FILLER_TOKENS for w in words):
        return False

    # Escalate immediately if any Roman-Hinglish cue token appears (note: "the" is English, not Hinglish!)
    hinglish_check = _HINGLISH_CUE_TOKENS - {"the"}
    for tok in words:
        if tok in hinglish_check:
            return False

    # Catch Hinglish "khol do" / "kar do" / "bol do" where bare "do" appears at sentence end
    if len(words) >= 2 and words[-1] == "do" and words[0] not in {"how", "what", "why", "can", "to", "i", "we", "you", "they", "please"}:
        return False

    # Reject consonant-only garbage and unknown OOV/garble tokens ("figeri", "buan", "badla", "notaryan")
    for tok in words:
        if is_suspicious_oov_token(tok):
            return False

    # Single-word utterances: only accept unambiguous control/reply words
    if len(words) == 1:
        return words[0] in _SAFE_SINGLE_WORDS

    # Two-word utterances: only accept clear English command/control phrases
    if len(words) == 2:
        if words[0] in _ENGLISH_COMMAND_STARTERS or words[1] in {"mode", "up", "down", "on", "off", "back", "forward", "status"}:
            return True
        return False

    # 3+ word clean ASCII English utterance with no Hinglish cues, high churn, or OOV garble
    return True


def _to_pcm16_16k(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Convert int16 or float32 mono/multichannel audio to 16 kHz mono int16 little-endian PCM bytes."""
    arr = np.asarray(audio)
    if arr.size == 0:
        return b""
    if arr.ndim > 1:
        arr = arr[:, 0]

    if sample_rate != 16000 and sample_rate > 0:
        f32 = arr.astype(np.float32) / 32768.0 if arr.dtype == np.int16 else arr.astype(np.float32)
        new_len = max(1, int(round(f32.size * 16000.0 / float(sample_rate))))
        x_old = np.linspace(0.0, 1.0, num=f32.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        resampled = np.interp(x_new, x_old, f32)
        arr = np.clip(resampled * 32767.0, -32768.0, 32767.0).astype(np.int16)
    elif arr.dtype != np.int16:
        f32 = arr.astype(np.float32)
        arr = np.clip(f32 * 32767.0, -32768.0, 32767.0).astype(np.int16)

    return arr.astype("<i2", copy=False).tobytes()


class AppleSpeechStreamSession:
    """Single-utterance live PCM stream backed by `ui/perla-stt` (macOS 26 SpeechAnalyzer)."""

    def __init__(
        self,
        binary_path: Path,
        locale: str = "en_IN",
        on_partial: Optional[Callable[[str], None]] = None,
        sample_rate: int = 16000,
    ) -> None:
        self.binary_path = Path(binary_path)
        self.locale = locale
        self.on_partial = on_partial
        self.sample_rate = sample_rate

        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._write_lock = threading.Lock()
        self._ready_event = threading.Event()
        self._done_event = threading.Event()
        self._closed_stdin = False
        self._aborted = False

        self.resolved_locale: str = locale
        self.prepare_ms: Optional[int] = None
        self.finalize_ms: Optional[int] = None
        self.latest_partial: str = ""
        self.final_text: str = ""
        self.final_confidence: Optional[float] = None
        self.partial_revisions: int = 0
        self.volatile_churn: float = 0.0
        self._partial_transitions: int = 0
        self._last_partial_words: list[str] = []
        self.error: Optional[str] = None

    def start(self) -> bool:
        """Spawn the `ui/perla-stt` helper and begin reading JSONL partial/final events."""
        if not self.binary_path.is_file() or not os.access(self.binary_path, os.X_OK):
            self.error = f"perla-stt binary missing or not executable: {self.binary_path}"
            return False
        try:
            self._proc = subprocess.Popen(
                [str(self.binary_path), "--locale", self.locale],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            self.error = str(exc)
            logger.warning("Failed to launch perla-stt: %s", exc)
            return False

        self._reader_thread = threading.Thread(
            target=self._read_stdout_loop,
            name="perla-apple-stt-reader",
            daemon=True,
        )
        self._reader_thread.start()
        return True

    def _read_stdout_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            self._done_event.set()
            return
        try:
            for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue

                ev_type = msg.get("type")
                if ev_type == "ready":
                    self.resolved_locale = str(msg.get("locale") or self.locale)
                    if msg.get("prepare_ms") is not None:
                        self.prepare_ms = int(msg["prepare_ms"])
                    self._ready_event.set()
                elif ev_type == "partial":
                    text = str(msg.get("text") or "").strip()
                    if text and text != self.latest_partial:
                        new_words = _ASCII_WORD_RE.findall(text.lower())
                        if self._last_partial_words and new_words:
                            self._partial_transitions += 1
                            revised = len(new_words) < len(self._last_partial_words)
                            if not revised:
                                stable = max(0, len(self._last_partial_words) - 1)
                                if any(
                                    self._last_partial_words[i] != new_words[i]
                                    for i in range(stable)
                                ):
                                    revised = True
                                else:
                                    prev_last = self._last_partial_words[-1]
                                    curr_at_prev = new_words[len(self._last_partial_words) - 1]
                                    if curr_at_prev != prev_last and not curr_at_prev.startswith(prev_last):
                                        revised = True
                            if revised:
                                self.partial_revisions += 1
                            self.volatile_churn = (
                                self.partial_revisions / float(self._partial_transitions)
                                if self._partial_transitions > 0
                                else 0.0
                            )
                        if new_words:
                            self._last_partial_words = new_words
                        self.latest_partial = text
                        if self.on_partial is not None and not self._aborted:
                            try:
                                self.on_partial(text)
                            except Exception:
                                logger.debug("on_partial callback raised", exc_info=True)
                elif ev_type == "final":
                    text = str(msg.get("text") or "").strip()
                    self.final_text = text
                    if msg.get("confidence") is not None:
                        try:
                            self.final_confidence = float(msg["confidence"])
                        except (TypeError, ValueError):
                            self.final_confidence = None
                    if msg.get("partial_revisions") is not None:
                        try:
                            self.partial_revisions = int(msg["partial_revisions"])
                        except (TypeError, ValueError):
                            pass
                    if msg.get("volatile_churn") is not None:
                        try:
                            self.volatile_churn = float(msg["volatile_churn"])
                        except (TypeError, ValueError):
                            pass
                    if msg.get("finalize_ms") is not None:
                        self.finalize_ms = int(msg["finalize_ms"])
                    self._done_event.set()
                elif ev_type == "error":
                    self.error = str(msg.get("error") or "unknown SpeechAnalyzer error")
                    self._done_event.set()
        except Exception as exc:
            self.error = str(exc)
        finally:
            self._ready_event.set()
            self._done_event.set()

    def feed(self, chunk: np.ndarray, sample_rate: Optional[int] = None) -> bool:
        """Stream a PCM chunk into `perla-stt` stdin (non-throwing)."""
        if self._aborted or self._closed_stdin:
            return False
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            return False
        pcm = _to_pcm16_16k(chunk, sample_rate=sample_rate or self.sample_rate)
        if not pcm:
            return True
        with self._write_lock:
            if self._closed_stdin or self._aborted or proc.stdin is None:
                return False
            try:
                proc.stdin.write(pcm)
                proc.stdin.flush()
                return True
            except (BrokenPipeError, OSError, ValueError):
                return False

    def finish(self, timeout: float = 3.0) -> str:
        """Close stdin (EOF) so `SpeechAnalyzer` finalizes and return the final transcript."""
        proc = self._proc
        if proc is None:
            return ""
        with self._write_lock:
            if not self._closed_stdin and proc.stdin is not None:
                self._closed_stdin = True
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        self._done_event.wait(timeout=timeout)
        try:
            proc.wait(timeout=max(0.2, min(1.0, timeout)))
        except subprocess.TimeoutExpired:
            self.abort()
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass

        if self.error:
            return ""
        return (self.final_text or self.latest_partial).strip()

    def abort(self) -> None:
        """Terminate the streaming subprocess immediately (e.g. on mute/timeout/cancel)."""
        self._aborted = True
        proc = self._proc
        if proc is None:
            return
        with self._write_lock:
            self._closed_stdin = True
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except OSError:
                    pass
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        self._done_event.set()


class AppleSpeechSTTEngine:
    """Streaming macOS 26 SpeechAnalyzer STT with automatic seamless Whisper MLX fallback.

    Modes (`engine_mode`):
      - ``"hybrid"`` (default): Real-time word-by-word streaming captions from macOS 26
        ``SpeechAnalyzer`` while speaking + Hinglish-accurate ``WhisperMLXEngine`` finalization.
      - ``"apple"``: Real-time streaming captions AND ~110-150ms ultra-fast finalization via
        macOS 26 ``SpeechAnalyzer``, with automatic fallback to ``WhisperMLXEngine`` if
        unavailable/unpermitted/empty.
      - ``"whisper"``: Pure ``WhisperMLXEngine`` without launching ``ui/perla-stt``.
    """

    def __init__(
        self,
        binary_path: Optional[str | Path] = None,
        locale: str = "en_IN",
        engine_mode: str = "hybrid",
        streaming_partials: bool = True,
        smart_hybrid: bool = True,
        fallback: Optional[WhisperMLXEngine] = None,
    ) -> None:
        self.binary_path = Path(binary_path) if binary_path is not None else _DEFAULT_BINARY
        self.locale = locale
        self.engine_mode = (engine_mode or "hybrid").strip().lower()
        self.streaming_partials = bool(streaming_partials)
        self.smart_hybrid = bool(smart_hybrid)
        self.fallback = fallback

        self._available: Optional[bool] = None
        self._resolved_locale: str = locale
        self._installed_locales: list[str] = []
        self._availability_detail: str = ""
        self.last_route: str = ""

    # Proxy dynamic Whisper properties so PerlaLivePTY.reload_config() stays drop-in compatible
    @property
    def model(self) -> Optional[str]:
        return self.fallback.model if self.fallback is not None else None

    @property
    def wake_model(self) -> Optional[str]:
        return self.fallback.wake_model if self.fallback is not None else None

    @wake_model.setter
    def wake_model(self, value: Optional[str]) -> None:
        if self.fallback is not None:
            self.fallback.wake_model = value

    @property
    def idle_unload_seconds(self) -> float:
        return self.fallback.idle_unload_seconds if self.fallback is not None else 0.0

    @idle_unload_seconds.setter
    def idle_unload_seconds(self, value: float) -> None:
        if self.fallback is not None:
            self.fallback.idle_unload_seconds = max(0.0, float(value))

    @property
    def mlx_cache_limit_mb(self) -> Optional[int]:
        return self.fallback.mlx_cache_limit_mb if self.fallback is not None else None

    @mlx_cache_limit_mb.setter
    def mlx_cache_limit_mb(self, value: Optional[int]) -> None:
        if self.fallback is not None and hasattr(self.fallback, "mlx_cache_limit_mb"):
            self.fallback.mlx_cache_limit_mb = max(0, int(value)) if value is not None else None

    def unload_primary_model(self) -> bool:
        if self.fallback is not None and hasattr(self.fallback, "unload_primary_model"):
            return bool(self.fallback.unload_primary_model())
        return False

    def unload_models(self) -> bool:
        if self.fallback is not None and hasattr(self.fallback, "unload_models"):
            return bool(self.fallback.unload_models())
        return False

    unload = unload_models

    def maybe_unload_if_idle(self, now: Optional[float] = None) -> bool:
        if self.fallback is not None and hasattr(self.fallback, "maybe_unload_if_idle"):
            return bool(self.fallback.maybe_unload_if_idle(now=now))
        return False

    @property
    def language(self) -> Optional[str]:
        return self.fallback.language if self.fallback is not None else "en"

    @language.setter
    def language(self, value: Optional[str]) -> None:
        if self.fallback is not None:
            self.fallback.language = value

    @property
    def task(self) -> str:
        return self.fallback.task if self.fallback is not None else "transcribe"

    @task.setter
    def task(self, value: str) -> None:
        if self.fallback is not None:
            self.fallback.task = value

    @property
    def romanize_devanagari(self) -> bool:
        return self.fallback.romanize_devanagari if self.fallback is not None else True

    @romanize_devanagari.setter
    def romanize_devanagari(self, value: bool) -> None:
        if self.fallback is not None:
            self.fallback.romanize_devanagari = bool(value)

    @property
    def initial_prompt(self) -> Optional[str]:
        return self.fallback.initial_prompt if self.fallback is not None else None

    @initial_prompt.setter
    def initial_prompt(self, value: Optional[str]) -> None:
        if self.fallback is not None:
            self.fallback.initial_prompt = value

    @property
    def wake_prompt(self) -> Optional[str]:
        return self.fallback.wake_prompt if self.fallback is not None else None

    @wake_prompt.setter
    def wake_prompt(self, value: Optional[str]) -> None:
        if self.fallback is not None:
            self.fallback.wake_prompt = value

    @property
    def is_available(self) -> bool:
        if self._available is None:
            self.check_available()
        return bool(self._available)

    @property
    def resolved_locale(self) -> str:
        return self._resolved_locale

    @property
    def installed_locales(self) -> list[str]:
        return list(self._installed_locales)

    @property
    def availability_detail(self) -> str:
        return self._availability_detail

    def check_available(self, timeout: float = 3.0) -> tuple[bool, str, list[str]]:
        """Probe `ui/perla-stt --check` without ever crashing or bypassing permissions."""
        if sys.platform != "darwin":
            self._available = False
            self._availability_detail = "Non-macOS platform"
            return False, self._availability_detail, []
        if not self.binary_path.is_file() or not os.access(self.binary_path, os.X_OK):
            self._available = False
            self._availability_detail = f"Binary missing: {self.binary_path}"
            return False, self._availability_detail, []
        try:
            proc = subprocess.run(
                [str(self.binary_path), "--check", "--locale", self.locale],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            payload: dict[str, Any] = {}
            for line in (proc.stdout or "").splitlines():
                line = line.strip()
                if line:
                    try:
                        parsed = json.loads(line)
                        if isinstance(parsed, dict):
                            payload = parsed
                    except json.JSONDecodeError:
                        pass
            avail = bool(payload.get("available")) and proc.returncode == 0
            loc = str(payload.get("locale") or "")
            installed = [str(x) for x in (payload.get("installed_locales") or [])]
            self._available = avail
            self._installed_locales = installed
            if loc:
                self._resolved_locale = loc
            self._availability_detail = (
                f"SpeechAnalyzer ready (locale={loc or self.locale}, installed={len(installed)})"
                if avail
                else f"SpeechAnalyzer unavailable (rc={proc.returncode})"
            )
            return avail, self._availability_detail, installed
        except (OSError, subprocess.TimeoutExpired) as exc:
            self._available = False
            self._availability_detail = f"Probe failed: {exc}"
            return False, self._availability_detail, []

    def load(self) -> None:
        """Check native macOS 26 SpeechAnalyzer availability and warm up Whisper fallback.

        When Apple SpeechAnalyzer is ready in ``apple`` or ``smart_hybrid`` mode, defer
        loading the ~1.54 GB primary Whisper model until first Hinglish/fallback escalation
        so startup RAM stays lean while keeping lightweight ``wake_model`` warm.
        """
        apple_ready = False
        if self.engine_mode in ("apple", "hybrid"):
            avail, detail, _ = self.check_available()
            apple_ready = avail
            if avail:
                logger.info("Apple SpeechAnalyzer ready: %s", detail)
            else:
                logger.warning("Apple SpeechAnalyzer unavailable (%s); using Whisper MLX fallback", detail)
        if self.fallback is not None:
            if hasattr(self.fallback, "lazy_primary"):
                self.fallback.lazy_primary = bool(
                    apple_ready and (self.engine_mode == "apple" or self.smart_hybrid)
                )
            self.fallback.load()

    def start_stream(
        self,
        on_partial: Optional[Callable[[str], None]] = None,
        sample_rate: int = 16000,
    ) -> Optional[AppleSpeechStreamSession]:
        """Start a non-blocking live streaming session for the current utterance (or None if disabled/unavailable)."""
        if self.engine_mode == "whisper":
            return None
        if not self.streaming_partials and self.engine_mode != "apple":
            return None
        if not self.is_available:
            return None

        session = AppleSpeechStreamSession(
            binary_path=self.binary_path,
            locale=self._resolved_locale or self.locale,
            on_partial=on_partial if self.streaming_partials else None,
            sample_rate=sample_rate,
        )
        if not session.start():
            logger.warning("Apple Speech stream start failed (%s); falling back", session.error)
            return None
        return session

    def transcribe_wav(self, wav_path: str | Path, timeout: float = 10.0) -> str:
        """Transcribe a WAV file directly using `ui/perla-stt --test-wav`."""
        if not self.is_available:
            return ""
        try:
            proc = subprocess.run(
                [str(self.binary_path), "--locale", self._resolved_locale or self.locale, "--test-wav", str(wav_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode != 0:
                return ""
            final_text = ""
            last_partial = ""
            for line in (proc.stdout or "").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") == "final":
                    final_text = str(msg.get("text") or "").strip()
                elif msg.get("type") == "partial":
                    last_partial = str(msg.get("text") or "").strip()
            return final_text or last_partial
        except (OSError, subprocess.TimeoutExpired):
            return ""

    def _transcribe_apple_oneshot(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Run one-shot PCM buffer through `ui/perla-stt` when no live stream was active."""
        if not self.is_available:
            return ""
        session = AppleSpeechStreamSession(
            binary_path=self.binary_path,
            locale=self._resolved_locale or self.locale,
            on_partial=None,
            sample_rate=sample_rate,
        )
        if not session.start():
            return ""
        session.feed(audio, sample_rate=sample_rate)
        raw = session.finish(timeout=4.0)
        return filter_segments(raw, strict_segments=False) if raw else ""

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        fast_wake: bool = False,
        stream_final: Optional[str] = None,
        stream_confidence: Optional[float] = None,
        stream_volatile_churn: Optional[float] = None,
    ) -> str:
        """Transcribe utterance using configured engine mode with seamless Whisper MLX fallback."""
        t0 = time.monotonic()

        # Standby wake-phrase check stays on warm ~150ms whisper-small-mlx so Hinglish
        # one-breath commands ("Hey Perla, Chrome khol do") preserve 100% accuracy.
        if fast_wake:
            self.last_route = "whisper_wake"
            if self.fallback is not None:
                return self.fallback.transcribe(audio, sample_rate=sample_rate, fast_wake=True)
            return self._transcribe_apple_oneshot(audio, sample_rate=sample_rate)

        mode = self.engine_mode

        if mode == "whisper":
            self.last_route = "whisper"
            if self.fallback is not None:
                return self.fallback.transcribe(audio, sample_rate=sample_rate, fast_wake=False)
            return ""

        cleaned_stream = filter_segments(stream_final, strict_segments=False) if stream_final else ""

        if mode == "apple":
            if cleaned_stream:
                self.last_route = "apple_stream"
                logger.debug("Apple Speech stream final reused in %.1fms", (time.monotonic() - t0) * 1000.0)
                return cleaned_stream
            apple_text = self._transcribe_apple_oneshot(audio, sample_rate=sample_rate)
            if apple_text:
                self.last_route = "apple_oneshot"
                return apple_text
            if self.fallback is not None:
                self.last_route = "whisper_fallback"
                logger.info("Apple Speech empty/unavailable; seamlessly falling back to Whisper MLX")
                return self.fallback.transcribe(audio, sample_rate=sample_rate, fast_wake=False)
            return ""

        # mode == "hybrid" (default):
        # Smart hybrid routing accepts crisp ~120ms Apple SpeechAnalyzer finals for clean English
        # & commands, while automatically escalating Hinglish/ambiguous/low-confidence utterances
        # to Whisper large-v3-turbo.
        if self.smart_hybrid and cleaned_stream and should_accept_apple_final(
            cleaned_stream,
            confidence=stream_confidence,
            volatile_churn=stream_volatile_churn,
        ):
            self.last_route = "apple_smart_hybrid"
            logger.debug(
                "Smart hybrid accepted Apple Speech final in %.1fms: %r",
                (time.monotonic() - t0) * 1000.0,
                cleaned_stream,
            )
            return cleaned_stream

        if self.fallback is not None:
            try:
                whisper_text = self.fallback.transcribe(audio, sample_rate=sample_rate, fast_wake=False)
                if whisper_text:
                    self.last_route = "whisper_hybrid_escalated"
                    return whisper_text
            except Exception as exc:
                logger.warning("Whisper MLX finalization failed (%s); falling back to Apple Speech", exc)

        if cleaned_stream:
            self.last_route = "apple_fallback"
            return cleaned_stream
        self.last_route = "apple_oneshot"
        return self._transcribe_apple_oneshot(audio, sample_rate=sample_rate)
