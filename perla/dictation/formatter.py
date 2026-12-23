"""Perla Flow — Context-aware dictation persona classifier, personal dictionary, offline cleaner, and LLM formatter."""

from __future__ import annotations

import inspect
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from perla.utils.logging_manager import redact_secrets

logger = logging.getLogger(__name__)

VALID_PERSONAS: frozenset[str] = frozenset({"ide_terminal", "email", "chat", "docs", "raw"})

# Ordered persona match rules (macOS app names, Windows window titles, and web app tab titles).
_IDE_EXACT_APPS: frozenset[str] = frozenset(
    {
        "code",
        "code - insiders",
        "cursor",
        "terminal",
        "iterm2",
        "iterm",
        "warp",
        "ghostty",
        "xcode",
        "pycharm",
        "webstorm",
        "goland",
        "clion",
        "rider",
        "rubymine",
        "intellij idea",
        "android studio",
        "sublime text",
        "alacritty",
        "kitty",
        "wezterm",
        "hyper",
        "zed",
        "windsurf",
        "windows terminal",
        "powershell",
        "windows powershell",
        "command prompt",
    }
)

_IDE_PATTERNS: tuple[str, ...] = (
    r"\bvisual\s+studio\s+code\b",
    r"\bvs\s*code\b",
    r"\bcode\s*-\s*insiders\b",
    r"\bcursor\b",
    r"\biterm2?\b",
    r"\bwindows\s+terminal\b",
    r"\bterminal\b",
    r"\bwarp\b",
    r"\bghostty\b",
    r"\bxcode\b",
    r"\bpycharm\b",
    r"\bintellij(?:\s+idea)?\b",
    r"\bwebstorm\b",
    r"\bgoland\b",
    r"\bclion\b",
    r"\brider\b",
    r"\brubymine\b",
    r"\bandroid\s+studio\b",
    r"\bsublime\s+text\b",
    r"\b(?:neovim|nvim|vim|emacs)\b",
    r"\balacritty\b",
    r"\bkitty\b",
    r"\bwezterm\b",
    r"\bpowershell\b",
    r"\bcommand\s+prompt\b",
    r"\bcmd\.exe\b",
    r"\bgit\s+bash\b",
    r"\bwindsurf\b",
    r"\bzed\b",
    r"\bantigravity\b",
    r"\bclaude\s+code\b",
)

_EMAIL_EXACT_APPS: frozenset[str] = frozenset(
    {
        "mail",
        "apple mail",
        "outlook",
        "microsoft outlook",
        "thunderbird",
        "spark",
        "superhuman",
        "airmail",
        "mimestream",
        "canary mail",
        "mailspring",
        "proton mail",
        "protonmail",
    }
)

_EMAIL_PATTERNS: tuple[str, ...] = (
    r"\bgmail\b",
    r"\bapple\s+mail\b",
    r"\bmicrosoft\s+outlook\b",
    r"\boutlook(?:\.live|\s+web)?\b",
    r"\bthunderbird\b",
    r"\bsuperhuman\b",
    r"\bspark(?:\s+mail)?\b",
    r"\bairmail\b",
    r"\bmimestream\b",
    r"\bcanary\s+mail\b",
    r"\bmailspring\b",
    r"\bproton\s*mail\b",
    r"\byahoo\s+mail\b",
    r"\bfastmail\b",
    r"\bzoho\s+mail\b",
    r"\bicloud\s+mail\b",
    r"\broundcube\b",
    r"\bcompose\s+mail\b",
    r"(?:^|\s[-—|]\s)mail$",
    r"^mail$",
)

_CHAT_PATTERNS: tuple[str, ...] = (
    r"\bslack\b",
    r"\bdiscord\b",
    r"\bwhatsapp\b",
    r"\btelegram\b",
    r"\b(?:imessage|messages)\b",
    r"\bmicrosoft\s+teams\b",
    r"\bms\s+teams\b",
    r"\bteams\b",
    r"\bsignal\b",
    r"\bmessenger\b",
    r"\bmattermost\b",
    r"\bzulip\b",
    r"\brocket\.chat\b",
    r"\bgoogle\s+chat\b",
    r"\bwechat\b",
    r"\bviber\b",
    r"\bskype\b",
    r"\bzoom\s+chat\b",
    r"\bwebex\b",
)

_DOCS_PATTERNS: tuple[str, ...] = (
    r"\bnotion\b",
    r"\bobsidian\b",
    r"\bgoogle\s+docs\b",
    r"\bmicrosoft\s+word\b",
    r"\bword\b",
    r"\bapple\s+notes\b",
    r"\bnotes\b",
    r"\bpages\b",
    r"\bbear\b",
    r"\bcraft\b",
    r"\bulysses\b",
    r"\bscrivener\b",
    r"\btypora\b",
    r"\blogseq\b",
    r"\broam\s+research\b",
    r"\bconfluence\b",
    r"\bdropbox\s+paper\b",
    r"\bcoda\b",
    r"\bquip\b",
    r"\bevernote\b",
    r"\bonenote\b",
    r"\blibreoffice\s+writer\b",
    r"\bgoogle\s+keep\b",
    r"\bia\s+writer\b",
    r"\btextedit\b",
    r"\bnotepad(?:\+\+)?\b",
    r"\bdrafts\b",
    r"\blinear\b",
    r"\bjira\b",
)

_IDE_RE = re.compile("|".join(_IDE_PATTERNS), re.IGNORECASE)
_EMAIL_RE = re.compile("|".join(_EMAIL_PATTERNS), re.IGNORECASE)
_CHAT_RE = re.compile("|".join(_CHAT_PATTERNS), re.IGNORECASE)
_DOCS_RE = re.compile("|".join(_DOCS_PATTERNS), re.IGNORECASE)


def classify_app_persona(app_name: str, window_title: str = "") -> str:
    """Classify the active app/window into a dictation persona.

    Returns one of: ``ide_terminal``, ``email``, ``chat``, ``docs``, ``raw``.
    Works across macOS app names, Windows window titles, and browser-hosted web apps
    (e.g. Gmail, Slack Web, Notion, Google Docs).
    """
    app_clean = (app_name or "").strip()
    title_clean = (window_title or "").strip()
    if not app_clean and not title_clean:
        return "raw"

    app_low = app_clean.lower()
    combined = " ".join(p for p in (app_clean, title_clean) if p)

    # Check exact IDE/terminal and email app names first (fast path)
    if app_low in _IDE_EXACT_APPS:
        return "ide_terminal"
    if app_low in _EMAIL_EXACT_APPS:
        return "email"
    # Check specific web/desktop apps in combined string
    if _EMAIL_RE.search(combined):
        return "email"
    if _CHAT_RE.search(combined):
        return "chat"
    if _IDE_RE.search(combined):
        return "ide_terminal"
    if _DOCS_RE.search(combined):
        return "docs"
    return "raw"


class PersonalDictionary:
    """Resilient YAML personal vocabulary & snippet expander (`~/.perla/dictionary.yaml`).

    Supports both flat top-level mappings (`term: replacement`) and nested `snippets:` /
    `terms:` maps. Applies case-insensitive whole-word boundary matching in a single pass
    ordered longest-first so multi-word phrases/snippets win over shorter sub-terms.
    """

    def __init__(self, path: str | Path = "~/.perla/dictionary.yaml") -> None:
        self.path = Path(path).expanduser()
        self._lock = threading.RLock()
        self._mtime_ns: int = -1
        self._terms: dict[str, str] = {}
        self._snippets: dict[str, str] = {}
        self._compiled_re: Optional[re.Pattern[str]] = None
        self._lookup_lower: dict[str, str] = {}
        self.reload(force=True)

    @property
    def terms(self) -> dict[str, str]:
        with self._lock:
            self._maybe_reload_locked()
            return dict(self._terms)

    @property
    def snippets(self) -> dict[str, str]:
        with self._lock:
            self._maybe_reload_locked()
            return dict(self._snippets)

    @property
    def entry_count(self) -> int:
        with self._lock:
            self._maybe_reload_locked()
            return len(self._lookup_lower)

    def _stat_mtime_ns(self) -> int:
        try:
            return self.path.stat().st_mtime_ns
        except OSError:
            return -1

    def _maybe_reload_locked(self) -> None:
        mtime = self._stat_mtime_ns()
        if mtime != self._mtime_ns:
            self._load_locked(mtime)

    def reload(self, *, force: bool = False) -> bool:
        """Reload dictionary from disk if modified (or forced). Returns True if loaded."""
        with self._lock:
            mtime = self._stat_mtime_ns()
            if not force and mtime == self._mtime_ns:
                return bool(self._lookup_lower)
            return self._load_locked(mtime)

    def _load_locked(self, mtime_ns: int) -> bool:
        self._mtime_ns = mtime_ns
        self._terms = {}
        self._snippets = {}
        self._lookup_lower = {}
        self._compiled_re = None

        if mtime_ns < 0 or not self.path.is_file():
            return False

        try:
            raw_text = self.path.read_text(encoding="utf-8")
            parsed = yaml.safe_load(raw_text)
        except Exception as exc:
            logger.warning(
                "Could not load dictation dictionary %s: %s",
                self.path.name,
                redact_secrets(str(exc)),
            )
            return False

        if not isinstance(parsed, dict):
            return False

        def _ingest_map(mapping: dict, target: dict[str, str]) -> None:
            for k, v in mapping.items():
                if not isinstance(k, str) or not isinstance(v, (str, int, float)):
                    continue
                key = k.strip()
                val = str(v)
                if key:
                    target[key] = val

        for k, v in parsed.items():
            if not isinstance(k, str):
                continue
            k_low = k.strip().lower()
            if k_low == "snippets" and isinstance(v, dict):
                _ingest_map(v, self._snippets)
            elif k_low in ("terms", "replacements", "vocabulary", "words") and isinstance(v, dict):
                _ingest_map(v, self._terms)
            elif isinstance(v, (str, int, float)):
                key = k.strip()
                if key:
                    self._terms[key] = str(v)

        merged: dict[str, str] = {}
        for k, v in self._terms.items():
            merged[k.lower()] = v
        for k, v in self._snippets.items():
            merged[k.lower()] = v

        self._lookup_lower = merged
        if merged:
            # Longest keys first so multi-word phrases & snippets match before sub-words
            ordered = sorted(merged.keys(), key=len, reverse=True)
            alternation = "|".join(re.escape(k) for k in ordered)
            # Whole-word boundary matching that handles both alphanumeric and symbolic terms
            self._compiled_re = re.compile(
                rf"(?<!\w)(?:{alternation})(?!\w)",
                re.IGNORECASE,
            )
        return bool(merged)

    def apply(self, text: str) -> str:
        """Apply personal dictionary replacements & snippets to ``text`` safely."""
        if not text:
            return text
        with self._lock:
            self._maybe_reload_locked()
            pattern = self._compiled_re
            lookup = self._lookup_lower
        if pattern is None or not lookup:
            return text

        def _replace(match: re.Match[str]) -> str:
            return lookup.get(match.group(0).lower(), match.group(0))

        return pattern.sub(_replace, text)


# ---------------------------------------------------------------------------
# Deterministic Offline Cleaner (English + Hinglish)
# ---------------------------------------------------------------------------

# Self-correction markers (order longest-first to avoid partial matches)
_SELF_CORRECTION_RE = re.compile(
    r"(?:,\s*|\s+|^)"
    r"(?:"
    r"actually\s+scratch\s+that"
    r"|never\s*mind\s+actually"
    r"|sorry\s+i\s+meant"
    r"|wait\s*,?\s*actually"
    r"|sorry\s*,?\s*actually"
    r"|no\s*,?\s*wait\s*,?\s*actually"
    r"|no\s*,?\s*wait"
    r"|wait\s*,?\s*no"
    r"|scratch\s+that"
    r"|nahi\s*,?\s*nahi"
    r"|ruko\s*,?\s*actually"
    r"|sorry\s*,?\s*nahi"
    r"|matlab\s*,?\s*nahi"
    r"|arey\s*,?\s*nahi"
    r")"
    r"(?:\s*[,:\-–—]\s*|\s+|$)",
    re.IGNORECASE,
)

# Hinglish + English hesitation fillers
_HINGLISH_COMBO_FILLER_RE = re.compile(
    r"(?:^|(?<=[\s,;:\(\[\-—]))"
    r"(?:matlab\s+(?:u+m+h*|u+h+m*|e+r+m*))"
    r"(?:(?=$|[\s,.;:!?)\]\-—]))",
    re.IGNORECASE,
)

# Strictly parenthetical / hesitation-linked "you know" fillers only (never eats "You know him well" or "Only you know the answer")
_YOU_KNOW_FILLER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Parenthetical ", you know," -> ", "
    (re.compile(r",\s*you\s+know\s*,", re.IGNORECASE), ", "),
    # Leading "you know, " at start of line/sentence
    (re.compile(r"(?:^|(?<=\n)|(?<=[.!?]\s))you\s+know,\s+", re.IGNORECASE), ""),
    # Trailing ", you know" at end of clause/line
    (re.compile(r",\s*you\s+know(?=[.!?]?(?:$|\n))", re.IGNORECASE), ""),
    # Directly preceded by an unambiguous hesitation token ("uh you know", "um, you know,")
    (
        re.compile(
            r"(?:^|(?<=[\s,;:\(\[\-—]))(?:u+h+m*|u+m+h*|e+r+m+|h+m+m+)[,\s]+you\s+know(?:\s*,\s*|\s+|$)",
            re.IGNORECASE,
        ),
        " ",
    ),
)

# Unambiguous spoken hesitation tokens (never valid English or Hinglish words)
_PURE_FILLER_RE = re.compile(
    r"(?:^|(?<=[\s,;:\(\[\-—]))"
    r"(?:u+h+m*|u+m+h*|e+r+m+|h+m+m+)"
    r"(?:(?=$|[\s,.;:!?)\]\-—]))",
    re.IGNORECASE,
)

# Valid Hinglish & English reduplications that must NOT be collapsed as accidental stutters
_INTENTIONAL_REDUPLICATIONS: frozenset[str] = frozenset(
    {
        "dheere",
        "dhire",
        "jaldi",
        "thoda",
        "kabhi",
        "saath",
        "sath",
        "baar",
        "bar",
        "alag",
        "ek",
        "chalte",
        "haste",
        "karte",
        "soch",
        "ghar",
        "baat",
        "ha",
        "bye",
        "blah",
        "haath",
        "aage",
        "peeche",
        "upar",
        "neeche",
        "subah",
        "raat",
        "roz",
    }
)

_STUTTER_RE = re.compile(r"\b([A-Za-z]+)(?:\s+\1)+\b", re.IGNORECASE)

# Shell/code prefixes that should NOT be auto-capitalized in `ide_terminal` persona
_CODE_LOWERCASE_START_RE = re.compile(
    r"^(?:"
    r"git|pytest|python3?|pip3?|uv|npm|npx|yarn|pnpm|node|deno|bun|cargo|rustc|"
    r"go|docker|kubectl|k8s|helm|terraform|make|cmake|brew|apt|sudo|cd|ls|cat|"
    r"grep|rg|sed|awk|find|curl|wget|ssh|scp|rsync|chmod|chown|mkdir|rm|cp|mv|"
    r"echo|export|env|which|ps|kill|tail|head|less|vim|nvim|code|cursor|agy|"
    r"claude|swiftc|clang|gcc|def|class|async|import|from|return|const|let|var|"
    r"function|select|insert|update|delete|http://|https://|./|../|/|--|\$"
    r")\b",
    re.IGNORECASE,
)


def _apply_self_correction_to_sentence(sentence: str) -> str:
    """Resolve self-correction markers within a single sentence safely without eating prior sentences."""
    current = sentence.strip()
    if not current:
        return ""

    # Resolve iteratively if speaker self-corrected more than once in the same clause
    for _ in range(4):
        match = _SELF_CORRECTION_RE.search(current)
        if not match:
            break
        before = current[: match.start()].strip(" ,;:-–—")
        after = current[match.end() :].strip(" ,;:-–—")

        # If speaker said marker at the very end with nothing after, preserve `before`
        if not after:
            current = before
            continue
        if not before:
            current = after
            continue

        before_words = before.split()
        after_words = after.split()

        # Rule 1: If `after` restarts from a pivot word present in `before` (e.g.
        # "Let's meet on Monday, wait actually on Tuesday" -> "Let's meet on Tuesday")
        first_after_low = re.sub(r"[^\w']", "", after_words[0].lower())
        spliced = False
        if first_after_low and len(before_words) >= 2:
            # Scan backwards for the closest pivot token in `before`
            for idx in range(len(before_words) - 1, -1, -1):
                bw_low = re.sub(r"[^\w']", "", before_words[idx].lower())
                if bw_low == first_after_low:
                    prefix = " ".join(before_words[:idx]).strip()
                    current = f"{prefix} {after}".strip() if prefix else after
                    spliced = True
                    break
        if spliced:
            continue

        # Rule 2: Full-clause replacement when `after` is substantial or `before` is short
        if len(after_words) >= 3 or len(before_words) <= len(after_words) + 1:
            current = after
            continue

        # Rule 3: Short 1-2 word correction at the end of a longer clause
        # (e.g. "Deploy to staging, wait actually production" -> "Deploy to production",
        #  "Meet at 3pm, wait actually 4pm" -> "Meet at 4pm",
        #  "Call me at 3, sorry actually 4 pm" -> "Call me at 4 pm")
        replace_count = 1
        if len(after_words) == 2 and len(before_words) >= 4:
            # If the last two words of `before` look like a number+unit ("3 pm") and `after` is "4 pm",
            # replace both; otherwise replace only the final target word ("Tuesday" -> "Wednesday morning")
            if re.fullmatch(r"\d+(?::\d+)?", before_words[-2]) and re.fullmatch(
                r"(?:am|pm|hrs?|hours?|mins?|minutes?|baje)", before_words[-1], re.IGNORECASE
            ):
                replace_count = 2
        kept_prefix = " ".join(before_words[:-replace_count]).strip()
        current = f"{kept_prefix} {after}".strip() if kept_prefix else after

    return current


def _strip_you_know_fillers(text: str) -> str:
    """Remove clearly parenthetical/hesitation 'you know' fillers while keeping real clauses intact."""
    out = text
    for pat, repl in _YOU_KNOW_FILLER_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _collapse_stutters(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        word = m.group(1)
        if word.lower() in _INTENTIONAL_REDUPLICATIONS:
            return m.group(0)
        return word

    return _STUTTER_RE.sub(_repl, text)


def _capitalize_sentences(text: str, *, persona: str) -> str:
    """Capitalize sentence starts cleanly while respecting code/CLI commands in `ide_terminal`."""
    if not text:
        return text

    if persona == "ide_terminal":
        stripped = text.lstrip()
        # Preserve lowercase code identifiers (`snake_case`, `camelCase`, `std::vector`, `python:alpine`, CLI commands, paths, flags)
        first_token = stripped.split()[0] if stripped.split() else ""
        if (
            _CODE_LOWERCASE_START_RE.match(stripped)
            or "_" in first_token
            or "/" in first_token
            or (":" in first_token and not first_token.endswith(":"))
            or first_token.startswith(("-", ".", "$", "@", "#"))
            or any(c.isupper() for c in first_token[1:])  # camelCase like getUserById
        ):
            return text

    chars = list(text)
    cap_next = True
    for idx, ch in enumerate(chars):
        if cap_next and ch.isalpha():
            # Only auto-uppercase if the whole token isn't already mixed-case, snake_case, or colon-qualified (std::vector, python:alpine, mailto:x)
            end = idx
            while end < len(chars) and (chars[end].isalnum() or chars[end] in "_:"):
                end += 1
            token = "".join(chars[idx:end])
            has_inner_colon = ":" in token and not token.rstrip(":").count(":") == 0 and not token.endswith(":")
            if (
                not any(c.isupper() for c in token[1:])
                and "_" not in token
                and not has_inner_colon
            ):
                chars[idx] = ch.upper()
            cap_next = False
        elif ch in ".!?\n":
            # Avoid capitalizing inside decimals or file extensions (e.g. "3.14", "main.py")
            if ch == ".":
                nxt = chars[idx + 1] if idx + 1 < len(chars) else ""
                if nxt and not nxt.isspace():
                    continue
            cap_next = True
        elif not ch.isspace() and ch not in "\"'([“‘":
            cap_next = False

    return "".join(chars)


def strip_fillers_and_clean(
    text: str,
    persona: str = "raw",
    dictionary: Optional[PersonalDictionary] = None,
) -> str:
    """Deterministic offline cleaner for English & Hinglish spoken dictation.

    - Resolves self-correction markers (`wait actually`, `sorry actually`, `nahi nahi`)
      within the affected sentence without eating prior completed sentences.
    - Removes English & Hinglish hesitation fillers (`uh`, `um`, `umm`, `erm`, `you know`,
      `matlab um`) while keeping valid English/Hinglish words intact.
    - Collapses accidental word stutters (`the the` -> `the`) while preserving natural
      Hinglish reduplications (`dheere dheere`, `jaldi jaldi`, `thoda thoda`).
    - Applies `PersonalDictionary` replacements & snippets.
    - Normalizes spacing, punctuation, and persona-appropriate capitalization.
    """
    if not text or not text.strip():
        return ""

    norm_persona = persona if persona in VALID_PERSONAS else "raw"

    # Normalize line endings and collapse inline horizontal whitespace
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.split("\n")]
    cleaned = "\n".join(lines).strip()

    # 1. Resolve self-corrections sentence-by-sentence so earlier sentences are never eaten
    resolved_lines: list[str] = []
    for line in cleaned.split("\n"):
        if not line:
            resolved_lines.append("")
            continue
        # Split sentence chunks while retaining terminators (ignore decimals / file extensions)
        parts = re.split(r"(?<=[.!?])\s+(?=\S)", line)
        fixed_parts = [_apply_self_correction_to_sentence(p) for p in parts]
        resolved_lines.append(" ".join(p for p in fixed_parts if p))
    cleaned = "\n".join(resolved_lines)

    # 2. Strip Hinglish combo fillers ("matlab um", "matlab uh"), parenthetical "you know", and pure hesitations
    cleaned = _HINGLISH_COMBO_FILLER_RE.sub(" ", cleaned)
    cleaned = _strip_you_know_fillers(cleaned)
    cleaned = _PURE_FILLER_RE.sub(" ", cleaned)

    # 3. Clean orphaned punctuation left behind after filler removal (preserve `::` and `:cmd`)
    cleaned = re.sub(r"[ \t]+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,;])(?:\s*[,;])+", r"\1", cleaned)
    cleaned = re.sub(r"(^|\n)\s*[,;]+\s*", r"\1", cleaned)
    cleaned = re.sub(r"(?<=[.!?])\s*[,;]+\s*", " ", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)

    # 4. Collapse accidental word stutters (preserving Hinglish reduplications)
    cleaned = _collapse_stutters(cleaned)

    # 5. Punctuation spacing BEFORE dictionary.apply() so dictionary snippets/identifiers are preserved verbatim.
    # Never insert spaces after `:` in `ide_terminal` or between word/colon tokens (`python:alpine`, `std::vector`, `HEAD:main`, `mailto:dev@example.com`).
    cleaned = re.sub(r"[ \t]+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,;])(?=[A-Za-z])", r"\1 ", cleaned)
    if norm_persona != "ide_terminal":
        cleaned = re.sub(r"(?<!\w)(?<!:):(?=[A-Za-z])(?!:)", ": ", cleaned)

    # 6. Apply personal dictionary & snippets (exact replacements preserved untouched)
    if dictionary is not None:
        cleaned = dictionary.apply(cleaned)

    # 7. Final horizontal whitespace normalization
    cleaned = "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.split("\n")).strip()

    # 8. Persona-aware capitalization and terminal punctuation
    cleaned = _capitalize_sentences(cleaned, persona=norm_persona)

    if norm_persona in ("email", "docs") and cleaned:
        words = cleaned.split()
        if len(words) >= 3 and cleaned[-1] not in ".!?:;\"')]}":
            cleaned = f"{cleaned}."

    return cleaned


# ---------------------------------------------------------------------------
# Persona-Specific LLM Cleanup Prompts & Bounded DictationFormatter
# ---------------------------------------------------------------------------

PERSONA_SYSTEM_PROMPTS: dict[str, str] = {
    "ide_terminal": (
        "You are an ultra-fast voice dictation formatter for an IDE or terminal. "
        "Clean up the user's dictated text so it is ready to paste directly at the cursor. "
        "Preserve exact code identifiers, camelCase/snake_case symbols, CLI commands, flags, "
        "file paths, and technical terms verbatim. Remove filler words and stutters. "
        "Preserve Hinglish/English naturally if spoken. Do NOT answer questions, do NOT add "
        "markdown code fences, and output ONLY the final cleaned text."
    ),
    "email": (
        "You are an ultra-fast voice dictation formatter for email composition. "
        "Turn the dictated transcript into clear, polite, well-punctuated email prose with "
        "natural capitalization and paragraphing. Remove fillers, hesitations, and self-corrections. "
        "Preserve the speaker's original language (English, Hindi, or Hinglish) and exact names/numbers. "
        "Do NOT invent extra content or sign-offs unless dictated. Output ONLY the final text."
    ),
    "chat": (
        "You are an ultra-fast voice dictation formatter for chat apps (Slack, Discord, WhatsApp, Teams). "
        "Make the dictated text crisp, natural, and conversational without stiff formality. "
        "Remove fillers and stutters, fix obvious punctuation, and preserve Hinglish/English naturally. "
        "Do NOT answer the message or add quotes/preamble. Output ONLY the final text."
    ),
    "docs": (
        "You are an ultra-fast voice dictation formatter for documents and notes (Notion, Obsidian, Docs). "
        "Clean up fillers, self-corrections, and grammar into clear, well-punctuated prose "
        "(using clean bullet points only when the speaker explicitly dictates a list). "
        "Preserve Hinglish/English naturally and keep all facts exact. Output ONLY the final text."
    ),
    "raw": (
        "You are an ultra-fast voice dictation cleaner. Remove spoken fillers and accidental stutters, "
        "fix spacing and basic punctuation, and preserve the speaker's exact wording and language "
        "(English or Hinglish). Output ONLY the final text."
    ),
}


def get_persona_system_prompt(persona: str) -> str:
    """Return the system prompt for ``persona`` (defaults to ``raw``)."""
    return PERSONA_SYSTEM_PROMPTS.get(persona, PERSONA_SYSTEM_PROMPTS["raw"])


@dataclass(frozen=True)
class FormatResult:
    """Outcome of formatting a raw STT transcript for cursor injection."""

    text: str
    persona: str
    used_llm: bool = False
    deterministic_text: str = ""
    latency_ms: float = 0.0
    llm_fallback_reason: str = ""


def _sanitize_llm_polish(candidate: str, deterministic: str) -> str:
    """Validate and unwrap LLM-polished text; reject empty, wrapper-polluted, or runaway outputs."""
    out = (candidate or "").strip()
    if not out:
        return ""
    # Strip accidental outer markdown fences or wrapping quotes not present in deterministic input
    if out.startswith("```") and out.endswith("```"):
        lines = out.splitlines()
        if len(lines) >= 3:
            out = "\n".join(lines[1:-1]).strip()
    if (
        len(out) >= 2
        and out[0] == out[-1]
        and out[0] in ('"', "'")
        and not (deterministic.startswith(out[0]) and deterministic.endswith(out[0]))
    ):
        out = out[1:-1].strip()
    if not out:
        return ""
    # Guard against an LLM answering the text as a prompt instead of formatting it
    max_allowed = max(len(deterministic) * 3 + 120, 180)
    if len(out) > max_allowed:
        return ""
    return out


class DictationFormatter:
    """Orchestrates deterministic offline cleanup + optional time-bounded LLM polish.

    Never stalls dictation: slow or failing `polish_fn` calls are bounded strictly by
    `llm_timeout_s` on a reusable bounded worker pool and fall back gracefully to the
    deterministic offline cleaned text.
    """

    def __init__(
        self,
        dictionary: Optional[PersonalDictionary] = None,
        polish_fn: Optional[Callable[..., str]] = None,
        *,
        use_llm_cleanup: bool = True,
        llm_timeout_s: float = 2.5,
        max_workers: int = 2,
    ) -> None:
        self.dictionary = dictionary
        self.polish_fn = polish_fn
        self.use_llm_cleanup = bool(use_llm_cleanup)
        self.llm_timeout_s = max(0.05, float(llm_timeout_s))
        self._max_workers = max(1, int(max_workers))
        self._exec_lock = threading.Lock()
        self._executor: Optional[ThreadPoolExecutor] = None
        self._closed = False

    def _get_executor(self) -> Optional[ThreadPoolExecutor]:
        with self._exec_lock:
            if self._closed:
                return None
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self._max_workers,
                    thread_name_prefix="perla-dictate-llm",
                )
            return self._executor

    def close(self) -> None:
        """Shut down the bounded LLM formatter executor without waiting on hung calls."""
        with self._exec_lock:
            self._closed = True
            ex = self._executor
            self._executor = None
        if ex is not None:
            try:
                ex.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                ex.shutdown(wait=False)

    def format(
        self,
        raw_text: str,
        *,
        app_name: str = "",
        window_title: str = "",
        persona: Optional[str] = None,
    ) -> FormatResult:
        """Clean and format ``raw_text`` for the active app persona."""
        t0 = time.monotonic()
        resolved_persona = (
            persona
            if (persona and persona in VALID_PERSONAS)
            else classify_app_persona(app_name, window_title)
        )

        det = strip_fillers_and_clean(
            raw_text,
            persona=resolved_persona,
            dictionary=self.dictionary,
        )
        if not det:
            return FormatResult(
                text="",
                persona=resolved_persona,
                used_llm=False,
                deterministic_text="",
                latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
            )

        # Skip LLM when disabled, unavailable, or raw-only trivial 1-word output
        if not self.use_llm_cleanup or self.polish_fn is None:
            return FormatResult(
                text=det,
                persona=resolved_persona,
                used_llm=False,
                deterministic_text=det,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
            )

        executor = self._get_executor()
        if executor is None:
            return FormatResult(
                text=det,
                persona=resolved_persona,
                used_llm=False,
                deterministic_text=det,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
                llm_fallback_reason="executor_closed",
            )

        system_prompt = get_persona_system_prompt(resolved_persona)
        cancel_event = threading.Event()

        def _invoke_polish() -> str:
            fn = self.polish_fn
            assert fn is not None
            kwargs: dict[str, Any] = {}
            try:
                sig = inspect.signature(fn)
                params = sig.parameters
                has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                if has_var_kw or "cancel_event" in params:
                    kwargs["cancel_event"] = cancel_event
                if has_var_kw or "timeout_s" in params:
                    kwargs["timeout_s"] = self.llm_timeout_s
            except (TypeError, ValueError):
                pass
            if kwargs:
                return fn(det, system_prompt, **kwargs)
            return fn(det, system_prompt)

        try:
            future = executor.submit(_invoke_polish)
            polished_raw = future.result(timeout=self.llm_timeout_s)
        except FuturesTimeoutError:
            cancel_event.set()
            future.cancel()
            logger.debug(
                "Dictation LLM polish timed out after %.2fs (persona=%s, chars=%d)",
                self.llm_timeout_s,
                resolved_persona,
                len(det),
            )
            return FormatResult(
                text=det,
                persona=resolved_persona,
                used_llm=False,
                deterministic_text=det,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
                llm_fallback_reason="timeout",
            )
        except Exception as exc:
            logger.debug(
                "Dictation LLM polish failed (persona=%s, chars=%d): %s",
                resolved_persona,
                len(det),
                redact_secrets(str(exc)),
            )
            return FormatResult(
                text=det,
                persona=resolved_persona,
                used_llm=False,
                deterministic_text=det,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
                llm_fallback_reason="error",
            )

        sanitized = _sanitize_llm_polish(str(polished_raw or ""), det)
        if not sanitized:
            return FormatResult(
                text=det,
                persona=resolved_persona,
                used_llm=False,
                deterministic_text=det,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
                llm_fallback_reason="invalid_output",
            )

        # Re-apply personal dictionary after LLM polish so exact user spellings/snippets are preserved
        if self.dictionary is not None:
            sanitized = self.dictionary.apply(sanitized)

        return FormatResult(
            text=sanitized,
            persona=resolved_persona,
            used_llm=True,
            deterministic_text=det,
            latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
        )
