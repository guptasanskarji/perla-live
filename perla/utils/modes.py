"""Voice mode presets for Perla: Normal, Brief (coding), Study (Senior SWE mentor), Drill, and Focus."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from perla.mentor.prompts import DRILL_MODE_PREFIX, STUDY_MODE_PREFIX


@dataclass(frozen=True)
class VoiceModeSpec:
    name: str
    label: str
    prompt_prefix: str
    allow_follow_up: bool
    spoken_confirmation: str
    allows_detailed_speech: bool = False
    speech_max_sentences: Optional[int] = 4
    speech_max_chars: Optional[int] = 520
    tts_rate: Optional[str] = None
    tts_pitch: Optional[str] = None


VOICE_MODES: dict[str, VoiceModeSpec] = {
    "normal": VoiceModeSpec(
        name="normal",
        label="Normal",
        prompt_prefix="",
        allow_follow_up=True,
        spoken_confirmation="Normal mode on ho gaya hai.",
        allows_detailed_speech=False,
        speech_max_sentences=4,
        speech_max_chars=520,
        tts_rate=None,
        tts_pitch=None,
    ),
    "brief": VoiceModeSpec(
        name="brief",
        label="Brief (1-2 lines)",
        prompt_prefix=(
            "[Brief Mode: lead with a single ultra-crisp 1-sentence key takeaway for speech, "
            "and put any extra structured details cleanly below for text] "
        ),
        allow_follow_up=True,
        spoken_confirmation="Brief mode on — ab main sirf ek do lines mein crisp answer doongi.",
        allows_detailed_speech=False,
        speech_max_sentences=1,
        speech_max_chars=160,
        tts_rate="+6%",
        tts_pitch="+0Hz",
    ),
    "study": VoiceModeSpec(
        name="study",
        label="Study (Senior SWE Mentor)",
        prompt_prefix=STUDY_MODE_PREFIX,
        allow_follow_up=True,
        spoken_confirmation="Study mode on — ab main 5 YoE Senior SWE mentor style mein simple Hinglish aur memory trick ke saath samjhaungi!",
        allows_detailed_speech=True,
        speech_max_sentences=None,
        speech_max_chars=None,
        tts_rate="-4%",
        tts_pitch="-1Hz",
    ),
    "drill": VoiceModeSpec(
        name="drill",
        label="Drill (Active Recall)",
        prompt_prefix=DRILL_MODE_PREFIX,
        allow_follow_up=True,
        spoken_confirmation="Drill mode on — chalo active recall revision shuru karte hain, bina spoon-feeding ke!",
        allows_detailed_speech=True,
        speech_max_sentences=None,
        speech_max_chars=None,
        tts_rate="-4%",
        tts_pitch="-1Hz",
    ),
    "focus": VoiceModeSpec(
        name="focus",
        label="Focus (Wake-Only)",
        prompt_prefix=(
            "[Focus Mode: lead with a concise 1-2 sentence key takeaway for speech and keep "
            "any structured details distraction-free] "
        ),
        allow_follow_up=False,
        spoken_confirmation="Focus mode on — ab main sirf Hey Perla ya orb click par hi sunungi.",
        allows_detailed_speech=False,
        speech_max_sentences=2,
        speech_max_chars=300,
        tts_rate=None,
        tts_pitch=None,
    ),
}

_MODE_SWITCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "normal",
        re.compile(
            r"\b(?:normal\s+mode(?:\s+on)?|default\s+mode|"
            r"(?:brief|short|coding|study(?:\s+focus)?|focus\s+study|padhai|tutor|drill|revision|quiz|focus|deep\s+work)"
            r"\s+mode\s+(?:off|band(?:\s+karo|\s+kar\s+do)?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "brief",
        re.compile(
            r"\b(?:brief|short|coding|concise)\s+mode(?:\s+(?:on|chalu|lagao|laga\s+do|karo|kar\s+do))?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "drill",
        re.compile(
            r"\b(?:drill|revision|quiz)\s+mode(?:\s+(?:on|chalu|lagao|laga\s+do|karo|kar\s+do))?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "study",
        re.compile(
            r"\b(?:study(?:\s+focus)?|focus\s+study|padhai|tutor|learning|interview)"
            r"\s+mode(?:\s+(?:on|chalu|lagao|laga\s+do|karo|kar\s+do))?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "focus",
        re.compile(
            r"\b(?:focus|deep\s+work|quiet)\s+mode(?:\s+(?:on|chalu|lagao|laga\s+do|karo|kar\s+do))?\b",
            re.IGNORECASE,
        ),
    ),
)

_MODE_QUERY_RE = re.compile(
    r"\b(?:which|what|kaunsa|kaun\s+sa|current|active)\s+mode\b",
    re.IGNORECASE,
)

_CODING_EXACT_APPS: frozenset[str] = frozenset(
    {
        "code",
        "code.exe",
        "visual studio code",
        "cursor",
        "terminal",
        "iterm",
        "iterm2",
        "xcode",
        "pycharm",
        "windowsterminal",
        "windows terminal",
        "powershell",
        "windows powershell",
        "pwsh",
    }
)
_CODING_TITLE_TOKENS: tuple[str, ...] = (
    "visual studio code",
    "cursor",
    "iterm2",
    "iterm",
    "xcode",
    "pycharm",
    "windowsterminal",
    "windows terminal",
    "powershell",
    "terminal",
)

_STUDY_EXACT_APPS: frozenset[str] = frozenset(
    {
        "preview",
        "obsidian",
        "notion",
        "books",
        "anki",
        "adobe acrobat",
        "adobe acrobat reader",
    }
)
_STUDY_TITLE_TOKENS: tuple[str, ...] = (
    "adobe acrobat",
    "obsidian",
    "notion",
    "preview",
    "books",
    "anki",
)

_COMM_EXACT_APPS: frozenset[str] = frozenset(
    {
        "mail",
        "slack",
        "whatsapp",
        "messages",
        "microsoft outlook",
        "outlook",
        "discord",
        "telegram",
    }
)
_COMM_TITLE_TOKENS: tuple[str, ...] = (
    "microsoft outlook",
    "whatsapp",
    "telegram",
    "messages",
    "discord",
    "slack",
    "mail",
)

_APP_PERSONA_HINTS: dict[str, str] = {
    "coding": "[App Context: Coding — be concise and technically precise] ",
    "study": "[App Context: Study — explain clearly in simple Hinglish/English] ",
    "communication": "[App Context: Communication — draft-first, polite and ready to copy, never auto-send] ",
}


def detect_app_persona(app_name: str) -> Optional[tuple[str, str]]:
    """
    Detect an adaptive persona hint from the active macOS app name or Windows window title.

    Returns:
        (persona_name, prompt_hint) for coding/study/communication apps, or None.
    """
    raw = (app_name or "").strip()
    if not raw:
        return None
    low = raw.lower()

    # For Windows foreground window titles like "main.py - Visual Studio Code", inspect trailing segment
    segments = [seg.strip() for seg in re.split(r"\s+[-—|]\s+", low) if seg.strip()]
    primary = segments[-1] if segments else low

    for exact_set, title_tokens, persona_name in (
        (_CODING_EXACT_APPS, _CODING_TITLE_TOKENS, "coding"),
        (_STUDY_EXACT_APPS, _STUDY_TITLE_TOKENS, "study"),
        (_COMM_EXACT_APPS, _COMM_TITLE_TOKENS, "communication"),
    ):
        if low in exact_set or primary in exact_set:
            return persona_name, _APP_PERSONA_HINTS[persona_name]
        for token in title_tokens:
            if re.search(rf"\b{re.escape(token)}\b", primary):
                return persona_name, _APP_PERSONA_HINTS[persona_name]

    return None


def parse_mode_command(text: str) -> tuple[Optional[str], bool]:
    """
    Parse spoken mode commands.

    Returns:
        (target_mode, is_status_query)
        - ("brief", False) -> switch to brief mode
        - (None, True)     -> user is asking which mode is currently active
        - (None, False)    -> not a mode command
    """
    cleaned = (text or "").strip(" .,!?")
    if not cleaned:
        return None, False

    if _MODE_QUERY_RE.search(cleaned):
        return None, True

    # Only match short/clear mode commands (avoid hijacking long essays that happen to mention "focus mode")
    if len(cleaned.split()) > 8:
        return None, False

    for mode_name, pattern in _MODE_SWITCH_PATTERNS:
        if pattern.search(cleaned):
            return mode_name, False

    return None, False


def get_mode_spec(mode_name: str) -> VoiceModeSpec:
    """Return the `VoiceModeSpec` for `mode_name`, falling back to `normal`."""
    normalized = (mode_name or "normal").strip().lower()
    return VOICE_MODES.get(normalized, VOICE_MODES["normal"])


class VoiceModeManager:
    """Tracks Perla's active voice mode and decorates prompts / follow-up behavior."""

    def __init__(self, initial_mode: str = "normal", full_speech: bool = False) -> None:
        self._mode = initial_mode if initial_mode in VOICE_MODES else "normal"
        self.full_speech = bool(full_speech)

    @property
    def current(self) -> VoiceModeSpec:
        return VOICE_MODES[self._mode]

    @property
    def name(self) -> str:
        return self._mode

    @property
    def allow_follow_up(self) -> bool:
        return VOICE_MODES[self._mode].allow_follow_up

    @property
    def allows_detailed_speech(self) -> bool:
        return self.full_speech or VOICE_MODES[self._mode].allows_detailed_speech

    @property
    def speech_max_sentences(self) -> Optional[int]:
        return VOICE_MODES[self._mode].speech_max_sentences

    @property
    def speech_max_chars(self) -> Optional[int]:
        return VOICE_MODES[self._mode].speech_max_chars

    @property
    def tts_rate(self) -> Optional[str]:
        return VOICE_MODES[self._mode].tts_rate

    @property
    def tts_pitch(self) -> Optional[str]:
        return VOICE_MODES[self._mode].tts_pitch

    def get_tts_prosody(
        self,
        default_rate: str = "+2%",
        default_pitch: str = "+0Hz",
    ) -> tuple[str, str]:
        """Return `(rate, pitch)` for the active mode, falling back to config defaults."""
        spec = VOICE_MODES[self._mode]
        return (
            spec.tts_rate if spec.tts_rate is not None else default_rate,
            spec.tts_pitch if spec.tts_pitch is not None else default_pitch,
        )

    def set_mode(self, mode_name: str) -> VoiceModeSpec:
        normalized = (mode_name or "normal").strip().lower()
        if normalized not in VOICE_MODES:
            normalized = "normal"
        self._mode = normalized
        return VOICE_MODES[self._mode]

    def format_prompt(
        self,
        text: str,
        app_name: str = "",
        auto_persona: bool = False,
    ) -> str:
        if not text:
            return text
        prefix = self.current.prompt_prefix
        if prefix:
            return f"{prefix}{text}"
        if self._mode == "normal" and auto_persona and app_name:
            persona = detect_app_persona(app_name)
            if persona is not None:
                return f"{persona[1]}{text}"
        return text

    def status_message(self) -> str:
        spec = self.current
        return f"Abhi {spec.label} mode active hai."
