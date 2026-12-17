"""Voice mode presets for Perla: Normal, Brief (coding), Study (tutor), and Focus (wake-only)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class VoiceModeSpec:
    name: str
    label: str
    prompt_prefix: str
    allow_follow_up: bool
    spoken_confirmation: str


VOICE_MODES: dict[str, VoiceModeSpec] = {
    "normal": VoiceModeSpec(
        name="normal",
        label="Normal",
        prompt_prefix="",
        allow_follow_up=True,
        spoken_confirmation="Normal mode on ho gaya hai.",
    ),
    "brief": VoiceModeSpec(
        name="brief",
        label="Brief (1-2 lines)",
        prompt_prefix="[Brief Mode: reply in 1-2 crisp sentences max, straight to the point] ",
        allow_follow_up=True,
        spoken_confirmation="Brief mode on — ab main sirf ek do lines mein crisp answer doongi.",
    ),
    "study": VoiceModeSpec(
        name="study",
        label="Study (Tutor)",
        prompt_prefix=(
            "[Study Mode: explain one concept clearly in simple Hinglish/English, "
            "then ask 1 short check question based strictly on what you just taught] "
        ),
        allow_follow_up=True,
        spoken_confirmation="Study mode on — chalo milke seekhte hain!",
    ),
    "focus": VoiceModeSpec(
        name="focus",
        label="Focus (Wake-Only)",
        prompt_prefix="[Focus Mode: keep reply concise and distraction-free] ",
        allow_follow_up=False,
        spoken_confirmation="Focus mode on — ab main sirf Hey Perla ya orb click par hi sunungi.",
    ),
}

_MODE_SWITCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "normal",
        re.compile(
            r"\b(?:normal\s+mode(?:\s+on)?|default\s+mode|"
            r"(?:brief|short|coding|study|padhai|tutor|focus|deep\s+work)\s+mode\s+(?:off|band(?:\s+karo|\s+kar\s+do)?))\b",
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
        "study",
        re.compile(
            r"\b(?:study|padhai|tutor|learning|interview)\s+mode(?:\s+(?:on|chalu|lagao|laga\s+do|karo|kar\s+do))?\b",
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


class VoiceModeManager:
    """Tracks Perla's active voice mode and decorates prompts / follow-up behavior."""

    def __init__(self, initial_mode: str = "normal") -> None:
        self._mode = initial_mode if initial_mode in VOICE_MODES else "normal"

    @property
    def current(self) -> VoiceModeSpec:
        return VOICE_MODES[self._mode]

    @property
    def name(self) -> str:
        return self._mode

    @property
    def allow_follow_up(self) -> bool:
        return VOICE_MODES[self._mode].allow_follow_up

    def set_mode(self, mode_name: str) -> VoiceModeSpec:
        normalized = (mode_name or "normal").strip().lower()
        if normalized not in VOICE_MODES:
            normalized = "normal"
        self._mode = normalized
        return VOICE_MODES[self._mode]

    def format_prompt(self, text: str) -> str:
        prefix = self.current.prompt_prefix
        if not prefix or not text:
            return text
        return f"{prefix}{text}"

    def status_message(self) -> str:
        spec = self.current
        return f"Abhi {spec.label} mode active hai."
