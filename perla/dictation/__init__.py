"""Perla Flow — Universal AI Voice-to-Cursor Dictation."""

from __future__ import annotations

from perla.dictation.engine import (
    STATE_IDLE,
    STATE_INJECTING,
    STATE_LISTENING,
    STATE_PROCESSING,
    DictationController,
    DictationResult,
    is_undo_dictation_command,
)
from perla.dictation.formatter import (
    PERSONA_SYSTEM_PROMPTS,
    VALID_PERSONAS,
    DictationFormatter,
    FormatResult,
    PersonalDictionary,
    classify_app_persona,
    get_persona_system_prompt,
    strip_fillers_and_clean,
)
from perla.dictation.injector import (
    InjectionResult,
    InjectionSafetyDecision,
    TextInjector,
    UndoResult,
    check_injection_safety,
    encode_utf16_code_units,
    is_secure_ax_element,
    is_secure_text_field,
)

__all__ = [
    "DictationController",
    "DictationFormatter",
    "DictationResult",
    "FormatResult",
    "InjectionResult",
    "InjectionSafetyDecision",
    "PERSONA_SYSTEM_PROMPTS",
    "PersonalDictionary",
    "STATE_IDLE",
    "STATE_INJECTING",
    "STATE_LISTENING",
    "STATE_PROCESSING",
    "TextInjector",
    "UndoResult",
    "VALID_PERSONAS",
    "check_injection_safety",
    "classify_app_persona",
    "encode_utf16_code_units",
    "get_persona_system_prompt",
    "is_secure_ax_element",
    "is_secure_text_field",
    "is_undo_dictation_command",
    "strip_fillers_and_clean",
]
