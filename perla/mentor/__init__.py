"""Perla Senior SWE Mentor & Adaptive Mastery Engine (pure Python stdlib)."""

from __future__ import annotations

from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # curriculum
    "CONCEPT_EDGES": ("perla.mentor.curriculum", "CONCEPT_EDGES"),
    "CONCEPT_SEEDS": ("perla.mentor.curriculum", "CONCEPT_SEEDS"),
    "PILLARS": ("perla.mentor.curriculum", "PILLARS"),
    "STARTER_CARDS": ("perla.mentor.curriculum", "STARTER_CARDS"),
    "CardSeed": ("perla.mentor.curriculum", "CardSeed"),
    "ConceptSeed": ("perla.mentor.curriculum", "ConceptSeed"),
    # fsrs
    "FSRS6_DEFAULT_W": ("perla.mentor.fsrs", "FSRS6_DEFAULT_W"),
    "RATING_AGAIN": ("perla.mentor.fsrs", "RATING_AGAIN"),
    "RATING_EASY": ("perla.mentor.fsrs", "RATING_EASY"),
    "RATING_GOOD": ("perla.mentor.fsrs", "RATING_GOOD"),
    "RATING_HARD": ("perla.mentor.fsrs", "RATING_HARD"),
    "FSRS6Scheduler": ("perla.mentor.fsrs", "FSRS6Scheduler"),
    "FSRSState": ("perla.mentor.fsrs", "FSRSState"),
    "format_interval_label": ("perla.mentor.fsrs", "format_interval_label"),
    "next_interval_days": ("perla.mentor.fsrs", "next_interval_days"),
    "preview_intervals": ("perla.mentor.fsrs", "preview_intervals"),
    "retrievability": ("perla.mentor.fsrs", "retrievability"),
    "schedule_review": ("perla.mentor.fsrs", "schedule_review"),
    # prompts
    "DRILL_MODE_PREFIX": ("perla.mentor.prompts", "DRILL_MODE_PREFIX"),
    "STUDY_MODE_PREFIX": ("perla.mentor.prompts", "STUDY_MODE_PREFIX"),
    "MentorEvalStreamFilter": ("perla.mentor.prompts", "MentorEvalStreamFilter"),
    "build_code_roast_prompt": ("perla.mentor.prompts", "build_code_roast_prompt"),
    "build_drill_system_prompt": ("perla.mentor.prompts", "build_drill_system_prompt"),
    "build_study_system_prompt": ("perla.mentor.prompts", "build_study_system_prompt"),
    "parse_and_strip_mentor_eval": ("perla.mentor.prompts", "parse_and_strip_mentor_eval"),
    # store
    "DEFAULT_MENTOR_DB_PATH": ("perla.mentor.store", "DEFAULT_MENTOR_DB_PATH"),
    "MENTOR_SECRET_REFUSAL_MESSAGE": ("perla.mentor.store", "MENTOR_SECRET_REFUSAL_MESSAGE"),
    "MentorStore": ("perla.mentor.store", "MentorStore"),
    # engine
    "DrillSession": ("perla.mentor.engine", "DrillSession"),
    "MentorManager": ("perla.mentor.engine", "MentorManager"),
    # telegram_quiz
    "ActiveQuizState": ("perla.mentor.telegram_quiz", "ActiveQuizState"),
    "TelegramQuizSession": ("perla.mentor.telegram_quiz", "TelegramQuizSession"),
    "build_quiz_card_message": ("perla.mentor.telegram_quiz", "build_quiz_card_message"),
    "build_reveal_and_grade_message": (
        "perla.mentor.telegram_quiz",
        "build_reveal_and_grade_message",
    ),
    "evaluate_quiz_reply": ("perla.mentor.telegram_quiz", "evaluate_quiz_reply"),
    "format_weakness_radar_message": (
        "perla.mentor.telegram_quiz",
        "format_weakness_radar_message",
    ),
    "register_mentor_telegram_callbacks": (
        "perla.mentor.telegram_quiz",
        "register_mentor_telegram_callbacks",
    ),
    # vault_sync
    "MentorVaultSync": ("perla.mentor.vault_sync", "MentorVaultSync"),
    "pillar_slug": ("perla.mentor.vault_sync", "pillar_slug"),
    # friction_watcher
    "FrictionSuggestion": ("perla.mentor.friction_watcher", "FrictionSuggestion"),
    "WorkFrictionWatcher": ("perla.mentor.friction_watcher", "WorkFrictionWatcher"),
    "build_friction_suggestion_card": (
        "perla.mentor.friction_watcher",
        "build_friction_suggestion_card",
    ),
}

__all__ = [
    "CONCEPT_EDGES",
    "CONCEPT_SEEDS",
    "DEFAULT_MENTOR_DB_PATH",
    "DRILL_MODE_PREFIX",
    "FSRS6_DEFAULT_W",
    "FSRS6Scheduler",
    "FSRSState",
    "MENTOR_SECRET_REFUSAL_MESSAGE",
    "PILLARS",
    "RATING_AGAIN",
    "RATING_EASY",
    "RATING_GOOD",
    "RATING_HARD",
    "STARTER_CARDS",
    "STUDY_MODE_PREFIX",
    "ActiveQuizState",
    "CardSeed",
    "ConceptSeed",
    "DrillSession",
    "FrictionSuggestion",
    "MentorEvalStreamFilter",
    "MentorManager",
    "MentorStore",
    "MentorVaultSync",
    "TelegramQuizSession",
    "WorkFrictionWatcher",
    "build_code_roast_prompt",
    "build_drill_system_prompt",
    "build_friction_suggestion_card",
    "build_quiz_card_message",
    "build_reveal_and_grade_message",
    "build_study_system_prompt",
    "evaluate_quiz_reply",
    "format_interval_label",
    "format_weakness_radar_message",
    "next_interval_days",
    "parse_and_strip_mentor_eval",
    "pillar_slug",
    "preview_intervals",
    "register_mentor_telegram_callbacks",
    "retrievability",
    "schedule_review",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'perla.mentor' has no attribute {name!r}")
    mod_name, attr_name = target
    mod = __import__(mod_name, fromlist=[attr_name])
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
