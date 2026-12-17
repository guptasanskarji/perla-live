"""Local zero-LLM macOS/Windows actions, desktop control, safety gate, and voice routines."""

from perla.actions.calendar_sync import (
    CalendarEvent,
    fetch_upcoming_google_calendar_events,
    format_calendar_events_speech,
    is_calendar_query,
    parse_ics_events,
)
from perla.actions.commands import InstantCommandEngine, InstantCommandResult
from perla.actions.diagnostics import (
    format_diagnostics_speech,
    is_diagnostics_request,
    run_voice_diagnostics,
)
from perla.actions.routines import RoutineManager, RoutineResult, RoutineSpec
from perla.actions.safety import RiskLevel, SafetyDecision, SafetyGate

__all__ = [
    "CalendarEvent",
    "InstantCommandEngine",
    "InstantCommandResult",
    "RiskLevel",
    "RoutineManager",
    "RoutineResult",
    "RoutineSpec",
    "SafetyDecision",
    "SafetyGate",
    "fetch_upcoming_google_calendar_events",
    "format_calendar_events_speech",
    "format_diagnostics_speech",
    "is_calendar_query",
    "is_diagnostics_request",
    "parse_ics_events",
    "run_voice_diagnostics",
]
