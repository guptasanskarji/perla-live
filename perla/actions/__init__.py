"""Local zero-LLM macOS/Windows actions, desktop control, safety gate, and voice routines."""

from perla.actions.commands import InstantCommandEngine, InstantCommandResult
from perla.actions.diagnostics import (
    format_diagnostics_speech,
    is_diagnostics_request,
    run_voice_diagnostics,
)
from perla.actions.routines import RoutineManager, RoutineResult, RoutineSpec
from perla.actions.safety import RiskLevel, SafetyDecision, SafetyGate

__all__ = [
    "InstantCommandEngine",
    "InstantCommandResult",
    "RiskLevel",
    "RoutineManager",
    "RoutineResult",
    "RoutineSpec",
    "SafetyDecision",
    "SafetyGate",
    "format_diagnostics_speech",
    "is_diagnostics_request",
    "run_voice_diagnostics",
]
