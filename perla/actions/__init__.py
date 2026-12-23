"""Local zero-LLM macOS/Windows actions, desktop control, safety gate, and voice routines."""

from perla.actions.browser_agent import (
    HUMAN_HANDOFF_MESSAGE,
    BrowserActionDecision,
    BrowserActionGuard,
    BrowserConfirmationGate,
    BrowserRisk,
    classify_browser_action,
    is_blocked_browser_url,
    is_browser_tool,
    sanitize_accessibility_snapshot,
)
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
from perla.actions.github_watchdog import (
    GitHubCommandResult,
    GitHubWatchdog,
    validate_repo_slug,
)
from perla.actions.routines import RoutineManager, RoutineResult, RoutineSpec
from perla.actions.safety import RiskLevel, SafetyDecision, SafetyGate
from perla.actions.shell_hook import (
    DEFAULT_HOOK_DIR,
    DEFAULT_SHELL_EVENTS_PATH,
    HOOK_MARKER_END,
    HOOK_MARKER_START,
    ShellEvent,
    ShellEventWatcher,
    generate_bash_hook,
    generate_powershell_hook,
    generate_zsh_hook,
    install_shell_hook,
    run_and_record_command,
    sanitize_shell_command,
)

__all__ = [
    "BrowserActionDecision",
    "BrowserActionGuard",
    "BrowserConfirmationGate",
    "BrowserRisk",
    "CalendarEvent",
    "DEFAULT_HOOK_DIR",
    "DEFAULT_SHELL_EVENTS_PATH",
    "GitHubCommandResult",
    "GitHubWatchdog",
    "HOOK_MARKER_END",
    "HOOK_MARKER_START",
    "HUMAN_HANDOFF_MESSAGE",
    "InstantCommandEngine",
    "InstantCommandResult",
    "RiskLevel",
    "RoutineManager",
    "RoutineResult",
    "RoutineSpec",
    "SafetyDecision",
    "SafetyGate",
    "ShellEvent",
    "ShellEventWatcher",
    "classify_browser_action",
    "fetch_upcoming_google_calendar_events",
    "format_calendar_events_speech",
    "format_diagnostics_speech",
    "generate_bash_hook",
    "generate_powershell_hook",
    "generate_zsh_hook",
    "install_shell_hook",
    "is_blocked_browser_url",
    "is_browser_tool",
    "is_calendar_query",
    "is_diagnostics_request",
    "parse_ics_events",
    "run_and_record_command",
    "run_voice_diagnostics",
    "sanitize_accessibility_snapshot",
    "sanitize_shell_command",
    "validate_repo_slug",
]
