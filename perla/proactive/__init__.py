"""Respectful Proactive Companion for Perla (call/DND gates, briefings, nudges, follow-ups, automations)."""

from perla.proactive.automations import (
    DEFAULT_AUTOMATIONS_PATH,
    AutomationCommandResult,
    AutomationRule,
    PersonalAutomationManager,
)
from perla.proactive.event_triggers import (
    LocalEventTriggerBus,
    TriggerAlert,
    build_shell_alert_card,
    read_battery_status,
    register_terminal_callbacks,
)
from perla.proactive.gates import (
    SILENT_PILL,
    SPEAK,
    SUPPRESS,
    DeliveryMode,
    evaluate_proactive_gate,
    is_dnd_active,
    is_in_active_call,
)
from perla.proactive.scheduler import (
    DEFAULT_PROACTIVE_STATE_PATH,
    ProactiveNotification,
    ProactiveScheduler,
    ProactiveVoiceResult,
    fetch_important_gmail_summary,
)

__all__ = [
    "AutomationCommandResult",
    "AutomationRule",
    "DEFAULT_AUTOMATIONS_PATH",
    "DEFAULT_PROACTIVE_STATE_PATH",
    "DeliveryMode",
    "LocalEventTriggerBus",
    "PersonalAutomationManager",
    "ProactiveNotification",
    "ProactiveScheduler",
    "ProactiveVoiceResult",
    "SILENT_PILL",
    "SPEAK",
    "SUPPRESS",
    "TriggerAlert",
    "build_shell_alert_card",
    "evaluate_proactive_gate",
    "fetch_important_gmail_summary",
    "is_dnd_active",
    "is_in_active_call",
    "read_battery_status",
    "register_terminal_callbacks",
]
