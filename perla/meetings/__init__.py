"""Consent-first local Meeting Copilot for Perla."""

from perla.meetings.copilot import (
    DEFAULT_MEETINGS_DIR,
    MeetingCopilot,
    MeetingSummary,
    MeetingVoiceResult,
    detect_meeting_app,
    extract_meeting_summary_local,
    summarize_meeting_transcript,
)

__all__ = [
    "DEFAULT_MEETINGS_DIR",
    "MeetingCopilot",
    "MeetingSummary",
    "MeetingVoiceResult",
    "detect_meeting_app",
    "extract_meeting_summary_local",
    "summarize_meeting_transcript",
]
