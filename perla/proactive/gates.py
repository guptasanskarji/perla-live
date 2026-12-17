"""Silence & respect gates for Perla's Proactive Companion (macOS & Windows)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

DeliveryMode = Literal["speak", "silent_pill", "suppress"]

SPEAK: DeliveryMode = "speak"
SILENT_PILL: DeliveryMode = "silent_pill"
SUPPRESS: DeliveryMode = "suppress"

_CALL_APP_KEYWORDS: tuple[str, ...] = (
    "zoom",
    "zoom.us",
    "google meet",
    "microsoft teams",
    "teams",
    "facetime",
    "discord",
    "webex",
    "skype",
    "loom",
)

_CALL_TITLE_KEYWORDS: tuple[str, ...] = (
    "google meet",
    "meet - ",
    "meet.google.com",
    "zoom meeting",
    "zoom workplace",
    "slack huddle",
    "huddle",
    "teams meeting",
    "microsoft teams",
    "facetime",
    "webex meeting",
    "discord | voice",
    "in a call",
)

_QUIET_MODES: frozenset[str] = frozenset({"focus", "sleep", "quiet", "dnd"})


def is_macos_dnd_active() -> bool:
    """Fast non-blocking check for macOS Focus / Do Not Disturb assertions (<1ms)."""
    if sys.platform != "darwin":
        return False
    assertions_path = Path.home() / "Library" / "DoNotDisturb" / "DB" / "Assertions.json"
    if not assertions_path.is_file():
        return False
    try:
        raw = json.loads(assertions_path.read_text(encoding="utf-8", errors="replace"))
        data = raw.get("data") if isinstance(raw, dict) else None
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    records = item.get("storeAssertionRecords")
                    if isinstance(records, list) and len(records) > 0:
                        return True
    except (OSError, json.JSONDecodeError, TypeError):
        return False
    return False


def is_windows_focus_assist_active() -> bool:
    """Fast non-blocking check for Windows Focus Assist / Presentation / Busy state."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        state = ctypes.c_int(0)
        hr = ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state))  # type: ignore[attr-defined]
        if hr == 0:
            # 2=QUNS_BUSY, 3=QUNS_RUNNING_D3D_FULL_SCREEN, 4=QUNS_PRESENTATION_MODE, 7=QUNS_QUIET_TIME
            return state.value in (2, 3, 4, 7)
    except Exception:
        return False
    return False


def is_dnd_active() -> bool:
    """Cross-platform fast non-blocking Do Not Disturb / Focus Assist detector."""
    if sys.platform == "darwin":
        return is_macos_dnd_active()
    if sys.platform == "win32":
        return is_windows_focus_assist_active()
    return False


def is_in_active_call(active_app: str = "", active_title: str = "") -> bool:
    """Return True if the frontmost application or window title indicates a live call/huddle."""
    app_low = (active_app or "").strip().lower()
    title_low = (active_title or "").strip().lower()
    if app_low and any(kw in app_low for kw in _CALL_APP_KEYWORDS):
        return True
    if title_low and any(kw in title_low for kw in _CALL_TITLE_KEYWORDS):
        return True
    return False


def evaluate_proactive_gate(
    *,
    is_muted: bool = False,
    mode: str = "normal",
    dnd_active: bool = False,
    active_app: str = "",
    active_title: str = "",
    mic_busy: bool = False,
) -> DeliveryMode:
    """Decide whether a proactive nudge should speak aloud, show a quiet HUD pill, or be suppressed.

    Rules:
    - Muted -> ``"suppress"`` (never interrupt or flash when explicitly muted).
    - Focus/Sleep mode, OS DND/Focus Assist, active video/audio call, or active mic -> ``"silent_pill"``.
    - Otherwise -> ``"speak"``.
    """
    if is_muted:
        return SUPPRESS

    if (mode or "normal").strip().lower() in _QUIET_MODES:
        return SILENT_PILL

    if dnd_active:
        return SILENT_PILL

    if is_in_active_call(active_app=active_app, active_title=active_title):
        return SILENT_PILL

    if mic_busy:
        return SILENT_PILL

    return SPEAK
