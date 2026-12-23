"""Lightweight background proactive companion scheduler for Perla.

Features (all strictly gated by call/DND/focus/mute respect rules):
1. 30-Second Morning Briefing (once/day after configured hour or on voice command)
2. 5-Minute Pre-Meeting / Upcoming Reminder Nudge (Google Calendar + local alarms)
3. Deep-Work Break Coach (gentle break nudge after configured active work interval)
4. Follow-Up Memory (persistent `"shaam ko yaad dilana ..."` / `"follow up later ..."`)
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

from perla.actions.calendar_sync import CalendarEvent, fetch_upcoming_google_calendar_events
from perla.actions.commands import fetch_weather
from perla.actions.shell_hook import ShellEventWatcher
from perla.proactive.automations import PersonalAutomationManager
from perla.proactive.event_triggers import LocalEventTriggerBus, TriggerAlert
from perla.proactive.gates import (
    SILENT_PILL,
    SPEAK,
    SUPPRESS,
    DeliveryMode,
    evaluate_proactive_gate,
    is_dnd_active,
)
from perla.utils.context import get_frontmost_app
from perla.utils.logging_manager import log_event, redact_secrets
from perla.utils.notes_timers import NotesAndTimersManager

logger = logging.getLogger(__name__)

DEFAULT_PROACTIVE_STATE_PATH = Path.home() / ".perla" / "proactive_state.json"

_PROMO_SENDER_HINTS: tuple[str, ...] = (
    "jobalerts-noreply@",
    "updates-noreply@linkedin.com",
    "noreply@builtin.com",
    "custcomm.",
    "marketing@",
    "newsletter@",
    "promo@",
    "offers@",
)
_PROMO_SUBJECT_HINTS: tuple[str, ...] = (
    "job matches",
    "is hiring:",
    "share their thoughts on linkedin",
    "get funds instantly",
    "annual reminder about",
    "privacy policy",
    "terms of service",
    "unsubscribe",
)
_IMPORTANT_OVERRIDE_HINTS: tuple[str, ...] = (
    "run failed",
    "action required",
    "security alert",
    "invoice",
    "statement",
    "interview",
    "offer",
    "urgent",
    "payment",
    "receipt",
)


def _parse_and_filter_important_gmail(
    raw_metadata: str,
    *,
    max_items: int = 3,
) -> list[tuple[str, str]]:
    """Extract crisp `(sender_label, subject)` pairs for genuinely important emails."""
    if not raw_metadata or not raw_metadata.strip():
        return []
    blocks = re.split(r"(?m)^---\s*$", raw_metadata)
    important: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for block in blocks:
        m_sub = re.search(r"(?m)^Subject:\s*(.+)$", block)
        m_from = re.search(r"(?m)^From:\s*(.+)$", block)
        if not m_sub or not m_from:
            continue
        subject = re.sub(r"\s+", " ", m_sub.group(1)).strip()
        sender_raw = re.sub(r"\s+", " ", m_from.group(1)).strip()
        if not subject:
            continue
        sub_low = subject.lower()
        from_low = sender_raw.lower()
        has_unsub = bool(re.search(r"(?m)^List-Unsubscribe:\s*\S+", block))
        is_override = any(h in sub_low for h in _IMPORTANT_OVERRIDE_HINTS)

        if not is_override:
            if any(h in from_low for h in _PROMO_SENDER_HINTS):
                continue
            if any(h in sub_low for h in _PROMO_SUBJECT_HINTS):
                continue
            if has_unsub and ("noreply" in from_low or "no-reply" in from_low):
                continue

        sender_label = re.sub(r"\s*<[^>]+>\s*", "", sender_raw).strip(" \"'") or sender_raw
        if "github.com" in from_low:
            sender_label = "GitHub"
        short_sub = subject if len(subject) <= 64 else subject[:61].rstrip() + "..."
        key = (sender_label.lower(), short_sub.lower())
        if key in seen:
            continue
        seen.add(key)
        important.append((redact_secrets(sender_label), redact_secrets(short_sub)))
        if len(important) >= max(1, int(max_items)):
            break
    return important


def fetch_important_gmail_summary(
    mcp_config_path: Optional[str | Path] = None,
    *,
    timeout: float = 8.0,
    secrets_path: Optional[Path] = None,
) -> str:
    """Optionally query ONLY a single configured Gmail MCP server for today's important emails.

    Returns an empty string immediately if no Gmail-capable MCP server is enabled locally.
    Never boots unrelated MCP servers and enforces one shared monotonic deadline across all calls.
    """
    from perla.mcp.client import (
        DEFAULT_MCP_CONFIG_PATH,
        MCPStdioClient,
        _expand_env_map,
        format_mcp_call_result,
        load_mcp_server_configs,
    )

    cfg_path = (
        Path(mcp_config_path).expanduser()
        if mcp_config_path is not None
        else DEFAULT_MCP_CONFIG_PATH
    )
    if not cfg_path.is_file():
        return ""
    try:
        configs = load_mcp_server_configs(cfg_path)
    except Exception:
        return ""

    gmail_cfg = None
    srv_list = [
        srv
        for srv in (configs.values() if isinstance(configs, dict) else configs)
        if not getattr(srv, "disabled", False)
    ]
    for srv in srv_list:
        name_low = srv.name.lower()
        if "gmail" in name_low or "google-workspace" in name_low:
            gmail_cfg = srv
            break
    if gmail_cfg is None:
        for srv in srv_list:
            if any(
                ("gmail" in Path(a).name.lower())
                if os.path.isabs(a)
                else ("gmail" in a.lower())
                for a in srv.args
            ):
                gmail_cfg = srv
                break
    if gmail_cfg is None:
        return ""

    expanded_env = _expand_env_map(gmail_cfg.env or {}, secrets_path=secrets_path)
    email = str(
        expanded_env.get("USER_GOOGLE_EMAIL")
        or os.environ.get("USER_GOOGLE_EMAIL")
        or ""
    ).strip()

    deadline = time.monotonic() + max(2.0, float(timeout))

    def _remaining() -> float:
        return deadline - time.monotonic()

    client = MCPStdioClient(gmail_cfg, secrets_path=secrets_path)
    try:
        rem = _remaining()
        if rem <= 0.0:
            return ""
        client.start(timeout=rem)

        rem = _remaining()
        if rem <= 0.0:
            return ""
        raw_tools = client.list_tools(timeout=rem)
        tool_names = {
            str(t.get("name") or "").strip() for t in raw_tools if isinstance(t, dict)
        }
        if (
            "search_gmail_messages" not in tool_names
            or "get_gmail_messages_content_batch" not in tool_names
        ):
            return ""

        rem = _remaining()
        if rem <= 0.0:
            return ""
        search_args: dict[str, Any] = {
            "query": "newer_than:1d in:inbox -category:promotions -category:social",
            "page_size": 10,
        }
        if email:
            search_args["user_google_email"] = email
        raw_search_res = client.call_tool("search_gmail_messages", search_args, timeout=rem)
        raw_search = format_mcp_call_result(raw_search_res)
        if not raw_search or "ACTION REQUIRED" in raw_search or raw_search.startswith("MCP tool error"):
            return ""
        msg_ids = re.findall(r"Message ID:\s*([0-9a-fA-F]+)", raw_search)
        if not msg_ids:
            return "Aaj koi urgent mail nahi aaya."

        rem = _remaining()
        if rem <= 0.0:
            return ""
        batch_args: dict[str, Any] = {"message_ids": msg_ids[:8], "format": "metadata"}
        if email:
            batch_args["user_google_email"] = email
        raw_meta_res = client.call_tool(
            "get_gmail_messages_content_batch", batch_args, timeout=rem
        )
        raw_meta = format_mcp_call_result(raw_meta_res)
        if not raw_meta or raw_meta.startswith("MCP tool error"):
            return ""
        important = _parse_and_filter_important_gmail(raw_meta, max_items=3)
        if not important:
            return "Aaj koi urgent mail nahi aaya."
        items_txt = ", ".join(f"{sender}: {subj}" for sender, subj in important)
        return f"Important mails: {items_txt}."
    except Exception as exc:
        logger.debug("Morning briefing Gmail check skipped: %s", exc)
        return ""
    finally:
        client.close()

_MORNING_BRIEFING_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"(?:good\s+)?morning\s+briefing(?:\s+(?:batao|do|de\s+do|sunao))?"
    r"|aaj\s+ka\s+(?:plan|briefing)\s+(?:batao|bata\s+do|kya\s+hai|sunao)"
    r"|(?:daily|today'?s?)\s+briefing(?:\s+batao)?"
    r"|brief\s+me\s+(?:on\s+)?(?:today|my\s+day)"
    r")$",
    re.IGNORECASE,
)

# Vague period follow-ups WITHOUT explicit clock digit/duration (exact clock times stay with NotesAndTimersManager)
_FOLLOWUP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "evening",
        re.compile(
            r"^(?:please\s+|perla\s+)?(?:aaj\s+)?sha+m\s+ko\s+yaad\s+dila(?:na|do|dena)?\s*(?:ki\s+|that\s+)?[:,-]?\s*(?P<task>.+)$",
            re.IGNORECASE,
        ),
    ),
    (
        "night",
        re.compile(
            r"^(?:please\s+|perla\s+)?(?:aaj\s+)?ra+t\s+(?:ko|mein|me)\s+yaad\s+dila(?:na|do|dena)?\s*(?:ki\s+|that\s+)?[:,-]?\s*(?P<task>.+)$",
            re.IGNORECASE,
        ),
    ),
    (
        "morning",
        re.compile(
            r"^(?:please\s+|perla\s+)?(?:kal\s+)?subah\s+(?:ko\s+)?yaad\s+dila(?:na|do|dena)?\s*(?:ki\s+|that\s+)?[:,-]?\s*(?P<task>.+)$",
            re.IGNORECASE,
        ),
    ),
    (
        "later",
        re.compile(
            r"^(?:please\s+|perla\s+)?(?:follow\s+up\s+later(?:\s+(?:on|about|to))?|baad\s+me(?:in)?\s+yaad\s+dila(?:na|do|dena)?(?:\s+ki)?)\s*[:,-]?\s*(?P<task>.+)$",
            re.IGNORECASE,
        ),
    ),
)

_EXPLICIT_TIME_HINT_RE = re.compile(
    r"\b(?:\d{1,2}\s*(?::\d{2}|a\.?m\.?|p\.?m\.?|baje)|\d+\s*(?:sec|min|hour|hr|ghant))\b",
    re.IGNORECASE,
)


@dataclass
class ProactiveNotification:
    """Single proactive message dispatched through the respect gate."""

    kind: str  # "morning_briefing" | "pre_meeting" | "break_coach" | "follow_up"
    title: str
    message: str
    delivery: DeliveryMode


@dataclass
class ProactiveVoiceResult:
    matched: bool
    action: str = ""
    title: str = ""
    message: str = ""
    speak: bool = True


class ProactiveScheduler:
    """Zero-idle-CPU background proactive companion with persistent dedup state."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        morning_briefing: bool = True,
        morning_start_hour: int = 7,
        pre_meeting_minutes: int = 5,
        break_interval_minutes: int = 90,
        tick_seconds: float = 30.0,
        default_city: str = "New Delhi",
        state_path: Optional[str | Path] = None,
        notes_timers: Optional[NotesAndTimersManager] = None,
        on_notify: Optional[Callable[[ProactiveNotification], None]] = None,
        weather_fetcher: Optional[Callable[[str], tuple[bool, str]]] = None,
        calendar_fetcher: Optional[Callable[[float, Optional[datetime]], tuple[bool, list[CalendarEvent], str]]] = None,
        mcp_calendar_summary_fn: Optional[Callable[[], str]] = None,
        mcp_mail_summary_fn: Optional[Callable[[], str]] = None,
        mcp_github_summary_fn: Optional[Callable[[], str]] = None,
        gate_context_fn: Optional[Callable[[], dict[str, Any]]] = None,
        clock_fn: Optional[Callable[[], datetime]] = None,
        on_tick: Optional[Callable[[], None]] = None,
        automations: Optional[PersonalAutomationManager] = None,
        on_telegram_push: Optional[Callable[[str], bool]] = None,
        on_telegram_alert: Optional[Callable[[TriggerAlert], bool]] = None,
        shell_watcher: Optional[ShellEventWatcher] = None,
        event_triggers: Optional[LocalEventTriggerBus] = None,
        watched_repos: Optional[list[Path | str]] = None,
        brain: Optional[Any] = None,
        mentor_manager: Optional[Any] = None,
        on_mentor_telegram_push: Optional[Callable[[str, Optional[dict[str, Any]]], bool]] = None,
        mentor_vault_sync: Optional[Any] = None,
        mentor_daily_quiz_time: str = "09:30",
        mentor_weekly_report_day: str = "sun",
        mentor_weekly_report_hour: int = 10,
        mentor_passive_friction_enabled: bool = True,
        mentor_broker: Optional[Any] = None,
        mentor_quiz_session: Optional[Any] = None,
        friction_watcher: Optional[Any] = None,
        mentor_telegram_chat_id: str = "",
    ) -> None:
        self.enabled = bool(enabled)
        self.morning_briefing = bool(morning_briefing)
        self.morning_start_hour = max(0, min(23, int(morning_start_hour)))
        self.pre_meeting_minutes = max(1, int(pre_meeting_minutes))
        self.break_interval_minutes = max(1, int(break_interval_minutes))
        self.tick_seconds = max(1.0, float(tick_seconds))
        self.default_city = default_city
        self.state_path = (
            Path(state_path).expanduser() if state_path is not None else DEFAULT_PROACTIVE_STATE_PATH
        )
        self.notes_timers = notes_timers
        self.on_notify = on_notify
        self._weather_fetcher = weather_fetcher or fetch_weather
        self._calendar_fetcher = calendar_fetcher
        self._mcp_calendar_summary_fn = mcp_calendar_summary_fn
        self._mcp_mail_summary_fn = mcp_mail_summary_fn
        self._mcp_github_summary_fn = mcp_github_summary_fn
        self._gate_context_fn = gate_context_fn
        self._clock_fn = clock_fn or (lambda: datetime.now().astimezone())
        self._on_tick = on_tick
        self.automations = automations
        self._on_telegram_push = on_telegram_push
        self._on_telegram_alert = on_telegram_alert
        self.shell_watcher = shell_watcher
        self.event_triggers = event_triggers
        self._watched_repos: list[Path | str] = list(watched_repos or [])
        self.mentor_manager = mentor_manager
        self._on_mentor_telegram_push = on_mentor_telegram_push
        self.mentor_vault_sync = mentor_vault_sync
        self.mentor_daily_quiz_time = str(mentor_daily_quiz_time or "09:30").strip() or "09:30"
        self.mentor_weekly_report_day = str(mentor_weekly_report_day or "sun").strip().lower() or "sun"
        self.mentor_weekly_report_hour = max(0, min(23, int(mentor_weekly_report_hour)))
        self.mentor_passive_friction_enabled = bool(mentor_passive_friction_enabled)
        self.mentor_broker = mentor_broker
        self.mentor_quiz_session = mentor_quiz_session
        self.mentor_telegram_chat_id = str(mentor_telegram_chat_id or "").strip()
        if friction_watcher is not None:
            self.friction_watcher = friction_watcher
        elif self.mentor_manager is not None and self.mentor_passive_friction_enabled:
            from perla.mentor.friction_watcher import WorkFrictionWatcher

            self.friction_watcher = WorkFrictionWatcher(self.mentor_manager.store)
        else:
            self.friction_watcher = None
        if brain is not None:
            from perla.bridge.telegram import _isolate_remote_brain

            self._brain = _isolate_remote_brain(brain)
        else:
            self._brain = None

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._session_start_epoch: float = self._now().timestamp()
        self._last_activity_epoch: float = self._session_start_epoch
        self._user_interacted_today: bool = False
        self._morning_briefing_inflight: bool = False
        self._state: dict[str, Any] = self._load_state()

    def _now(self) -> datetime:
        dt = self._clock_fn()
        if dt.tzinfo is None:
            return dt.astimezone()
        return dt

    # ------------------------------------------------------------------
    # Persistent state helpers
    # ------------------------------------------------------------------

    def _default_state(self) -> dict[str, Any]:
        return {
            "last_morning_briefing_date": "",
            "last_mentor_daily_quiz_date": "",
            "last_mentor_weekly_radar_week": "",
            "last_mentor_weekly_vault_sync_week": "",
            "nudged_event_ids": [],
            "last_break_nudge_epoch": 0.0,
            "follow_ups": [],
        }

    def _load_state(self) -> dict[str, Any]:
        base = self._default_state()
        if not self.state_path.is_file():
            return base
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                base.update(raw)
                if not isinstance(base.get("nudged_event_ids"), list):
                    base["nudged_event_ids"] = []
                if not isinstance(base.get("follow_ups"), list):
                    base["follow_ups"] = []
        except (OSError, json.JSONDecodeError) as exc:
            logger.debug("Could not load proactive state %s: %s", self.state_path, exc)
        return base

    def _save_state_locked(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            # Keep dedup list bounded
            if len(self._state["nudged_event_ids"]) > 200:
                self._state["nudged_event_ids"] = self._state["nudged_event_ids"][-200:]
            if len(self._state["follow_ups"]) > 100:
                self._state["follow_ups"] = self._state["follow_ups"][-100:]
            tmp = self.state_path.with_name(f".{self.state_path.name}.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(self._state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, self.state_path)
        except OSError as exc:
            logger.debug("Could not save proactive state %s: %s", self.state_path, exc)

    # ------------------------------------------------------------------
    # Gate evaluation & dispatch
    # ------------------------------------------------------------------

    def _current_delivery_mode(self) -> DeliveryMode:
        ctx: dict[str, Any] = {}
        if self._gate_context_fn is not None:
            try:
                raw_ctx = self._gate_context_fn()
                if not isinstance(raw_ctx, dict):
                    raise TypeError(
                        f"gate_context_fn returned {type(raw_ctx).__name__}, expected dict"
                    )
                ctx = raw_ctx
            except Exception as exc:
                logger.warning(
                    "Proactive gate_context_fn failed (%s); failing safe to SILENT_PILL",
                    exc,
                )
                log_event("proactive_gate_error", level="WARNING", error=str(exc))
                return SILENT_PILL
        else:
            try:
                ctx = {
                    "is_muted": False,
                    "mode": "normal",
                    "dnd_active": is_dnd_active(),
                    "active_app": get_frontmost_app(),
                    "active_title": "",
                    "mic_busy": False,
                }
            except Exception as exc:
                logger.warning(
                    "Default proactive gate context failed (%s); failing safe to SILENT_PILL",
                    exc,
                )
                log_event("proactive_gate_error", level="WARNING", error=str(exc))
                return SILENT_PILL
        return evaluate_proactive_gate(
            is_muted=bool(ctx.get("is_muted", False)),
            mode=str(ctx.get("mode", "normal")),
            dnd_active=bool(ctx.get("dnd_active", False)),
            active_app=str(ctx.get("active_app", "")),
            active_title=str(ctx.get("active_title", "")),
            mic_busy=bool(ctx.get("mic_busy", False)),
        )

    def _dispatch(self, kind: str, title: str, message: str, *, force_speak: bool = False) -> Optional[ProactiveNotification]:
        delivery: DeliveryMode = SPEAK if force_speak else self._current_delivery_mode()
        if delivery == SUPPRESS:
            log_event("proactive_suppressed", kind=kind)
            return None
        note = ProactiveNotification(kind=kind, title=title, message=message, delivery=delivery)
        log_event("proactive_dispatched", kind=kind, delivery=delivery)
        if self.on_notify is not None:
            try:
                self.on_notify(note)
            except Exception as exc:
                logger.debug("Proactive notification callback failed: %s", exc)
        return note

    # ------------------------------------------------------------------
    # Calendar helper
    # ------------------------------------------------------------------

    def _get_upcoming_calendar_events(self, hours_ahead: float, now: datetime) -> list[CalendarEvent]:
        try:
            if self._calendar_fetcher is not None:
                ok, events, _ = self._calendar_fetcher(hours_ahead, now)
            else:
                ok, events, _ = fetch_upcoming_google_calendar_events(
                    hours_ahead=hours_ahead,
                    now=now,
                )
            return events if ok else []
        except Exception:
            return []

    # ------------------------------------------------------------------
    # 1. Morning Briefing
    # ------------------------------------------------------------------

    def build_morning_briefing(self, *, now: Optional[datetime] = None) -> str:
        """Compose a concise ~30-second spoken morning briefing."""
        ref_now = now or self._now()
        sections: list[str] = ["Good morning! Aaj ka quick briefing:"]

        # Weather
        try:
            w_ok, w_text = self._weather_fetcher(self.default_city)
            if w_ok and w_text:
                sections.append(w_text.strip().rstrip(".") + ".")
        except Exception:
            pass

        # Top 3 pending todos
        todos: list[str] = []
        if self.notes_timers is not None:
            todos = self.notes_timers.get_pending_todos(limit=3)
        if todos:
            sections.append(f"Top tasks: {', '.join(todos)}.")
        else:
            sections.append("Koi pending todo nahi hai.")

        # Today's alarms / reminders
        alarms: list[dict[str, Any]] = []
        if self.notes_timers is not None:
            alarms = self.notes_timers.get_upcoming_timers(within_seconds=16 * 3600)
        if alarms:
            alarm_labels = [str(a.get("label") or "Reminder") for a in alarms[:3]]
            sections.append(f"Aaj ke reminders: {', '.join(alarm_labels)}.")

        # Google Calendar upcoming events
        cal_events = self._get_upcoming_calendar_events(hours_ahead=16.0, now=ref_now)
        if cal_events:
            ev_parts: list[str] = []
            for ev in cal_events[:3]:
                when = "All day" if ev.all_day else ev.start.strftime("%I:%M %p").lstrip("0")
                ev_parts.append(f"{when} {ev.summary}")
            sections.append(f"Calendar meetings: {', '.join(ev_parts)}.")
        elif self._mcp_calendar_summary_fn is not None:
            try:
                mcp_sum = (self._mcp_calendar_summary_fn() or "").strip()
                if mcp_sum:
                    sections.append(mcp_sum)
            except Exception:
                pass

        # Important morning emails (when Gmail MCP is configured)
        if self._mcp_mail_summary_fn is not None:
            try:
                mail_sum = (self._mcp_mail_summary_fn() or "").strip()
                if mail_sum:
                    sections.append(mail_sum)
            except Exception:
                pass

        # GitHub CI Watchdog & open PR summary (when repos are configured)
        if self._mcp_github_summary_fn is not None:
            try:
                gh_sum = (self._mcp_github_summary_fn() or "").strip()
                if gh_sum:
                    sections.append(gh_sum)
            except Exception:
                pass

        # Senior SWE Mentor Revision Radar (defensive: errors never break Morning Briefing)
        if self.mentor_manager is not None:
            try:
                stats = self.mentor_manager.store.get_stats(now=ref_now)
                due_cnt = int(stats.get("due_cards", 0))
                if due_cnt > 0:
                    due_top = self.mentor_manager.store.get_due_cards(limit=1, now=ref_now)
                    top_title = (
                        str(due_top[0].get("concept_title") or due_top[0].get("concept_id") or "")
                        if due_top
                        else ""
                    )
                    focus = f" (top focus: {top_title})" if top_title else ""
                    sections.append(
                        f"Revision Radar: {due_cnt} Senior SWE card(s) due{focus} — "
                        "Telegram pe /quiz ya '5 minute revision karao' bolo."
                    )
            except Exception as exc:
                logger.debug("Morning briefing Mentor Revision Radar skipped: %s", exc)

        return " ".join(sections)

    def should_trigger_morning_briefing(self, *, now: Optional[datetime] = None) -> bool:
        """Fast non-blocking check indicating whether the daily Morning Briefing is eligible right now."""
        ref_now = now or self._now()
        today_str = ref_now.strftime("%Y-%m-%d")
        with self._lock:
            if not self.enabled or not self.morning_briefing:
                return False
            if self._morning_briefing_inflight:
                return False
            if ref_now.hour < self.morning_start_hour:
                return False
            return self._state.get("last_morning_briefing_date") != today_str

    def trigger_morning_briefing(
        self,
        *,
        force: bool = False,
        now: Optional[datetime] = None,
    ) -> Optional[ProactiveNotification]:
        """Fire the Morning Briefing once per calendar day (or immediately when `force=True`)."""
        ref_now = now or self._now()
        today_str = ref_now.strftime("%Y-%m-%d")
        with self._lock:
            if not force:
                if not self.morning_briefing:
                    return None
                if ref_now.hour < self.morning_start_hour:
                    return None
                if self._state.get("last_morning_briefing_date") == today_str:
                    return None
                if self._morning_briefing_inflight:
                    return None
                self._morning_briefing_inflight = True

        try:
            msg = self.build_morning_briefing(now=ref_now)
            note = self._dispatch(
                "morning_briefing",
                "Perla · Morning Briefing",
                msg,
                force_speak=force,
            )
            if note is not None or force:
                with self._lock:
                    self._state["last_morning_briefing_date"] = today_str
                    self._save_state_locked()
            return note
        finally:
            if not force:
                with self._lock:
                    self._morning_briefing_inflight = False

    # ------------------------------------------------------------------
    # 2. 5-Minute Pre-Meeting / Upcoming Reminder Nudge
    # ------------------------------------------------------------------

    def check_pre_meeting_nudges(self, *, now: Optional[datetime] = None) -> list[ProactiveNotification]:
        """Check local alarms + Google Calendar for events starting in ~pre_meeting_minutes."""
        ref_now = now or self._now()
        window_sec = float(self.pre_meeting_minutes) * 60.0 + 45.0
        min_sec = 20.0  # avoid duplicating the exact firing moment
        candidates: list[tuple[str, str, float]] = []

        # Local upcoming alarms/timers
        if self.notes_timers is not None:
            for item in self.notes_timers.get_upcoming_timers(within_seconds=window_sec):
                rem = float(item.get("remaining_seconds", 0.0))
                if min_sec <= rem <= window_sec:
                    candidates.append((str(item["id"]), str(item.get("label") or "Reminder"), rem))

        # Google Calendar upcoming events
        for ev in self._get_upcoming_calendar_events(hours_ahead=1.0, now=ref_now):
            if ev.all_day:
                continue
            rem = (ev.start - ref_now).total_seconds()
            if min_sec <= rem <= window_sec:
                ev_key = f"gcal:{ev.uid}:{ev.start.strftime('%Y%m%dT%H%M')}"
                candidates.append((ev_key, ev.summary, rem))

        fired: list[ProactiveNotification] = []
        for event_id, title, rem_sec in candidates:
            with self._lock:
                if event_id in self._state["nudged_event_ids"]:
                    continue
            mins = max(1, int(round(rem_sec / 60.0)))
            msg = f"Heads up: {mins} minute mein tumhara event hai — {title}."
            note = self._dispatch("pre_meeting", "Perla · Upcoming Event", msg)
            if note is not None:
                with self._lock:
                    if event_id not in self._state["nudged_event_ids"]:
                        self._state["nudged_event_ids"].append(event_id)
                        self._save_state_locked()
                fired.append(note)
        return fired

    # ------------------------------------------------------------------
    # 3. Deep-Work Break Coach
    # ------------------------------------------------------------------

    def record_user_activity(
        self,
        *,
        now: Optional[datetime] = None,
        trigger_briefing: bool = True,
    ) -> Optional[ProactiveNotification]:
        """Record active user interaction; optionally triggers first-of-day Morning Briefing when eligible."""
        ref_now = now or self._now()
        now_ts = ref_now.timestamp()
        with self._lock:
            # If user was idle > 20 min, treat as a fresh deep-work stretch
            if (now_ts - self._last_activity_epoch) > (20 * 60):
                self._session_start_epoch = now_ts
            self._last_activity_epoch = now_ts
            self._user_interacted_today = True
        if trigger_briefing and self.enabled and self.morning_briefing:
            return self.trigger_morning_briefing(force=False, now=ref_now)
        return None

    def check_break_coach(self, *, now: Optional[datetime] = None) -> Optional[ProactiveNotification]:
        """Offer one gentle break nudge after `break_interval_minutes` of active work with cooldown."""
        ref_now = now or self._now()
        now_ts = ref_now.timestamp()
        threshold_sec = float(self.break_interval_minutes) * 60.0
        idle_reset_sec = 20.0 * 60.0

        with self._lock:
            idle_sec = now_ts - self._last_activity_epoch
            if (not self._user_interacted_today) or idle_sec > idle_reset_sec:
                self._session_start_epoch = now_ts
                return None

            worked_sec = now_ts - self._session_start_epoch
            last_break = float(self._state.get("last_break_nudge_epoch", 0.0) or 0.0)
            since_last_break = now_ts - last_break if last_break > 0 else threshold_sec + 1.0
            if worked_sec < threshold_sec or since_last_break < threshold_sec:
                return None

        mins = int(round(worked_sec / 60.0))
        msg = (
            f"{mins} minute se lagatar kaam chal raha hai — "
            "ek chhota 2 minute ka paani aur eyes-rest break le lo."
        )
        note = self._dispatch("break_coach", "Perla · Break Coach", msg)
        if note is not None:
            with self._lock:
                self._state["last_break_nudge_epoch"] = now_ts
                self._session_start_epoch = now_ts
                self._save_state_locked()
        return note

    # ------------------------------------------------------------------
    # 4. Persistent Follow-Up Memory
    # ------------------------------------------------------------------

    def add_follow_up(
        self,
        task: str,
        *,
        period: str = "later",
        due_at: Optional[datetime] = None,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """Persist a follow-up reminder in `proactive_state.json`."""
        ref_now = now or self._now()
        clean_task = re.sub(r"\s+", " ", (task or "")).strip(" .,!?")
        if due_at is None:
            if period == "evening":
                target = ref_now.replace(hour=18, minute=0, second=0, microsecond=0)
                if target <= ref_now + timedelta(minutes=5):
                    target = target + timedelta(days=1)
            elif period == "night":
                target = ref_now.replace(hour=21, minute=0, second=0, microsecond=0)
                if target <= ref_now + timedelta(minutes=5):
                    target = target + timedelta(days=1)
            elif period == "morning":
                target = ref_now.replace(hour=9, minute=0, second=0, microsecond=0)
                if target <= ref_now + timedelta(minutes=5):
                    target = target + timedelta(days=1)
            else:
                target = ref_now + timedelta(hours=2)
        else:
            target = due_at if due_at.tzinfo is not None else due_at.replace(tzinfo=ref_now.tzinfo)

        entry = {
            "id": f"fu-{uuid.uuid4().hex[:8]}",
            "text": clean_task,
            "period": period,
            "due_epoch": round(target.timestamp(), 1),
            "due_iso": target.isoformat(timespec="minutes"),
            "delivered": False,
        }
        with self._lock:
            self._state["follow_ups"].append(entry)
            self._save_state_locked()
        return entry

    def pending_follow_ups(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(f) for f in self._state["follow_ups"] if not f.get("delivered")]

    def check_follow_ups(self, *, now: Optional[datetime] = None) -> list[ProactiveNotification]:
        """Deliver any due follow-ups cleanly once."""
        ref_now = now or self._now()
        now_ts = ref_now.timestamp()
        due_items: list[dict[str, Any]] = []
        with self._lock:
            for item in self._state["follow_ups"]:
                if not item.get("delivered") and float(item.get("due_epoch", 0.0)) <= now_ts:
                    due_items.append(dict(item))

        fired: list[ProactiveNotification] = []
        for item in due_items:
            msg = f"Follow-up reminder: {item['text']}."
            note = self._dispatch("follow_up", "Perla · Follow-Up", msg)
            if note is not None:
                with self._lock:
                    for raw in self._state["follow_ups"]:
                        if raw.get("id") == item["id"]:
                            raw["delivered"] = True
                            break
                    self._save_state_locked()
                fired.append(note)
        return fired

    # ------------------------------------------------------------------
    # Voice Command Routing
    # ------------------------------------------------------------------

    def handle_voice_command(self, text: str, *, now: Optional[datetime] = None) -> ProactiveVoiceResult:
        """Handle Morning Briefing and Follow-Up voice commands locally (~1ms)."""
        cleaned = (text or "").strip().strip(" .,!?-—")
        if not cleaned:
            return ProactiveVoiceResult(matched=False)

        if _MORNING_BRIEFING_RE.match(cleaned):
            ref_now = now or self._now()
            msg = self.build_morning_briefing(now=ref_now)
            with self._lock:
                self._state["last_morning_briefing_date"] = ref_now.strftime("%Y-%m-%d")
                self._save_state_locked()
            return ProactiveVoiceResult(
                matched=True,
                action="morning_briefing",
                title="Perla · Morning Briefing",
                message=msg,
                speak=True,
            )

        # Skip utterances with explicit numeric clock/duration (let NotesAndTimersManager handle those)
        if not _EXPLICIT_TIME_HINT_RE.search(cleaned):
            for period, pat in _FOLLOWUP_PATTERNS:
                m = pat.match(cleaned)
                if m:
                    task = (m.group("task") or "").strip(" .,!?")
                    if not task:
                        return ProactiveVoiceResult(matched=False)
                    entry = self.add_follow_up(task, period=period, now=now)
                    due_dt = datetime.fromtimestamp(float(entry["due_epoch"])).astimezone()
                    when_str = due_dt.strftime("%I:%M %p").lstrip("0")
                    return ProactiveVoiceResult(
                        matched=True,
                        action="follow_up",
                        title="Perla · Follow-Up Saved",
                        message=f"Done! Main {when_str} par yaad dila dungi: {task}.",
                        speak=True,
                    )

        return ProactiveVoiceResult(matched=False)

    # ------------------------------------------------------------------
    # 5. Personal Recurring Automations
    # ------------------------------------------------------------------

    def check_personal_automations(self, *, now: Optional[datetime] = None) -> list[ProactiveNotification]:
        """Evaluate due personal automations and route to Telegram and/or voice (respecting gates)."""
        if self.automations is None:
            return []
        ref_now = now or self._now()
        due_rules = self.automations.check_due(now_dt=ref_now)
        emitted: list[ProactiveNotification] = []
        for rule in due_rules:
            output = self.automations.execute_rule(
                rule,
                default_city=self.default_city,
                notes_timers=self.notes_timers,
                weather_fetcher=self._weather_fetcher,
                calendar_fetcher=self._calendar_fetcher,
                brain=self._brain,
                now=ref_now,
            )
            title = f"Perla · {rule.name}"
            if rule.channel in ("telegram", "both") and self._on_telegram_push is not None:
                try:
                    pushed = bool(self._on_telegram_push(output))
                    log_event(
                        "automation_telegram_pushed",
                        rule_id=rule.id,
                        action_kind=rule.action_kind,
                        pushed=pushed,
                    )
                except Exception as exc:
                    logger.debug("Automation Telegram push failed: %s", exc)
            if rule.channel in ("voice", "both"):
                note = self._dispatch("automation", title, output)
                if note is not None:
                    emitted.append(note)
            elif rule.channel == "telegram":
                emitted.append(
                    ProactiveNotification(
                        kind="automation",
                        title=title,
                        message=output,
                        delivery=SILENT_PILL,
                    )
                )
        return emitted

    # ------------------------------------------------------------------
    # 6. Local Event Triggers (Shell Hook, Low Battery, EOD Git)
    # ------------------------------------------------------------------

    def check_event_triggers(
        self,
        *,
        now: Optional[datetime] = None,
        shell_events: Optional[list[Any]] = None,
    ) -> list[ProactiveNotification]:
        """Evaluate local terminal/battery/git event triggers gated by proactive respect rules."""
        if self.event_triggers is None:
            return []
        ref_now = now or self._now()
        alerts: list[TriggerAlert] = []
        if self.shell_watcher is not None or shell_events is not None:
            try:
                alerts.extend(
                    self.event_triggers.check_shell_events(
                        self.shell_watcher,
                        events=shell_events,
                    )
                )
            except Exception as exc:
                logger.debug("Shell event trigger check skipped: %s", exc)
        try:
            bat_alert = self.event_triggers.check_low_battery()
            if bat_alert is not None:
                alerts.append(bat_alert)
        except Exception as exc:
            logger.debug("Low battery check skipped: %s", exc)
        try:
            repos: list[Path | str] = list(self._watched_repos)
            for discovered in self.event_triggers.discovered_repos():
                if discovered not in repos:
                    repos.append(discovered)
            if repos:
                alerts.extend(self.event_triggers.check_eod_uncommitted_git(repos, now=ref_now))
        except Exception as exc:
            logger.debug("EOD git check skipped: %s", exc)

        emitted: list[ProactiveNotification] = []
        eod_alerts_present = False
        eod_delivered = False
        for alert in alerts:
            if alert.kind == "on_eod_uncommitted_git":
                eod_alerts_present = True
            tg_delivered = False
            # Deliver Telegram alert even when laptop Perla is muted (matches check_personal_automations)
            if self._on_telegram_alert is not None:
                try:
                    tg_delivered = bool(self._on_telegram_alert(alert))
                except Exception as exc:
                    logger.debug("Event trigger Telegram alert failed: %s", exc)
            note = self._dispatch(alert.kind, alert.title, alert.message)
            if note is not None:
                emitted.append(note)
            if alert.kind == "on_eod_uncommitted_git" and (note is not None or tg_delivered):
                eod_delivered = True

        # Only keep today's EOD git check stamped if at least one channel delivered it
        if eod_alerts_present and not eod_delivered and hasattr(self.event_triggers, "clear_eod_git_check_date"):
            self.event_triggers.clear_eod_git_check_date(ref_now.strftime("%Y-%m-%d"))
        return emitted

    # ------------------------------------------------------------------
    # 7. Senior SWE Mentor Schedules (Daily Quiz, Weekly Radar & Friction Bridge)
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_hhmm(raw: str, default: tuple[int, int] = (9, 30)) -> tuple[int, int]:
        m = re.match(r"^\s*(\d{1,2})\s*:\s*(\d{2})\s*$", str(raw or ""))
        if not m:
            return default
        hr = int(m.group(1))
        mn = int(m.group(2))
        if 0 <= hr <= 23 and 0 <= mn <= 59:
            return (hr, mn)
        return default

    def _deliver_mentor_telegram(
        self,
        text: str,
        reply_markup: Optional[dict[str, Any]] = None,
    ) -> bool:
        if self._on_mentor_telegram_push is not None:
            try:
                return bool(self._on_mentor_telegram_push(text, reply_markup))
            except TypeError:
                return bool(self._on_mentor_telegram_push(text))  # type: ignore[call-arg]
            except Exception as exc:
                logger.debug("Mentor Telegram push failed: %s", exc)
                return False
        if self._on_telegram_push is not None:
            try:
                return bool(self._on_telegram_push(text))
            except Exception as exc:
                logger.debug("Mentor fallback Telegram push failed: %s", exc)
                return False
        return False

    def check_mentor_schedules(
        self,
        *,
        now: Optional[datetime] = None,
        shell_events: Optional[list[Any]] = None,
    ) -> list[ProactiveNotification]:
        """Run Daily 60s Telegram Micro-Quiz, Weekly Weakness Radar (+Vault Sync), and Work-Friction Bridge."""
        if self.mentor_manager is None:
            return []
        ref_now = now or self._now()
        emitted: list[ProactiveNotification] = []

        # 7a. Daily 60s Telegram Micro-Quiz (once per calendar day at/after daily_quiz_time when due > 0)
        try:
            quiz_h, quiz_m = self._parse_hhmm(self.mentor_daily_quiz_time, (9, 30))
            today_str = ref_now.strftime("%Y-%m-%d")
            past_quiz_time = (ref_now.hour, ref_now.minute) >= (quiz_h, quiz_m)
            with self._lock:
                already_sent_quiz = self._state.get("last_mentor_daily_quiz_date") == today_str
            if past_quiz_time and not already_sent_quiz:
                due_cards = self.mentor_manager.store.get_due_cards(limit=1, now=ref_now)
                if due_cards:
                    card = due_cards[0]
                    quiz_markup: Optional[dict[str, Any]] = None
                    if self.mentor_broker is not None:
                        from perla.mentor.telegram_quiz import (
                            TelegramQuizSession,
                            build_quiz_card_message,
                        )

                        eff_chat_id = self.mentor_telegram_chat_id or "default"
                        tok = (
                            self.mentor_quiz_session.start_card(eff_chat_id, card).quiz_token
                            if self.mentor_quiz_session is not None
                            else TelegramQuizSession.new_quiz_token()
                        )
                        quiz_text, quiz_markup = build_quiz_card_message(
                            card,
                            self.mentor_manager,
                            self.mentor_broker,
                            quiz_token=tok,
                        )
                    else:
                        title = card.get("concept_title") or card.get("concept_id")
                        quiz_text = (
                            f"🧠 Daily 60s Senior SWE Micro-Quiz — {title}\n"
                            f"❓ {card['prompt']}\n"
                            "Telegram pe `/quiz` bhej ke interactive buttons ke saath practice karo!"
                        )
                    pushed = self._deliver_mentor_telegram(quiz_text, quiz_markup)
                    if pushed or (self._on_mentor_telegram_push is None and self._on_telegram_push is None):
                        with self._lock:
                            self._state["last_mentor_daily_quiz_date"] = today_str
                            self._save_state_locked()
                        emitted.append(
                            ProactiveNotification(
                                kind="mentor_daily_quiz",
                                title="Perla · Daily Micro-Quiz",
                                message=quiz_text,
                                delivery=SILENT_PILL,
                            )
                        )
        except Exception as exc:
            logger.debug("Mentor daily quiz check skipped: %s", exc)

        # 7b. Weekly Weakness Radar + Obsidian Vault Sync (tracked independently so vault sync never burns Telegram push!)
        try:
            day_map = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
            target_wd = day_map.get(self.mentor_weekly_report_day, 6)
            iso_yr, iso_wk, _ = ref_now.isocalendar()
            week_key = f"{iso_yr}-W{iso_wk:02d}"
            with self._lock:
                already_sent_weekly = self._state.get("last_mentor_weekly_radar_week") == week_key
                already_synced_vault = self._state.get("last_mentor_weekly_vault_sync_week") == week_key
            if (
                ref_now.weekday() == target_wd
                and ref_now.hour >= self.mentor_weekly_report_hour
            ):
                vault_synced_this_tick = False
                if self.mentor_vault_sync is not None and not already_synced_vault:
                    try:
                        self.mentor_vault_sync.sync_all(now=ref_now)
                        vault_synced_this_tick = True
                        with self._lock:
                            self._state["last_mentor_weekly_vault_sync_week"] = week_key
                            self._save_state_locked()
                    except Exception as exc:
                        logger.debug("Weekly radar vault sync skipped: %s", exc)

                if not already_sent_weekly:
                    from perla.mentor.telegram_quiz import format_weakness_radar_message

                    radar_text = format_weakness_radar_message(
                        self.mentor_manager,
                        now=ref_now,
                        header="📊 Weekly Senior SWE Weakness Radar (5 YoE)",
                    )
                    if vault_synced_this_tick or already_synced_vault:
                        radar_text = f"{radar_text}\n🗂 Obsidian vault synced."
                    has_tg = self._on_mentor_telegram_push is not None or self._on_telegram_push is not None
                    pushed = self._deliver_mentor_telegram(radar_text, None) if has_tg else False
                    if pushed or not has_tg:
                        with self._lock:
                            self._state["last_mentor_weekly_radar_week"] = week_key
                            self._save_state_locked()
                        emitted.append(
                            ProactiveNotification(
                                kind="mentor_weekly_radar",
                                title="Perla · Weekly Weakness Radar",
                                message=radar_text,
                                delivery=SILENT_PILL,
                            )
                        )
        except Exception as exc:
            logger.debug("Mentor weekly radar check skipped: %s", exc)

        # 7c. Passive Work-Friction Bridge (V4-4 Shell Hook -> >=3 hits consent card; mark prompted ONLY on delivery ack!)
        if self.mentor_passive_friction_enabled and self.friction_watcher is not None:
            try:
                events = (
                    list(shell_events)
                    if shell_events is not None
                    else (
                        self.shell_watcher.poll_new_events()
                        if self.shell_watcher is not None
                        else []
                    )
                )
                failed_events: list[Any] = []
                for ev in events:
                    raw_ec = getattr(ev, "exit_code", None)
                    if raw_ec is None or isinstance(raw_ec, bool):
                        continue
                    try:
                        if int(raw_ec) != 0:
                            failed_events.append(ev)
                    except (TypeError, ValueError):
                        continue
                if failed_events:
                    suggestions = self.friction_watcher.observe_events(failed_events, now=ref_now)
                    for sug in suggestions:
                        sug_markup: Optional[dict[str, Any]] = None
                        if self.mentor_broker is not None:
                            from perla.mentor.friction_watcher import build_friction_suggestion_card

                            sug_text, sug_markup = build_friction_suggestion_card(
                                sug,
                                self.mentor_broker,
                            )
                        else:
                            sug_text = (
                                f"🧩 Work-Friction Pattern: '{sug.concept_title}' hit {sug.hit_count}x "
                                f"({sug.summary})."
                            )
                        delivered = self._deliver_mentor_telegram(sug_text, sug_markup)
                        if delivered and hasattr(self.mentor_manager.store, "mark_friction_prompted"):
                            self.mentor_manager.store.mark_friction_prompted(sug.suggestion_id)
                        emitted.append(
                            ProactiveNotification(
                                kind="mentor_friction_suggestion",
                                title="Perla · Work-Friction Suggestion",
                                message=sug_text,
                                delivery=SILENT_PILL,
                            )
                        )
            except Exception as exc:
                logger.debug("Mentor passive friction check skipped: %s", exc)

        return emitted

    # ------------------------------------------------------------------
    # Tick & Background Daemon Lifecycle
    # ------------------------------------------------------------------

    def tick(self, *, now: Optional[datetime] = None) -> list[ProactiveNotification]:
        """Run one proactive check cycle (safe to call directly in tests)."""
        if not self.enabled:
            return []
        ref_now = now or self._now()
        emitted: list[ProactiveNotification] = []
        emitted.extend(self.check_pre_meeting_nudges(now=ref_now))
        emitted.extend(self.check_follow_ups(now=ref_now))
        emitted.extend(self.check_personal_automations(now=ref_now))

        # Poll shell events ONCE so both LocalEventTriggerBus and WorkFrictionWatcher receive them
        polled_shell_events: Optional[list[Any]] = None
        if self.shell_watcher is not None and (
            self.event_triggers is not None
            or (self.mentor_manager is not None and self.mentor_passive_friction_enabled and self.friction_watcher is not None)
        ):
            try:
                polled_shell_events = self.shell_watcher.poll_new_events()
            except Exception as exc:
                logger.debug("Shared shell watcher poll skipped: %s", exc)
                polled_shell_events = []

        emitted.extend(self.check_event_triggers(now=ref_now, shell_events=polled_shell_events))
        emitted.extend(self.check_mentor_schedules(now=ref_now, shell_events=polled_shell_events))
        brk = self.check_break_coach(now=ref_now)
        if brk is not None:
            emitted.append(brk)
        if self._on_tick is not None:
            try:
                self._on_tick()
            except Exception as exc:
                logger.debug("ProactiveScheduler on_tick hook error: %s", exc)
        return emitted

    def _loop(self) -> None:
        while not self._stop_event.wait(timeout=self.tick_seconds):
            try:
                self.tick()
            except Exception as exc:
                logger.debug("ProactiveScheduler tick error: %s", exc)

    def start(self) -> None:
        """Start the lightweight background scheduler daemon thread (idempotent)."""
        if not self.enabled:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop,
                name="perla-proactive",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the background scheduler thread cleanly."""
        self._stop_event.set()
        with self._lock:
            t = self._thread
            self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()
