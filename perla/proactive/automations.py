"""Personal natural-language recurring automations for Perla (voice + Telegram).

Persists user-defined daily/weekly automations atomically in ``~/.perla/automations.json``
(``0600`` perms), enforces ``check_remote_safety()`` against shell/destructive/power commands,
and evaluates due rules once per calendar day within a 2-minute firing window.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from perla.actions.calendar_sync import CalendarEvent, fetch_upcoming_google_calendar_events
from perla.actions.commands import fetch_weather
from perla.utils.logging_manager import log_event, redact_secrets
from perla.utils.notes_timers import NotesAndTimersManager

logger = logging.getLogger(__name__)

DEFAULT_AUTOMATIONS_PATH = Path.home() / ".perla" / "automations.json"

VALID_SCHEDULE_KINDS: frozenset[str] = frozenset({"daily", "weekly"})
VALID_CHANNELS: frozenset[str] = frozenset({"telegram", "voice", "both"})
VALID_ACTION_KINDS: frozenset[str] = frozenset(
    {"digest", "weather", "todos", "calendar", "reminder", "prompt"}
)

WEEKDAY_NAMES: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

_WEEKDAY_MAP: dict[str, int] = {
    "monday": 0,
    "mondays": 0,
    "mon": 0,
    "somwar": 0,
    "somvaar": 0,
    "tuesday": 1,
    "tuesdays": 1,
    "tue": 1,
    "tues": 1,
    "mangalwar": 1,
    "mangalvaar": 1,
    "wednesday": 2,
    "wednesdays": 2,
    "wed": 2,
    "budhwar": 2,
    "budhvaar": 2,
    "thursday": 3,
    "thursdays": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "guruwar": 3,
    "guruvaar": 3,
    "friday": 4,
    "fridays": 4,
    "fri": 4,
    "shukrawar": 4,
    "shukravaar": 4,
    "saturday": 5,
    "saturdays": 5,
    "sat": 5,
    "shaniwar": 5,
    "shanivaar": 5,
    "sunday": 6,
    "sundays": 6,
    "sun": 6,
    "raviwar": 6,
    "ravivaar": 6,
}

_LIST_AUTOMATIONS_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"(?:mere|meri|my|all)?\s*(?:scheduled\s+|personal\s+)?automations?"
    r"(?:\s+(?:batao|bata\s+do|dikhao|list(?:\s+karo)?|kya\s+hai|show(?:\s+karo)?))?"
    r"|(?:list|show)\s+(?:all\s+|my\s+)?(?:scheduled\s+|personal\s+)?automations?"
    r")$",
    re.IGNORECASE,
)

_DELETE_AUTOMATION_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"(?:delete|remove|cancel)\s+automation\s*#?(\d+)"
    r"|automation\s*#?(\d+)\s+(?:delete|remove|cancel|hatao|hata\s+do)(?:\s+karo|\s+kar\s+do)?"
    r")$",
    re.IGNORECASE,
)

_PAUSE_AUTOMATION_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"(?:pause|disable|stop)\s+automation\s*#?(\d+)"
    r"|automation\s*#?(\d+)\s+(?:pause|disable|band|off)(?:\s+karo|\s+kar\s+do)?"
    r")$",
    re.IGNORECASE,
)

_RESUME_AUTOMATION_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"(?:resume|enable|unpause|start)\s+automation\s*#?(\d+)"
    r"|automation\s*#?(\d+)\s+(?:resume|enable|chalu|on)(?:\s+karo|\s+kar\s+do)?"
    r")$",
    re.IGNORECASE,
)

_DAILY_SCHEDULE_RE = re.compile(
    r"\b(?:har\s+roz|har\s+din|rozana|rojana|daily|every\s+day|everyday|each\s+day)\b",
    re.IGNORECASE,
)

_WEEKDAY_ALT = "|".join(sorted(_WEEKDAY_MAP.keys(), key=len, reverse=True))
_WEEKLY_SCHEDULE_RE = re.compile(
    rf"\b(?:(?:har|every|each)\s+(?P<day1>{_WEEKDAY_ALT})|(?:on\s+)?(?P<day2>(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)s))\b",
    re.IGNORECASE,
)

# Time patterns (ordered from most specific to general)
_TIME_AMP_RE = re.compile(
    r"\b(?:at\s+)?(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ampm>a\.?m\.?|p\.?m\.?)\b",
    re.IGNORECASE,
)
_TIME_HINGLISH_BAJE_RE = re.compile(
    r"\b(?:(?P<period>subah|morning|sha+m|evening|dopahar|afternoon|ra+t|night)\s+)?"
    r"(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*baje\b",
    re.IGNORECASE,
)
_TIME_24H_RE = re.compile(
    r"\b(?:at\s+)?(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)\b",
    re.IGNORECASE,
)
_TIME_AT_HOUR_RE = re.compile(
    r"\b(?:at\s+|(?P<period>subah|morning|sha+m|evening|dopahar|afternoon|ra+t|night)\s+)(?P<h>\d{1,2})\b",
    re.IGNORECASE,
)

_CHANNEL_BOTH_RE = re.compile(
    r"\b(?:on\s+both|both\s+channels?|voice\s+(?:and|aur)\s+telegram|telegram\s+(?:and|aur)\s+voice)\b",
    re.IGNORECASE,
)
_CHANNEL_TELEGRAM_RE = re.compile(
    r"\b(?:(?:on|via|to|in)\s+telegram|telegram\s+(?:par|pe|mein|me)|telegram)\b",
    re.IGNORECASE,
)
_CHANNEL_VOICE_RE = re.compile(
    r"\b(?:on\s+voice|via\s+voice|bol\s+kar|laptop\s+(?:par|pe)|desktop\s+(?:par|pe))\b",
    re.IGNORECASE,
)

_REMINDER_HINT_RE = re.compile(
    r"\b(?:yaad\s+dila(?:na|do|dena)?|remind(?:\s+me)?|reminder)\b",
    re.IGNORECASE,
)
_BRIEFING_HINT_RE = re.compile(
    r"\b(?:morning\s+briefing|daily\s+briefing|briefing|digest)\b",
    re.IGNORECASE,
)
_WEATHER_HINT_RE = re.compile(r"\b(?:weather|mausam)\b", re.IGNORECASE)
_TODOS_HINT_RE = re.compile(r"\b(?:todos?|to-dos?|tasks?|kaam)\b", re.IGNORECASE)
_CALENDAR_HINT_RE = re.compile(r"\b(?:calendar|meetings?|events?|schedule)\b", re.IGNORECASE)


def _chmod_private(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _check_automation_safety(text: str) -> tuple[bool, str]:
    """Validate an automation text against Telegram's strict Remote SafetyGate."""
    from perla.bridge.telegram import check_remote_safety

    return check_remote_safety(text)


@dataclass
class AutomationRule:
    """Single persisted recurring daily or weekly automation rule."""

    id: int
    name: str
    schedule_kind: str  # "daily" | "weekly"
    hour: int
    minute: int
    weekday: Optional[int]  # 0=Mon..6=Sun or None for daily
    channel: str  # "telegram" | "voice" | "both"
    action_kind: str  # "digest" | "weather" | "todos" | "calendar" | "reminder" | "prompt"
    query: str = ""
    enabled: bool = True
    last_run_date: str = ""
    created_at: str = ""

    def schedule_label(self) -> str:
        hhmm = f"{int(self.hour):02d}:{int(self.minute):02d}"
        if self.schedule_kind == "weekly" and self.weekday is not None and 0 <= self.weekday <= 6:
            return f"Every {WEEKDAY_NAMES[self.weekday]} {hhmm}"
        return f"Daily {hhmm}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["schedule_label"] = self.schedule_label()
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Optional["AutomationRule"]:
        try:
            rule_id = int(raw.get("id", 0))
            if rule_id <= 0:
                return None
            schedule_kind = str(raw.get("schedule_kind") or "daily").strip().lower()
            if schedule_kind not in VALID_SCHEDULE_KINDS:
                schedule_kind = "daily"
            hour = max(0, min(23, int(raw.get("hour", 9))))
            minute = max(0, min(59, int(raw.get("minute", 0))))
            raw_wd = raw.get("weekday")
            weekday: Optional[int] = None
            if schedule_kind == "weekly" and raw_wd is not None:
                weekday = max(0, min(6, int(raw_wd)))
            channel = str(raw.get("channel") or "voice").strip().lower()
            if channel not in VALID_CHANNELS:
                channel = "voice"
            action_kind = str(raw.get("action_kind") or "reminder").strip().lower()
            if action_kind not in VALID_ACTION_KINDS:
                action_kind = "reminder"
            name = str(raw.get("name") or f"Automation #{rule_id}").strip()[:120]
            query = str(raw.get("query") or "").strip()[:500]
            enabled = bool(raw.get("enabled", True))
            last_run_date = str(raw.get("last_run_date") or "").strip()
            created_at = str(raw.get("created_at") or "").strip()
            return cls(
                id=rule_id,
                name=name,
                schedule_kind=schedule_kind,
                hour=hour,
                minute=minute,
                weekday=weekday,
                channel=channel,
                action_kind=action_kind,
                query=query,
                enabled=enabled,
                last_run_date=last_run_date,
                created_at=created_at,
            )
        except (TypeError, ValueError):
            return None


@dataclass
class AutomationCommandResult:
    """Result of handling a natural-language automation command."""

    matched: bool
    action: str = ""
    title: str = ""
    message: str = ""
    speak: bool = True
    rule: Optional[AutomationRule] = None


def _adjust_hour_for_period(hour: int, period: str) -> int:
    p = (period or "").strip().lower()
    if p in ("subah", "morning", "am", "a.m.", "a.m"):
        return 0 if hour == 12 else hour
    if p.startswith(("sha", "even", "dopah", "after", "pm", "p.m")):
        return hour + 12 if 1 <= hour <= 11 else hour
    if p.startswith(("ra", "night")):
        if hour == 12:
            return 0
        return hour + 12 if 1 <= hour <= 11 else hour
    return hour


def _extract_time(text: str) -> tuple[int, int, Optional[re.Match[str]]]:
    """Extract `(hour, minute, match)` from English/Hinglish text."""
    m = _TIME_AMP_RE.search(text)
    if m:
        h = int(m.group("h"))
        mi = int(m.group("m") or 0)
        if 1 <= h <= 12 and 0 <= mi <= 59:
            return (_adjust_hour_for_period(h, m.group("ampm")), mi, m)

    m = _TIME_HINGLISH_BAJE_RE.search(text)
    if m:
        h = int(m.group("h"))
        mi = int(m.group("m") or 0)
        period = m.group("period") or ""
        if not period:
            low = text.lower()
            if re.search(r"\b(?:subah|morning)\b", low):
                period = "subah"
            elif re.search(r"\b(?:sha+m|evening)\b", low):
                period = "shaam"
            elif re.search(r"\b(?:ra+t|night)\b", low):
                period = "raat"
            elif re.search(r"\b(?:dopahar|afternoon)\b", low):
                period = "dopahar"
        if 0 <= h <= 23 and 0 <= mi <= 59:
            return (_adjust_hour_for_period(h, period) if h <= 12 else h, mi, m)

    m = _TIME_24H_RE.search(text)
    if m:
        h = int(m.group("h"))
        mi = int(m.group("m"))
        if 0 <= h <= 23 and 0 <= mi <= 59:
            return (h, mi, m)

    m = _TIME_AT_HOUR_RE.search(text)
    if m:
        h = int(m.group("h"))
        period = m.group("period") or ""
        if 0 <= h <= 23:
            return (_adjust_hour_for_period(h, period) if h <= 12 else h, 0, m)

    low = text.lower()
    if re.search(r"\b(?:sha+m|evening)\b", low):
        return (18, 0, None)
    if re.search(r"\b(?:ra+t|night)\b", low):
        return (21, 0, None)
    return (9, 0, None)


def _strip_boilerplate_for_payload(text: str) -> str:
    """Remove schedule, time, channel, and delivery boilerplate to isolate the core task/query."""
    cleaned = _DAILY_SCHEDULE_RE.sub(" ", text)
    cleaned = _WEEKLY_SCHEDULE_RE.sub(" ", cleaned)
    for pat in (_TIME_AMP_RE, _TIME_HINGLISH_BAJE_RE, _TIME_24H_RE, _TIME_AT_HOUR_RE):
        cleaned = pat.sub(" ", cleaned)
    cleaned = _CHANNEL_BOTH_RE.sub(" ", cleaned)
    cleaned = _CHANNEL_TELEGRAM_RE.sub(" ", cleaned)
    cleaned = _CHANNEL_VOICE_RE.sub(" ", cleaned)
    cleaned = re.sub(
        r"\b(?:subah|morning|sha+m|evening|dopahar|afternoon|ra+t|night|ko|pe|par)\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b(?:please|perla|mujhe|mere|meri|my|send(?:\s+me)?|bhej(?:\s+dena|\s+do|na)?|"
        r"bata(?:\s+dena|\s+do|na|o)?|yaad\s+dila(?:na|do|dena)?|remind(?:\s+me)?(?:\s+to|\s+about)?|"
        r"kar\s+dena|kar\s+do|karo|dena|bol\s+dena|sunana|ki|that|about|for)\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:!?-")
    return cleaned


_AUTOMATION_DELIVERY_VERB_RE = re.compile(
    r"\b(?:remind|yaad\s+dila(?:na|do|dena)?|bhej(?:o|\s+do|\s+dena)?|"
    r"send|schedule|automate|briefing|bata\s+dena)\b",
    re.IGNORECASE,
)
_INTERROGATIVE_START_RE = re.compile(
    r"^(?:what|why|how|who|where|when|explain|define|is|are|do|does|can|could|should)\b",
    re.IGNORECASE,
)


def _isolate_automation_brain(brain: Optional[Any]) -> Optional[Any]:
    """Restrict scheduled automation brain strictly to REMOTE_SAFE_BRAIN_TOOLS."""
    if brain is None:
        return None
    from perla.bridge.telegram import _isolate_remote_brain

    return _isolate_remote_brain(brain)


def _parse_create_automation(text: str, *, source: str = "voice") -> Optional[dict[str, Any]]:
    """Parse a recurring English/Hinglish automation creation request into structured fields."""
    clean = (text or "").strip().strip(" .,!?")
    if not clean:
        return None

    schedule_kind: Optional[str] = None
    weekday: Optional[int] = None

    m_weekly = _WEEKLY_SCHEDULE_RE.search(clean)
    if m_weekly:
        day_token = (m_weekly.group("day1") or m_weekly.group("day2") or "").strip().lower()
        if day_token in _WEEKDAY_MAP:
            schedule_kind = "weekly"
            weekday = _WEEKDAY_MAP[day_token]
    elif _DAILY_SCHEDULE_RE.search(clean):
        schedule_kind = "daily"
        weekday = None

    if schedule_kind is None:
        return None

    hour, minute, time_match = _extract_time(clean)
    time_found = time_match is not None
    has_delivery_verb = bool(_AUTOMATION_DELIVERY_VERB_RE.search(clean))
    if not time_found and not has_delivery_verb:
        return None
    if _INTERROGATIVE_START_RE.match(clean) and not (time_found and has_delivery_verb):
        return None

    # Detect delivery channel
    if _CHANNEL_BOTH_RE.search(clean):
        channel = "both"
    elif _CHANNEL_TELEGRAM_RE.search(clean):
        channel = "telegram"
    elif _CHANNEL_VOICE_RE.search(clean):
        channel = "voice"
    else:
        channel = "telegram" if source == "telegram" else "voice"

    has_briefing = bool(_BRIEFING_HINT_RE.search(clean))
    has_weather = bool(_WEATHER_HINT_RE.search(clean))
    has_todos = bool(_TODOS_HINT_RE.search(clean))
    has_calendar = bool(_CALENDAR_HINT_RE.search(clean))
    has_reminder = bool(_REMINDER_HINT_RE.search(clean))

    digest_parts: list[str] = []
    if has_weather:
        digest_parts.append("weather")
    if has_todos:
        digest_parts.append("todos")
    if has_calendar:
        digest_parts.append("calendar")

    payload = _strip_boilerplate_for_payload(clean)

    if has_briefing or len(digest_parts) >= 2:
        action_kind = "digest"
        query = ",".join(digest_parts) if digest_parts else "weather,todos,calendar"
        name = "Morning Briefing" if has_briefing else (" + ".join(p.title() for p in digest_parts) + " Digest")
    elif has_weather and not has_reminder:
        action_kind = "weather"
        # Optional city extraction
        city = re.sub(r"\b(?:weather|mausam|ka|in|of|for)\b", " ", payload, flags=re.IGNORECASE)
        city = re.sub(r"\s+", " ", city).strip(" ,.;:!?-")
        query = city
        name = f"Weather ({city})" if city else "Weather Update"
    elif has_todos and not has_reminder:
        action_kind = "todos"
        query = ""
        name = "Pending Todos"
    elif has_calendar and not has_reminder:
        action_kind = "calendar"
        query = ""
        name = "Calendar Schedule"
    elif has_reminder:
        action_kind = "reminder"
        query = payload or "Scheduled reminder"
        name = query[:60].capitalize()
    else:
        if not payload:
            return None
        action_kind = "prompt"
        query = payload
        name = payload[:60].capitalize()

    return {
        "name": name,
        "schedule_kind": schedule_kind,
        "hour": hour,
        "minute": minute,
        "weekday": weekday,
        "channel": channel,
        "action_kind": action_kind,
        "query": query,
    }


_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.RLock] = {}


def _get_path_lock(path: Path) -> threading.RLock:
    """Return a canonical per-path RLock so all managers sharing an automations file serialize cleanly."""
    try:
        key = path.expanduser().resolve(strict=False)
    except OSError:
        key = path.expanduser()
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock


class PersonalAutomationManager:
    """Manages persistent recurring daily/weekly automations for Voice and Telegram."""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self._explicit_path = Path(path).expanduser() if path is not None else None
        self._rules: list[AutomationRule] = []
        self._last_mtime_ns: int = -1
        with self._lock:
            self._load_locked(force=True)

    @property
    def _lock(self) -> threading.RLock:
        return _get_path_lock(self.path)

    @property
    def path(self) -> Path:
        return self._explicit_path if self._explicit_path is not None else DEFAULT_AUTOMATIONS_PATH

    def _stat_mtime_ns(self) -> int:
        try:
            return self.path.stat().st_mtime_ns
        except OSError:
            return -1

    def _load_locked(self, *, force: bool = False) -> None:
        mtime = self._stat_mtime_ns()
        if not force and mtime == self._last_mtime_ns:
            return
        self._last_mtime_ns = mtime
        if mtime < 0 or not self.path.is_file():
            self._rules = []
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            items = raw.get("automations") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            loaded: list[AutomationRule] = []
            if isinstance(items, list):
                for entry in items:
                    if isinstance(entry, dict):
                        rule = AutomationRule.from_dict(entry)
                        if rule is not None:
                            loaded.append(rule)
            self._rules = loaded
        except (OSError, json.JSONDecodeError) as exc:
            logger.debug("Could not load automations %s: %s", self.path, exc)
            self._rules = []

    def _save_locked(self) -> None:
        target = self.path
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "automations": [asdict(r) for r in self._rules],
        }
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _chmod_private(tmp)
        os.replace(tmp, target)
        _chmod_private(target)
        self._last_mtime_ns = self._stat_mtime_ns()

    def list_rules(self) -> list[AutomationRule]:
        with self._lock:
            self._load_locked()
            return [AutomationRule(**asdict(r)) for r in self._rules]

    def add_rule(
        self,
        *,
        name: str,
        schedule_kind: str,
        hour: int,
        minute: int,
        weekday: Optional[int],
        channel: str,
        action_kind: str,
        query: str = "",
        enabled: bool = True,
    ) -> AutomationRule:
        with self._lock:
            self._load_locked()
            next_id = max((r.id for r in self._rules), default=0) + 1
            rule = AutomationRule(
                id=next_id,
                name=(name or f"Automation #{next_id}").strip()[:120],
                schedule_kind=schedule_kind if schedule_kind in VALID_SCHEDULE_KINDS else "daily",
                hour=max(0, min(23, int(hour))),
                minute=max(0, min(59, int(minute))),
                weekday=(max(0, min(6, int(weekday))) if schedule_kind == "weekly" and weekday is not None else None),
                channel=channel if channel in VALID_CHANNELS else "voice",
                action_kind=action_kind if action_kind in VALID_ACTION_KINDS else "reminder",
                query=redact_secrets((query or "").strip())[:500],
                enabled=bool(enabled),
                last_run_date="",
                created_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            )
            self._rules.append(rule)
            self._save_locked()
            log_event(
                "automation_created",
                rule_id=rule.id,
                schedule=rule.schedule_label(),
                channel=rule.channel,
                action_kind=rule.action_kind,
            )
            return AutomationRule(**asdict(rule))

    def set_enabled(self, rule_id: int, enabled: bool) -> Optional[AutomationRule]:
        with self._lock:
            self._load_locked()
            for r in self._rules:
                if r.id == int(rule_id):
                    r.enabled = bool(enabled)
                    self._save_locked()
                    return AutomationRule(**asdict(r))
            return None

    def toggle_rule(self, rule_id: int) -> Optional[AutomationRule]:
        with self._lock:
            self._load_locked()
            for r in self._rules:
                if r.id == int(rule_id):
                    r.enabled = not r.enabled
                    self._save_locked()
                    return AutomationRule(**asdict(r))
            return None

    def delete_rule(self, rule_id: int) -> bool:
        with self._lock:
            self._load_locked()
            before = len(self._rules)
            self._rules = [r for r in self._rules if r.id != int(rule_id)]
            if len(self._rules) == before:
                return False
            self._save_locked()
            log_event("automation_deleted", rule_id=int(rule_id))
            return True

    def format_rules_summary(self) -> str:
        rules = self.list_rules()
        if not rules:
            return "Abhi koi scheduled automation nahi hai. Example: 'har roz subah 9 baje weather aur todos telegram par bhej dena'."
        lines = ["Tumhare scheduled automations:"]
        for r in rules:
            status = "Active" if r.enabled else "Paused"
            lines.append(f"#{r.id} [{status}] {r.schedule_label()} -> {r.channel} | {r.name} ({r.action_kind})")
        return "\n".join(lines)

    def handle(self, text: str, *, source: str = "voice") -> AutomationCommandResult:
        """Handle natural Hinglish/English commands to create, list, pause, resume, or delete automations."""
        clean = (text or "").strip().strip(" .,!?")
        if not clean:
            return AutomationCommandResult(matched=False)

        # 1. List automations
        if _LIST_AUTOMATIONS_RE.match(clean):
            return AutomationCommandResult(
                matched=True,
                action="list_automations",
                title="Perla · Automations",
                message=self.format_rules_summary(),
                speak=True,
            )

        # 2. Delete automation
        m_del = _DELETE_AUTOMATION_RE.match(clean)
        if m_del:
            rid = int(m_del.group(1) or m_del.group(2))
            if self.delete_rule(rid):
                return AutomationCommandResult(
                    matched=True,
                    action="delete_automation",
                    title="Perla · Automation Deleted",
                    message=f"Automation #{rid} delete kar diya hai.",
                    speak=True,
                )
            return AutomationCommandResult(
                matched=True,
                action="delete_automation",
                title="Perla · Automations",
                message=f"Automation #{rid} nahi mila.",
                speak=True,
            )

        # 3. Pause automation
        m_pause = _PAUSE_AUTOMATION_RE.match(clean)
        if m_pause:
            rid = int(m_pause.group(1) or m_pause.group(2))
            updated = self.set_enabled(rid, False)
            if updated is not None:
                return AutomationCommandResult(
                    matched=True,
                    action="pause_automation",
                    title="Perla · Automation Paused",
                    message=f"Automation #{rid} ({updated.name}) pause kar diya hai.",
                    speak=True,
                    rule=updated,
                )
            return AutomationCommandResult(
                matched=True,
                action="pause_automation",
                title="Perla · Automations",
                message=f"Automation #{rid} nahi mila.",
                speak=True,
            )

        # 4. Resume automation
        m_res = _RESUME_AUTOMATION_RE.match(clean)
        if m_res:
            rid = int(m_res.group(1) or m_res.group(2))
            updated = self.set_enabled(rid, True)
            if updated is not None:
                return AutomationCommandResult(
                    matched=True,
                    action="resume_automation",
                    title="Perla · Automation Resumed",
                    message=f"Automation #{rid} ({updated.name}) resume kar diya hai.",
                    speak=True,
                    rule=updated,
                )
            return AutomationCommandResult(
                matched=True,
                action="resume_automation",
                title="Perla · Automations",
                message=f"Automation #{rid} nahi mila.",
                speak=True,
            )

        # 5. Create recurring automation
        parsed = _parse_create_automation(clean, source=source)
        if parsed is None:
            return AutomationCommandResult(matched=False)

        # Strict safety gate: NEVER allow destructive/shell/lock/power automations!
        safe, reason = _check_automation_safety(clean)
        if not safe:
            log_event("automation_safety_blocked", level="WARNING", reason=reason)
            return AutomationCommandResult(
                matched=True,
                action="blocked",
                title="Perla · SafetyGate",
                message=reason,
                speak=True,
            )

        rule = self.add_rule(
            name=parsed["name"],
            schedule_kind=parsed["schedule_kind"],
            hour=parsed["hour"],
            minute=parsed["minute"],
            weekday=parsed["weekday"],
            channel=parsed["channel"],
            action_kind=parsed["action_kind"],
            query=parsed["query"],
        )
        msg = (
            f"Automation #{rule.id} save kar diya: {rule.schedule_label()} "
            f"({rule.channel}) — {rule.name}."
        )
        return AutomationCommandResult(
            matched=True,
            action="create_automation",
            title="Perla · Automation Saved",
            message=msg,
            speak=True,
            rule=rule,
        )

    def check_due(self, now_dt: Optional[datetime] = None) -> list[AutomationRule]:
        """Return enabled rules due in the 2-minute window `[target, target+120s)` not yet run today."""
        ref_now = now_dt if now_dt is not None else datetime.now().astimezone()
        if ref_now.tzinfo is None:
            ref_now = ref_now.astimezone()
        today_iso = ref_now.strftime("%Y-%m-%d")
        yesterday_dt = ref_now - timedelta(days=1)
        yesterday_iso = yesterday_dt.strftime("%Y-%m-%d")

        due: list[AutomationRule] = []
        changed = False
        with self._lock:
            self._load_locked()
            for rule in self._rules:
                if not rule.enabled:
                    continue
                is_midnight_rollover = (
                    rule.hour == 23
                    and rule.minute >= 58
                    and ref_now.hour == 0
                    and ref_now.minute < 2
                )
                if is_midnight_rollover:
                    run_date_iso = yesterday_iso
                    run_weekday = yesterday_dt.weekday()
                    target_dt = yesterday_dt.replace(
                        hour=rule.hour,
                        minute=rule.minute,
                        second=0,
                        microsecond=0,
                    )
                else:
                    run_date_iso = today_iso
                    run_weekday = ref_now.weekday()
                    target_dt = ref_now.replace(
                        hour=rule.hour,
                        minute=rule.minute,
                        second=0,
                        microsecond=0,
                    )
                if rule.last_run_date == run_date_iso:
                    continue
                if rule.schedule_kind == "weekly":
                    if rule.weekday is None or rule.weekday != run_weekday:
                        continue
                delta_sec = (ref_now - target_dt).total_seconds()
                if 0.0 <= delta_sec < 120.0:
                    rule.last_run_date = run_date_iso
                    changed = True
                    due.append(AutomationRule(**asdict(rule)))
            if changed:
                self._save_locked()
        return due

    def execute_rule(
        self,
        rule: AutomationRule,
        *,
        default_city: str = "New Delhi",
        notes_timers: Optional[NotesAndTimersManager] = None,
        weather_fetcher: Optional[Callable[[str], tuple[bool, str]]] = None,
        calendar_fetcher: Optional[
            Callable[[float, Optional[datetime]], tuple[bool, list[CalendarEvent], str]]
        ] = None,
        brain: Optional[Any] = None,
        now: Optional[datetime] = None,
    ) -> str:
        """Execute a due automation rule safely and return a concise formatted message."""
        w_fetch = weather_fetcher or fetch_weather
        ref_now = now or datetime.now().astimezone()

        def _weather_line(city: str = "") -> str:
            target_city = (city or default_city or "New Delhi").strip()
            try:
                ok, summary = w_fetch(target_city)
                if ok and summary:
                    return summary.strip()
            except Exception as exc:
                logger.debug("Automation weather lookup failed: %s", exc)
            return f"Weather unavailable for {target_city}."

        def _todos_line() -> str:
            todos = notes_timers.get_pending_todos(limit=5) if notes_timers is not None else []
            if not todos:
                return "Pending todos: koi pending task nahi hai."
            return "Pending todos: " + "; ".join(f"{i}. {t}" for i, t in enumerate(todos, start=1))

        def _calendar_line() -> str:
            try:
                if calendar_fetcher is not None:
                    ok, events, err = calendar_fetcher(24.0, ref_now)
                else:
                    ok, events, err = fetch_upcoming_google_calendar_events(hours_ahead=24.0, now=ref_now)
                if ok and events:
                    parts = []
                    for ev in events[:4]:
                        when = "All day" if ev.all_day else ev.start.strftime("%I:%M %p").lstrip("0")
                        parts.append(f"{when} {ev.summary}")
                    return "Upcoming calendar: " + ", ".join(parts)
                if ok:
                    return "Upcoming calendar: aaj koi meeting scheduled nahi hai."
                return f"Calendar: {err}" if err else "Calendar unavailable."
            except Exception as exc:
                logger.debug("Automation calendar lookup failed: %s", exc)
                return "Calendar unavailable."

        kind = rule.action_kind
        if kind == "weather":
            body = _weather_line(rule.query)
        elif kind == "todos":
            body = _todos_line()
        elif kind == "calendar":
            body = _calendar_line()
        elif kind == "reminder":
            body = f"Reminder: {rule.query or rule.name}"
        elif kind == "digest":
            requested = [p.strip().lower() for p in (rule.query or "").split(",") if p.strip()]
            if not requested:
                requested = ["weather", "todos", "calendar"]
            sections: list[str] = []
            if "weather" in requested:
                sections.append(_weather_line())
            if "todos" in requested:
                sections.append(_todos_line())
            if "calendar" in requested:
                sections.append(_calendar_line())
            body = "\n".join(sections) if sections else _weather_line()
        elif kind == "prompt":
            safe, reason = _check_automation_safety(rule.query)
            if not safe:
                body = reason
            elif brain is not None and hasattr(brain, "respond"):
                try:
                    safe_brain = _isolate_automation_brain(brain)
                    res = safe_brain.respond(rule.query, auto_persona=False)
                    body = (getattr(res, "text", "") or "").strip() or f"Automation prompt: {rule.query}"
                except Exception as exc:
                    body = f"Automation query failed: {redact_secrets(str(exc))}"
            else:
                body = f"Scheduled prompt: {rule.query or rule.name}"
        else:
            body = f"Reminder: {rule.name}"

        return redact_secrets(f"[{rule.name}]\n{body}".strip())
