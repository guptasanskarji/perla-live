"""Zero-OAuth Google Calendar iCal (.ics) feed sync for Perla (pure Python stdlib).

Reads the user's private Google Calendar iCal URL strictly from environment variable
``GOOGLE_CALENDAR_ICS_URL`` or ``~/.perla/secrets.env`` (NEVER stored in ``config.yaml``).
"""

from __future__ import annotations

import logging
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Callable, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from perla.brain.providers import resolve_api_key
from perla.utils.logging_manager import redact_secrets

logger = logging.getLogger(__name__)

_UNFOLD_RE = re.compile(r"\r?\n[ \t]")
_ICS_OFFSET_RE = re.compile(r"^(\d{8}T\d{6})([+-]\d{2}:?\d{2})$")

_CALENDAR_QUERY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:aaj\s+ki|today'?s?|todays|upcoming|next)\s+meetings?\b", re.IGNORECASE),
    re.compile(r"\b(?:google\s+)?calendar\s+(?:check|sync|events?|batao|dikhao|dekho)\b", re.IGNORECASE),
    re.compile(r"\b(?:mere|my|show|list|check)\s+(?:google\s+)?calendar(?:\s+events?)?\b", re.IGNORECASE),
    re.compile(r"\bwhat(?:'s|\s+is|\s+are)\s+(?:on\s+)?my\s+(?:calendar|schedule|meetings?)\b", re.IGNORECASE),
    re.compile(r"\b(?:aaj\s+ka\s+schedule|meetings?\s+batao|calendar\s+batao)\b", re.IGNORECASE),
)

_CACHE_LOCK = threading.Lock()
_ICS_CACHE: dict[str, tuple[float, str]] = {}


@dataclass(frozen=True)
class CalendarEvent:
    """Single parsed calendar event normalized into local timezone."""

    uid: str
    summary: str
    start: datetime
    end: Optional[datetime] = None
    all_day: bool = False
    location: str = ""
    source: str = "google_calendar"


def _local_tz() -> tzinfo:
    return datetime.now().astimezone().tzinfo or timezone.utc


def _unescape_ics_text(raw: str) -> str:
    return (
        raw.replace("\\n", " ")
        .replace("\\N", " ")
        .replace("\\,", ",")
        .replace("\\;", ";")
        .replace("\\\\", "\\")
        .strip()
    )


def _parse_ics_datetime(
    value: str,
    params: dict[str, str],
    local_tz: tzinfo,
) -> tuple[Optional[datetime], bool]:
    """Parse an RFC 5545 DTSTART/DTEND value into a timezone-aware local datetime."""
    raw = (value or "").strip()
    if not raw:
        return None, False

    val_type = params.get("VALUE", "").upper()
    # All-day date: YYYYMMDD
    if val_type == "DATE" or (len(raw) == 8 and raw.isdigit()):
        try:
            dt = datetime.strptime(raw[:8], "%Y%m%d").replace(tzinfo=local_tz)
            return dt, True
        except ValueError:
            return None, False

    # UTC timestamp: YYYYMMDDTHHMMSSZ
    if raw.endswith("Z") and len(raw) >= 16:
        try:
            dt_utc = datetime.strptime(raw[:15], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            return dt_utc.astimezone(local_tz), False
        except ValueError:
            return None, False

    # Explicit timezone offset: YYYYMMDDTHHMMSS+0530 / -07:00
    m_off = _ICS_OFFSET_RE.match(raw)
    if m_off:
        base_str, off_str = m_off.group(1), m_off.group(2).replace(":", "")
        try:
            dt = datetime.strptime(f"{base_str}{off_str}", "%Y%m%dT%H%M%S%z")
            return dt.astimezone(local_tz), False
        except ValueError:
            return None, False

    # Standard local or TZID timestamp: YYYYMMDDTHHMMSS
    if len(raw) >= 15 and "T" in raw:
        try:
            naive = datetime.strptime(raw[:15], "%Y%m%dT%H%M%S")
        except ValueError:
            return None, False
        tzid = params.get("TZID", "").strip().strip('"')
        if tzid:
            try:
                src_tz = ZoneInfo(tzid)
                return naive.replace(tzinfo=src_tz).astimezone(local_tz), False
            except (ZoneInfoNotFoundError, KeyError, ValueError):
                pass
        return naive.replace(tzinfo=local_tz), False

    return None, False


def _parse_ics_line(line: str) -> tuple[str, dict[str, str], str]:
    if ":" not in line:
        return "", {}, ""
    left, value = line.split(":", 1)
    parts = left.split(";")
    prop_name = parts[0].strip().upper()
    params: dict[str, str] = {}
    for seg in parts[1:]:
        if "=" in seg:
            k, v = seg.split("=", 1)
            params[k.strip().upper()] = v.strip()
    return prop_name, params, value.strip()


def _expand_simple_rrule(
    ev: CalendarEvent,
    rrule: str,
    window_start: Optional[datetime],
    window_end: Optional[datetime],
    local_tz: tzinfo,
) -> list[CalendarEvent]:
    """Expand basic DAILY/WEEKLY recurring events within a target time window."""
    if not rrule or window_start is None or window_end is None:
        return [ev]

    rules: dict[str, str] = {}
    for pair in rrule.split(";"):
        if "=" in pair:
            k, v = pair.split("=", 1)
            rules[k.strip().upper()] = v.strip().upper()

    freq = rules.get("FREQ")
    if freq not in ("DAILY", "WEEKLY"):
        return [ev]

    try:
        interval = max(1, int(rules.get("INTERVAL", "1")))
    except ValueError:
        interval = 1

    count_limit: Optional[int] = None
    if "COUNT" in rules:
        try:
            count_limit = max(1, int(rules["COUNT"]))
        except ValueError:
            count_limit = None

    until_dt: Optional[datetime] = None
    if "UNTIL" in rules:
        until_dt, _ = _parse_ics_datetime(rules["UNTIL"], {}, local_tz)

    step = timedelta(days=interval if freq == "DAILY" else 7 * interval)
    duration = (ev.end - ev.start) if ev.end is not None else None

    out: list[CalendarEvent] = []
    cur = ev.start
    occ = 0
    # Fast-forward near window_start for long-running recurring events
    if cur < window_start - step and count_limit is None:
        delta_days = (window_start - cur).days
        step_days = max(1, step.days)
        jumps = max(0, (delta_days // step_days) - 1)
        cur = cur + step * jumps

    for _ in range(400):
        if cur > window_end:
            break
        if until_dt is not None and cur > until_dt:
            break
        if count_limit is not None and occ >= count_limit:
            break
        occ += 1
        if cur >= window_start - timedelta(days=1):
            out.append(
                CalendarEvent(
                    uid=f"{ev.uid}@{cur.strftime('%Y%m%dT%H%M')}",
                    summary=ev.summary,
                    start=cur,
                    end=(cur + duration) if duration is not None else None,
                    all_day=ev.all_day,
                    location=ev.location,
                    source=ev.source,
                )
            )
        cur = cur + step
    return out or [ev]


def parse_ics_events(
    ics_text: str,
    *,
    local_tz: Optional[tzinfo] = None,
    window_start: Optional[datetime] = None,
    window_end: Optional[datetime] = None,
) -> list[CalendarEvent]:
    """Parse VEVENT blocks from an RFC 5545 `.ics` string into sorted CalendarEvents."""
    if not ics_text:
        return []
    tz = local_tz or _local_tz()
    unfolded = _UNFOLD_RE.sub("", ics_text)

    events: list[CalendarEvent] = []
    in_event = False
    fields: dict[str, tuple[dict[str, str], str]] = {}

    for raw_line in unfolded.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if upper == "BEGIN:VEVENT":
            in_event = True
            fields = {}
            continue
        if upper == "END:VEVENT":
            if in_event:
                dtstart_entry = fields.get("DTSTART")
                if dtstart_entry is not None:
                    start_dt, all_day = _parse_ics_datetime(dtstart_entry[1], dtstart_entry[0], tz)
                    if start_dt is not None:
                        end_dt: Optional[datetime] = None
                        dtend_entry = fields.get("DTEND")
                        if dtend_entry is not None:
                            end_dt, _ = _parse_ics_datetime(dtend_entry[1], dtend_entry[0], tz)
                        summary = _unescape_ics_text(fields.get("SUMMARY", ({}, "Untitled Event"))[1])
                        location = _unescape_ics_text(fields.get("LOCATION", ({}, ""))[1])
                        uid = (fields.get("UID", ({}, ""))[1] or f"{summary}-{start_dt.isoformat()}").strip()
                        status = (fields.get("STATUS", ({}, ""))[1] or "").strip().upper()
                        if status != "CANCELLED":
                            ev = CalendarEvent(
                                uid=uid,
                                summary=summary or "Untitled Event",
                                start=start_dt,
                                end=end_dt,
                                all_day=all_day,
                                location=location,
                            )
                            rrule_val = fields.get("RRULE", ({}, ""))[1]
                            if rrule_val and window_start is not None and window_end is not None:
                                events.extend(
                                    _expand_simple_rrule(ev, rrule_val, window_start, window_end, tz)
                                )
                            else:
                                events.append(ev)
            in_event = False
            fields = {}
            continue
        if in_event:
            prop, params, val = _parse_ics_line(line)
            if prop:
                fields[prop] = (params, val)

    events.sort(key=lambda e: (e.start, e.summary.lower()))
    return events


def resolve_google_calendar_ics_url(
    *,
    secrets_path: Optional[str | Path] = None,
    environ: Optional[dict[str, str]] = None,
) -> str:
    """Resolve `GOOGLE_CALENDAR_ICS_URL` from env vars or `~/.perla/secrets.env`."""
    return resolve_api_key(
        "GOOGLE_CALENDAR_ICS_URL",
        secrets_path=secrets_path,
        environ=environ,
    )


def _download_ics(url: str, timeout: float = 8.0) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Perla-Voice-Assistant/1.0"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(4 * 1024 * 1024)  # 4 MB safety cap
    return data.decode("utf-8", errors="replace")


def fetch_upcoming_google_calendar_events(
    *,
    hours_ahead: float = 24.0,
    include_today_all_day: bool = True,
    now: Optional[datetime] = None,
    ics_url: Optional[str] = None,
    secrets_path: Optional[str | Path] = None,
    environ: Optional[dict[str, str]] = None,
    timeout: float = 8.0,
    cache_ttl_seconds: float = 120.0,
    fetcher: Optional[Callable[[str, float], str]] = None,
) -> tuple[bool, list[CalendarEvent], str]:
    """Fetch and filter upcoming Google Calendar events from the private `.ics` feed."""
    url = (
        ics_url.strip()
        if ics_url is not None
        else resolve_google_calendar_ics_url(secrets_path=secrets_path, environ=environ)
    )
    if not url:
        return (
            False,
            [],
            "Google Calendar sync abhi set nahi hai. ~/.perla/secrets.env mein "
            "GOOGLE_CALENDAR_ICS_URL add karo ya `perla-doctor --setup-mcp google-calendar` chalao.",
        )

    if not (url.startswith("https://") or url.startswith("http://")):
        return (False, [], "Invalid GOOGLE_CALENDAR_ICS_URL (must start with https:// or http://).")

    ref_now = now.astimezone() if (now is not None and now.tzinfo is not None) else (
        now.replace(tzinfo=_local_tz()) if now is not None else datetime.now().astimezone()
    )
    tz = ref_now.tzinfo or _local_tz()

    ics_text = ""
    now_mono = time.monotonic()
    if cache_ttl_seconds > 0 and fetcher is None:
        with _CACHE_LOCK:
            cached = _ICS_CACHE.get(url)
            if cached is not None and (now_mono - cached[0]) < cache_ttl_seconds:
                ics_text = cached[1]

    if not ics_text:
        try:
            dl = fetcher or _download_ics
            ics_text = dl(url, timeout)
            if cache_ttl_seconds > 0 and fetcher is None:
                with _CACHE_LOCK:
                    _ICS_CACHE[url] = (now_mono, ics_text)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            safe_err = redact_secrets(str(exc))
            logger.warning("Google Calendar ICS fetch failed: %s", safe_err)
            return (False, [], f"Google Calendar fetch nahi ho paya: {safe_err}")

    win_start = ref_now - timedelta(minutes=10)
    win_end = ref_now + timedelta(hours=max(0.25, float(hours_ahead)))
    all_events = parse_ics_events(
        ics_text,
        local_tz=tz,
        window_start=win_start,
        window_end=win_end,
    )

    today = ref_now.date()
    upcoming: list[CalendarEvent] = []
    for ev in all_events:
        if ev.all_day:
            if include_today_all_day and ev.start.date() == today:
                upcoming.append(ev)
        else:
            if win_start <= ev.start <= win_end:
                upcoming.append(ev)

    upcoming.sort(key=lambda e: (e.all_day, e.start))
    return (True, upcoming, "")


def format_calendar_events_speech(
    events: list[CalendarEvent],
    *,
    now: Optional[datetime] = None,
    max_items: int = 5,
) -> str:
    """Format upcoming calendar events into a natural concise spoken summary."""
    _ = now
    if not events:
        return "Abhi aane wale 24 ghanton mein koi scheduled Google Calendar meeting nahi hai."

    shown = events[: max(1, int(max_items))]
    parts: list[str] = []
    for ev in shown:
        if ev.all_day:
            when = "All day"
        else:
            when = ev.start.strftime("%I:%M %p").lstrip("0")
        loc = f" ({ev.location})" if ev.location else ""
        parts.append(f"{when} {ev.summary}{loc}")

    count = len(events)
    extra = f" aur {count - len(shown)} aur" if count > len(shown) else ""
    return f"Tumhare Google Calendar mein {count} upcoming event(s) hain: {', '.join(parts)}{extra}."


def is_calendar_query(text: str) -> bool:
    """Return True if the user utterance is asking about today's Google Calendar / meetings."""
    clean = (text or "").strip()
    if not clean:
        return False
    return any(pat.search(clean) for pat in _CALENDAR_QUERY_PATTERNS)


def clear_calendar_cache() -> None:
    """Clear in-memory ICS feed cache (useful in tests)."""
    with _CACHE_LOCK:
        _ICS_CACHE.clear()
