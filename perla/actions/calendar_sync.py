"""Zero-OAuth Google Calendar iCal (.ics) feed sync for Perla (pure Python stdlib).

Reads the user's private Google Calendar iCal URL strictly from environment variable
``GOOGLE_CALENDAR_ICS_URL`` or ``~/.perla/secrets.env`` (NEVER stored in ``config.yaml``).
"""

from __future__ import annotations

import calendar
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


_ICS_WEEKDAY_MAP: dict[str, int] = {
    "MO": 0,
    "TU": 1,
    "WE": 2,
    "TH": 3,
    "FR": 4,
    "SA": 5,
    "SU": 6,
}
_BYDAY_TOKEN_RE = re.compile(r"^([+-]?\d+)?(MO|TU|WE|TH|FR|SA|SU)$", re.IGNORECASE)


def _resolve_event_tz(params: dict[str, str], default_tz: tzinfo) -> tzinfo:
    tzid = (params.get("TZID") or "").strip().strip('"')
    if tzid:
        try:
            return ZoneInfo(tzid)
        except (ZoneInfoNotFoundError, KeyError, ValueError):
            pass
    return default_tz


def _add_months(dt: datetime, months: int, src_tz: tzinfo) -> datetime:
    total = (dt.year * 12 + (dt.month - 1)) + months
    year, month_idx = divmod(total, 12)
    month = month_idx + 1
    max_day = calendar.monthrange(year, month)[1]
    day = min(dt.day, max_day)
    return datetime(year, month, day, dt.hour, dt.minute, dt.second, dt.microsecond, tzinfo=src_tz)


def _nth_weekday_of_month(year: int, month: int, weekday: int, ordinal: int) -> Optional[int]:
    days_in_month = calendar.monthrange(year, month)[1]
    matching = [d for d in range(1, days_in_month + 1) if datetime(year, month, d).weekday() == weekday]
    if not matching:
        return None
    if ordinal > 0:
        return matching[ordinal - 1] if ordinal <= len(matching) else None
    if ordinal < 0:
        idx = len(matching) + ordinal
        return matching[idx] if 0 <= idx < len(matching) else None
    return None


def _parse_exdates(
    exdate_entries: list[tuple[dict[str, str], str]],
    local_tz: tzinfo,
) -> tuple[set[int], set[tuple[int, int, int]]]:
    """Parse EXDATE lines into (excluded_epoch_seconds, excluded_all_day_ymd)."""
    excluded_epochs: set[int] = set()
    excluded_dates: set[tuple[int, int, int]] = set()
    for params, raw_val in exdate_entries:
        for item in raw_val.split(","):
            tok = item.strip()
            if not tok:
                continue
            dt, is_all_day = _parse_ics_datetime(tok, params, local_tz)
            if dt is None:
                continue
            if is_all_day:
                excluded_dates.add((dt.year, dt.month, dt.day))
            else:
                excluded_epochs.add(int(dt.timestamp()))
    return excluded_epochs, excluded_dates


def _expand_simple_rrule(
    ev: CalendarEvent,
    rrule: str,
    window_start: Optional[datetime],
    window_end: Optional[datetime],
    local_tz: tzinfo,
    *,
    src_tz: Optional[tzinfo] = None,
    exdates: Optional[tuple[set[int], set[tuple[int, int, int]]]] = None,
) -> list[CalendarEvent]:
    """Expand DAILY/WEEKLY/MONTHLY/YEARLY recurring events with BYDAY, EXDATE, and DST-safe ZoneInfo."""
    if not rrule or window_start is None or window_end is None:
        return [ev]

    rules: dict[str, str] = {}
    for pair in rrule.split(";"):
        if "=" in pair:
            k, v = pair.split("=", 1)
            rules[k.strip().upper()] = v.strip().upper()

    freq = rules.get("FREQ")
    if freq not in ("DAILY", "WEEKLY", "MONTHLY", "YEARLY"):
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

    byday_specs: list[tuple[Optional[int], int]] = []
    if "BYDAY" in rules:
        for tok in rules["BYDAY"].split(","):
            m = _BYDAY_TOKEN_RE.match(tok.strip())
            if m:
                ord_str, wd_str = m.group(1), m.group(2).upper()
                byday_specs.append((int(ord_str) if ord_str else None, _ICS_WEEKDAY_MAP[wd_str]))

    eff_tz = src_tz or ev.start.tzinfo or local_tz
    base_src = ev.start.astimezone(eff_tz)
    duration = (ev.end - ev.start) if ev.end is not None else None
    excluded_epochs, excluded_dates = exdates if exdates is not None else (set(), set())

    def _is_excluded(dt_local: datetime) -> bool:
        if ev.all_day and (dt_local.year, dt_local.month, dt_local.day) in excluded_dates:
            return True
        if int(dt_local.timestamp()) in excluded_epochs:
            return True
        if (dt_local.year, dt_local.month, dt_local.day) in excluded_dates:
            return True
        return False

    def _wall_dt(year: int, month: int, day: int) -> datetime:
        return datetime(
            year,
            month,
            day,
            base_src.hour,
            base_src.minute,
            base_src.second,
            base_src.microsecond,
            tzinfo=eff_tz,
        )

    def _iter_occurrences():
        if freq == "DAILY":
            byday_set = {wd for _, wd in byday_specs} if byday_specs else None
            start_day = base_src.date()
            idx = 0
            if count_limit is None and base_src < window_start - timedelta(days=interval * 2):
                delta_days = (window_start.astimezone(eff_tz).date() - start_day).days
                idx = max(0, (delta_days // interval) - 1)
            for _ in range(1500):
                d = start_day + timedelta(days=idx * interval)
                idx += 1
                cand = _wall_dt(d.year, d.month, d.day)
                if byday_set is not None and cand.weekday() not in byday_set:
                    continue
                yield cand
        elif freq == "WEEKLY":
            weekdays = sorted({wd for _, wd in byday_specs}) if byday_specs else [base_src.weekday()]
            week_monday = base_src.date() - timedelta(days=base_src.weekday())
            week_idx = 0
            if count_limit is None and base_src < window_start - timedelta(days=14 * interval):
                delta_weeks = (window_start.astimezone(eff_tz).date() - week_monday).days // 7
                week_idx = max(0, (delta_weeks // interval) - 1)
            for _ in range(600):
                cur_monday = week_monday + timedelta(days=week_idx * 7 * interval)
                week_idx += 1
                for wd in weekdays:
                    d = cur_monday + timedelta(days=wd)
                    cand = _wall_dt(d.year, d.month, d.day)
                    if cand < base_src:
                        continue
                    yield cand
        elif freq == "MONTHLY":
            step_idx = 0
            if count_limit is None and base_src < window_start - timedelta(days=62 * interval):
                w_src = window_start.astimezone(eff_tz)
                months_diff = (w_src.year - base_src.year) * 12 + (w_src.month - base_src.month)
                step_idx = max(0, (months_diff // interval) - 1)
            for _ in range(400):
                anchor = _add_months(base_src, step_idx * interval, eff_tz)
                step_idx += 1
                if byday_specs:
                    days_set: set[int] = set()
                    days_in_m = calendar.monthrange(anchor.year, anchor.month)[1]
                    for ordinal, wd in byday_specs:
                        if ordinal is not None:
                            day_num = _nth_weekday_of_month(anchor.year, anchor.month, wd, ordinal)
                            if day_num is not None:
                                days_set.add(day_num)
                        else:
                            for d_num in range(1, days_in_m + 1):
                                if datetime(anchor.year, anchor.month, d_num).weekday() == wd:
                                    days_set.add(d_num)
                    for d_num in sorted(days_set):
                        cand = _wall_dt(anchor.year, anchor.month, d_num)
                        if cand < base_src:
                            continue
                        yield cand
                else:
                    if anchor < base_src:
                        continue
                    yield anchor
        elif freq == "YEARLY":
            step_idx = 0
            if count_limit is None and base_src < window_start - timedelta(days=400 * interval):
                w_src = window_start.astimezone(eff_tz)
                years_diff = w_src.year - base_src.year
                step_idx = max(0, (years_diff // interval) - 1)
            for _ in range(200):
                cand = _add_months(base_src, step_idx * 12 * interval, eff_tz)
                step_idx += 1
                if cand < base_src:
                    continue
                yield cand

    out: list[CalendarEvent] = []
    occ = 0
    for cand_src in _iter_occurrences():
        cand_local = cand_src.astimezone(local_tz)
        if cand_local > window_end:
            break
        if until_dt is not None and cand_local > until_dt:
            break
        if count_limit is not None and occ >= count_limit:
            break
        occ += 1
        if _is_excluded(cand_local):
            continue
        if cand_local >= window_start - timedelta(days=1):
            out.append(
                CalendarEvent(
                    uid=f"{ev.uid}@{cand_local.strftime('%Y%m%dT%H%M')}",
                    summary=ev.summary,
                    start=cand_local,
                    end=(cand_local + duration) if duration is not None else None,
                    all_day=ev.all_day,
                    location=ev.location,
                    source=ev.source,
                )
            )
    return out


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
    alarm_depth = 0
    fields: dict[str, tuple[dict[str, str], str]] = {}
    exdate_entries: list[tuple[dict[str, str], str]] = []

    for raw_line in unfolded.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if upper == "BEGIN:VEVENT":
            in_event = True
            alarm_depth = 0
            fields = {}
            exdate_entries = []
            continue
        if in_event and upper == "BEGIN:VALARM":
            alarm_depth += 1
            continue
        if in_event and upper == "END:VALARM":
            alarm_depth = max(0, alarm_depth - 1)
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
                                src_tz = _resolve_event_tz(dtstart_entry[0], tz)
                                ex_parsed = _parse_exdates(exdate_entries, tz)
                                events.extend(
                                    _expand_simple_rrule(
                                        ev,
                                        rrule_val,
                                        window_start,
                                        window_end,
                                        tz,
                                        src_tz=src_tz,
                                        exdates=ex_parsed,
                                    )
                                )
                            else:
                                events.append(ev)
            in_event = False
            alarm_depth = 0
            fields = {}
            exdate_entries = []
            continue
        if in_event and alarm_depth == 0:
            prop, params, val = _parse_ics_line(line)
            if prop == "EXDATE":
                exdate_entries.append((params, val))
            elif prop:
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
