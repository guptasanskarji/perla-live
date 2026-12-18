"""Hands-free voice notes, restart-safe alarms/timers, and persistent todos (~0 MB RAM)."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

from perla.utils.subprocess_utils import reap_popen_async

logger = logging.getLogger(__name__)

_TASKS_FILE_LOCKS_GUARD = threading.Lock()
_TASKS_FILE_LOCKS: dict[str, threading.RLock] = {}


def _get_tasks_file_lock(path: Path) -> threading.RLock:
    """Return a canonical process-wide RLock keyed by resolved tasks_state.json path."""
    try:
        key = str(Path(path).expanduser().resolve(strict=False))
    except OSError:
        key = str(Path(path).expanduser())
    with _TASKS_FILE_LOCKS_GUARD:
        lock = _TASKS_FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _TASKS_FILE_LOCKS[key] = lock
        return lock


def _stat_mtime_ns(path: Path) -> Optional[int]:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None

MAX_TIMER_SECONDS = 24 * 3600  # 24 hours safety cap for duration timers
MAX_ALARM_SECONDS = 7 * 24 * 3600  # 7 days safety cap for clock-time alarms

_NUMBER_WORDS: dict[str, float] = {
    "half": 0.5,
    "aadha": 0.5,
    "adha": 0.5,
    "a": 1.0,
    "an": 1.0,
    "one": 1.0,
    "ek": 1.0,
    "two": 2.0,
    "do": 2.0,
    "three": 3.0,
    "teen": 3.0,
    "four": 4.0,
    "chaar": 4.0,
    "char": 4.0,
    "five": 5.0,
    "paanch": 5.0,
    "panch": 5.0,
    "six": 6.0,
    "chhe": 6.0,
    "seven": 7.0,
    "saat": 7.0,
    "eight": 8.0,
    "aath": 8.0,
    "nine": 9.0,
    "nau": 9.0,
    "ten": 10.0,
    "das": 10.0,
    "fifteen": 15.0,
    "pandrah": 15.0,
    "twenty": 20.0,
    "bees": 20.0,
    "twenty five": 25.0,
    "twenty-five": 25.0,
    "thirty": 30.0,
    "tees": 30.0,
    "forty five": 45.0,
    "forty-five": 45.0,
    "sixty": 60.0,
}

_ORDINAL_TO_INDEX: dict[str, int] = {
    "first": 1,
    "1st": 1,
    "pehla": 1,
    "pehle": 1,
    "one": 1,
    "ek": 1,
    "second": 2,
    "2nd": 2,
    "doosra": 2,
    "dusra": 2,
    "two": 2,
    "do": 2,
    "third": 3,
    "3rd": 3,
    "teesra": 3,
    "tisra": 3,
    "three": 3,
    "teen": 3,
    "fourth": 4,
    "4th": 4,
    "chautha": 4,
    "four": 4,
    "chaar": 4,
    "fifth": 5,
    "5th": 5,
    "paanchwa": 5,
    "five": 5,
    "paanch": 5,
}

_UNIT_MULTIPLIERS: dict[str, float] = {
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "ghanta": 3600.0,
    "ghante": 3600.0,
}

# Note save patterns (capture note content)
_SAVE_NOTE_PATTERNS = (
    re.compile(
        r"^(?:ek\s+)?note\s+(?:save\s+karo|save\s+kar\s+do|likho|likh\s+lo|likh\s+do|add\s+karo)\s*[:,-]?\s*(.*)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:save\s+(?:a\s+|this\s+)?note|take\s+a\s+note|add\s+(?:a\s+)?note|note\s+down|write\s+a\s+note)\s*(?:that\s+|ki\s+)?[:,-]?\s*(.*)$",
        re.IGNORECASE,
    ),
)

_READ_NOTES_RE = re.compile(
    r"\b(?:read|show|list|check)\s+(?:my\s+|last\s+)?notes?\b|"
    r"\b(?:mere|last|recent)?\s*notes?\s+(?:padho|padh\s+do|batao|dikhao|check\s+karo)\b",
    re.IGNORECASE,
)

# Persistent Todo patterns (carefully anchored so coding prompts like "create a task queue in Python" never hijack)
_TODO_ADD_PATTERNS = (
    re.compile(
        r"^(?:todo|to-do|to\s+do|task)\s+(?:add\s+karo|add\s+kar\s+do|likho|likh\s+lo|jodo|jod\s+do)\s*[:,-]?\s*(.*)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^add\s+(?:a\s+|new\s+)?(?:todo|to-do|to\s+do|task)\s*(?:to\s+|for\s+|that\s+|ki\s+)?[:,-]?\s*(.*)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^add\s+to\s+(?:my\s+)?(?:todos?|to-dos?|tasks?)\s*[:,-]?\s*(.*)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(.+?)\s+(?:todo|to-do|task)\s+(?:mein|me)\s+(?:add\s+karo|add\s+kar\s+do|daal\s+do)$",
        re.IGNORECASE,
    ),
)

_TODO_LIST_RE = re.compile(
    r"^(?:"
    r"(?:mere|my)\s+(?:pending\s+)?(?:tasks?|todos?|to-dos?)(?:\s+(?:batao|dikhao|padho|check\s+karo|kya\s+hain))?|"
    r"(?:show|list|read|check)\s+(?:my\s+|all\s+|pending\s+)?(?:todos?|to-dos?|tasks?)|"
    r"(?:todo|to-do)\s+list(?:\s+(?:batao|dikhao|check\s+karo))?|"
    r"pending\s+(?:tasks?|todos?|to-dos?)(?:\s+(?:batao|dikhao|kya\s+hain))?"
    r")$",
    re.IGNORECASE,
)

_TODO_DONE_PATTERNS = (
    re.compile(
        r"^(?:todo|to-do|task)\s+(?:done|complete|completed|finish|finished)\s*[:,-]?\s*(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:todo|to-do|task)\s+(.+?)\s+(?:complete\s+kar\s+do|complete\s+karo|done\s+kar\s+do|done\s+karo|done|completed)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^mark\s+(?:(?:todo|to-do|task)\s+)?(.+?)\s+(?:as\s+)?(?:done|complete|completed|finished)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^complete\s+(?:todo|to-do|task)\s+(.+)$",
        re.IGNORECASE,
    ),
)

_TIMER_STATUS_RE = re.compile(
    r"\b(?:check|show|list|active)\s+(?:my\s+)?(?:timers?|alarms?)\b|"
    r"\b(?:timers?|alarms?)\s+(?:check\s+karo|status|batao|kitna)\b|"
    r"\bkitna\s+time\s+bacha\s+hai\b|"
    r"\bhow\s+much\s+time\s+(?:is\s+)?left\b",
    re.IGNORECASE,
)

_TIMER_CANCEL_RE = re.compile(
    r"\b(?:cancel|stop|clear|delete|remove)\s+(?:all\s+|my\s+|the\s+)?(?:timers?|alarms?)\b|"
    r"\b(?:all\s+)?(?:timers?|alarms?)\s+(?:cancel|band|stop|hat[ao])\b|"
    r"\b(?:cancel|stop)\s+(?:all\s+|my\s+|the\s+)?reminders?\b",
    re.IGNORECASE,
)

_TIMER_HINT_RE = re.compile(
    r"\b(?:timer|remind\s+me|reminder|yaad\s+dila(?:na|do|dena)?|alarm)\b",
    re.IGNORECASE,
)

_TIMER_COMMAND_RE = re.compile(
    r"\b(?:set\s+(?:an?\s+)?(?:timer|reminder|alarm)|start\s+(?:a\s+)?timer|"
    r"(?:timer|reminder|alarm)\s+(?:lagao|laga\s+do|set\s+karo|chalu\s+karo)|"
    r"remind\s+me|yaad\s+dila(?:na|do|dena)?)\b",
    re.IGNORECASE,
)

_WORD_NUM_PATTERN = "|".join(
    sorted((re.escape(k) for k in _NUMBER_WORDS.keys()), key=len, reverse=True)
)
_UNIT_TOKEN_PATTERN = (
    r"(?:" + "|".join(sorted((re.escape(k) for k in _UNIT_MULTIPLIERS.keys()), key=len, reverse=True)) + r")"
)
_DURATION_RE = re.compile(
    rf"\b(?:(?P<num_digit>\d+(?:\.\d+)?)\s*|(?P<num_word>{_WORD_NUM_PATTERN})\s+)(?:an\s+)?(?P<unit>{_UNIT_TOKEN_PATTERN})\b",
    re.IGNORECASE,
)

# Clock-time alarm regexes (English & Hinglish)
_DAY_WORD_RE = re.compile(r"\b(?P<day>kal|tomorrow|parso|day\s+after\s+tomorrow|aaj|today)\b", re.IGNORECASE)
_PERIOD_WORD_RE = re.compile(
    r"\b(?P<period>subah|savere|morning|dopahar|afternoon|shaam|sham|evening|raat|night)\b",
    re.IGNORECASE,
)
_CLOCK_AMPM_RE = re.compile(
    r"(?:\b(?:at|for)\s+)?\b(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>a\.?m\.?|p\.?m\.?)\b",
    re.IGNORECASE,
)
_CLOCK_BAJE_RE = re.compile(
    r"\b(?:(?P<saade>saade|sadhe)\s+)?(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*baje\b",
    re.IGNORECASE,
)
_CLOCK_24H_RE = re.compile(
    r"\b(?:at|for)\s+(?P<hour>\d{1,2}):(?P<minute>\d{2})\b",
    re.IGNORECASE,
)
_CLOCK_PERIOD_HOUR_RE = re.compile(
    r"\b(?P<period>subah|savere|morning|dopahar|afternoon|shaam|sham|evening|raat|night)\s+"
    r"(?:(?:at|for)\s+)?(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\b",
    re.IGNORECASE,
)


def parse_duration_seconds(text: str) -> tuple[Optional[float], str]:
    """
    Extract total duration in seconds from English/Hinglish text.
    Supports compound durations like "1 hour 30 minutes", "half an hour", "aadha ghanta", "10 min".

    Returns:
        (total_seconds or None, remaining_text_without_duration_tokens)
    """
    if not text:
        return None, ""

    # Normalize "half an hour" -> "half hour"
    normalized = re.sub(r"\bhalf\s+an\s+hour\b", "half hour", text, flags=re.IGNORECASE)
    matches = list(_DURATION_RE.finditer(normalized))
    if not matches:
        return None, text

    total = 0.0
    for m in matches:
        raw_num = (m.group("num_digit") or m.group("num_word") or "").lower().strip()
        raw_unit = m.group("unit").lower().strip()
        if raw_num in _NUMBER_WORDS:
            val = _NUMBER_WORDS[raw_num]
        else:
            try:
                val = float(raw_num)
            except ValueError:
                continue
        mult = _UNIT_MULTIPLIERS.get(raw_unit, 0.0)
        total += val * mult

    cleaned = _DURATION_RE.sub(" ", normalized)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return (total if total > 0 else None), cleaned


def parse_clock_time_seconds(
    text: str,
    now: Optional[datetime] = None,
) -> tuple[Optional[float], str]:
    """
    Parse an English or Hinglish clock time and return positive seconds until the next occurrence.

    Examples:
        - "kal subah 8 baje yaad dilana"
        - "set an alarm for 7:30 am"
        - "shaam 6 baje reminder lagao gym jana hai"
        - "at 9 pm remind me to stretch"
        - "aaj raat 11 baje"

    Returns:
        (seconds_until_fire or None, cleaned_text_without_clock_tokens)
    """
    if not text:
        return None, ""

    if now is None:
        ref = datetime.now().astimezone()
    elif now.tzinfo is None:
        ref = now.astimezone()
    else:
        ref = now
    hour: Optional[int] = None
    minute = 0
    ampm: Optional[str] = None
    explicit_period: Optional[str] = None
    matched_span: Optional[tuple[int, int]] = None
    is_12h_ambiguous = False

    m = _CLOCK_AMPM_RE.search(text)
    if m:
        hour = int(m.group("hour"))
        minute = int(m.group("minute") or 0)
        ampm = m.group("ampm").replace(".", "").lower()
        matched_span = m.span()
    else:
        m = _CLOCK_BAJE_RE.search(text)
        if m:
            hour = int(m.group("hour"))
            minute = int(m.group("minute") or (30 if m.group("saade") else 0))
            matched_span = m.span()
            is_12h_ambiguous = True
        else:
            m = _CLOCK_24H_RE.search(text)
            if m:
                hour = int(m.group("hour"))
                minute = int(m.group("minute"))
                matched_span = m.span()
            else:
                m = _CLOCK_PERIOD_HOUR_RE.search(text)
                if m:
                    explicit_period = m.group("period").lower()
                    hour = int(m.group("hour"))
                    minute = int(m.group("minute") or 0)
                    matched_span = m.span()

    if hour is None or matched_span is None:
        return None, text
    if minute < 0 or minute > 59:
        return None, text

    period_match = _PERIOD_WORD_RE.search(text)
    period = explicit_period or (period_match.group("period").lower() if period_match else None)
    day_match = _DAY_WORD_RE.search(text)
    day_word = day_match.group("day").lower() if day_match else None

    midnight_end_of_day = False
    if ampm is not None:
        if hour < 1 or hour > 12:
            return None, text
        if ampm == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
        is_12h_ambiguous = False
    elif period is not None:
        if hour < 0 or hour > 23:
            return None, text
        if period in ("subah", "savere", "morning"):
            if hour == 12:
                hour = 0
        elif period in ("dopahar", "afternoon"):
            if 1 <= hour <= 6:
                hour += 12
        elif period in ("shaam", "sham", "evening"):
            if 1 <= hour <= 11:
                hour += 12
        elif period in ("raat", "night"):
            if 1 <= hour <= 11:
                hour += 12
            elif hour == 12:
                hour = 0
                midnight_end_of_day = True
        is_12h_ambiguous = False
    else:
        if hour < 0 or hour > 23:
            return None, text

    day_offset: Optional[int] = None
    if day_word in ("kal", "tomorrow"):
        day_offset = 1
    elif day_word in ("parso", "day after tomorrow"):
        day_offset = 2
    elif day_word in ("aaj", "today"):
        day_offset = 0

    eff_day_offset = (day_offset or 0) + (1 if midnight_end_of_day else 0)
    base_date = ref.date() + timedelta(days=eff_day_offset)
    target = datetime(
        year=base_date.year,
        month=base_date.month,
        day=base_date.day,
        hour=hour,
        minute=minute,
        second=0,
        microsecond=0,
        tzinfo=ref.tzinfo,
    )

    if day_offset is None or day_offset == 0:
        if target <= ref:
            if is_12h_ambiguous and 1 <= hour <= 11:
                pm_candidate = target + timedelta(hours=12)
                if pm_candidate > ref:
                    target = pm_candidate
                else:
                    target = target + timedelta(days=1)
            else:
                target = target + timedelta(days=1)

    delta_secs = (target - ref).total_seconds()
    if delta_secs <= 0 or delta_secs > MAX_ALARM_SECONDS:
        return None, text

    # Build cleaned text without the matched clock, day, and period tokens
    cleaned = text[: matched_span[0]] + " " + text[matched_span[1] :]
    cleaned = _DAY_WORD_RE.sub(" ", cleaned)
    cleaned = _PERIOD_WORD_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return float(delta_secs), cleaned


def format_duration(seconds: float) -> str:
    """Format seconds cleanly for speech/HUD (e.g. '10 minutes', '1 hour 15 minutes', '30 seconds')."""
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return f"{secs} second" if secs == 1 else f"{secs} seconds"
    hours, rem = divmod(secs, 3600)
    mins, rem_secs = divmod(rem, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours} hour" if hours == 1 else f"{hours} hours")
    if mins:
        parts.append(f"{mins} minute" if mins == 1 else f"{mins} minutes")
    if not hours and rem_secs:
        parts.append(f"{rem_secs} seconds")
    return " ".join(parts) or "0 seconds"


def _strip_clock_tokens(text: str) -> str:
    out = _CLOCK_AMPM_RE.sub(" ", text)
    out = _CLOCK_BAJE_RE.sub(" ", out)
    out = _CLOCK_24H_RE.sub(" ", out)
    out = _CLOCK_PERIOD_HOUR_RE.sub(" ", out)
    out = _DAY_WORD_RE.sub(" ", out)
    out = _PERIOD_WORD_RE.sub(" ", out)
    return re.sub(r"\s+", " ", out).strip(" .,!?")


def _extract_reminder_label(original: str) -> str:
    """Pull out the human reminder label (e.g. 'paani peena hai', 'gym jana hai', 'stretch') if present."""
    # Common phrasing: "... yaad dilana <label>", "... reminder lagao <label>", "remind me ... to <label>"
    m = re.search(
        r"\b(?:"
        r"yaad\s+dilana|yaad\s+dila\s+dena|yaad\s+dila\s+do|"
        r"(?:timer|reminder|alarm)\s+(?:lagao|laga\s+do|set\s+karo|chalu\s+karo)|"
        r"remind\s+me(?:\s+in\s+[^,]+?)?\s+(?:to|about|for)|"
        r"for"
        r")\s+(.+)$",
        original,
        re.IGNORECASE,
    )
    if m:
        candidate = m.group(1).strip(" .,!?")
        # Strip duration & clock-time boilerplate if the user said "timer for 10 minutes" or "alarm for 7:30 am"
        candidate = _DURATION_RE.sub(" ", candidate)
        candidate = _strip_clock_tokens(candidate)
        candidate = re.sub(
            r"^(?:to|ki|ke\s+liye|ka|timer|reminder|alarm|lagao|laga\s+do|set\s+karo|kar\s+do)\b",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip(" .,!?")
        if candidate and candidate.lower() not in (
            "timer",
            "reminder",
            "alarm",
            "baad",
            "mein",
            "me",
            "lagao",
            "laga do",
        ):
            return candidate
    return ""


def send_windows_notification(title: str, message: str) -> None:
    """Trigger a lightweight non-blocking Windows tray balloon notification via PowerShell."""
    if sys.platform != "win32":
        return
    safe_title = title.replace("'", "''").replace("\r", " ").replace("\n", " ")
    safe_msg = message.replace("'", "''").replace("\r", " ").replace("\n", " ")
    ps_script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$n = New-Object System.Windows.Forms.NotifyIcon; "
        "$n.Icon = [System.Drawing.SystemIcons]::Information; "
        f"$n.BalloonTipTitle = '{safe_title}'; "
        f"$n.BalloonTipText = '{safe_msg}'; "
        "$n.Visible = $true; "
        "$n.ShowBalloonTip(5000); "
        "Start-Sleep -Milliseconds 5200; "
        "$n.Dispose()"
    )
    try:
        popen_kwargs: dict[str, object] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if create_no_window:
            popen_kwargs["creationflags"] = create_no_window
        proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
            **popen_kwargs,  # type: ignore[arg-type]
        )
        reap_popen_async(proc, timeout=10.0)
    except Exception as e:
        logger.debug("Windows notification failed: %s", e)


def send_macos_notification(title: str, message: str) -> None:
    """Display a native desktop notification (macOS osascript banner or Windows PowerShell balloon)."""
    if sys.platform == "win32":
        send_windows_notification(title, message)
        return
    if sys.platform != "darwin":
        return
    safe_title = title.replace("\\", "\\\\").replace('"', '\\"')
    safe_msg = message.replace("\\", "\\\\").replace('"', '\\"')
    script = f'display notification "{safe_msg}" with title "{safe_title}" sound name "Glass"'
    try:
        subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=3.0, check=False)
    except Exception as e:
        logger.debug("macOS notification failed: %s", e)


@dataclass
class ActiveTimer:
    timer_id: int
    label: str
    duration_seconds: float
    fire_at: float
    fire_at_epoch: float
    handle: Optional[threading.Timer] = None


@dataclass
class TodoItem:
    todo_id: int
    text: str
    done: bool
    created_at: str


@dataclass
class NoteTimerResult:
    matched: bool
    title: str = ""
    message: str = ""
    speak: bool = True


class NotesAndTimersManager:
    """
    Handles hands-free voice notes (`~/.perla/notes.md`), restart-safe alarms/timers,
    and persistent todos (`~/.perla/tasks_state.json`).
    All commands execute locally in ~1 ms without hitting an LLM.
    """

    def __init__(
        self,
        notes_path: Optional[Path] = None,
        on_timer_fired: Optional[Callable[[str, str], None]] = None,
        state_path: Optional[Path] = None,
    ) -> None:
        self.notes_path = notes_path or (Path.home() / ".perla" / "notes.md")
        self._state_path_override: Optional[Path] = state_path
        self.on_timer_fired = on_timer_fired
        self._lock = threading.RLock()
        self._timers: dict[int, ActiveTimer] = {}
        self._todos: list[TodoItem] = []
        self._next_id: int = 1
        self._next_todo_id: int = 1
        self._loaded_state_path: Optional[Path] = None
        self._loaded_mtime_ns: Optional[int] = None
        self._sched_stop = threading.Event()
        self._sched_wake = threading.Event()
        self._sched_thread: Optional[threading.Thread] = None

    def _file_lock(self) -> threading.RLock:
        return _get_tasks_file_lock(self.state_path)

    def _ensure_scheduler_locked(self) -> None:
        """Start the lightweight wall-clock alarm scheduler thread (sleep-resilient on macOS)."""
        if self._sched_thread is not None and self._sched_thread.is_alive():
            return
        self._sched_stop.clear()
        self._sched_thread = threading.Thread(
            target=self._scheduler_loop,
            name="perla-timer-scheduler",
            daemon=True,
        )
        self._sched_thread.start()

    def _scheduler_loop(self) -> None:
        """Wall-clock `fire_at_epoch` loop so OS sleep never delays pending alarms."""
        while not self._sched_stop.is_set():
            due_ids: list[int] = []
            wait_sec = 0.5
            now_epoch = time.time()
            with self._lock:
                if not self._timers:
                    self._sched_thread = None
                    return
                soonest = float("inf")
                for tid, entry in list(self._timers.items()):
                    rem = entry.fire_at_epoch - now_epoch
                    if rem <= 0.0:
                        due_ids.append(tid)
                    elif rem < soonest:
                        soonest = rem
                if not due_ids and soonest < float("inf"):
                    # Cap wake interval to 0.5s so macOS sleep wakeups fire alarms within <=0.5s
                    wait_sec = max(0.01, min(0.5, soonest))

            for tid in due_ids:
                self._on_fire(tid)

            if not due_ids:
                self._sched_wake.wait(timeout=wait_sec)
                self._sched_wake.clear()

    @property
    def state_path(self) -> Path:
        if self._state_path_override is not None:
            return self._state_path_override
        return self.notes_path.parent / "tasks_state.json"

    @state_path.setter
    def state_path(self, value: Optional[Path]) -> None:
        self._state_path_override = value
        self._loaded_state_path = None
        self._loaded_mtime_ns = None

    # ------------------------------------------------------------------
    # Atomic JSON Persistence (timers + todos)
    # ------------------------------------------------------------------

    def _read_state_file(self, path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {"version": 1, "timers": [], "todos": []}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Failed to read tasks state %s: %s", path, e)
        return {"version": 1, "timers": [], "todos": []}

    def _ensure_todos_loaded_locked(self) -> None:
        path = self.state_path
        cur_mtime = _stat_mtime_ns(path)
        if self._loaded_state_path == path and self._loaded_mtime_ns == cur_mtime:
            return
        self._loaded_state_path = path
        self._loaded_mtime_ns = cur_mtime
        self._todos = []
        self._next_todo_id = 1
        if cur_mtime is None:
            return
        data = self._read_state_file(path)
        raw_todos = data.get("todos")
        if isinstance(raw_todos, list):
            for entry in raw_todos:
                if not isinstance(entry, dict):
                    continue
                text = str(entry.get("text") or "").strip()
                if not text:
                    continue
                tid = int(entry.get("id") or self._next_todo_id)
                self._next_todo_id = max(self._next_todo_id, tid + 1)
                self._todos.append(
                    TodoItem(
                        todo_id=tid,
                        text=text,
                        done=bool(entry.get("done", False)),
                        created_at=str(entry.get("created_at") or ""),
                    )
                )

    def _save_state_locked(self) -> None:
        path = self.state_path
        payload = {
            "version": 1,
            "timers": [
                {
                    "id": t.timer_id,
                    "label": t.label,
                    "duration_seconds": t.duration_seconds,
                    "fire_at_epoch": t.fire_at_epoch,
                }
                for t in sorted(self._timers.values(), key=lambda x: x.fire_at_epoch)
            ],
            "todos": [
                {
                    "id": td.todo_id,
                    "text": td.text,
                    "done": td.done,
                    "created_at": td.created_at,
                }
                for td in self._todos
            ],
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, path)
            self._loaded_state_path = path
            self._loaded_mtime_ns = _stat_mtime_ns(path)
        except OSError as e:
            logger.warning("Failed to persist tasks state %s: %s", path, e)

    def restore_pending(self) -> int:
        """Reload saved future alarms/timers & todos from disk and re-arm daemon handles."""
        path = self.state_path
        now_epoch = time.time()
        now_mono = time.monotonic()

        restored = 0
        pruned_expired = False

        with _get_tasks_file_lock(path):
            with self._lock:
                cur_mtime = _stat_mtime_ns(path)
                data = self._read_state_file(path)

                # Cancel any existing RAM handles before re-arming from disk
                for existing in self._timers.values():
                    if existing.handle is not None:
                        existing.handle.cancel()
                self._timers.clear()

                # Reload todos
                self._todos = []
                self._next_todo_id = 1
                raw_todos = data.get("todos")
                if isinstance(raw_todos, list):
                    for entry in raw_todos:
                        if not isinstance(entry, dict):
                            continue
                        text = str(entry.get("text") or "").strip()
                        if not text:
                            continue
                        td_id = int(entry.get("id") or self._next_todo_id)
                        self._next_todo_id = max(self._next_todo_id, td_id + 1)
                        self._todos.append(
                            TodoItem(
                                todo_id=td_id,
                                text=text,
                                done=bool(entry.get("done", False)),
                                created_at=str(entry.get("created_at") or ""),
                            )
                        )
                self._loaded_state_path = path
                self._loaded_mtime_ns = cur_mtime

                # Reload and re-arm future timers/alarms
                raw_timers = data.get("timers")
                if isinstance(raw_timers, list):
                    for entry in raw_timers:
                        if not isinstance(entry, dict):
                            continue
                        try:
                            fire_at_epoch = float(entry["fire_at_epoch"])
                            duration_seconds = float(entry.get("duration_seconds") or 0.0)
                            tid = int(entry.get("id") or self._next_id)
                        except (KeyError, TypeError, ValueError):
                            pruned_expired = True
                            continue

                        remaining = fire_at_epoch - now_epoch
                        if remaining <= 0.1 or remaining > MAX_ALARM_SECONDS:
                            pruned_expired = True
                            continue

                        label = re.sub(r"\s+", " ", str(entry.get("label") or "")).strip()
                        self._next_id = max(self._next_id, tid + 1)
                        self._timers[tid] = ActiveTimer(
                            timer_id=tid,
                            label=label,
                            duration_seconds=duration_seconds if duration_seconds > 0 else remaining,
                            fire_at=now_mono + remaining,
                            fire_at_epoch=fire_at_epoch,
                            handle=None,
                        )
                        restored += 1

                if restored > 0:
                    self._ensure_scheduler_locked()
                    self._sched_wake.set()

                if pruned_expired and path.is_file():
                    self._save_state_locked()

        return restored

    def shutdown(self) -> None:
        """Cancel in-memory timer handles on exit WITHOUT wiping future entries from tasks_state.json."""
        self._sched_stop.set()
        self._sched_wake.set()
        with self._lock:
            for entry in self._timers.values():
                if entry.handle is not None:
                    entry.handle.cancel()
            self._timers.clear()
            sched = self._sched_thread
            self._sched_thread = None
        if sched is not None and sched.is_alive():
            sched.join(timeout=1.0)

    def saved_future_timer_count(self) -> int:
        """Read-only count of future persisted timers/alarms (for perla-doctor)."""
        now_epoch = time.time()
        with self._lock:
            if self._timers:
                return sum(1 for t in self._timers.values() if t.fire_at_epoch > now_epoch)
        path = self.state_path
        if not path.is_file():
            return 0
        data = self._read_state_file(path)
        raw_timers = data.get("timers")
        if not isinstance(raw_timers, list):
            return 0
        count = 0
        for entry in raw_timers:
            if isinstance(entry, dict):
                try:
                    if float(entry.get("fire_at_epoch", 0.0)) > now_epoch:
                        count += 1
                except (TypeError, ValueError):
                    pass
        return count

    # ------------------------------------------------------------------
    # Notes
    # ------------------------------------------------------------------

    def save_note(self, content: str) -> NoteTimerResult:
        clean = re.sub(r"\s+", " ", (content or "")).strip()
        if not clean:
            return NoteTimerResult(
                matched=True,
                title="Perla · Note",
                message="Note mein kya likhna hai? Jaise bolo: note save karo kal meeting hai.",
            )
        try:
            self.notes_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.notes_path.exists():
                self.notes_path.write_text("# Perla Voice Notes\n\n", encoding="utf-8")
            ts = datetime.now().strftime("%Y-%m-%d %H:%M")
            with open(self.notes_path, "a", encoding="utf-8") as f:
                f.write(f"- [{ts}] {clean}\n")
        except OSError as e:
            logger.warning("Failed to save voice note: %s", e)
            return NoteTimerResult(
                matched=True,
                title="Perla · Note Error",
                message="Note save karne mein error aa gaya.",
            )
        return NoteTimerResult(
            matched=True,
            title="Perla · Note Saved",
            message=f"Note save kar diya: {clean}",
        )

    def read_recent_notes(self, limit: int = 3) -> NoteTimerResult:
        if not self.notes_path.is_file():
            return NoteTimerResult(
                matched=True,
                title="Perla · Notes",
                message="Abhi koi saved note nahi hai.",
            )
        try:
            lines = [
                ln.strip()
                for ln in self.notes_path.read_text(encoding="utf-8").splitlines()
                if ln.strip().startswith("- ")
            ]
        except OSError:
            lines = []

        if not lines:
            return NoteTimerResult(
                matched=True,
                title="Perla · Notes",
                message="Abhi koi saved note nahi hai.",
            )

        recent = lines[-limit:]
        spoken_items: list[str] = []
        for idx, raw in enumerate(reversed(recent), 1):
            body = re.sub(r"^-\s*\[[^\]]+\]\s*", "", raw).strip()
            spoken_items.append(f"{idx}. {body}")
        joined = " ".join(spoken_items)
        return NoteTimerResult(
            matched=True,
            title=f"Perla · Last {len(recent)} Notes",
            message=f"Tumhare recent notes hain: {joined}",
        )

    # ------------------------------------------------------------------
    # Persistent Todos
    # ------------------------------------------------------------------

    def pending_todo_count(self) -> int:
        with self._file_lock():
            with self._lock:
                self._ensure_todos_loaded_locked()
                return sum(1 for td in self._todos if not td.done)

    def get_pending_todos(self, limit: int = 5) -> list[str]:
        """Return text of pending todo items (oldest-first, up to `limit`)."""
        with self._file_lock():
            with self._lock:
                self._ensure_todos_loaded_locked()
                return [td.text for td in self._todos if not td.done][: max(0, int(limit))]

    def add_todo_item(self, text: str) -> dict[str, Any]:
        """Add a todo item under the canonical per-path lock and return its serialized dict."""
        clean = re.sub(r"\s+", " ", (text or "")).strip()
        with self._file_lock():
            with self._lock:
                self._ensure_todos_loaded_locked()
                tid = self._next_todo_id
                self._next_todo_id += 1
                item = TodoItem(
                    todo_id=tid,
                    text=clean,
                    done=False,
                    created_at=datetime.now().isoformat(timespec="seconds"),
                )
                self._todos.append(item)
                self._save_state_locked()
                return {
                    "id": item.todo_id,
                    "text": item.text,
                    "done": item.done,
                    "created_at": item.created_at,
                }

    def toggle_todo_item(self, todo_id: int) -> Optional[dict[str, Any]]:
        """Toggle a todo's done state by ID under the canonical per-path lock."""
        with self._file_lock():
            with self._lock:
                self._ensure_todos_loaded_locked()
                for td in self._todos:
                    if td.todo_id == todo_id:
                        td.done = not td.done
                        self._save_state_locked()
                        return {
                            "id": td.todo_id,
                            "text": td.text,
                            "done": td.done,
                            "created_at": td.created_at,
                        }
                return None

    def delete_todo_item(self, todo_id: int) -> bool:
        """Delete a todo by ID under the canonical per-path lock."""
        with self._file_lock():
            with self._lock:
                self._ensure_todos_loaded_locked()
                kept = [td for td in self._todos if td.todo_id != todo_id]
                if len(kept) == len(self._todos):
                    return False
                self._todos = kept
                self._save_state_locked()
                return True

    def add_todo(self, text: str) -> NoteTimerResult:
        clean = re.sub(r"\s+", " ", (text or "")).strip(" .,!?")
        if not clean:
            return NoteTimerResult(
                matched=True,
                title="Perla · Todos",
                message="Todo mein kya add karna hai? Jaise bolo: todo add karo PR review karna hai.",
            )
        with self._file_lock():
            with self._lock:
                self._ensure_todos_loaded_locked()
                tid = self._next_todo_id
                self._next_todo_id += 1
                self._todos.append(
                    TodoItem(
                        todo_id=tid,
                        text=clean,
                        done=False,
                        created_at=datetime.now().isoformat(timespec="seconds"),
                    )
                )
                self._save_state_locked()
                pending = sum(1 for td in self._todos if not td.done)
        return NoteTimerResult(
            matched=True,
            title=f"Perla · Todo Added ({pending} pending)",
            message=f"Todo add kar diya: {clean}.",
        )

    def list_todos(self) -> NoteTimerResult:
        with self._file_lock():
            with self._lock:
                self._ensure_todos_loaded_locked()
                pending = [td for td in self._todos if not td.done]
        if not pending:
            return NoteTimerResult(
                matched=True,
                title="Perla · Todos",
                message="Abhi koi pending task nahi hai — sab clear hai!",
            )
        items = [f"{idx}. {td.text}" for idx, td in enumerate(pending[:8], 1)]
        extra = f" aur {len(pending) - 8} aur." if len(pending) > 8 else ""
        return NoteTimerResult(
            matched=True,
            title=f"Perla · {len(pending)} Pending Task(s)",
            message=f"Tumhare {len(pending)} pending tasks hain: {' '.join(items)}{extra}",
        )

    def complete_todo(self, target: str) -> NoteTimerResult:
        raw = re.sub(r"\s+", " ", (target or "")).strip(" .,!?")
        if not raw:
            return NoteTimerResult(
                matched=True,
                title="Perla · Todos",
                message="Kaunsa task complete karna hai? Number ya naam batao.",
            )
        with self._file_lock():
            with self._lock:
                self._ensure_todos_loaded_locked()
                pending = [td for td in self._todos if not td.done]
                if not pending:
                    return NoteTimerResult(
                        matched=True,
                        title="Perla · Todos",
                        message="Abhi koi pending task nahi hai.",
                    )

                chosen: Optional[TodoItem] = None
                idx_num: Optional[int] = None
                num_token = re.sub(r"^(?:number|no\.?|#)\s*", "", raw, flags=re.IGNORECASE).strip().lower()
                if num_token.isdigit():
                    idx_num = int(num_token)
                elif num_token in _ORDINAL_TO_INDEX:
                    idx_num = _ORDINAL_TO_INDEX[num_token]

                if idx_num is not None:
                    if 1 <= idx_num <= len(pending):
                        chosen = pending[idx_num - 1]
                    else:
                        for td in pending:
                            if td.todo_id == idx_num:
                                chosen = td
                                break
                else:
                    q_low = raw.lower()
                    for td in pending:
                        if q_low in td.text.lower():
                            chosen = td
                            break

                if chosen is None:
                    return NoteTimerResult(
                        matched=True,
                        title="Perla · Todos",
                        message=f"Pending tasks mein '{raw}' nahi mila.",
                    )

                chosen.done = True
                self._save_state_locked()
                remaining = sum(1 for td in self._todos if not td.done)

        rem_msg = f" Ab {remaining} pending." if remaining else " Saare tasks complete ho gaye!"
        return NoteTimerResult(
            matched=True,
            title="Perla · Task Done",
            message=f"Task complete mark kar diya: {chosen.text}.{rem_msg}",
        )

    # ------------------------------------------------------------------
    # Timers & Clock-Time Alarms
    # ------------------------------------------------------------------

    def set_timer(
        self,
        duration_seconds: float,
        label: str = "",
        *,
        max_seconds: float = MAX_TIMER_SECONDS,
        clock_time_hint: str = "",
    ) -> NoteTimerResult:
        if duration_seconds <= 0:
            return NoteTimerResult(
                matched=True,
                title="Perla · Timer",
                message="Valid time batao — jaise 5 minutes ya 30 seconds.",
            )
        if duration_seconds > max_seconds:
            limit_desc = "7 days" if max_seconds > MAX_TIMER_SECONDS else "24 hours"
            return NoteTimerResult(
                matched=True,
                title="Perla · Timer Limit",
                message=f"Timer maximum {limit_desc} tak set kar sakte hain.",
            )

        clean_label = re.sub(r"\s+", " ", (label or "")).strip()
        with self._file_lock():
            with self._lock:
                self._ensure_todos_loaded_locked()
                tid = self._next_id
                self._next_id += 1
                fire_at = time.monotonic() + duration_seconds
                fire_at_epoch = time.time() + duration_seconds
                self._timers[tid] = ActiveTimer(
                    timer_id=tid,
                    label=clean_label,
                    duration_seconds=duration_seconds,
                    fire_at=fire_at,
                    fire_at_epoch=fire_at_epoch,
                    handle=None,
                )
                self._save_state_locked()
                self._ensure_scheduler_locked()
                self._sched_wake.set()

        dur_str = format_duration(duration_seconds)
        if clock_time_hint:
            if clean_label:
                msg = f"Done! {clock_time_hint} ({dur_str} baad) yaad dila doongi: {clean_label}."
                title = f"Perla · Alarm ({clock_time_hint})"
            else:
                msg = f"Done! {clock_time_hint} ({dur_str} baad) ka alarm set kar diya hai."
                title = f"Perla · Alarm ({clock_time_hint})"
        elif clean_label:
            msg = f"Done! {dur_str} baad yaad dila doongi: {clean_label}."
            title = f"Perla · Reminder ({dur_str})"
        else:
            msg = f"Done! {dur_str} ka timer laga diya hai."
            title = f"Perla · Timer ({dur_str})"
        return NoteTimerResult(matched=True, title=title, message=msg)

    def _on_fire(self, timer_id: int) -> None:
        with self._file_lock():
            with self._lock:
                entry = self._timers.pop(timer_id, None)
                if entry is not None:
                    self._ensure_todos_loaded_locked()
                    self._save_state_locked()
        if entry is None:
            return
        dur_str = format_duration(entry.duration_seconds)
        if entry.label:
            title = "Perla · Reminder"
            msg = f"Time up! Yaad dilana tha: {entry.label}."
        else:
            title = "Perla · Timer Done"
            msg = f"Time up! Tumhara {dur_str} ka timer poora ho gaya hai."

        send_macos_notification(title, msg)
        if self.on_timer_fired is not None:
            try:
                self.on_timer_fired(title, msg)
            except Exception as e:
                logger.debug("Timer callback error: %s", e)

    def timer_status(self) -> NoteTimerResult:
        now_epoch = time.time()
        with self._lock:
            active = sorted(self._timers.values(), key=lambda t: t.fire_at_epoch)
        if not active:
            return NoteTimerResult(
                matched=True,
                title="Perla · Timers",
                message="Abhi koi active timer nahi chal raha.",
            )
        parts: list[str] = []
        for entry in active:
            rem = max(0.0, entry.fire_at_epoch - now_epoch)
            rem_str = format_duration(rem)
            if entry.label:
                parts.append(f"{entry.label} mein {rem_str} bache hain")
            else:
                parts.append(f"{rem_str} bache hain")
        return NoteTimerResult(
            matched=True,
            title=f"Perla · {len(active)} Active Timer(s)",
            message="; ".join(parts) + ".",
        )

    def cancel_all(self) -> NoteTimerResult:
        with self._file_lock():
            with self._lock:
                self._ensure_todos_loaded_locked()
                count = len(self._timers)
                for entry in self._timers.values():
                    if entry.handle is not None:
                        entry.handle.cancel()
                self._timers.clear()
                if count > 0 or self.state_path.is_file():
                    self._save_state_locked()
                self._sched_wake.set()
        if count == 0:
            return NoteTimerResult(
                matched=True,
                title="Perla · Timers",
                message="Koi active timer nahi tha.",
            )
        return NoteTimerResult(
            matched=True,
            title="Perla · Timer Cancelled",
            message=f"{count} timer cancel kar diya." if count == 1 else f"Saare {count} timers cancel kar diye.",
        )

    @property
    def active_timer_count(self) -> int:
        with self._lock:
            return len(self._timers)

    def get_upcoming_timers(self, within_seconds: Optional[float] = None) -> list[dict[str, Any]]:
        """Return active timers/alarms sorted by soonest firing time."""
        now_wall = time.time()
        with self._lock:
            entries = sorted(self._timers.values(), key=lambda t: t.fire_at_epoch)
            out: list[dict[str, Any]] = []
            for entry in entries:
                rem = max(0.0, entry.fire_at_epoch - now_wall)
                if within_seconds is not None and rem > within_seconds:
                    continue
                fire_epoch = entry.fire_at_epoch or (now_wall + rem)
                out.append(
                    {
                        "id": f"timer:{entry.timer_id}:{int(fire_epoch)}",
                        "label": entry.label or "Reminder",
                        "remaining_seconds": rem,
                        "fire_epoch": fire_epoch,
                    }
                )
            return out

    # ------------------------------------------------------------------
    # Unified Voice Command Router
    # ------------------------------------------------------------------

    def handle(self, text: str) -> NoteTimerResult:
        cleaned = (text or "").strip(" .,!?")
        if not cleaned:
            return NoteTimerResult(matched=False)

        # 1. Read saved notes
        if _READ_NOTES_RE.search(cleaned):
            return self.read_recent_notes()

        # 2. Save a voice note
        for pat in _SAVE_NOTE_PATTERNS:
            m = pat.match(cleaned)
            if m:
                return self.save_note(m.group(1))

        # 3. Persistent Todos (list / mark done / add)
        if _TODO_LIST_RE.match(cleaned):
            return self.list_todos()

        for pat in _TODO_DONE_PATTERNS:
            m = pat.match(cleaned)
            if m:
                return self.complete_todo(m.group(1))

        for pat in _TODO_ADD_PATTERNS:
            m = pat.match(cleaned)
            if m:
                return self.add_todo(m.group(1))

        # 4. Cancel active timer(s) / alarm(s)
        if _TIMER_CANCEL_RE.search(cleaned):
            return self.cancel_all()

        # 5. Check timer / alarm status
        if _TIMER_STATUS_RE.search(cleaned):
            return self.timer_status()

        # 6. Set a duration timer or clock-time alarm (never hijack coding questions about timers)
        if _TIMER_HINT_RE.search(cleaned):
            secs, _ = parse_duration_seconds(cleaned)
            if secs is not None:
                label = _extract_reminder_label(cleaned)
                return self.set_timer(secs, label=label)

            clock_secs, _ = parse_clock_time_seconds(cleaned)
            if clock_secs is not None:
                label = _extract_reminder_label(cleaned)
                fire_dt = datetime.now().astimezone() + timedelta(seconds=clock_secs)
                clock_str = fire_dt.strftime("%I:%M %p").lstrip("0")
                return self.set_timer(
                    clock_secs,
                    label=label,
                    max_seconds=MAX_ALARM_SECONDS,
                    clock_time_hint=clock_str,
                )

            if _TIMER_COMMAND_RE.search(cleaned) and len(cleaned.split()) <= 10:
                return NoteTimerResult(
                    matched=True,
                    title="Perla · Timer",
                    message="Kitne time ka timer ya reminder lagana hai? Jaise bolo: 10 minute baad yaad dilana.",
                )

        return NoteTimerResult(matched=False)
