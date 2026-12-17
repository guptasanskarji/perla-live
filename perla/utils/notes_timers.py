"""Hands-free voice notes, timers, and reminders with native macOS notifications (~0 MB RAM)."""

from __future__ import annotations

import logging
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

MAX_TIMER_SECONDS = 24 * 3600  # 24 hours safety cap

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

_TIMER_STATUS_RE = re.compile(
    r"\b(?:check|show|list|active)\s+(?:my\s+)?timers?\b|"
    r"\btimers?\s+(?:check\s+karo|status|batao|kitna)\b|"
    r"\bkitna\s+time\s+bacha\s+hai\b|"
    r"\bhow\s+much\s+time\s+(?:is\s+)?left\b",
    re.IGNORECASE,
)

_TIMER_CANCEL_RE = re.compile(
    r"\b(?:cancel|stop|clear|delete|remove)\s+(?:all\s+|my\s+|the\s+)?timers?\b|"
    r"\b(?:all\s+)?timers?\s+(?:cancel|band|stop|hat[ao])\b|"
    r"\b(?:cancel|stop)\s+(?:all\s+|my\s+|the\s+)?reminders?\b",
    re.IGNORECASE,
)

_TIMER_HINT_RE = re.compile(
    r"\b(?:timer|remind\s+me|reminder|yaad\s+dila(?:na|do|dena)?|alarm)\b",
    re.IGNORECASE,
)

_TIMER_COMMAND_RE = re.compile(
    r"\b(?:set\s+(?:a\s+)?(?:timer|reminder|alarm)|start\s+(?:a\s+)?timer|"
    r"(?:timer|reminder|alarm)\s+(?:lagao|laga\s+do|set\s+karo|chalu\s+karo)|"
    r"remind\s+me|yaad\s+dila(?:na|do|dena)?)\b",
    re.IGNORECASE,
)

_NUM_TOKEN_PATTERN = (
    r"(?:\d+(?:\.\d+)?|"
    + "|".join(sorted((re.escape(k) for k in _NUMBER_WORDS.keys()), key=len, reverse=True))
    + r")"
)
_UNIT_TOKEN_PATTERN = (
    r"(?:" + "|".join(sorted((re.escape(k) for k in _UNIT_MULTIPLIERS.keys()), key=len, reverse=True)) + r")"
)
_DURATION_RE = re.compile(
    rf"\b(?P<num>{_NUM_TOKEN_PATTERN})\s*(?:an\s+)?(?P<unit>{_UNIT_TOKEN_PATTERN})\b",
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
        raw_num = m.group("num").lower().strip()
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


def _extract_reminder_label(original: str) -> str:
    """Pull out the human reminder label (e.g. 'paani peena hai' or 'stretch') if present."""
    # Common phrasing: "... yaad dilana <label>" or "remind me in 5 min to <label>"
    m = re.search(
        r"\b(?:yaad\s+dilana|yaad\s+dila\s+dena|yaad\s+dila\s+do|remind\s+me(?:\s+in\s+[^,]+?)?\s+(?:to|about|for)|for)\s+(.+)$",
        original,
        re.IGNORECASE,
    )
    if m:
        candidate = m.group(1).strip(" .,!?")
        # Strip trailing duration/command boilerplate if the user said "timer for 10 minutes"
        candidate = _DURATION_RE.sub("", candidate).strip(" .,!?")
        candidate = re.sub(
            r"^(?:to|ki|ke\s+liye|ka|timer|lagao|laga\s+do|set\s+karo|kar\s+do)\b",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip(" .,!?")
        if candidate and candidate.lower() not in ("timer", "reminder", "alarm", "baad", "mein", "me"):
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
        subprocess.Popen(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
            **popen_kwargs,  # type: ignore[arg-type]
        )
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
    handle: threading.Timer


@dataclass
class NoteTimerResult:
    matched: bool
    title: str = ""
    message: str = ""
    speak: bool = True


class NotesAndTimersManager:
    """
    Handles hands-free voice notes (`~/.perla/notes.md`) and concurrent timers/reminders.
    All commands execute locally in ~1 ms without hitting an LLM.
    """

    def __init__(
        self,
        notes_path: Optional[Path] = None,
        on_timer_fired: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.notes_path = notes_path or (Path.home() / ".perla" / "notes.md")
        self.on_timer_fired = on_timer_fired
        self._lock = threading.Lock()
        self._timers: dict[int, ActiveTimer] = {}
        self._next_id: int = 1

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
    # Timers & Reminders
    # ------------------------------------------------------------------

    def set_timer(self, duration_seconds: float, label: str = "") -> NoteTimerResult:
        if duration_seconds <= 0:
            return NoteTimerResult(
                matched=True,
                title="Perla · Timer",
                message="Valid time batao — jaise 5 minutes ya 30 seconds.",
            )
        if duration_seconds > MAX_TIMER_SECONDS:
            return NoteTimerResult(
                matched=True,
                title="Perla · Timer Limit",
                message="Timer maximum 24 hours tak set kar sakte hain.",
            )

        clean_label = re.sub(r"\s+", " ", (label or "")).strip()
        with self._lock:
            tid = self._next_id
            self._next_id += 1
            fire_at = time.monotonic() + duration_seconds
            handle = threading.Timer(duration_seconds, self._on_fire, args=(tid,))
            handle.daemon = True
            self._timers[tid] = ActiveTimer(
                timer_id=tid,
                label=clean_label,
                duration_seconds=duration_seconds,
                fire_at=fire_at,
                handle=handle,
            )
            handle.start()

        dur_str = format_duration(duration_seconds)
        if clean_label:
            msg = f"Done! {dur_str} baad yaad dila doongi: {clean_label}."
            title = f"Perla · Reminder ({dur_str})"
        else:
            msg = f"Done! {dur_str} ka timer laga diya hai."
            title = f"Perla · Timer ({dur_str})"
        return NoteTimerResult(matched=True, title=title, message=msg)

    def _on_fire(self, timer_id: int) -> None:
        with self._lock:
            entry = self._timers.pop(timer_id, None)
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
        now = time.monotonic()
        with self._lock:
            active = sorted(self._timers.values(), key=lambda t: t.fire_at)
        if not active:
            return NoteTimerResult(
                matched=True,
                title="Perla · Timers",
                message="Abhi koi active timer nahi chal raha.",
            )
        parts: list[str] = []
        for entry in active:
            rem = max(0.0, entry.fire_at - now)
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
        with self._lock:
            count = len(self._timers)
            for entry in self._timers.values():
                entry.handle.cancel()
            self._timers.clear()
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

        # 3. Cancel active timer(s)
        if _TIMER_CANCEL_RE.search(cleaned):
            return self.cancel_all()

        # 4. Check timer status / remaining time
        if _TIMER_STATUS_RE.search(cleaned):
            return self.timer_status()

        # 5. Set a timer or reminder (never hijack coding questions like "how does a timer work in JS?")
        if _TIMER_HINT_RE.search(cleaned):
            secs, _ = parse_duration_seconds(cleaned)
            if secs is not None:
                label = _extract_reminder_label(cleaned)
                return self.set_timer(secs, label=label)
            if _TIMER_COMMAND_RE.search(cleaned) and len(cleaned.split()) <= 10:
                return NoteTimerResult(
                    matched=True,
                    title="Perla · Timer",
                    message="Kitne time ka timer ya reminder lagana hai? Jaise bolo: 10 minute baad yaad dilana.",
                )

        return NoteTimerResult(matched=False)
