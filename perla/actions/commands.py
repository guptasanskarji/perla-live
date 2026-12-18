"""Instant zero-LLM macOS/Windows command & desktop action engine (~1 ms local execution)."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from perla.actions.safety import SafetyGate
from perla.utils.subprocess_utils import win_no_window_kwargs

logger = logging.getLogger(__name__)

# Friendly aliases -> macOS application names for `open -a`
APP_ALIASES: dict[str, str] = {
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "vs code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "code": "Visual Studio Code",
    "terminal": "Terminal",
    "iterm": "iTerm",
    "finder": "Finder",
    "notes": "Notes",
    "spotify": "Spotify",
    "slack": "Slack",
    "settings": "System Settings",
    "system settings": "System Settings",
    "calculator": "Calculator",
    "calendar": "Calendar",
    "whatsapp": "WhatsApp",
    "zoom": "zoom.us",
    "arc": "Arc",
    "cursor": "Cursor",
}

# Friendly aliases -> Windows launch targets for `cmd /c start "" <target>`
WINDOWS_APP_ALIASES: dict[str, str] = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "edge": "msedge",
    "microsoft edge": "msedge",
    "vs code": "code",
    "vscode": "code",
    "code": "code",
    "terminal": "wt",
    "windows terminal": "wt",
    "cmd": "cmd",
    "powershell": "powershell",
    "notepad": "notepad",
    "notes": "notepad",
    "explorer": "explorer",
    "file explorer": "explorer",
    "finder": "explorer",
    "spotify": "spotify",
    "slack": "slack",
    "calculator": "calc",
    "settings": "ms-settings:",
    "system settings": "ms-settings:",
    "cursor": "cursor",
    "whatsapp": "whatsapp:",
    "zoom": "zoom",
}


def _active_app_aliases() -> dict[str, str]:
    return WINDOWS_APP_ALIASES if sys.platform == "win32" else APP_ALIASES


_REPEAT_PHRASES = {
    "again",
    "do it again",
    "a little more",
    "thoda aur",
    "aur",
    "ek baar aur",
    "repeat",
}

_OPEN_APP_RE = re.compile(r"^(?:open|launch|start)\s+([a-zA-Z0-9 ._-]+?)(?:\s+khol\s+do|\s+karo)?$", re.I)
_HINGLISH_OPEN_RE = re.compile(r"^([a-zA-Z0-9 ._-]+?)\s+(?:khol\s+do|kholo|open\s+kar\s+do|open\s+karo)$", re.I)
_CLICK_AT_RE = re.compile(r"^(?:(double)\s+)?click(?:\s+at)?\s+(\d{1,5})\s*[,\s]\s*(\d{1,5})$", re.I)
_TYPE_RE = re.compile(r"^type\s+(.+)$", re.I)
_PRESS_RE = re.compile(r"^press\s+([a-z0-9+ -]+)$", re.I)

# Everyday OS mastery patterns (strictly anchored to avoid hijacking coding questions)
_TIME_QUERY_RE = re.compile(
    r"^(?:"
    r"(?:abhi\s+)?kitne\s+baje\s+hain|"
    r"(?:abhi\s+)?(?:kitna\s+time\s+hua\s+hai|time\s+kya\s+(?:hua\s+)?hai)|"
    r"what\s+time\s+is\s+it(?:\s+now)?|"
    r"what(?:'s| is)\s+the\s+time(?:\s+now)?|"
    r"tell\s+me\s+the\s+time|"
    r"current\s+time|"
    r"time\s+batao"
    r")$",
    re.I,
)

_DATE_QUERY_RE = re.compile(
    r"^(?:"
    r"aaj\s+kya\s+(?:date|tarikh)\s+hai|"
    r"aaj\s+ki\s+date(?:\s+kya\s+hai)?|"
    r"aaj\s+kaunsa\s+din\s+hai|"
    r"what(?:'s| is)\s+today(?:'s)?\s+date|"
    r"what\s+date\s+is\s+it(?:\s+today)?|"
    r"today(?:'s)?\s+date|"
    r"date\s+batao"
    r")$",
    re.I,
)

_BATTERY_QUERY_RE = re.compile(
    r"^(?:"
    r"(?:laptop\s+ki\s+)?battery\s+kitni\s+(?:bachi\s+)?hai|"
    r"(?:laptop\s+ki\s+)?battery\s+kitna\s+(?:bacha\s+)?hai|"
    r"check\s+(?:my\s+)?battery|"
    r"battery\s+(?:status|level|percentage|batao)"
    r")$",
    re.I,
)

_FILE_FIND_PATTERNS = (
    re.compile(
        r"^(?:mera|meri|mere)\s+(.+?)\s+(?:file\s+)?dhundo(?:\s+(?:(?:aur|and)\s+)?(open|kholo|khol\s+do))?$",
        re.I,
    ),
    re.compile(
        r"^(.+?)\s+file\s+dhundo(?:\s+(?:(?:aur|and)\s+)?(open|kholo|khol\s+do))?$",
        re.I,
    ),
    re.compile(
        r"^(?:find|search)\s+(?:my\s+)?file(?:\s+(?:named|called))?\s+(.+)$",
        re.I,
    ),
)

_OPEN_SUFFIX_RE = re.compile(r"\s+(?:(?:and|aur)\s+)?(?:open|kholo|khol\s+do)$", re.I)

_MEDIA_PLAY_PHRASES = frozenset({"play music", "gaana chalao", "music chalao", "resume music", "gaana play karo"})
_MEDIA_PAUSE_PHRASES = frozenset({"pause music", "gaana pause karo", "music pause karo", "gaana roko", "stop music"})
_MEDIA_NEXT_PHRASES = frozenset({"next song", "next track", "agla gaana", "next gaana"})
_MEDIA_PREV_PHRASES = frozenset({"previous song", "prev song", "previous track", "pichla gaana"})
_MEDIA_NOW_PHRASES = frozenset(
    {
        "kaunsa gaana chal raha hai",
        "what song is playing",
        "what's playing",
        "whats playing",
        "current song",
        "now playing",
    }
)

_DARK_MODE_ON_PHRASES = frozenset({"dark mode on", "enable dark mode", "dark mode lagao", "dark mode chalu karo"})
_DARK_MODE_OFF_PHRASES = frozenset(
    {"dark mode off", "disable dark mode", "light mode", "light mode on", "light mode lagao"}
)
_BRIGHTNESS_UP_PHRASES = frozenset({"brightness up", "brightness badhao", "increase brightness"})
_BRIGHTNESS_DOWN_PHRASES = frozenset({"brightness down", "brightness kam karo", "decrease brightness"})
_DND_ON_PHRASES = frozenset(
    {"do not disturb on", "dnd on", "enable do not disturb", "enable dnd", "do not disturb chalu karo"}
)
_DND_OFF_PHRASES = frozenset(
    {"do not disturb off", "dnd off", "disable do not disturb", "disable dnd", "do not disturb band karo"}
)
_LOCK_SCREEN_PHRASES = frozenset(
    {"lock screen", "screen lock karo", "lock my screen", "lock my mac", "lock my computer"}
)

_TILE_LEFT_PHRASES = frozenset({"window left half", "left half mein karo", "tile left", "snap left"})
_TILE_RIGHT_PHRASES = frozenset({"window right half", "right half mein karo", "tile right", "snap right"})
_TILE_MAX_PHRASES = frozenset({"maximize window", "window maximize karo", "window full screen", "full window karo"})

_WEATHER_DEFAULT_PHRASES = frozenset(
    {
        "weather batao",
        "aaj ka weather",
        "aaj ka mausam",
        "mausam kaisa hai",
        "weather kaisa hai",
        "what's the weather",
        "whats the weather",
        "what is the weather",
        "check weather",
        "weather today",
    }
)
_WEATHER_IN_CITY_RE = re.compile(
    r"^(?:(?:what(?:'s| is)\s+the\s+|check\s+)?weather\s+(?:in|for|at)|mausam\s+(?:in|of))\s+([a-zA-Z][a-zA-Z\s.-]{1,35})$",
    re.I,
)
_WEATHER_HINGLISH_CITY_RE = re.compile(
    r"^([a-zA-Z][a-zA-Z\s.-]{1,35})\s+(?:ka\s+(?:weather|mausam)(?:\s+(?:batao|kaisa\s+hai))?|mein\s+(?:weather|mausam)\s+(?:kaisa\s+hai|batao))$",
    re.I,
)
_WEATHER_FORBIDDEN_CITY_WORDS = frozenset({"api", "app", "code", "json", "python", "react", "model", "endpoint", "service"})

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "freezing drizzle",
    57: "heavy freezing drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "freezing rain",
    67: "heavy freezing rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    77: "snow grains",
    80: "light rain showers",
    81: "moderate rain showers",
    82: "heavy rain showers",
    85: "light snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "severe thunderstorm with hail",
}

_SKIP_SEARCH_DIRS = frozenset({".git", "node_modules", ".venv", "__pycache__", ".cache", ".Trash"})


def has_accessibility_permission() -> bool:
    """Return True if desktop automation is permitted (always True on Windows; AXIsProcessTrusted on macOS)."""
    if sys.platform == "win32":
        return True
    if sys.platform != "darwin":
        return False
    try:
        lib = ctypes.CDLL(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        lib.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(lib.AXIsProcessTrusted())
    except Exception:
        return False


def format_current_time(now: Optional[datetime] = None) -> str:
    ref = now or datetime.now()
    t_str = ref.strftime("%I:%M %p").lstrip("0")
    return f"Abhi {t_str} ho rahe hain."


def format_current_date(now: Optional[datetime] = None) -> str:
    ref = now or datetime.now()
    day_num = str(ref.day)
    return f"Aaj {ref.strftime('%A')}, {day_num} {ref.strftime('%B %Y')} hai."


def parse_pmset_battery(output: str) -> str:
    """Parse macOS `pmset -g batt` stdout into a crisp spoken status line."""
    text = (output or "").strip()
    pct_m = re.search(r"(\d{1,3})%", text)
    if not pct_m:
        return "Battery info available nahi hai (shayad desktop ya AC power hai)."

    pct = int(pct_m.group(1))
    low = text.lower()
    if "discharging" in low:
        state = "discharging"
    elif "finishing charge" in low or "charging" in low:
        state = "charging"
    elif "charged" in low:
        state = "charged"
    elif "ac attached" in low:
        state = "plugged in"
    else:
        state = "connected"

    rem_m = re.search(r"(\d+):(\d{2})\s+remaining", low)
    rem_phrase = ""
    if rem_m:
        hrs, mins = int(rem_m.group(1)), int(rem_m.group(2))
        if hrs > 0 or mins > 0:
            parts: list[str] = []
            if hrs:
                parts.append(f"{hrs} hour" if hrs == 1 else f"{hrs} hours")
            if mins:
                parts.append(f"{mins} minute" if mins == 1 else f"{mins} minutes")
            rem_text = " ".join(parts)
            if state == "charging":
                rem_phrase = f", full hone mein {rem_text}"
            else:
                rem_phrase = f", lagbhag {rem_text} bache hain"

    if state == "charged":
        return f"Battery {pct}% full charged hai."
    return f"Battery {pct}% hai, {state}{rem_phrase}."


def get_battery_status() -> tuple[bool, str]:
    """Read local battery percentage and charging state on macOS (`pmset`) or Windows (PowerShell)."""
    if sys.platform == "win32":
        ps_cmd = (
            "$b = Get-CimInstance Win32_Battery | Select-Object -First 1 EstimatedChargeRemaining,BatteryStatus; "
            "if ($b) { $b | ConvertTo-Json -Compress }"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=3.0,
                **win_no_window_kwargs(),
            )
            raw = (proc.stdout or "").strip()
            if proc.returncode == 0 and raw:
                data = json.loads(raw)
                pct = data.get("EstimatedChargeRemaining")
                status_code = data.get("BatteryStatus")
                if pct is not None:
                    state = "charging" if status_code in (2, 6, 7, 8, 9) else "discharging"
                    if int(pct) >= 100 and state == "charging":
                        return True, f"Battery {int(pct)}% full charged hai."
                    return True, f"Battery {int(pct)}% hai, {state}."
            return False, "Battery info available nahi hai (shayad desktop PC hai)."
        except Exception as e:
            return False, f"Battery check nahi ho payi: {e}"

    try:
        proc = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=2.5)
        if proc.returncode != 0:
            return False, "Battery status check nahi ho paya."
        msg = parse_pmset_battery(proc.stdout or "")
        return ("%" in msg), msg
    except Exception as e:
        return False, f"Battery check nahi ho payi: {e}"


def parse_file_search_command(text: str) -> Optional[tuple[str, bool]]:
    """Return `(query, open_top)` if `text` is a local file finder command; else None."""
    cleaned = (text or "").strip().strip(".,!?")
    if not cleaned:
        return None
    for idx, pat in enumerate(_FILE_FIND_PATTERNS):
        m = pat.match(cleaned)
        if not m:
            continue
        raw_query = (m.group(1) or "").strip(" .,!?\"'")
        open_top = False
        if idx in (0, 1) and m.lastindex and m.lastindex >= 2 and m.group(2):
            open_top = True
        if _OPEN_SUFFIX_RE.search(raw_query):
            open_top = True
            raw_query = _OPEN_SUFFIX_RE.sub("", raw_query).strip(" .,!?\"'")
        raw_query = re.sub(r"\s+file$", "", raw_query, flags=re.I).strip(" .,!?\"'")
        if not raw_query or len(raw_query.split()) > 6:
            return None
        return raw_query, open_top
    return None


def _is_clean_search_path(path: Path) -> bool:
    for part in path.parts:
        if part in _SKIP_SEARCH_DIRS or (part.startswith(".") and part not in (".", "..")):
            return False
    return True


def search_local_files(
    query: str,
    roots: Optional[list[Path]] = None,
    limit: int = 3,
    *,
    max_results: Optional[int] = None,
) -> list[Path]:
    """Search for matching files under Desktop, Documents, and Downloads (Spotlight `mdfind` on macOS)."""
    clean_q = (query or "").strip()
    if not clean_q:
        return []
    eff_limit = max(1, int(max_results if max_results is not None else limit))
    search_roots = roots if roots is not None else [
        Path.home() / "Desktop",
        Path.home() / "Documents",
        Path.home() / "Downloads",
    ]
    valid_roots = [r for r in search_roots if r.is_dir()]
    if not valid_roots:
        return []

    q_low = clean_q.lower()
    candidates: list[Path] = []

    if sys.platform == "darwin":
        cmd = ["mdfind"]
        for r in valid_roots:
            cmd.extend(["-onlyin", str(r)])
        cmd.extend(["-name", clean_q])
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2.5)
            if proc.returncode == 0:
                for line in (proc.stdout or "").splitlines():
                    p = Path(line.strip())
                    if p.name and _is_clean_search_path(p):
                        candidates.append(p)
        except Exception as e:
            logger.debug("mdfind search failed: %s", e)
    else:
        max_depth = 4
        for root in valid_roots:
            root_depth = len(root.parts)
            for dirpath, dirnames, filenames in os.walk(root):
                cur = Path(dirpath)
                depth = len(cur.parts) - root_depth
                dirnames[:] = [
                    d for d in dirnames
                    if d not in _SKIP_SEARCH_DIRS and not d.startswith(".") and depth < max_depth
                ]
                for fname in filenames:
                    if fname.startswith("."):
                        continue
                    if q_low in fname.lower():
                        candidates.append(cur / fname)
                        if len(candidates) >= eff_limit * 4:
                            break
                if len(candidates) >= eff_limit * 4:
                    break

    # Deduplicate and rank by closeness of basename match then shallowest path
    seen: set[str] = set()
    unique: list[Path] = []
    for p in candidates:
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)

    unique.sort(
        key=lambda p: (
            0 if p.stem.lower() == q_low else (1 if p.name.lower().startswith(q_low) else 2),
            len(p.parts),
            len(p.name),
        )
    )
    return unique[:eff_limit]


def parse_weather_command(text: str, default_city: str = "New Delhi") -> Optional[str]:
    """Return city name if `text` is a weather query, otherwise None."""
    cleaned = (text or "").strip().strip(".,!?")
    lower = cleaned.lower()
    if not lower:
        return None
    if lower in _WEATHER_DEFAULT_PHRASES:
        return default_city or "New Delhi"

    for pat in (_WEATHER_IN_CITY_RE, _WEATHER_HINGLISH_CITY_RE):
        m = pat.match(cleaned)
        if m:
            city = re.sub(r"\s+", " ", m.group(1)).strip(" .,!?")
            words = city.lower().split()
            if not words or len(words) > 4:
                return None
            if any(w in _WEATHER_FORBIDDEN_CITY_WORDS for w in words):
                return None
            return city
    return None


def describe_wmo_code(code: int) -> str:
    return _WMO_WEATHER_CODES.get(int(code), "clear conditions")


def format_weather_summary(city_name: str, current: dict[str, Any]) -> str:
    temp = current.get("temperature_2m")
    feels = current.get("apparent_temperature")
    humidity = current.get("relative_humidity_2m")
    wind = current.get("wind_speed_10m")
    wmo = current.get("weather_code")

    desc = describe_wmo_code(int(wmo)) if wmo is not None else "clear"
    temp_s = f"{round(float(temp))}°C" if temp is not None else "unknown"
    parts = [f"{city_name} mein abhi {temp_s} hai"]
    if feels is not None and temp is not None and abs(float(feels) - float(temp)) >= 1.5:
        parts[0] += f" (feels like {round(float(feels))}°C)"
    parts.append(desc)
    if humidity is not None:
        parts.append(f"humidity {int(round(float(humidity)))}%")
    if wind is not None:
        parts.append(f"wind {round(float(wind))} km/h")
    return ", ".join(parts) + "."


def _fetch_json(url: str, timeout: float = 2.5) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "Perla-Voice-Assistant/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_weather(city: str, timeout: float = 2.5) -> tuple[bool, str]:
    """Fetch live weather from zero-API-key Open-Meteo using stdlib urllib with graceful offline fallback."""
    clean_city = (city or "New Delhi").strip()
    geo_url = (
        "https://geocoding-api.open-meteo.com/v1/search?"
        + urllib.parse.urlencode({"name": clean_city, "count": 1, "language": "en", "format": "json"})
    )
    try:
        geo = _fetch_json(geo_url, timeout=timeout)
        results = geo.get("results") or []
        if not results:
            return False, f"'{clean_city}' city weather ke liye nahi mili."
        place = results[0]
        lat = place["latitude"]
        lon = place["longitude"]
        resolved_name = str(place.get("name") or clean_city)

        wx_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode(
                {
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
                    "timezone": "auto",
                }
            )
        )
        wx = _fetch_json(wx_url, timeout=timeout)
        current = wx.get("current") or {}
        if "temperature_2m" not in current:
            return False, f"{resolved_name} ka live weather data abhi unavailable hai."
        return True, format_weather_summary(resolved_name, current)
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError, ValueError) as e:
        logger.debug("Weather lookup failed for %s: %s", clean_city, e)
        return (
            False,
            f"Internet nahi mil raha ya weather service slow hai — {clean_city} ka weather abhi check nahi ho paya.",
        )


@dataclass
class InstantCommandResult:
    matched: bool
    executed: bool = False
    dry_run: bool = False
    needs_confirmation: bool = False
    message: str = ""
    action_desc: str = ""
    speak: bool = False


class InstantCommandEngine:
    """
    Executes common desktop/macOS/Windows commands in ~1 ms without waiting for an LLM.

    - Safe app launches, time/date, battery, Spotlight file search, media, dark mode,
      brightness, DND, window tiling, and zero-key Open-Meteo weather run locally.
    - Scroll, tabs, zoom, shortcuts, click, type, and lock_screen pass through `SafetyGate`
      and support `dry_run` preview + `"again"` / `"thoda aur"` repeat memory.
    """

    def __init__(
        self,
        safety_gate: Optional[SafetyGate] = None,
        default_city: str = "New Delhi",
    ) -> None:
        self.safety = safety_gate or SafetyGate(dry_run=False)
        self.default_city = default_city or "New Delhi"
        self._last_repeatable: Optional[tuple[str, dict]] = None
        self._pending_confirmation: Optional[tuple[str, dict, str]] = None

    @property
    def has_pending_confirmation(self) -> bool:
        return self._pending_confirmation is not None

    def is_instant_command(self, text: str) -> bool:
        """Pure read-only check whether ``text`` matches an instant local command (zero side effects)."""
        cleaned = (text or "").strip().strip(".,!?")
        lower = cleaned.lower()
        if not lower:
            return False
        if self._pending_confirmation is not None and lower in (
            "confirm",
            "yes confirm",
            "haan confirm",
            "proceed",
            "yes do it",
            "cancel",
            "no",
            "nahi",
            "abort",
            "rehne do",
        ):
            return True
        if lower in (
            "dry run on",
            "enable dry run",
            "dry run off",
            "disable dry run",
            "scroll down",
            "neeche scroll karo",
            "scroll niche",
            "scroll down more",
            "aur neeche",
            "scroll up",
            "upar scroll karo",
            "scroll up more",
            "aur upar",
            "next tab",
            "agla tab",
            "previous tab",
            "prev tab",
            "pichla tab",
            "new tab",
            "naya tab",
            "zoom in",
            "bada karo",
            "zoom out",
            "chhota karo",
            "reset zoom",
        ):
            return True
        if (
            lower in _MEDIA_PLAY_PHRASES
            or lower in _MEDIA_PAUSE_PHRASES
            or lower in _MEDIA_NEXT_PHRASES
            or lower in _MEDIA_PREV_PHRASES
            or lower in _MEDIA_NOW_PHRASES
            or lower in _DARK_MODE_ON_PHRASES
            or lower in _DARK_MODE_OFF_PHRASES
            or lower in _BRIGHTNESS_UP_PHRASES
            or lower in _BRIGHTNESS_DOWN_PHRASES
            or lower in _DND_ON_PHRASES
            or lower in _DND_OFF_PHRASES
            or lower in _LOCK_SCREEN_PHRASES
            or lower in _TILE_LEFT_PHRASES
            or lower in _TILE_RIGHT_PHRASES
            or lower in _TILE_MAX_PHRASES
        ):
            return True
        if (
            _TIME_QUERY_RE.match(cleaned)
            or _DATE_QUERY_RE.match(cleaned)
            or _BATTERY_QUERY_RE.match(cleaned)
            or parse_file_search_command(cleaned) is not None
            or parse_weather_command(cleaned, default_city=self.default_city) is not None
        ):
            return True
        if lower in _REPEAT_PHRASES and self._last_repeatable is not None:
            return True
        m = _OPEN_APP_RE.match(cleaned) or _HINGLISH_OPEN_RE.match(cleaned)
        if m and m.group(1).strip().lower() in _active_app_aliases():
            return True
        if _PRESS_RE.match(lower) or _CLICK_AT_RE.match(lower) or _TYPE_RE.match(cleaned):
            return True
        return False

    def _run_osascript(self, script: str) -> tuple[bool, str]:
        try:
            proc = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if proc.returncode == 0:
                return True, (proc.stdout or "").strip()
            return False, (proc.stderr or proc.stdout or "").strip()
        except Exception as e:
            return False, str(e)

    def _cg_scroll(self, delta_lines: int) -> tuple[bool, str]:
        """Scroll vertically via macOS CoreGraphics CGEvent (requires Accessibility)."""
        if not has_accessibility_permission():
            return (
                False,
                "Scroll ke liye macOS Accessibility permission chahiye. System Settings mein Accessibility mein apna Terminal ya VS Code allow kar do.",
            )
        try:
            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            cg.CGEventCreateScrollWheelEvent.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_int32,
            ]
            cg.CGEventCreateScrollWheelEvent.restype = ctypes.c_void_p
            cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
            cg.CFRelease.argtypes = [ctypes.c_void_p]
            # kCGScrollEventUnitLine = 1, kCGHIDEventTap = 0
            ev = cg.CGEventCreateScrollWheelEvent(None, 1, 1, int(delta_lines))
            if not ev:
                return False, "Could not create scroll event."
            cg.CGEventPost(0, ev)
            cg.CFRelease(ev)
            return True, ""
        except Exception as e:
            return False, str(e)

    def _cg_click(self, x: int, y: int, double: bool = False) -> tuple[bool, str]:
        """Click at screen coordinates via CoreGraphics CGEvent (requires Accessibility)."""
        if not has_accessibility_permission():
            return (
                False,
                "Click ke liye macOS Accessibility permission chahiye. System Settings mein Accessibility on kar do.",
            )
        try:
            class CGPoint(ctypes.Structure):
                _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            cg.CGEventCreateMouseEvent.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                CGPoint,
                ctypes.c_uint32,
            ]
            cg.CGEventCreateMouseEvent.restype = ctypes.c_void_p
            cg.CGEventSetIntegerValueField.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_int64,
            ]
            cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
            cg.CFRelease.argtypes = [ctypes.c_void_p]

            pt = CGPoint(float(x), float(y))
            # kCGEventLeftMouseDown=1, kCGEventLeftMouseUp=2, kCGMouseButtonLeft=0
            clicks = 2 if double else 1
            for count in range(1, clicks + 1):
                down = cg.CGEventCreateMouseEvent(None, 1, pt, 0)
                up = cg.CGEventCreateMouseEvent(None, 2, pt, 0)
                if count > 1:
                    # kCGMouseEventClickState = 1
                    cg.CGEventSetIntegerValueField(down, 1, count)
                    cg.CGEventSetIntegerValueField(up, 1, count)
                cg.CGEventPost(0, down)
                cg.CGEventPost(0, up)
                cg.CFRelease(down)
                cg.CFRelease(up)
            return True, ""
        except Exception as e:
            return False, str(e)

    def _keystroke(self, key: str, modifiers: list[str]) -> tuple[bool, str]:
        if not has_accessibility_permission():
            return (
                False,
                "Shortcut key ke liye macOS Accessibility permission chahiye. System Settings mein Accessibility on kar do.",
            )
        key_codes = {
            "enter": 36,
            "return": 36,
            "escape": 53,
            "esc": 53,
            "tab": 48,
            "space": 49,
            "up": 126,
            "down": 125,
            "left": 123,
            "right": 124,
        }
        mod_map = {
            "cmd": "command down",
            "command": "command down",
            "shift": "shift down",
            "opt": "option down",
            "option": "option down",
            "alt": "option down",
            "ctrl": "control down",
            "control": "control down",
        }
        using_parts = [mod_map[m] for m in modifiers if m in mod_map]
        using_clause = f" using {{{', '.join(using_parts)}}}" if using_parts else ""
        k_low = key.lower()
        if k_low in key_codes:
            script = f'tell application "System Events" to key code {key_codes[k_low]}{using_clause}'
        else:
            safe_k = key.replace("\\", "\\\\").replace('"', '\\"')
            script = f'tell application "System Events" to keystroke "{safe_k}"{using_clause}'
        return self._run_osascript(script)

    # ------------------------------------------------------------------
    # macOS Everyday OS Mastery Helpers
    # ------------------------------------------------------------------

    def _mac_media_control(self, action: str) -> tuple[bool, str]:
        if action == "now_playing":
            script = (
                'if application "Spotify" is running then\n'
                '  tell application "Spotify"\n'
                '    if player state is playing or player state is paused then\n'
                '      return "Spotify::" & (name of current track) & " by " & (artist of current track)\n'
                "    end if\n"
                "  end tell\n"
                "end if\n"
                'if application "Music" is running then\n'
                '  tell application "Music"\n'
                '    if player state is playing or player state is paused then\n'
                '      return "Apple Music::" & (name of current track) & " by " & (artist of current track)\n'
                "    end if\n"
                "  end tell\n"
                "end if\n"
                'return "NONE"'
            )
            ok, out = self._run_osascript(script)
            if not ok:
                return False, "Media player status check nahi ho paya."
            if not out or out == "NONE":
                return True, "Abhi Spotify ya Apple Music par koi gaana nahi chal raha."
            if "::" in out:
                app_name, track = out.split("::", 1)
                return True, f"Abhi {app_name} par {track} chal raha hai."
            return True, f"Abhi {out} chal raha hai."

        cmd_map = {
            "play": "play",
            "pause": "pause",
            "next": "next track",
            "previous": "previous track",
        }
        verb = cmd_map.get(action)
        if not verb:
            return False, f"Unknown media action: {action}"

        script = (
            'if application "Spotify" is running then\n'
            f'  tell application "Spotify" to {verb}\n'
            '  return "Spotify"\n'
            'else if application "Music" is running then\n'
            f'  tell application "Music" to {verb}\n'
            '  return "Apple Music"\n'
            "else\n"
            '  return "NONE"\n'
            "end if"
        )
        ok, out = self._run_osascript(script)
        if not ok:
            return False, out or "Media control failed."
        if out == "NONE":
            return False, "Spotify ya Apple Music abhi khula nahi hai."
        return True, f"{out}: {action}."

    def _mac_set_dark_mode(self, enabled: bool) -> tuple[bool, str]:
        val = "true" if enabled else "false"
        script = f'tell application "System Events" to tell appearance preferences to set dark mode to {val}'
        ok, err = self._run_osascript(script)
        if ok:
            return True, "Dark mode ON kar diya." if enabled else "Light mode ON kar diya."
        return False, err or "Appearance toggle failed."

    def _mac_adjust_brightness(self, direction: str) -> tuple[bool, str]:
        if not has_accessibility_permission():
            return (
                False,
                "Brightness control ke liye macOS Accessibility permission chahiye. System Settings mein Accessibility on kar do.",
            )
        code = 144 if direction == "up" else 145
        script = (
            'tell application "System Events"\n'
            f"  repeat 2 times\n    key code {code}\n  end repeat\n"
            "end tell"
        )
        ok, err = self._run_osascript(script)
        if ok:
            return True, "Brightness badha di." if direction == "up" else "Brightness kam kar di."
        return False, err or "Brightness change nahi ho payi."

    def _mac_set_dnd(self, enabled: bool) -> tuple[bool, str]:
        shortcuts_bin = shutil.which("shortcuts")
        target_name = "Turn Do Not Disturb On" if enabled else "Turn Do Not Disturb Off"
        if not shortcuts_bin:
            return (
                False,
                "macOS Shortcuts CLI available nahi hai — Control Center se Focus / Do Not Disturb toggle kar lo.",
            )
        try:
            proc = subprocess.run(
                [shortcuts_bin, "run", target_name],
                capture_output=True,
                text=True,
                timeout=4.0,
            )
            if proc.returncode == 0:
                return True, "Do Not Disturb ON ho gaya." if enabled else "Do Not Disturb OFF ho gaya."
            return (
                False,
                f"Shortcuts app mein '{target_name}' naam ka 1-step Focus shortcut bana lo, phir voice se DND toggle chalega.",
            )
        except Exception as e:
            return False, f"Do Not Disturb toggle nahi ho paya: {e}"

    def _mac_lock_screen(self) -> tuple[bool, str]:
        if has_accessibility_permission():
            ok, err = self._run_osascript(
                'tell application "System Events" to keystroke "q" using {command down, control down}'
            )
            if ok:
                return True, "Screen lock kar di."
            logger.debug("AppleScript lock fallback to pmset: %s", err)
        try:
            proc = subprocess.run(["pmset", "displaysleepnow"], capture_output=True, text=True, timeout=3.0)
            if proc.returncode == 0:
                return True, "Screen lock kar di."
            return False, (proc.stderr or "").strip() or "Screen lock nahi ho payi."
        except Exception as e:
            return False, str(e)

    def _mac_tile_window(self, layout: str) -> tuple[bool, str]:
        if not has_accessibility_permission():
            return (
                False,
                "Window tiling ke liye macOS Accessibility permission chahiye. System Settings mein Accessibility on kar do.",
            )
        if layout == "left":
            pos_expr = "{0, 25}"
            size_expr = "{(screenW / 2) as integer, screenH - 25}"
        elif layout == "right":
            pos_expr = "{(screenW / 2) as integer, 25}"
            size_expr = "{(screenW / 2) as integer, screenH - 25}"
        else:
            pos_expr = "{0, 25}"
            size_expr = "{screenW, screenH - 25}"

        script = (
            'tell application "Finder" to set desktopBounds to bounds of window of desktop\n'
            "set screenW to item 3 of desktopBounds\n"
            "set screenH to item 4 of desktopBounds\n"
            'tell application "System Events"\n'
            "  set frontApp to first application process whose frontmost is true\n"
            "  tell frontApp\n"
            "    if (count of windows) > 0 then\n"
            f"      set position of window 1 to {pos_expr}\n"
            f"      set size of window 1 to {size_expr}\n"
            "    end if\n"
            "  end tell\n"
            "end tell"
        )
        ok, err = self._run_osascript(script)
        if ok:
            return True, f"Window {layout} mein set kar diya."
        return False, err or "Window resize nahi ho paya."

    # ------------------------------------------------------------------
    # Windows Helpers
    # ------------------------------------------------------------------

    def _win_open_app(self, target: str) -> tuple[bool, str]:
        """Launch a Windows application, file, or URI target safely without cmd.exe shell parsing."""
        clean = (target or "").strip()
        if not clean:
            return False, "Empty target."
        try:
            startfile = getattr(os, "startfile", None)
            if startfile is None:
                return False, "os.startfile is unavailable on this platform."
            startfile(clean)
            return True, ""
        except Exception as e:
            return False, str(e)

    def _win_scroll(self, delta_lines: int) -> tuple[bool, str]:
        """Scroll vertically on Windows via pyautogui."""
        try:
            import pyautogui
        except ImportError:
            return (
                False,
                "Windows scroll ke liye pyautogui missing hai. Install karo: uv pip install pyautogui",
            )
        try:
            pyautogui.scroll(int(delta_lines) * 40)
            return True, ""
        except Exception as e:
            return False, str(e)

    def _win_click(self, x: int, y: int, double: bool = False) -> tuple[bool, str]:
        """Click at screen coordinates on Windows via pyautogui."""
        try:
            import pyautogui
        except ImportError:
            return (
                False,
                "Windows click ke liye pyautogui missing hai. Install karo: uv pip install pyautogui",
            )
        try:
            if double:
                pyautogui.doubleClick(int(x), int(y))
            else:
                pyautogui.click(int(x), int(y))
            return True, ""
        except Exception as e:
            return False, str(e)

    def _win_type_text(self, text: str) -> tuple[bool, str]:
        """Type text on Windows via pyautogui."""
        try:
            import pyautogui
        except ImportError:
            return (
                False,
                "Windows typing ke liye pyautogui missing hai. Install karo: uv pip install pyautogui",
            )
        try:
            pyautogui.write(text, interval=0.01)
            return True, ""
        except Exception as e:
            return False, str(e)

    def _win_keystroke(self, key: str, modifiers: list[str]) -> tuple[bool, str]:
        """Press a key or hotkey combination on Windows via pyautogui."""
        try:
            import pyautogui
        except ImportError:
            return (
                False,
                "Windows shortcuts ke liye pyautogui missing hai. Install karo: uv pip install pyautogui",
            )
        key_map = {
            "enter": "enter",
            "return": "enter",
            "escape": "esc",
            "esc": "esc",
            "tab": "tab",
            "space": "space",
            "up": "up",
            "down": "down",
            "left": "left",
            "right": "right",
        }
        mod_map = {
            "cmd": "ctrl",
            "command": "ctrl",
            "ctrl": "ctrl",
            "control": "ctrl",
            "shift": "shift",
            "opt": "alt",
            "option": "alt",
            "alt": "alt",
            "win": "win",
        }
        mapped_mods = [mod_map[m.lower()] for m in modifiers if m.lower() in mod_map]
        mapped_key = key_map.get(key.lower(), key.lower())
        try:
            if mapped_mods:
                pyautogui.hotkey(*mapped_mods, mapped_key)
            else:
                pyautogui.press(mapped_key)
            return True, ""
        except Exception as e:
            return False, str(e)

    def _win_media_control(self, action: str) -> tuple[bool, str]:
        if action == "now_playing":
            return True, "Windows par currently playing track ke liye apna media player check kar lo."
        vk_map = {"play": 0xB3, "pause": 0xB3, "next": 0xB0, "previous": 0xB1}
        vk = vk_map.get(action)
        if vk is None:
            return False, f"Unknown media action: {action}"
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            user32.keybd_event(vk, 0, 0, 0)
            user32.keybd_event(vk, 0, 2, 0)
            return True, f"Media {action} bhej diya."
        except Exception as e:
            return False, str(e)

    def _win_set_dark_mode(self, enabled: bool) -> tuple[bool, str]:
        val = 0 if enabled else 1
        ps = (
            "$p = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize'; "
            f"Set-ItemProperty -Path $p -Name AppsUseLightTheme -Value {val}; "
            f"Set-ItemProperty -Path $p -Name SystemUsesLightTheme -Value {val}"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps],
                capture_output=True,
                text=True,
                timeout=3.0,
                **win_no_window_kwargs(),
            )
            if proc.returncode == 0:
                return True, "Dark mode ON kar diya." if enabled else "Light mode ON kar diya."
            return False, (proc.stderr or "").strip() or "Theme change failed."
        except Exception as e:
            return False, str(e)

    def _win_adjust_brightness(self, direction: str) -> tuple[bool, str]:
        delta = 15 if direction == "up" else -15
        ps = (
            "$cur = (Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightness).CurrentBrightness; "
            f"$nxt = [Math]::Max(5, [Math]::Min(100, $cur + ({delta}))); "
            "(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1, $nxt)"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps],
                capture_output=True,
                text=True,
                timeout=3.0,
                **win_no_window_kwargs(),
            )
            if proc.returncode == 0:
                return True, "Brightness badha di." if direction == "up" else "Brightness kam kar di."
            return False, "Brightness change nahi ho payi."
        except Exception as e:
            return False, str(e)

    def _win_set_dnd(self, enabled: bool) -> tuple[bool, str]:
        return (
            False,
            "Windows par Focus / Do Not Disturb toggle karne ke liye Win+A daba kar Focus button use karo.",
        )

    def _win_lock_screen(self) -> tuple[bool, str]:
        try:
            ctypes.windll.user32.LockWorkStation()  # type: ignore[attr-defined]
            return True, "Screen lock kar di."
        except Exception as e:
            return False, str(e)

    def _win_tile_window(self, layout: str) -> tuple[bool, str]:
        key = {"left": "left", "right": "right", "maximize": "up"}.get(layout, "up")
        return self._win_keystroke(key, ["win"])

    # ------------------------------------------------------------------
    # Unified Action Execution & SafetyGate Dispatch
    # ------------------------------------------------------------------

    def _execute_action(
        self,
        action_kind: str,
        params: dict,
        desc: str,
        bypass_confirmation: bool = False,
        speak_on_success: bool = False,
    ) -> InstantCommandResult:
        detail = params.get("text") or params.get("app") or params.get("combo") or params.get("path") or ""
        decision = self.safety.evaluate(action_kind, str(detail))

        if decision.needs_confirmation and not bypass_confirmation:
            self._pending_confirmation = (action_kind, params, desc)
            return InstantCommandResult(
                matched=True,
                executed=False,
                needs_confirmation=True,
                action_desc=desc,
                speak=True,
                message=f"Safety check: {desc} risky lag raha hai — confirm karne ke liye 'confirm' bolo ya 'cancel'.",
            )

        if self.safety.dry_run:
            return InstantCommandResult(
                matched=True,
                executed=False,
                dry_run=True,
                action_desc=desc,
                speak=True,
                message=f"Dry run preview: would run {desc}.",
            )

        ok = False
        msg_or_err = ""
        if sys.platform == "win32":
            if action_kind == "open_app":
                ok, msg_or_err = self._win_open_app(params["app"])
            elif action_kind == "open_file":
                ok, msg_or_err = self._win_open_app(params["path"])
            elif action_kind == "scroll":
                ok, msg_or_err = self._win_scroll(params["delta"])
                if ok:
                    self._last_repeatable = (action_kind, params)
            elif action_kind == "shortcut":
                ok, msg_or_err = self._win_keystroke(params["key"], params.get("modifiers", []))
                if ok and params.get("repeatable"):
                    self._last_repeatable = (action_kind, params)
            elif action_kind == "click":
                ok, msg_or_err = self._win_click(params["x"], params["y"], double=params.get("double", False))
            elif action_kind == "type_text":
                ok, msg_or_err = self._win_type_text(params["text"])
            elif action_kind == "media":
                ok, msg_or_err = self._win_media_control(params["action"])
            elif action_kind == "dark_mode":
                ok, msg_or_err = self._win_set_dark_mode(bool(params["enabled"]))
            elif action_kind == "brightness":
                ok, msg_or_err = self._win_adjust_brightness(params["direction"])
                if ok:
                    self._last_repeatable = (action_kind, params)
            elif action_kind == "dnd":
                ok, msg_or_err = self._win_set_dnd(bool(params["enabled"]))
            elif action_kind == "lock_screen":
                ok, msg_or_err = self._win_lock_screen()
            elif action_kind == "window_tile":
                ok, msg_or_err = self._win_tile_window(params["layout"])
        else:
            if action_kind == "open_app":
                app_name = params["app"]
                proc = subprocess.run(["open", "-a", app_name], capture_output=True, text=True, timeout=4.0)
                ok = proc.returncode == 0
                msg_or_err = (proc.stderr or "").strip()
            elif action_kind == "open_file":
                proc = subprocess.run(["open", params["path"]], capture_output=True, text=True, timeout=4.0)
                ok = proc.returncode == 0
                msg_or_err = (proc.stderr or "").strip()
            elif action_kind == "scroll":
                ok, msg_or_err = self._cg_scroll(params["delta"])
                if ok:
                    self._last_repeatable = (action_kind, params)
            elif action_kind == "shortcut":
                ok, msg_or_err = self._keystroke(params["key"], params.get("modifiers", []))
                if ok and params.get("repeatable"):
                    self._last_repeatable = (action_kind, params)
            elif action_kind == "click":
                ok, msg_or_err = self._cg_click(params["x"], params["y"], double=params.get("double", False))
            elif action_kind == "type_text":
                if not has_accessibility_permission():
                    ok, msg_or_err = False, "Type karne ke liye macOS Accessibility permission chahiye."
                else:
                    safe_t = params["text"].replace("\\", "\\\\").replace('"', '\\"')
                    ok, msg_or_err = self._run_osascript(f'tell application "System Events" to keystroke "{safe_t}"')
            elif action_kind == "media":
                ok, msg_or_err = self._mac_media_control(params["action"])
            elif action_kind == "dark_mode":
                ok, msg_or_err = self._mac_set_dark_mode(bool(params["enabled"]))
            elif action_kind == "brightness":
                ok, msg_or_err = self._mac_adjust_brightness(params["direction"])
                if ok:
                    self._last_repeatable = (action_kind, params)
            elif action_kind == "dnd":
                ok, msg_or_err = self._mac_set_dnd(bool(params["enabled"]))
            elif action_kind == "lock_screen":
                ok, msg_or_err = self._mac_lock_screen()
            elif action_kind == "window_tile":
                ok, msg_or_err = self._mac_tile_window(params["layout"])

        if ok:
            return InstantCommandResult(
                matched=True,
                executed=True,
                action_desc=desc,
                speak=speak_on_success,
                message=msg_or_err or f"Done: {desc}.",
            )
        return InstantCommandResult(
            matched=True,
            executed=False,
            action_desc=desc,
            speak=True,
            message=msg_or_err or f"Could not execute {desc}.",
        )

    def handle(self, text: str) -> InstantCommandResult:
        """Parse and execute an instant local command if matched; otherwise matched=False."""
        cleaned = (text or "").strip().strip(".,!?")
        lower = cleaned.lower()
        if not lower:
            return InstantCommandResult(matched=False)

        # 0. Handle pending safety confirmation
        if self._pending_confirmation is not None:
            if lower in ("confirm", "yes confirm", "haan confirm", "proceed", "yes do it"):
                kind, params, desc = self._pending_confirmation
                self._pending_confirmation = None
                return self._execute_action(kind, params, desc, bypass_confirmation=True)
            if lower in ("cancel", "no", "nahi", "abort", "rehne do"):
                self._pending_confirmation = None
                return InstantCommandResult(
                    matched=True,
                    executed=False,
                    speak=True,
                    message="Cancelled, action skip kar diya.",
                )

        # 1. Dry-run mode toggle by voice
        if lower in ("dry run on", "enable dry run"):
            self.safety.dry_run = True
            return InstantCommandResult(
                matched=True, executed=True, speak=True, message="Desktop dry run mode ON ho gaya."
            )
        if lower in ("dry run off", "disable dry run"):
            self.safety.dry_run = False
            return InstantCommandResult(
                matched=True, executed=True, speak=True, message="Desktop dry run mode OFF ho gaya."
            )

        # 2. Instant Time & Date (~0 ms)
        if _TIME_QUERY_RE.match(cleaned):
            return InstantCommandResult(
                matched=True,
                executed=True,
                speak=True,
                action_desc="current time",
                message=format_current_time(),
            )
        if _DATE_QUERY_RE.match(cleaned):
            return InstantCommandResult(
                matched=True,
                executed=True,
                speak=True,
                action_desc="today's date",
                message=format_current_date(),
            )

        # 3. Battery Status (~10 ms)
        if _BATTERY_QUERY_RE.match(cleaned):
            ok, msg = get_battery_status()
            return InstantCommandResult(
                matched=True,
                executed=ok,
                speak=True,
                action_desc="battery status",
                message=msg,
            )

        # 4. Instant Zero-API-Key Weather (Open-Meteo)
        wx_city = parse_weather_command(cleaned, default_city=self.default_city)
        if wx_city is not None:
            ok, msg = fetch_weather(wx_city)
            return InstantCommandResult(
                matched=True,
                executed=ok,
                speak=True,
                action_desc=f"weather in {wx_city}",
                message=msg,
            )

        # 5. Voice File Finder (Spotlight mdfind on macOS / fast home search on Windows)
        file_req = parse_file_search_command(cleaned)
        if file_req is not None:
            query, open_top = file_req
            matches = search_local_files(query, limit=3)
            if not matches:
                return InstantCommandResult(
                    matched=True,
                    executed=True,
                    speak=True,
                    action_desc=f"find file {query}",
                    message=f"'{query}' ke liye koi file Desktop, Documents ya Downloads mein nahi mili.",
                )
            if open_top:
                top = matches[0]
                res = self._execute_action(
                    "open_file",
                    {"path": str(top)},
                    f"open {top.name}",
                    speak_on_success=True,
                )
                if res.executed:
                    res.message = f"Top match khol diya: {top.name} ({top.parent.name})."
                return res
            listed = ", ".join(f"{i}. {p.name} ({p.parent.name})" for i, p in enumerate(matches, 1))
            return InstantCommandResult(
                matched=True,
                executed=True,
                speak=True,
                action_desc=f"found {len(matches)} file(s) for {query}",
                message=f"{len(matches)} matching files mili: {listed}.",
            )

        # 6. Media Control (Spotify / Apple Music on macOS, media keys on Windows)
        if lower in _MEDIA_NOW_PHRASES:
            ok, msg = (
                self._win_media_control("now_playing")
                if sys.platform == "win32"
                else self._mac_media_control("now_playing")
            )
            return InstantCommandResult(
                matched=True,
                executed=ok,
                speak=True,
                action_desc="now playing",
                message=msg,
            )
        if lower in _MEDIA_PLAY_PHRASES:
            return self._execute_action("media", {"action": "play"}, "play music")
        if lower in _MEDIA_PAUSE_PHRASES:
            return self._execute_action("media", {"action": "pause"}, "pause music")
        if lower in _MEDIA_NEXT_PHRASES:
            return self._execute_action("media", {"action": "next"}, "next song")
        if lower in _MEDIA_PREV_PHRASES:
            return self._execute_action("media", {"action": "previous"}, "previous song")

        # 7. System Toggles (Dark/Light mode, Brightness, DND, Lock Screen via SafetyGate)
        if lower in _DARK_MODE_ON_PHRASES:
            return self._execute_action("dark_mode", {"enabled": True}, "dark mode on")
        if lower in _DARK_MODE_OFF_PHRASES:
            return self._execute_action("dark_mode", {"enabled": False}, "light mode on")
        if lower in _BRIGHTNESS_UP_PHRASES:
            return self._execute_action("brightness", {"direction": "up"}, "brightness up")
        if lower in _BRIGHTNESS_DOWN_PHRASES:
            return self._execute_action("brightness", {"direction": "down"}, "brightness down")
        if lower in _DND_ON_PHRASES:
            return self._execute_action("dnd", {"enabled": True}, "do not disturb on", speak_on_success=True)
        if lower in _DND_OFF_PHRASES:
            return self._execute_action("dnd", {"enabled": False}, "do not disturb off", speak_on_success=True)
        if lower in _LOCK_SCREEN_PHRASES:
            return self._execute_action("lock_screen", {}, "lock screen")

        # 8. Window Tiling
        if lower in _TILE_LEFT_PHRASES:
            return self._execute_action("window_tile", {"layout": "left"}, "window left half")
        if lower in _TILE_RIGHT_PHRASES:
            return self._execute_action("window_tile", {"layout": "right"}, "window right half")
        if lower in _TILE_MAX_PHRASES:
            return self._execute_action("window_tile", {"layout": "maximize"}, "maximize window")

        # 9. Repeat last action ("again", "thoda aur")
        if lower in _REPEAT_PHRASES and self._last_repeatable is not None:
            kind, params = self._last_repeatable
            return self._execute_action(kind, params, f"repeat {kind}")

        # 10. Scrolling
        if lower in ("scroll down", "neeche scroll karo", "scroll niche"):
            return self._execute_action("scroll", {"delta": -6}, "scroll down")
        if lower in ("scroll down more", "aur neeche"):
            return self._execute_action("scroll", {"delta": -14}, "scroll down more")
        if lower in ("scroll up", "upar scroll karo"):
            return self._execute_action("scroll", {"delta": 6}, "scroll up")
        if lower in ("scroll up more", "aur upar"):
            return self._execute_action("scroll", {"delta": 14}, "scroll up more")

        # 11. Tabs & Zoom shortcuts
        primary_mod = "ctrl" if sys.platform == "win32" else "cmd"
        if lower in ("next tab", "agla tab"):
            if sys.platform == "win32":
                return self._execute_action(
                    "shortcut", {"key": "tab", "modifiers": ["ctrl"], "repeatable": True}, "next tab"
                )
            return self._execute_action(
                "shortcut", {"key": "]", "modifiers": ["cmd", "shift"], "repeatable": True}, "next tab"
            )
        if lower in ("previous tab", "prev tab", "pichla tab"):
            if sys.platform == "win32":
                return self._execute_action(
                    "shortcut", {"key": "tab", "modifiers": ["ctrl", "shift"], "repeatable": True}, "previous tab"
                )
            return self._execute_action(
                "shortcut", {"key": "[", "modifiers": ["cmd", "shift"], "repeatable": True}, "previous tab"
            )
        if lower in ("new tab", "naya tab"):
            return self._execute_action("shortcut", {"key": "t", "modifiers": [primary_mod]}, "new tab")
        if lower in ("zoom in", "bada karo"):
            return self._execute_action(
                "shortcut", {"key": "=", "modifiers": [primary_mod], "repeatable": True}, "zoom in"
            )
        if lower in ("zoom out", "chhota karo"):
            return self._execute_action(
                "shortcut", {"key": "-", "modifiers": [primary_mod], "repeatable": True}, "zoom out"
            )
        if lower in ("reset zoom",):
            return self._execute_action("shortcut", {"key": "0", "modifiers": [primary_mod]}, "reset zoom")

        # 12. Open known desktop apps
        m = _OPEN_APP_RE.match(cleaned) or _HINGLISH_OPEN_RE.match(cleaned)
        if m:
            raw_app = m.group(1).strip().lower()
            aliases = _active_app_aliases()
            if raw_app in aliases:
                app_name = aliases[raw_app]
                return self._execute_action("open_app", {"app": app_name}, f"open {app_name}")

        # 13. Explicit key combo: "press cmd+t", "press enter", "press escape"
        pm = _PRESS_RE.match(lower)
        if pm:
            combo = pm.group(1).strip()
            parts = [p.strip() for p in re.split(r"[+\s]+", combo) if p.strip()]
            if parts:
                key = parts[-1]
                mods = parts[:-1]
                return self._execute_action(
                    "shortcut", {"key": key, "modifiers": mods, "combo": combo}, f"press {combo}"
                )

        # 14. Explicit coordinate click: "click at 500 300" / "double click at 500 300"
        cm = _CLICK_AT_RE.match(lower)
        if cm:
            is_double = bool(cm.group(1))
            x, y = int(cm.group(2)), int(cm.group(3))
            label = "double click" if is_double else "click"
            return self._execute_action(
                "click", {"x": x, "y": y, "double": is_double}, f"{label} at {x}, {y}"
            )

        # 15. Explicit desktop typing: "type hello world"
        tm = _TYPE_RE.match(cleaned)
        if tm:
            payload = tm.group(1).strip()
            if payload:
                return self._execute_action("type_text", {"text": payload}, f"type '{payload[:30]}'")

        return InstantCommandResult(matched=False)
