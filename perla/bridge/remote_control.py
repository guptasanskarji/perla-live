"""Travel Mode (keep the laptop awake with the lid closed) and Telegram laptop control helpers."""

from __future__ import annotations

import getpass
import logging
import re
import subprocess
import sys
import threading
from typing import Any, Callable, Optional

from perla.actions import commands as cmd_mod
from perla.actions.commands import InstantCommandEngine

logger = logging.getLogger(__name__)

Runner = Callable[[list[str]], tuple[int, str]]

_PMSET = "/usr/bin/pmset"
SUDOERS_FILE = "/etc/sudoers.d/perla-travel"

_TRAVEL_RE = re.compile(
    r"^(?:please\s+|perla\s+)?(?:/travel|travel(?:\s+mode)?)"
    r"(?:\s+(on|off|start|stop|status|chalu|band|enable|disable)"
    r"(?:\s+(?:karo|kar\s+do|hai|do))?)?$",
    re.IGNORECASE,
)
_PC_PREFIX_RE = re.compile(r"^(?:/pc|pc|laptop)(?:\s+(.*))?$", re.IGNORECASE)
_CONFIRM_WORDS = frozenset(
    {"confirm", "yes confirm", "haan confirm", "proceed", "yes do it", "cancel", "no", "nahi", "abort", "rehne do"}
)

PC_HELP = (
    "Laptop control (Telegram se):\n"
    "- open chrome / spotify kholo\n"
    "- type hello world\n"
    "- press enter, press cmd+tab, press cmd+w\n"
    "- click 500 300 (screen coordinates, /screen se dekho)\n"
    "- scroll down / scroll up, next tab, new tab, zoom in\n"
    "- play / pause / next song, brightness up, dnd on, dark mode on\n"
    "Har action ke baad screenshot aata hai. Risky action pe 'confirm' ya 'cancel' bhejo."
)


def _default_runner(argv: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=10)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)


def sudoers_setup_command() -> str:
    """One-time command the owner runs so Perla may toggle `pmset disablesleep` without a password."""
    user = getpass.getuser()
    rule = (
        f"{user} ALL=(root) NOPASSWD: {_PMSET} -a disablesleep 0, {_PMSET} -a disablesleep 1, "
        f"{_PMSET} -a lowpowermode 0, {_PMSET} -a lowpowermode 1"
    )
    return (
        f"echo '{rule}' | sudo tee {SUDOERS_FILE} >/dev/null && "
        f"sudo chmod 440 {SUDOERS_FILE} && sudo visudo -cf {SUDOERS_FILE}"
    )


def parse_battery(output: str) -> tuple[Optional[int], bool]:
    """Return (percent, on_battery) from `pmset -g batt`."""
    m = re.search(r"(\d{1,3})%", output or "")
    pct = int(m.group(1)) if m else None
    low = (output or "").lower()
    on_battery = "battery power" in low or "discharging" in low
    return pct, on_battery


def parse_cpu_speed_limit(output: str) -> Optional[int]:
    """Return CPU_Speed_Limit (100 = no thermal throttling) from `pmset -g therm`, if recorded."""
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", output or "")
    return int(m.group(1)) if m else None


def parse_low_power_mode(output: str) -> Optional[bool]:
    """Return the current `lowpowermode` setting from `pmset -g`, or None when not reported."""
    m = re.search(r"^\s*lowpowermode\s+(\d)", output or "", re.MULTILINE)
    return (m.group(1) != "0") if m else None


def parse_travel_command(text: str) -> Optional[str]:
    """Return "on", "off" or "status" for a travel-mode command, else None."""
    m = _TRAVEL_RE.match((text or "").strip(" .,!?"))
    if not m:
        return None
    word = (m.group(1) or "status").lower()
    if word in ("on", "start", "chalu", "enable"):
        return "on"
    if word in ("off", "stop", "band", "disable"):
        return "off"
    return "status"


class TravelMode:
    """
    Keeps the Mac awake with the lid closed (`pmset -a disablesleep 1`) so the Telegram bridge keeps
    working from a bag, and turns itself off on low battery or thermal throttling.

    Lite extras while on: macOS Low Power Mode (previous value restored on off), Perla's voice
    pipeline paused through `on_change(True/False)`, and optional `quit_apps` closed.
    """

    def __init__(
        self,
        *,
        notify: Optional[Callable[[str], None]] = None,
        runner: Optional[Runner] = None,
        min_battery: int = 20,
        min_cpu_speed: int = 70,
        check_interval_seconds: float = 60.0,
        on_change: Optional[Callable[[bool], None]] = None,
        quit_apps: Optional[list[str]] = None,
    ) -> None:
        self.notify = notify
        self.on_change = on_change
        self.quit_apps = [a.strip() for a in (quit_apps or []) if isinstance(a, str) and a.strip()]
        self.low_power_on = False
        self._prev_low_power: Optional[bool] = None
        self.run = runner or _default_runner
        self.min_battery = int(min_battery)
        self.min_cpu_speed = int(min_cpu_speed)
        self.check_interval_seconds = max(5.0, float(check_interval_seconds))
        self.enabled = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _set_sleep_disabled(self, disabled: bool) -> tuple[bool, str]:
        if sys.platform != "darwin":
            return False, "Travel mode abhi sirf macOS pe chalta hai."
        code, out = self.run(["sudo", "-n", _PMSET, "-a", "disablesleep", "1" if disabled else "0"])
        if code != 0:
            logger.info("Travel mode pmset failed: %s", out.strip()[:200])
            return False, (
                "Travel mode ke liye ek baar laptop pe ye command chalao (password maangega):\n"
                f"{sudoers_setup_command()}"
            )
        return True, ""

    def _set_low_power(self, on: bool) -> bool:
        code, out = self.run(["sudo", "-n", _PMSET, "-a", "lowpowermode", "1" if on else "0"])
        if code != 0:
            logger.info("Travel mode lowpowermode failed: %s", out.strip()[:200])
        return code == 0

    def _enter_lite(self) -> str:
        """Low power + voice pause + quit apps; returns an extra note for the reply ("" when all fine)."""
        note = ""
        _, pm_out = self.run([_PMSET, "-g"])
        self._prev_low_power = parse_low_power_mode(pm_out)
        if self._prev_low_power:
            self.low_power_on = True
        elif self._set_low_power(True):
            self.low_power_on = True
        else:
            note = (
                "Low Power Mode on nahi hua: ek baar ye updated setup command chalao:\n"
                f"{sudoers_setup_command()}"
            )
        for app in self.quit_apps:
            safe = app.replace("\\", "").replace('"', "")
            self.run(["osascript", "-e", f'quit app "{safe}"'])
        self._notify_change(True)
        return note

    def _exit_lite(self) -> None:
        if self.low_power_on and self._prev_low_power is not True:
            self._set_low_power(False)
        self.low_power_on = False
        self._prev_low_power = None
        self._notify_change(False)

    def _notify_change(self, enabled: bool) -> None:
        if self.on_change is None:
            return
        try:
            self.on_change(enabled)
        except Exception as exc:
            logger.warning("Travel mode on_change failed: %s", exc)

    def status_text(self) -> str:
        _, batt_out = self.run([_PMSET, "-g", "batt"])
        _, therm_out = self.run([_PMSET, "-g", "therm"])
        pct, on_battery = parse_battery(batt_out)
        speed = parse_cpu_speed_limit(therm_out)
        parts = [f"Travel mode {'ON' if self.enabled else 'OFF'}."]
        if pct is not None:
            parts.append(f"Battery {pct}% ({'battery pe' if on_battery else 'charger pe'}).")
        parts.append("Temperature normal." if speed is None or speed >= 100 else f"CPU throttle {speed}% (garam hai).")
        if self.enabled:
            parts.append(f"Low Power {'ON' if self.low_power_on else 'OFF'}.")
            if self.on_change is not None:
                parts.append("Voice (mic/wake) paused.")
        return " ".join(parts)

    def enable(self) -> str:
        with self._lock:
            ok, err = self._set_sleep_disabled(True)
            if not ok:
                return err
            already_on = self.enabled
            self.enabled = True
            note = "" if already_on else self._enter_lite()
            self._stop.clear()
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._monitor, name="perla-travel-mode", daemon=True)
                self._thread.start()
        msg = (
            "Travel mode ON. Ab lid band karke laptop bag mein rakh sakte ho, Telegram chalta rahega. "
            f"Battery {self.min_battery}% se kam ya laptop garam hua toh main khud off kar dungi. "
            + self.status_text()
        )
        return f"{msg}\n{note}" if note else msg

    def disable(self, reason: str = "") -> str:
        with self._lock:
            was_enabled = self.enabled
            self.enabled = False
            self._stop.set()
            ok, err = self._set_sleep_disabled(False)
            if was_enabled:
                self._exit_lite()
        if not ok and was_enabled:
            return err
        msg = "Travel mode OFF. Laptop ab normal sleep karega."
        return f"{reason} {msg}".strip()

    def check_once(self) -> Optional[str]:
        """Run one safety check; returns the auto-off message when travel mode was switched off."""
        if not self.enabled:
            return None
        _, batt_out = self.run([_PMSET, "-g", "batt"])
        pct, on_battery = parse_battery(batt_out)
        if on_battery and pct is not None and pct <= self.min_battery:
            return self.disable(f"Battery {pct}% reh gayi hai, isliye travel mode band kar rahi hoon.")
        _, therm_out = self.run([_PMSET, "-g", "therm"])
        speed = parse_cpu_speed_limit(therm_out)
        if speed is not None and speed < self.min_cpu_speed:
            return self.disable("Laptop bahut garam ho gaya hai, isliye travel mode band kar rahi hoon.")
        return None

    def _monitor(self) -> None:
        while not self._stop.wait(self.check_interval_seconds):
            try:
                msg = self.check_once()
            except Exception as exc:  # never let the monitor thread die silently mid-travel
                logger.warning("Travel mode check failed: %s", exc)
                continue
            if msg:
                if self.notify is not None:
                    try:
                        self.notify(msg)
                    except Exception as exc:
                        logger.warning("Travel mode notify failed: %s", exc)
                return

    def handle(self, action: str) -> str:
        if action == "on":
            return self.enable()
        if action == "off":
            return self.disable()
        return self.status_text()

    def shutdown(self) -> None:
        """Restore normal sleep when Perla stops so the laptop is never left sleepless."""
        if self.enabled:
            self.disable()


def _is_informational(text: str) -> bool:
    """Time/date/battery/weather/file-search queries keep their normal Telegram routing."""
    return bool(
        cmd_mod._TIME_QUERY_RE.match(text)
        or cmd_mod._DATE_QUERY_RE.match(text)
        or cmd_mod._BATTERY_QUERY_RE.match(text)
        or cmd_mod.parse_file_search_command(text) is not None
        or cmd_mod.parse_weather_command(text) is not None
    )


class LaptopControl:
    """Routes desktop-control commands (open/type/press/click/scroll/media...) from Telegram to the
    local `InstantCommandEngine`, keeping its SafetyGate confirmations."""

    def __init__(self, engine: Optional[InstantCommandEngine] = None) -> None:
        self.engine = engine or InstantCommandEngine()

    def match(self, text: str) -> Optional[str]:
        """Return the command to execute (prefix stripped), or None when this isn't a laptop command."""
        clean = (text or "").strip().strip(".,!?")
        m = _PC_PREFIX_RE.match(clean)
        explicit = m is not None
        if m:
            clean = (m.group(1) or "help").strip().strip(".,!?")
        lower = clean.lower()
        if lower in ("help", "?"):
            return "help" if explicit else None
        if lower in _CONFIRM_WORDS:
            return clean if self.engine.has_pending_confirmation else None
        if not self.engine.is_instant_command(clean):
            return None
        if not explicit and _is_informational(clean):
            return None
        return clean

    def execute(self, command: str) -> tuple[str, bool]:
        """Run a matched command; returns (reply, executed)."""
        if command == "help":
            return PC_HELP, False
        res: Any = self.engine.handle(command)
        if not getattr(res, "matched", False):
            return "Ye laptop command samajh nahi aaya. '/pc help' bhejo.", False
        msg = res.message or ("Ho gaya." if res.executed else "Nahi ho paya.")
        if res.needs_confirmation:
            msg += "\n'confirm' bhejo karne ke liye, ya 'cancel'."
        return msg, bool(res.executed)
