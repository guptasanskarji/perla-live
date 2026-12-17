"""Instant zero-LLM macOS/Windows command & desktop action engine (~1 ms local execution)."""

from __future__ import annotations

import ctypes
import logging
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional

from perla.actions.safety import SafetyGate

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


@dataclass
class InstantCommandResult:
    matched: bool
    executed: bool = False
    dry_run: bool = False
    needs_confirmation: bool = False
    message: str = ""
    action_desc: str = ""


class InstantCommandEngine:
    """
    Executes common desktop/macOS commands in ~1 ms without waiting for an LLM.

    - Safe app launches (`open Chrome`, `VS Code khol do`) work even without Accessibility.
    - Scroll, tabs, zoom, shortcuts, click, and type pass through `SafetyGate` and
      support `dry_run` preview + `"again"` / `"thoda aur"` repeat memory.
    """

    def __init__(self, safety_gate: Optional[SafetyGate] = None) -> None:
        self.safety = safety_gate or SafetyGate(dry_run=False)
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
            safe_k = key.replace('"', '\\"')
            script = f'tell application "System Events" to keystroke "{safe_k}"{using_clause}'
        return self._run_osascript(script)

    def _win_open_app(self, target: str) -> tuple[bool, str]:
        """Launch a Windows application or URI target non-blockingly."""
        try:
            subprocess.Popen(
                ["cmd", "/c", "start", "", target],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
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

    def _execute_action(
        self,
        action_kind: str,
        params: dict,
        desc: str,
        bypass_confirmation: bool = False,
    ) -> InstantCommandResult:
        detail = params.get("text") or params.get("app") or params.get("combo") or ""
        decision = self.safety.evaluate(action_kind, str(detail))

        if decision.needs_confirmation and not bypass_confirmation:
            self._pending_confirmation = (action_kind, params, desc)
            return InstantCommandResult(
                matched=True,
                executed=False,
                needs_confirmation=True,
                action_desc=desc,
                message=f"Safety check: {desc} risky lag raha hai — confirm karne ke liye 'confirm' bolo ya 'cancel'.",
            )

        if self.safety.dry_run:
            return InstantCommandResult(
                matched=True,
                executed=False,
                dry_run=True,
                action_desc=desc,
                message=f"Dry run preview: would run {desc}.",
            )

        ok = False
        err = ""
        if sys.platform == "win32":
            if action_kind == "open_app":
                ok, err = self._win_open_app(params["app"])
            elif action_kind == "scroll":
                ok, err = self._win_scroll(params["delta"])
                if ok:
                    self._last_repeatable = (action_kind, params)
            elif action_kind == "shortcut":
                ok, err = self._win_keystroke(params["key"], params.get("modifiers", []))
                if ok and params.get("repeatable"):
                    self._last_repeatable = (action_kind, params)
            elif action_kind == "click":
                ok, err = self._win_click(params["x"], params["y"], double=params.get("double", False))
            elif action_kind == "type_text":
                ok, err = self._win_type_text(params["text"])
        else:
            if action_kind == "open_app":
                app_name = params["app"]
                proc = subprocess.run(["open", "-a", app_name], capture_output=True, text=True, timeout=4.0)
                ok = proc.returncode == 0
                err = (proc.stderr or "").strip()
            elif action_kind == "scroll":
                ok, err = self._cg_scroll(params["delta"])
                if ok:
                    self._last_repeatable = (action_kind, params)
            elif action_kind == "shortcut":
                ok, err = self._keystroke(params["key"], params.get("modifiers", []))
                if ok and params.get("repeatable"):
                    self._last_repeatable = (action_kind, params)
            elif action_kind == "click":
                ok, err = self._cg_click(params["x"], params["y"], double=params.get("double", False))
            elif action_kind == "type_text":
                if not has_accessibility_permission():
                    ok, err = False, "Type karne ke liye macOS Accessibility permission chahiye."
                else:
                    safe_t = params["text"].replace("\\", "\\\\").replace('"', '\\"')
                    ok, err = self._run_osascript(f'tell application "System Events" to keystroke "{safe_t}"')

        if ok:
            return InstantCommandResult(
                matched=True,
                executed=True,
                action_desc=desc,
                message=f"Done: {desc}.",
            )
        return InstantCommandResult(
            matched=True,
            executed=False,
            action_desc=desc,
            message=err or f"Could not execute {desc}.",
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
                    message="Cancelled, action skip kar diya.",
                )

        # 1. Dry-run mode toggle by voice
        if lower in ("dry run on", "enable dry run"):
            self.safety.dry_run = True
            return InstantCommandResult(matched=True, executed=True, message="Desktop dry run mode ON ho gaya.")
        if lower in ("dry run off", "disable dry run"):
            self.safety.dry_run = False
            return InstantCommandResult(matched=True, executed=True, message="Desktop dry run mode OFF ho gaya.")

        # 2. Repeat last action ("again", "thoda aur")
        if lower in _REPEAT_PHRASES and self._last_repeatable is not None:
            kind, params = self._last_repeatable
            return self._execute_action(kind, params, f"repeat {kind}")

        # 3. Scrolling
        if lower in ("scroll down", "neeche scroll karo", "scroll niche"):
            return self._execute_action("scroll", {"delta": -6}, "scroll down")
        if lower in ("scroll down more", "aur neeche"):
            return self._execute_action("scroll", {"delta": -14}, "scroll down more")
        if lower in ("scroll up", "upar scroll karo"):
            return self._execute_action("scroll", {"delta": 6}, "scroll up")
        if lower in ("scroll up more", "aur upar"):
            return self._execute_action("scroll", {"delta": 14}, "scroll up more")

        # 4. Tabs & Zoom shortcuts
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

        # 5. Open known desktop apps
        m = _OPEN_APP_RE.match(cleaned) or _HINGLISH_OPEN_RE.match(cleaned)
        if m:
            raw_app = m.group(1).strip().lower()
            aliases = _active_app_aliases()
            if raw_app in aliases:
                app_name = aliases[raw_app]
                return self._execute_action("open_app", {"app": app_name}, f"open {app_name}")

        # 6. Explicit key combo: "press cmd+t", "press enter", "press escape"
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

        # 7. Explicit coordinate click: "click at 500 300" / "double click at 500 300"
        cm = _CLICK_AT_RE.match(lower)
        if cm:
            is_double = bool(cm.group(1))
            x, y = int(cm.group(2)), int(cm.group(3))
            label = "double click" if is_double else "click"
            return self._execute_action(
                "click", {"x": x, "y": y, "double": is_double}, f"{label} at {x}, {y}"
            )

        # 8. Explicit desktop typing: "type hello world"
        tm = _TYPE_RE.match(cleaned)
        if tm:
            payload = tm.group(1).strip()
            if payload:
                return self._execute_action("type_text", {"text": payload}, f"type '{payload[:30]}'")

        return InstantCommandResult(matched=False)
