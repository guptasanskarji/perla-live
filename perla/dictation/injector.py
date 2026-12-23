"""Perla Flow — Fail-closed privacy/secure-field gate & cross-platform cursor text injector.

Zero-cleartext logging guarantee: dictated text is NEVER logged anywhere in this module.
Only metadata (persona, char_count, duration_ms, method, blocked_reason, redacted errors)
is emitted to logs.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

from perla.utils.logging_manager import redact_secrets
from perla.utils.subprocess_utils import win_no_window_kwargs
from perla.vision.privacy import check_vision_privacy

logger = logging.getLogger(__name__)

# Win32 SendInput & clipboard constants for Unicode typing and Ctrl+V / Ctrl+Z
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
VK_RETURN = 0x0D
VK_CONTROL = 0x11
VK_V = 0x56
VK_Z = 0x5A
EM_GETPASSWORDCHAR = 0x00D2
SMTO_ABORTIFHUNG = 0x0002
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002


@dataclass(frozen=True)
class InjectionSafetyDecision:
    """Result of the fail-closed privacy & secure-field pre-injection gate."""

    allowed: bool
    reason: str = ""
    category: str = ""  # "", "password_manager", "sensitive_url", "sensitive_title", "secure_text_field"


@dataclass(frozen=True)
class InjectionResult:
    """Result of attempting to inject text at the active OS cursor."""

    success: bool
    blocked_reason: str = ""
    char_count: int = 0
    duration_ms: float = 0.0
    method: str = ""  # "clipboard_paste", "win32_send_input", ""
    clipboard_restored: bool = False
    error: str = ""


@dataclass(frozen=True)
class UndoResult:
    """Result of single-step dictation undo."""

    success: bool
    reason: str = ""
    undone_chars: int = 0


@dataclass
class _LastInjectionRecord:
    timestamp: float
    char_count: int
    app_name: str
    method: str
    active: bool = True


def is_secure_ax_element(role: str = "", subrole: str = "", description: str = "") -> bool:
    """Return True if Accessibility attributes indicate a password or secure input field."""
    for raw in (role, subrole, description):
        low = (raw or "").strip().lower()
        if not low:
            continue
        if (
            low == "axsecuretextfield"
            or "securetextfield" in low
            or "securetext" in low
            or "axpassword" in low
            or "password" in low
            or "passcode" in low
            or "pin field" in low
        ):
            return True
    return False


_MACOS_FOCUSED_AX_SCRIPT = (
    'tell application "System Events"\n'
    "  set frontProc to first application process whose frontmost is true\n"
    '  set focusedEl to value of attribute "AXFocusedUIElement" of frontProc\n'
    '  set elRole to ""\n'
    '  set elSubrole to ""\n'
    '  set elDesc to ""\n'
    '  try\n    set elRole to (value of attribute "AXRole" of focusedEl) as text\n  end try\n'
    '  try\n    set elSubrole to (value of attribute "AXSubrole" of focusedEl) as text\n  end try\n'
    '  try\n    set elDesc to (value of attribute "AXDescription" of focusedEl) as text\n  end try\n'
    '  return elRole & "|" & elSubrole & "|" & elDesc\n'
    "end tell"
)


def _check_macos_secure_event_input() -> Optional[bool]:
    """Fast (<0.1ms) Carbon HIToolbox check (requires zero Accessibility permissions)."""
    try:
        hitoolbox = ctypes.CDLL(
            "/System/Library/Frameworks/Carbon.framework/Frameworks/HIToolbox.framework/HIToolbox"
        )
        fn = hitoolbox.IsSecureEventInputEnabled
        fn.argtypes = []
        fn.restype = ctypes.c_bool
        return bool(fn())
    except Exception:
        return None


_EXPECTED_MACOS_AX_SKIP_MARKERS: tuple[str, ...] = (
    "not allowed assistive access",
    "can't get attribute",
    "can't get value",
    "can't get first application process",
    "(-1719)",
    "(-1728)",
    "(-1002)",
    "(-25211)",
)


def _check_macos_secure_text_field(timeout: float = 0.6) -> bool:
    """Inspect macOS secure input via Carbon HIToolbox first (<0.1ms), then AX osascript (fail-closed on timeout/crash)."""
    secure_event = _check_macos_secure_event_input()
    if secure_event is True:
        return True

    try:
        proc = subprocess.run(
            ["osascript", "-e", _MACOS_FOCUSED_AX_SCRIPT],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        logger.warning("macOS secure-field AX probe timed out after %.2fs (fail-closed)", timeout)
        return True
    except FileNotFoundError:
        return False
    except Exception as exc:
        logger.warning(
            "macOS secure-field AX probe failed unexpectedly (fail-closed): %s",
            redact_secrets(str(exc)),
        )
        return True

    if proc.returncode != 0:
        err_low = (proc.stderr or "").lower()
        if any(marker in err_low for marker in _EXPECTED_MACOS_AX_SKIP_MARKERS) or not err_low.strip():
            return False
        logger.warning(
            "macOS secure-field AX probe exited with unexpected error rc=%d (fail-closed): %s",
            proc.returncode,
            redact_secrets((proc.stderr or "").strip()[:160]),
        )
        return True

    raw = (proc.stdout or "").strip()
    if not raw:
        return False
    parts = raw.split("|")
    role = parts[0] if len(parts) > 0 else ""
    subrole = parts[1] if len(parts) > 1 else ""
    desc = parts[2] if len(parts) > 2 else ""
    return is_secure_ax_element(role, subrole, desc)


def _configure_win32_send_message_timeout(user32: Any) -> Any:
    """Set explicit 64-bit argtypes/restype on `user32.SendMessageTimeoutW`."""
    try:
        from ctypes import wintypes

        t_hwnd: Any = wintypes.HWND
        t_uint: Any = wintypes.UINT
        t_wparam: Any = wintypes.WPARAM
        t_lparam: Any = wintypes.LPARAM
    except Exception:
        t_hwnd = ctypes.c_void_p
        t_uint = ctypes.c_uint
        t_wparam = ctypes.c_size_t
        t_lparam = ctypes.c_ssize_t

    fn = user32.SendMessageTimeoutW
    try:
        fn.argtypes = [
            t_hwnd,
            t_uint,
            t_wparam,
            t_lparam,
            t_uint,
            t_uint,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        fn.restype = ctypes.c_ssize_t
    except (AttributeError, TypeError):
        pass
    return fn


def _check_windows_secure_text_field(*, user32: Any = None) -> bool:
    """Fast Win32 check via GetGUIThreadInfo + SendMessageTimeoutW (SMTO_ABORTIFHUNG, 100ms)."""
    try:
        if user32 is None:
            windll = getattr(ctypes, "windll", None)
            if windll is None:
                return False
            user32 = windll.user32

        class _RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long),
            ]

        class _GUITHREADINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", ctypes.c_uint),
                ("flags", ctypes.c_uint),
                ("hwndActive", ctypes.c_void_p),
                ("hwndFocus", ctypes.c_void_p),
                ("hwndCapture", ctypes.c_void_p),
                ("hwndMenuOwner", ctypes.c_void_p),
                ("hwndMoveSize", ctypes.c_void_p),
                ("hwndCaret", ctypes.c_void_p),
                ("rcCaret", _RECT),
            ]

        gti = _GUITHREADINFO()
        gti.cbSize = ctypes.sizeof(_GUITHREADINFO)
        if not user32.GetGUIThreadInfo(0, ctypes.byref(gti)):
            return False
        hwnd_focus = gti.hwndFocus
        if not hwnd_focus:
            return False

        send_msg_timeout = _configure_win32_send_message_timeout(user32)
        result = ctypes.c_size_t(0)
        ok = send_msg_timeout(
            hwnd_focus,
            EM_GETPASSWORDCHAR,
            0,
            0,
            SMTO_ABORTIFHUNG,
            100,
            ctypes.byref(result),
        )
        if not ok:
            logger.warning("Windows SendMessageTimeoutW timed out / hung (fail-closed)")
            return True
        return result.value != 0
    except Exception as exc:
        logger.warning("Windows secure-field check failed (fail-closed): %s", redact_secrets(str(exc)))
        return True


def is_secure_text_field(*, platform_name: Optional[str] = None) -> bool:
    """Return True if the currently focused OS input control is a password / secure text field."""
    plat = platform_name or sys.platform
    if plat == "darwin":
        return _check_macos_secure_text_field()
    if plat == "win32":
        return _check_windows_secure_text_field()
    return False


def check_injection_safety(
    app_name: str = "",
    window_title: str = "",
    tab_url: str = "",
    *,
    check_secure_field: bool = True,
    secure_field_checker: Optional[Callable[[], bool]] = None,
) -> InjectionSafetyDecision:
    """Fail-closed privacy & secure-field gate evaluated BEFORE any text injection.

    Blocks injection in:
      1. Password managers / credential stores (1Password, Bitwarden, Keychain Access, KeePass, etc.)
      2. Private / Incognito / banking / OTP / auth windows & URLs (via `check_vision_privacy`)
      3. Focused OS password / secure text input fields (`AXSecureTextField`, Win32 password edit)
    """
    privacy = check_vision_privacy(
        app_name=app_name,
        window_title=window_title,
        tab_url=tab_url,
    )
    if not privacy.allowed:
        cat = privacy.blocked_category or "privacy_blocked"
        return InjectionSafetyDecision(
            allowed=False,
            category=cat,
            reason=f"Blocked dictation injection for privacy ({cat}).",
        )

    if check_secure_field:
        checker = secure_field_checker or is_secure_text_field
        try:
            if bool(checker()):
                return InjectionSafetyDecision(
                    allowed=False,
                    category="secure_text_field",
                    reason="Blocked dictation injection into password / secure input field.",
                )
        except Exception as exc:
            # Fail-closed if an explicit secure-field probe errors unexpectedly?
            # Log sanitized warning and block so secure fields are never bypassed on probe crash.
            logger.warning(
                "Secure-field check raised error (fail-closed): %s",
                redact_secrets(str(exc)),
            )
            return InjectionSafetyDecision(
                allowed=False,
                category="secure_text_field",
                reason="Blocked dictation injection (secure-field check failed closed).",
            )

    return InjectionSafetyDecision(allowed=True)


# ---------------------------------------------------------------------------
# Platform Clipboard & Keystroke Primitives
# ---------------------------------------------------------------------------


def _macos_read_clipboard(timeout: float = 1.5) -> bytes:
    proc = subprocess.run(
        ["pbpaste"],
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pbpaste exited with code {proc.returncode}")
    return proc.stdout or b""


def _macos_write_clipboard(data: bytes, timeout: float = 1.5) -> None:
    proc = subprocess.run(
        ["pbcopy"],
        input=data,
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pbcopy exited with code {proc.returncode}")


def _macos_send_keystroke(key: str, timeout: float = 1.5) -> None:
    if key not in ("v", "z"):
        raise ValueError(f"Unsupported keystroke: {key!r}")
    script = f'tell application "System Events" to keystroke "{key}" using command down'
    proc = subprocess.run(
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err = redact_secrets((proc.stderr or "").strip())
        raise RuntimeError(f"osascript keystroke failed (rc={proc.returncode}): {err}")


def _windows_read_clipboard_win32(*, user32: Any = None, kernel32: Any = None) -> Optional[bytes]:
    """Read UTF-8 bytes from Win32 clipboard via OpenClipboard / CF_UNICODETEXT (exact, no trailing newline)."""
    if user32 is None or kernel32 is None:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        user32 = user32 or windll.user32
        kernel32 = kernel32 or windll.kernel32

    try:
        user32.OpenClipboard.argtypes = [ctypes.c_void_p]
        user32.OpenClipboard.restype = ctypes.c_int
        user32.GetClipboardData.argtypes = [ctypes.c_uint]
        user32.GetClipboardData.restype = ctypes.c_void_p
        user32.CloseClipboard.argtypes = []
        user32.CloseClipboard.restype = ctypes.c_int
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalUnlock.restype = ctypes.c_int
    except (AttributeError, TypeError):
        pass

    if not user32.OpenClipboard(None):
        raise RuntimeError("Win32 OpenClipboard failed")
    try:
        hmem = user32.GetClipboardData(CF_UNICODETEXT)
        if not hmem:
            return b""
        ptr = kernel32.GlobalLock(hmem)
        if not ptr:
            return b""
        try:
            text = ctypes.wstring_at(ptr)
            return text.encode("utf-8")
        finally:
            kernel32.GlobalUnlock(hmem)
    finally:
        user32.CloseClipboard()


def _windows_write_clipboard_win32(
    data: bytes,
    *,
    user32: Any = None,
    kernel32: Any = None,
) -> bool:
    """Write UTF-8 bytes to Win32 clipboard via OpenClipboard / CF_UNICODETEXT."""
    if user32 is None or kernel32 is None:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return False
        user32 = user32 or windll.user32
        kernel32 = kernel32 or windll.kernel32

    try:
        user32.OpenClipboard.argtypes = [ctypes.c_void_p]
        user32.OpenClipboard.restype = ctypes.c_int
        user32.EmptyClipboard.argtypes = []
        user32.EmptyClipboard.restype = ctypes.c_int
        user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
        user32.SetClipboardData.restype = ctypes.c_void_p
        user32.CloseClipboard.argtypes = []
        user32.CloseClipboard.restype = ctypes.c_int
        kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalUnlock.restype = ctypes.c_int
        kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
        kernel32.GlobalFree.restype = ctypes.c_void_p
    except (AttributeError, TypeError):
        pass

    text = data.decode("utf-8", errors="replace")
    raw_u16 = (text + "\x00").encode("utf-16-le")

    if not user32.OpenClipboard(None):
        raise RuntimeError("Win32 OpenClipboard failed")
    hmem = None
    owned_by_system = False
    try:
        user32.EmptyClipboard()
        hmem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(raw_u16))
        if not hmem:
            raise RuntimeError("Win32 GlobalAlloc failed")
        ptr = kernel32.GlobalLock(hmem)
        if not ptr:
            raise RuntimeError("Win32 GlobalLock failed")
        try:
            ctypes.memmove(ptr, raw_u16, len(raw_u16))
        finally:
            kernel32.GlobalUnlock(hmem)
        if not user32.SetClipboardData(CF_UNICODETEXT, hmem):
            raise RuntimeError("Win32 SetClipboardData failed")
        owned_by_system = True
        return True
    finally:
        if hmem and not owned_by_system:
            kernel32.GlobalFree(hmem)
        user32.CloseClipboard()


def _windows_read_clipboard(timeout: float = 1.5) -> bytes:
    win32_res = _windows_read_clipboard_win32()
    if win32_res is not None:
        return win32_res
    proc = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-WindowStyle",
            "Hidden",
            "-Command",
            "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
            "$v = Get-Clipboard -Raw; if ($null -ne $v) { [Console]::Out.Write($v) }",
        ],
        capture_output=True,
        timeout=timeout,
        **win_no_window_kwargs(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Get-Clipboard exited with code {proc.returncode}")
    return proc.stdout or b""


def _windows_write_clipboard(data: bytes, timeout: float = 1.5) -> None:
    if _windows_write_clipboard_win32(data):
        return
    proc = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-WindowStyle",
            "Hidden",
            "-Command",
            "[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false); "
            "$inputText = [Console]::In.ReadToEnd(); Set-Clipboard -Value $inputText",
        ],
        input=data,
        capture_output=True,
        timeout=timeout,
        **win_no_window_kwargs(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Set-Clipboard exited with code {proc.returncode}")


def encode_utf16_code_units(text: str) -> list[int]:
    """Encode a Python str into UTF-16LE 16-bit code units (handles emoji surrogate pairs)."""
    if not text:
        return []
    raw = text.encode("utf-16-le")
    return [int.from_bytes(raw[i : i + 2], "little") for i in range(0, len(raw), 2)]


def _build_win32_input_types() -> tuple[Any, Any]:
    """Define Win32 KEYBDINPUT / INPUT ctypes structures lazily for Windows SendInput."""

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", ctypes.c_long),
            ("dy", ctypes.c_long),
            ("mouseData", ctypes.c_uint),
            ("dwFlags", ctypes.c_uint),
            ("time", ctypes.c_uint),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", ctypes.c_ushort),
            ("wScan", ctypes.c_ushort),
            ("dwFlags", ctypes.c_uint),
            ("time", ctypes.c_uint),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", ctypes.c_uint),
            ("wParamL", ctypes.c_ushort),
            ("wParamH", ctypes.c_ushort),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", _MOUSEINPUT),
            ("ki", _KEYBDINPUT),
            ("hi", _HARDWAREINPUT),
        ]

    class _INPUT(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_uint),
            ("union", _INPUT_UNION),
        ]

    return _INPUT, _KEYBDINPUT


def _windows_send_unicode_text(text: str, *, user32: Any = None) -> bool:
    """Type Unicode text on Windows via Win32 SendInput (`KEYEVENTF_UNICODE`), using `VK_RETURN` for newlines."""
    if not text:
        return True

    events_spec: list[tuple[int, int, int]] = []  # (wVk, wScan, base_flags)
    for ch in text:
        if ch == "\r":
            continue
        if ch == "\n":
            events_spec.append((VK_RETURN, 0, 0))
            continue
        for unit in encode_utf16_code_units(ch):
            events_spec.append((0, unit, KEYEVENTF_UNICODE))

    if not events_spec:
        return True

    if user32 is None:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return False
        user32 = windll.user32

    _INPUT, _KEYBDINPUT = _build_win32_input_types()
    n_events = len(events_spec) * 2
    arr = (_INPUT * n_events)()
    idx = 0
    for vk, scan, flags in events_spec:
        # Key down
        arr[idx].type = INPUT_KEYBOARD
        arr[idx].union.ki = _KEYBDINPUT(vk, scan, flags, 0, 0)
        idx += 1
        # Key up
        arr[idx].type = INPUT_KEYBOARD
        arr[idx].union.ki = _KEYBDINPUT(vk, scan, flags | KEYEVENTF_KEYUP, 0, 0)
        idx += 1

    sent = int(user32.SendInput(n_events, ctypes.byref(arr), ctypes.sizeof(_INPUT)))
    return sent == n_events


def _windows_send_ctrl_key(vk_code: int, *, user32: Any = None) -> None:
    """Dispatch Ctrl+<vk_code> on Windows via Win32 SendInput."""
    if user32 is None:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            raise RuntimeError("Win32 user32 unavailable for SendInput")
        user32 = windll.user32

    _INPUT, _KEYBDINPUT = _build_win32_input_types()
    arr = (_INPUT * 4)()
    arr[0].type = INPUT_KEYBOARD
    arr[0].union.ki = _KEYBDINPUT(VK_CONTROL, 0, 0, 0, 0)
    arr[1].type = INPUT_KEYBOARD
    arr[1].union.ki = _KEYBDINPUT(vk_code, 0, 0, 0, 0)
    arr[2].type = INPUT_KEYBOARD
    arr[2].union.ki = _KEYBDINPUT(vk_code, 0, KEYEVENTF_KEYUP, 0, 0)
    arr[3].type = INPUT_KEYBOARD
    arr[3].union.ki = _KEYBDINPUT(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0, 0)

    sent = int(user32.SendInput(4, ctypes.byref(arr), ctypes.sizeof(_INPUT)))
    if sent != 4:
        raise RuntimeError(f"Win32 SendInput sent {sent}/4 events")


@contextlib.contextmanager
def _null_context() -> Iterator[None]:
    yield


def _enter_suppressor(suppressor: Optional[Callable[..., Any]]) -> Any:
    """Invoke a clipboard-memory suppression hook (context manager factory or plain callable)."""
    if suppressor is None:
        return _null_context()
    try:
        res = suppressor()
        if hasattr(res, "__enter__") and hasattr(res, "__exit__"):
            return res
    except Exception as exc:
        logger.debug("Clipboard suppressor hook error: %s", redact_secrets(str(exc)))
    return _null_context()


class TextInjector:
    """Cross-platform fail-closed cursor text injector with atomic clipboard restoration & single-step undo."""

    def __init__(
        self,
        *,
        platform_name: Optional[str] = None,
        preserve_clipboard: bool = True,
        restore_clipboard_delay_ms: int = 180,
        undo_window_seconds: float = 60.0,
        clipboard_read_fn: Optional[Callable[[], bytes | str]] = None,
        clipboard_write_fn: Optional[Callable[[bytes], None]] = None,
        paste_keystroke_fn: Optional[Callable[[], None]] = None,
        undo_keystroke_fn: Optional[Callable[[], None]] = None,
        win_send_unicode_fn: Optional[Callable[[str], bool]] = None,
        secure_field_fn: Optional[Callable[[], bool]] = None,
        suppress_clipboard_memory: Optional[Callable[[], Any]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.platform_name = platform_name or sys.platform
        self.preserve_clipboard = bool(preserve_clipboard)
        self.restore_clipboard_delay_ms = max(0, int(restore_clipboard_delay_ms))
        self.undo_window_seconds = max(1.0, float(undo_window_seconds))

        self._clipboard_read_fn = clipboard_read_fn
        self._clipboard_write_fn = clipboard_write_fn
        self._paste_keystroke_fn = paste_keystroke_fn
        self._undo_keystroke_fn = undo_keystroke_fn
        self._win_send_unicode_fn = win_send_unicode_fn
        self._secure_field_fn = secure_field_fn
        self.suppress_clipboard_memory = suppress_clipboard_memory
        self._sleep_fn = sleep_fn or time.sleep
        self._clock_fn = clock_fn or time.monotonic

        self._lock = threading.Lock()
        self._last_injection: Optional[_LastInjectionRecord] = None

    @property
    def can_undo(self) -> bool:
        with self._lock:
            rec = self._last_injection
            if rec is None or not rec.active:
                return False
            return (float(self._clock_fn()) - rec.timestamp) <= self.undo_window_seconds

    def _read_clipboard_bytes(self) -> bytes:
        if self._clipboard_read_fn is not None:
            raw = self._clipboard_read_fn()
            return raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
        if self.platform_name == "darwin":
            return _macos_read_clipboard()
        if self.platform_name == "win32":
            return _windows_read_clipboard()
        raise RuntimeError(f"Clipboard read unsupported on platform {self.platform_name}")

    def _write_clipboard_bytes(self, data: bytes) -> None:
        if self._clipboard_write_fn is not None:
            self._clipboard_write_fn(data)
            return
        if self.platform_name == "darwin":
            _macos_write_clipboard(data)
            return
        if self.platform_name == "win32":
            _windows_write_clipboard(data)
            return
        raise RuntimeError(f"Clipboard write unsupported on platform {self.platform_name}")

    def _dispatch_paste(self) -> None:
        if self._paste_keystroke_fn is not None:
            self._paste_keystroke_fn()
            return
        if self.platform_name == "darwin":
            _macos_send_keystroke("v")
            return
        if self.platform_name == "win32":
            _windows_send_ctrl_key(VK_V)
            return
        raise RuntimeError(f"Paste keystroke unsupported on platform {self.platform_name}")

    def _dispatch_undo(self) -> None:
        if self._undo_keystroke_fn is not None:
            self._undo_keystroke_fn()
            return
        if self.platform_name == "darwin":
            _macos_send_keystroke("z")
            return
        if self.platform_name == "win32":
            _windows_send_ctrl_key(VK_Z)
            return
        raise RuntimeError(f"Undo keystroke unsupported on platform {self.platform_name}")

    def _inject_via_clipboard_checked(self, text: str) -> tuple[bool, bool, str]:
        """Same atomic clipboard save/paste/restore, returning accurate `clipboard_restored` flag."""
        payload = text.encode("utf-8")
        original: Optional[bytes] = None
        saved = False
        restored = False
        ok = False
        err_msg = ""

        with _enter_suppressor(self.suppress_clipboard_memory):
            if self.preserve_clipboard:
                try:
                    original = self._read_clipboard_bytes()
                    saved = True
                except Exception as exc:
                    logger.debug("Clipboard backup failed: %s", redact_secrets(str(exc)))
                    saved = False
            try:
                self._write_clipboard_bytes(payload)
                self._dispatch_paste()
                if self.preserve_clipboard and saved and self.restore_clipboard_delay_ms > 0:
                    self._sleep_fn(self.restore_clipboard_delay_ms / 1000.0)
                ok = True
            except Exception as exc:
                ok = False
                err_msg = redact_secrets(str(exc))
            finally:
                if self.preserve_clipboard and saved and original is not None:
                    try:
                        self._write_clipboard_bytes(original)
                        restored = True
                    except Exception as exc:
                        logger.warning(
                            "Clipboard restore failed after dictation paste: %s",
                            redact_secrets(str(exc)),
                        )
                        restored = False

        return ok, restored, err_msg

    def inject(
        self,
        text: str,
        *,
        app_name: str = "",
        window_title: str = "",
        tab_url: str = "",
        persona: str = "raw",
        check_secure_field: bool = True,
    ) -> InjectionResult:
        """Validate privacy/secure-field gate and inject ``text`` at the active OS cursor."""
        t0 = time.monotonic()
        if not text:
            return InjectionResult(
                success=False,
                blocked_reason="empty_text",
                char_count=0,
                duration_ms=0.0,
            )

        checker = self._secure_field_fn or (
            lambda: is_secure_text_field(platform_name=self.platform_name)
        )
        safety = check_injection_safety(
            app_name=app_name,
            window_title=window_title,
            tab_url=tab_url,
            check_secure_field=check_secure_field,
            secure_field_checker=checker,
        )
        if not safety.allowed:
            dur = round((time.monotonic() - t0) * 1000.0, 1)
            logger.info(
                "Dictation injection blocked (persona=%s, category=%s, chars=%d, duration_ms=%.1f)",
                persona,
                safety.category,
                len(text),
                dur,
            )
            return InjectionResult(
                success=False,
                blocked_reason=safety.category or "privacy_blocked",
                char_count=0,
                duration_ms=dur,
            )

        method = ""
        ok = False
        restored = False
        err_msg = ""

        with self._lock:
            if self.platform_name == "win32":
                # Primary on Windows: Win32 SendInput KEYEVENTF_UNICODE (zero clipboard touch!)
                send_fn = self._win_send_unicode_fn or _windows_send_unicode_text
                try:
                    if bool(send_fn(text)):
                        ok = True
                        method = "win32_send_input"
                except Exception as exc:
                    logger.debug(
                        "Win32 SendInput failed, falling back to clipboard paste: %s",
                        redact_secrets(str(exc)),
                    )
                if not ok:
                    ok, restored, err_msg = self._inject_via_clipboard_checked(text)
                    method = "clipboard_paste" if ok else ""
            else:
                ok, restored, err_msg = self._inject_via_clipboard_checked(text)
                method = "clipboard_paste" if ok else ""

            if ok:
                self._last_injection = _LastInjectionRecord(
                    timestamp=float(self._clock_fn()),
                    char_count=len(text),
                    app_name=app_name,
                    method=method,
                    active=True,
                )

        dur = round((time.monotonic() - t0) * 1000.0, 1)
        if ok:
            logger.info(
                "Dictation injected (persona=%s, method=%s, chars=%d, duration_ms=%.1f, clipboard_restored=%s)",
                persona,
                method,
                len(text),
                dur,
                restored,
            )
        else:
            logger.warning(
                "Dictation injection failed (persona=%s, chars=%d, duration_ms=%.1f, error=%s)",
                persona,
                len(text),
                dur,
                err_msg or "unknown",
            )

        return InjectionResult(
            success=ok,
            blocked_reason="" if ok else "injection_failed",
            char_count=len(text) if ok else 0,
            duration_ms=dur,
            method=method,
            clipboard_restored=restored,
            error=err_msg,
        )

    def undo_last(self) -> UndoResult:
        """Reverse the last dictation injection (`⌘Z` on macOS, `Ctrl+Z` on Windows) once."""
        with self._lock:
            rec = self._last_injection
            if rec is None or not rec.active:
                return UndoResult(success=False, reason="nothing_to_undo")
            elapsed = float(self._clock_fn()) - rec.timestamp
            if elapsed > self.undo_window_seconds:
                self._last_injection = None
                return UndoResult(success=False, reason="undo_window_expired")

            undone_chars = rec.char_count
            try:
                self._dispatch_undo()
            except Exception as exc:
                err = redact_secrets(str(exc))
                logger.warning("Dictation undo failed: %s", err)
                return UndoResult(success=False, reason=f"undo_failed:{err}")

            self._last_injection = None
            logger.info("Dictation undo dispatched (chars=%d)", undone_chars)
            return UndoResult(success=True, undone_chars=undone_chars)
