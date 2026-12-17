"""Fast macOS/Windows context awareness: active app/window, browser tab URL/title, and clipboard."""

from __future__ import annotations

import ctypes
import logging
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Optional

from perla.actions.commands import has_accessibility_permission

logger = logging.getLogger(__name__)

_CLIPBOARD_TRIGGER_PATTERNS = (
    r"\bclipboard\s+(?:padho|padh\s+lo|dekho|check\s+karo|explain\s+karo|batao)\b",
    r"\bread\s+(?:my\s+|the\s+)?clipboard\b",
    r"\bexplain\s+(?:my\s+|the\s+)?clipboard\b",
    r"\bjo\s+(?:maine\s+)?copy\s+kiya\b",
    r"\bselected\s+text\b",
    r"\b(?:isko|is\s+code\s+ko|is\s+error\s+ko|yeh\s+code|ye\s+code|yeh\s+error|ye\s+error)\s+(?:explain|samjhao|fix|debug|padho|batao)\b",
    r"\b(?:explain|fix|debug|summarize|summarise|review|translate)\s+(?:this|this\s+code|this\s+error|this\s+text|it)\b",
    r"\b(?:yeh|ye|isko)\s+(?:samjhao|samjha\s+do|explain\s+karo|explain\s+kar\s+do|fix\s+karo|summarize\s+karo)\b",
)

_TAB_TRIGGER_PATTERNS = (
    r"\b(?:this|current|active)\s+(?:tab|page|website|url|link|site)\b",
    r"\bwhat\s+(?:tab|page|website|site)\s+am\s+i\s+on\b",
    r"\b(?:is|yeh|ye)\s+(?:tab|page|website|site)\s+(?:mein|me|pe|par|ko)\b",
    r"\bbrowser\s+(?:mein|me|pe|par)\s+(?:kya|kaunsa|kaun\s+sa)\b",
    r"\bactive\s+tab\b",
)

_CLIPBOARD_RE = re.compile("|".join(_CLIPBOARD_TRIGGER_PATTERNS), re.IGNORECASE)
_TAB_RE = re.compile("|".join(_TAB_TRIGGER_PATTERNS), re.IGNORECASE)

_BROWSER_APPS = {
    "Google Chrome",
    "Brave Browser",
    "Safari",
    "Arc",
    "Microsoft Edge",
}


@dataclass
class ActiveContext:
    app_name: str = ""
    tab_title: str = ""
    tab_url: str = ""
    snippet: str = ""
    snippet_source: str = ""  # "selection" or "clipboard"


def detect_context_kind(text: str) -> Optional[str]:
    """
    Detect if spoken text asks for fast local context instead of a full screenshot.

    Returns:
        "tab"       - active browser tab URL/title (+ app)
        "clipboard" - selected text or clipboard snippet (+ active app)
        None        - normal prompt
    """
    if not text or not text.strip():
        return None
    if _TAB_RE.search(text):
        return "tab"
    if _CLIPBOARD_RE.search(text):
        return "clipboard"
    return None


def _run_osascript(script: str, timeout: float = 2.0) -> str:
    if sys.platform != "darwin":
        return ""
    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return (proc.stdout or "").strip()
    except Exception as e:
        logger.debug("osascript context error: %s", e)
    return ""


def _get_windows_foreground_title() -> str:
    """Read active Windows foreground window title via user32 GetForegroundWindow + GetWindowTextW."""
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return ""
        user32 = windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = int(user32.GetWindowTextLengthW(hwnd))
        buf = ctypes.create_unicode_buffer(max(length + 1, 256))
        user32.GetWindowTextW(hwnd, buf, len(buf))
        return (buf.value or "").strip()
    except Exception as e:
        logger.debug("Windows active window title read failed: %s", e)
        return ""


def get_frontmost_app() -> str:
    """Return the active frontmost application name (macOS) or foreground window title (Windows)."""
    if sys.platform == "win32":
        return _get_windows_foreground_title()
    return _run_osascript(
        'tell application "System Events" to get name of first application process whose frontmost is true'
    )


def _read_browser_tab(app_name: str) -> tuple[str, str]:
    """Return (title, url) for the active tab of a supported macOS browser."""
    if app_name == "Safari":
        title = _run_osascript('tell application "Safari" to get name of front document')
        url = _run_osascript('tell application "Safari" to get URL of front document')
        return title, url
    if app_name in ("Google Chrome", "Brave Browser", "Microsoft Edge"):
        title = _run_osascript(
            f'tell application "{app_name}" to get title of active tab of front window'
        )
        url = _run_osascript(
            f'tell application "{app_name}" to get URL of active tab of front window'
        )
        return title, url
    if app_name == "Arc":
        script = (
            'tell application "Arc"\n'
            "  set t to active tab of front window\n"
            "  return (title of t) & linefeed & (URL of t)\n"
            "end tell"
        )
        out = _run_osascript(script)
        if out:
            parts = out.splitlines()
            return (parts[0].strip(), parts[1].strip() if len(parts) > 1 else "")
    return "", ""


def get_active_browser_tab(frontmost_app: str = "") -> tuple[str, str, str]:
    """
    Return (browser_name, tab_title, tab_url).
    Prefers `frontmost_app` if it is a browser; otherwise checks running browsers in priority order.
    """
    if sys.platform == "win32":
        win_title = (frontmost_app or _get_windows_foreground_title()).strip()
        if not win_title:
            return "", "", ""
        win_browsers = (
            ("Google Chrome", (" - google chrome", " — google chrome")),
            ("Microsoft Edge", (" - microsoft edge", " — microsoft edge", " - microsoft\u200b edge")),
            ("Brave Browser", (" - brave", " — brave")),
            ("Mozilla Firefox", (" - mozilla firefox", " — mozilla firefox")),
            ("Arc", (" - arc", " — arc")),
        )
        lowered = win_title.lower()
        for browser_name, suffixes in win_browsers:
            for suffix in suffixes:
                if lowered.endswith(suffix):
                    page_title = win_title[: len(win_title) - len(suffix)].strip(" -—|")
                    return browser_name, page_title or win_title, ""
        return "", "", ""

    candidates: list[str] = []
    if frontmost_app in _BROWSER_APPS:
        candidates.append(frontmost_app)
    for b in ("Google Chrome", "Arc", "Brave Browser", "Safari", "Microsoft Edge"):
        if b not in candidates:
            candidates.append(b)

    for browser in candidates:
        running = _run_osascript(f'application "{browser}" is running')
        if running.lower() != "true":
            continue
        title, url = _read_browser_tab(browser)
        if url or title:
            return browser, title, url
    return "", "", ""


def _read_windows_clipboard(timeout: float = 1.5) -> str:
    """Read plain text from Windows clipboard via PowerShell Get-Clipboard with tkinter fallback."""
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-Clipboard"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return (proc.stdout or "").rstrip("\r\n")
    except Exception as e:
        logger.debug("PowerShell Get-Clipboard failed: %s", e)

    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        try:
            return str(root.clipboard_get() or "")
        finally:
            root.destroy()
    except Exception as e:
        logger.debug("tkinter clipboard fallback failed: %s", e)
    return ""


def read_clipboard(timeout: float = 1.5) -> str:
    """Read plain text from clipboard (`pbpaste` on macOS, PowerShell/tkinter on Windows)."""
    if sys.platform == "win32":
        return _read_windows_clipboard(timeout=timeout)
    if sys.platform != "darwin":
        return ""
    try:
        proc = subprocess.run(
            ["pbpaste"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return proc.stdout or ""
    except Exception as e:
        logger.debug("pbpaste failed: %s", e)
    return ""


def _write_clipboard(text: str) -> None:
    if sys.platform != "darwin":
        return
    try:
        subprocess.run(["pbcopy"], input=text, text=True, timeout=1.5, check=False)
    except Exception:
        pass


def read_selected_or_clipboard(max_chars: int = 2800) -> tuple[str, str]:
    """
    Grab currently highlighted text (if macOS Accessibility is enabled, using non-destructive
    clipboard save/restore) or gracefully fall back to the existing clipboard text.

    Returns:
        (snippet, source) where source is "selection", "clipboard", or "".
    """
    previous_clip = read_clipboard()

    if sys.platform == "darwin" and has_accessibility_permission():
        marker = f"__PERLA_SEL_PROBE_{int(time.time() * 1000)}__"
        _write_clipboard(marker)
        _run_osascript('tell application "System Events" to keystroke "c" using {command down}')
        time.sleep(0.08)
        grabbed = read_clipboard()
        _write_clipboard(previous_clip)
        if grabbed and grabbed != marker and grabbed.strip():
            return _clean_snippet(grabbed, max_chars=max_chars), "selection"

    if previous_clip and previous_clip.strip():
        return _clean_snippet(previous_clip, max_chars=max_chars), "clipboard"

    return "", ""


def _clean_snippet(raw: str, max_chars: int = 2800) -> str:
    """Collapse newlines/tabs cleanly onto a single line safe for PTY injection."""
    collapsed = re.sub(r"\s+", " ", raw).strip()
    if len(collapsed) > max_chars:
        collapsed = collapsed[:max_chars].rstrip() + " ... [truncated]"
    return collapsed


def gather_context(kind: str) -> ActiveContext:
    """Collect active app, browser tab, and/or selected/clipboard snippet in ~20-50ms."""
    app = get_frontmost_app()
    ctx = ActiveContext(app_name=app)

    if kind == "tab":
        browser, title, url = get_active_browser_tab(frontmost_app=app)
        if browser and not ctx.app_name:
            ctx.app_name = browser
        ctx.tab_title = _clean_snippet(title, max_chars=240)
        ctx.tab_url = url.strip()
        # Also include short clipboard if user copied something from the page
        clip = read_clipboard()
        if clip and clip.strip() and len(clip.strip()) <= 1200:
            ctx.snippet = _clean_snippet(clip, max_chars=1200)
            ctx.snippet_source = "clipboard"
        return ctx

    # kind == "clipboard" (selected text or clipboard)
    snippet, source = read_selected_or_clipboard()
    ctx.snippet = snippet
    ctx.snippet_source = source
    if app in _BROWSER_APPS:
        _, title, url = get_active_browser_tab(frontmost_app=app)
        ctx.tab_title = _clean_snippet(title, max_chars=200)
        ctx.tab_url = url.strip()
    return ctx


def build_context_prompt(user_text: str, ctx: ActiveContext) -> str:
    """Build a crisp single-line prompt enriched with fast local macOS context."""
    parts: list[str] = []
    if ctx.app_name:
        parts.append(f"App: {ctx.app_name}")
    if ctx.tab_title or ctx.tab_url:
        tab_str = " — ".join(p for p in (ctx.tab_title, ctx.tab_url) if p)
        parts.append(f"Active Tab: {tab_str}")
    if ctx.snippet:
        label = "Selected Text" if ctx.snippet_source == "selection" else "Clipboard"
        parts.append(f"{label}: {ctx.snippet}")

    request = _clean_snippet(user_text or "Explain this context clearly.", max_chars=600)
    if not parts:
        return request
    header = " | ".join(parts)
    label = "Windows Context" if sys.platform == "win32" else "Mac Context"
    return f"[{label} — {header}] User request: {request}"
