"""Fast macOS/Windows context awareness: active app/window, browser tab URL/title, webpage/YouTube reader, and clipboard."""

from __future__ import annotations

import ctypes
import html as html_lib
import ipaddress
import json
import logging
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Optional

from perla.actions.commands import has_accessibility_permission
from perla.utils.subprocess_utils import win_no_window_kwargs

logger = logging.getLogger(__name__)

_VIDEO_TRIGGER_PATTERNS = (
    r"\b(?:is|yeh|ye)\s+(?:youtube\s+)?video\s+(?:ko\s+)?(?:summarize|summarise|explain|samjhao|samjha\s+do)\b",
    r"\b(?:summarize|summarise|explain)\s+(?:this|the|current)?\s*(?:youtube\s+)?video\b",
    r"\byoutube\s+video\s+(?:summarize|summarise|explain|samjhao|key\s+points)\b",
    r"\b(?:is|yeh|ye)\s+(?:youtube\s+)?video\s+(?:ke|ka|ki)\s+(?:key\s+points|summary|highlights|takeaways)\b",
    r"\b(?:key\s+points|summary|takeaways)\s+(?:of|from)\s+(?:this|the)\s+(?:youtube\s+)?video\b",
)

_PAGE_TRIGGER_PATTERNS = (
    r"\b(?:is|yeh|ye)\s+(?:page|webpage|article|blog|post)\s+(?:ko\s+)?(?:summarize|summarise|explain|samjhao|samjha\s+do|padho|read\s+karo)\b",
    r"\b(?:summarize|summarise|explain|read)\s+(?:this|the|current)\s+(?:page|webpage|article|blog|post)\b",
    r"\b(?:is|yeh|ye)\s+(?:page|webpage|article)\s+(?:ke|ka|ki)\s+(?:key\s+points|summary|highlights)\b",
)

_REWRITE_TRIGGER_PATTERNS = (
    r"\b(?:isko|is\s+(?:message|email|mail|text|draft)\s+ko|yeh\s+(?:message|email|draft)|ye\s+(?:message|email|draft))\s+"
    r"(?:polite|formal|professional|friendly|casual|concise|short|crisp)\s+(?:banao|bana\s+do|karo|kar\s+do|likho|rewrite\s+karo)\b",
    r"\b(?:isko|is\s+(?:message|email|mail|text|draft)\s+ko)\s+rewrite\s+karo\b",
    r"\brewrite\s+(?:this|it|the\s+(?:message|email|draft|text))\s*(?:politely|formally|professionally|nicely|concisely|clearly)?\b",
    r"\b(?:polish|improve|refine|proofread)\s+(?:this|the|my)\s+(?:message|email|mail|draft|text|reply)\b",
    r"\b(?:grammar|english|spelling)\s+(?:fix|check|theek|correct|improve)\s*(?:karo|kar\s+do)?\b",
    r"\bfix\s+(?:the\s+|my\s+)?grammar\b",
)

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

_VIDEO_RE = re.compile("|".join(_VIDEO_TRIGGER_PATTERNS), re.IGNORECASE)
_PAGE_RE = re.compile("|".join(_PAGE_TRIGGER_PATTERNS), re.IGNORECASE)
_REWRITE_RE = re.compile("|".join(_REWRITE_TRIGGER_PATTERNS), re.IGNORECASE)
_CLIPBOARD_RE = re.compile("|".join(_CLIPBOARD_TRIGGER_PATTERNS), re.IGNORECASE)
_TAB_RE = re.compile("|".join(_TAB_TRIGGER_PATTERNS), re.IGNORECASE)

_SENSITIVE_HOST_SUBSTRINGS: tuple[str, ...] = (
    "1password",
    "bitwarden",
    "lastpass",
    "dashlane",
    "paypal",
    "stripe",
    "hdfcbank",
    "icicibank",
    "onlinesbi",
    "bankofamerica",
    "accounts.google",
    "localhost",
    "127.0.0.1",
)
_SENSITIVE_HOST_LABELS: frozenset[str] = frozenset({"chase"})
_SENSITIVE_PATH_TOKENS: tuple[str, ...] = (
    "/login",
    "/signin",
    "/checkout",
    "/billing",
)

_HTTP_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
_MAX_WEBPAGE_BYTES = 512 * 1024
_MAX_YOUTUBE_HTML_BYTES = 2 * 1024 * 1024
_YT_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")

_BROWSER_APPS = {
    "Google Chrome",
    "Brave Browser",
    "Safari",
    "Arc",
    "Microsoft Edge",
    "Firefox",
    "Mozilla Firefox",
    "Firefox Developer Edition",
    "Zen Browser",
    "Opera",
    "Vivaldi",
}
_STDLIB_URLOPEN = urllib.request.urlopen


def is_browser_app(app_name: str) -> bool:
    """Return True if `app_name` identifies a web browser (macOS app name or Windows title)."""
    clean = (app_name or "").strip()
    if not clean:
        return False
    if clean in _BROWSER_APPS:
        return True
    low = clean.lower()
    return any(
        tok in low
        for tok in (
            "google chrome",
            "microsoft edge",
            "microsoft\u200b edge",
            "brave browser",
            " - brave",
            " — brave",
            "mozilla firefox",
            "firefox",
            "safari",
            " - arc",
            " — arc",
            "zen browser",
            "vivaldi",
            "opera",
        )
    )


def _is_disallowed_ip(addr_str: str) -> bool:
    """Return True if an IP literal is loopback, private, link-local, multicast, reserved, or unspecified."""
    cleaned = (addr_str or "").strip().strip("[]")
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    if not cleaned:
        return False
    try:
        ip = ipaddress.ip_address(cleaned)
    except ValueError:
        # Catch integer/octal/short IPv4 forms like 2130706433 or 0177.0.0.1
        try:
            packed = socket.inet_aton(cleaned)
            ip = ipaddress.IPv4Address(packed)
        except OSError:
            return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _host_resolves_to_disallowed_ip(host: str) -> bool:
    """Resolve DNS for `host` and return True if ANY returned IP is private/loopback/link-local/reserved."""
    if not host:
        return True
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return False
    for info in infos:
        sockaddr = info[4]
        if sockaddr and _is_disallowed_ip(str(sockaddr[0])):
            return True
    return False


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect target against SSRF & sensitive URL rules BEFORE following it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        if is_sensitive_url(resolved, resolve_dns=True):
            raise urllib.error.URLError(
                f"Blocked redirect to sensitive or private network URL: {resolved}"
            )
        parsed = urllib.parse.urlparse(resolved)
        if parsed.scheme.lower() not in ("http", "https"):
            raise urllib.error.URLError(f"Blocked redirect to non-HTTP scheme: {parsed.scheme}")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


@dataclass
class ActiveContext:
    app_name: str = ""
    tab_title: str = ""
    tab_url: str = ""
    snippet: str = ""
    snippet_source: str = ""  # "selection", "clipboard", "youtube_transcript", or "webpage"
    context_kind: str = ""  # "tab", "clipboard", "video", "page", or "rewrite"
    privacy_blocked: bool = False
    privacy_note: str = ""


def is_sensitive_url(url: str, *, resolve_dns: bool = False) -> bool:
    """Return True if URL points to a banking, password-manager, auth, checkout, or private/local host."""
    raw = (url or "").strip()
    if not raw:
        return False
    has_scheme = "://" in raw
    candidate = raw if has_scheme else f"https://{raw}"
    try:
        parsed = urllib.parse.urlparse(candidate)
    except Exception:
        return True

    if has_scheme and parsed.scheme.lower() not in ("http", "https"):
        return True

    host = (parsed.hostname or "").lower().rstrip(".")
    path = (parsed.path or "").lower()

    if not host:
        return True

    if host.endswith((".local", ".internal", ".localhost")):
        return True

    if _is_disallowed_ip(host):
        return True

    if any(tok in host for tok in _SENSITIVE_HOST_SUBSTRINGS):
        return True

    host_labels = [lbl for lbl in host.split(".") if lbl]
    if any(lbl in _SENSITIVE_HOST_LABELS for lbl in host_labels):
        return True

    if any(tok in path for tok in _SENSITIVE_PATH_TOKENS):
        return True

    if resolve_dns and _host_resolves_to_disallowed_ip(host):
        return True

    return False


def extract_youtube_video_id(url: str) -> Optional[str]:
    """Extract a YouTube video ID from watch, youtu.be, shorts, embed, or live URLs."""
    raw = (url or "").strip()
    if not raw:
        return None
    candidate = raw if "://" in raw else f"https://{raw}"
    try:
        parsed = urllib.parse.urlparse(candidate)
    except Exception:
        return None

    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]

    video_id: Optional[str] = None
    path_parts = [p for p in parsed.path.split("/") if p]

    if host == "youtu.be":
        if path_parts:
            video_id = path_parts[0]
    elif host in ("youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"):
        if parsed.path == "/watch" or (path_parts and path_parts[0] == "watch"):
            qs = urllib.parse.parse_qs(parsed.query)
            vals = qs.get("v")
            if vals:
                video_id = vals[0]
        elif len(path_parts) >= 2 and path_parts[0] in ("shorts", "embed", "live", "v"):
            video_id = path_parts[1]

    if video_id and _YT_VIDEO_ID_RE.match(video_id):
        return video_id
    return None


def parse_youtube_captions_xml(xml_text: str, max_chars: int = 2800) -> str:
    """Parse YouTube timedtext XML captions into clean single-line text."""
    if not xml_text or not xml_text.strip():
        return ""
    try:
        root = ET.fromstring(xml_text.strip())
    except ET.ParseError:
        return ""

    parts: list[str] = []
    text_nodes = root.findall(".//text")
    if text_nodes:
        for node in text_nodes:
            chunk = "".join(node.itertext())
            if chunk:
                parts.append(html_lib.unescape(chunk))
    else:
        for node in root.findall(".//p"):
            chunk = "".join(node.itertext())
            if chunk:
                parts.append(html_lib.unescape(chunk))

    if not parts:
        return ""
    return _clean_snippet(" ".join(parts), max_chars=max_chars)


def _select_caption_track_url(tracks: list[dict]) -> str:
    """Select the best caption track URL, preferring English then Hindi."""
    valid = [t for t in tracks if isinstance(t, dict) and t.get("baseUrl")]
    if not valid:
        return ""

    def _score(track: dict) -> tuple[int, int]:
        lang = str(track.get("languageCode") or "").lower()
        is_asr = 1 if str(track.get("kind") or "").lower() == "asr" else 0
        if lang == "en" or lang.startswith("en-"):
            return (0, is_asr)
        if lang == "hi" or lang.startswith("hi-"):
            return (1, is_asr)
        return (2, is_asr)

    valid.sort(key=_score)
    return str(valid[0].get("baseUrl") or "").strip()


def fetch_youtube_transcript(video_id: str, timeout: float = 3.0, max_chars: int = 2800) -> str:
    """Fetch YouTube captions via pure stdlib urllib + XML parser; returns '' on any error."""
    vid = (video_id or "").strip()
    if not vid or not _YT_VIDEO_ID_RE.match(vid):
        return ""

    watch_url = f"https://www.youtube.com/watch?v={urllib.parse.quote(vid)}&hl=en"
    req = urllib.request.Request(
        watch_url,
        headers={
            "User-Agent": _HTTP_USER_AGENT,
            "Accept-Language": "en-US,en;q=0.9,hi;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read(_MAX_YOUTUBE_HTML_BYTES)
        watch_html = raw_bytes.decode("utf-8", errors="replace")
    except Exception as e:
        logger.debug("YouTube watch page fetch failed for %s: %s", vid, e)
        return ""

    match = re.search(r'"captionTracks"\s*:\s*', watch_html)
    if not match:
        return ""

    try:
        tracks, _ = json.JSONDecoder().raw_decode(watch_html, match.end())
    except Exception as e:
        logger.debug("YouTube captionTracks JSON decode failed: %s", e)
        return ""

    if not isinstance(tracks, list) or not tracks:
        return ""

    caption_url = _select_caption_track_url(tracks)
    if not caption_url or not caption_url.startswith(("http://", "https://")):
        return ""

    cap_req = urllib.request.Request(caption_url, headers={"User-Agent": _HTTP_USER_AGENT})
    try:
        with urllib.request.urlopen(cap_req, timeout=timeout) as cap_resp:
            cap_bytes = cap_resp.read(_MAX_WEBPAGE_BYTES)
        cap_xml = cap_bytes.decode("utf-8", errors="replace")
    except Exception as e:
        logger.debug("YouTube caption XML fetch failed: %s", e)
        return ""

    return parse_youtube_captions_xml(cap_xml, max_chars=max_chars)


class _ReadableHTMLParser(HTMLParser):
    """Minimal stdlib HTML-to-readable-text extractor that strips boilerplate tags."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "nav", "footer", "header"})
    _BLOCK_TAGS = frozenset(
        {
            "p",
            "div",
            "section",
            "article",
            "main",
            "li",
            "ul",
            "ol",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "br",
            "tr",
            "td",
            "th",
            "blockquote",
            "pre",
            "hr",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_stack: list[str] = []
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        low = tag.lower()
        if low in self._SKIP_TAGS:
            self._skip_stack.append(low)
        elif not self._skip_stack and low in self._BLOCK_TAGS:
            self._chunks.append(" ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        low = tag.lower()
        if not self._skip_stack and low in self._BLOCK_TAGS:
            self._chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if self._skip_stack and low in self._SKIP_TAGS:
            for idx in range(len(self._skip_stack) - 1, -1, -1):
                if self._skip_stack[idx] == low:
                    del self._skip_stack[idx:]
                    break
        elif not self._skip_stack and low in self._BLOCK_TAGS:
            self._chunks.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._skip_stack and data:
            self._chunks.append(data)

    def get_text(self) -> str:
        return "".join(self._chunks)


def extract_readable_text_from_html(html: str, max_chars: int = 2800) -> str:
    """Extract readable article text from HTML, stripping script/style/nav/footer/header/svg."""
    if not html or not html.strip():
        return ""
    parser = _ReadableHTMLParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception as e:
        logger.debug("HTML readable text parse failed: %s", e)
        return ""
    return _clean_snippet(parser.get_text(), max_chars=max_chars)


def fetch_webpage_text(url: str, timeout: float = 3.0, max_chars: int = 2800) -> str:
    """Fetch readable webpage text via stdlib urllib (512 KB cap); refuses sensitive/private URLs & redirects."""
    raw = (url or "").strip()
    if not raw or is_sensitive_url(raw, resolve_dns=True):
        return ""
    try:
        parsed = urllib.parse.urlparse(raw)
    except Exception:
        return ""
    if parsed.scheme.lower() not in ("http", "https"):
        return ""

    req = urllib.request.Request(
        raw,
        headers={
            "User-Agent": _HTTP_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
        },
    )
    try:
        if urllib.request.urlopen is _STDLIB_URLOPEN:
            opener = urllib.request.build_opener(_SafeRedirectHandler())
            cm = opener.open(req, timeout=timeout)
        else:
            cm = urllib.request.urlopen(req, timeout=timeout)
        with cm as resp:
            final_url = resp.geturl() if hasattr(resp, "geturl") else raw
            if final_url and is_sensitive_url(final_url, resolve_dns=True):
                return ""
            charset = "utf-8"
            headers = getattr(resp, "headers", None)
            if headers is not None and hasattr(headers, "get_content_charset"):
                charset = headers.get_content_charset() or "utf-8"
            raw_bytes = resp.read(_MAX_WEBPAGE_BYTES)
        body = raw_bytes.decode(charset, errors="replace")
    except Exception as e:
        logger.debug("Webpage fetch failed for %s: %s", raw, e)
        return ""

    return extract_readable_text_from_html(body, max_chars=max_chars)


def detect_context_kind(text: str) -> Optional[str]:
    """
    Detect if spoken text asks for fast local/web context instead of a full screenshot.

    Returns:
        "document"  - local PDF/PPTX/XLSX/CSV/text document Q&A
        "video"     - active YouTube video tab + transcript
        "page"      - active browser webpage + readable article body
        "rewrite"   - selected text or clipboard draft-first rewrite
        "tab"       - active browser tab URL/title (+ app)
        "clipboard" - selected text or clipboard snippet (+ active app)
        None        - normal prompt
    """
    if not text or not text.strip():
        return None
    from perla.vision.documents import is_document_request

    if is_document_request(text):
        return "document"
    if _VIDEO_RE.search(text):
        return "video"
    if _PAGE_RE.search(text):
        return "page"
    if _REWRITE_RE.search(text):
        return "rewrite"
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


def get_frontmost_window_title() -> str:
    """Return the actual frontmost window title on macOS or Windows (for Firefox, Terminal, Mail, etc.)."""
    if sys.platform == "win32":
        return _get_windows_foreground_title()
    if sys.platform != "darwin":
        return ""
    return _run_osascript(
        'tell application "System Events"\n'
        "  set frontProc to first application process whose frontmost is true\n"
        "  if (count of windows of frontProc) > 0 then\n"
        "    return name of front window of frontProc\n"
        "  end if\n"
        "end tell"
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


def _normalize_browser_url(raw: str) -> str:
    """Validate and normalize an extracted browser address-bar string to an http(s) URL."""
    val = (raw or "").strip().strip('"').strip("'")
    if not val or " " in val:
        return ""
    lower = val.lower()
    # Ignore internal browser / non-web schemes
    if lower.startswith(("about:", "chrome:", "edge:", "brave:", "arc:", "moz-extension:", "file:", "javascript:", "data:", "view-source:")):
        return ""
    if "://" not in val:
        # Chrome/Edge UIA address bar frequently omits https:// (e.g. "youtube.com/watch?v=abc")
        if "." not in val.split("/")[0] and not lower.startswith("localhost"):
            return ""
        val = f"https://{val}"
    try:
        parsed = urllib.parse.urlparse(val)
    except Exception:
        return ""
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        return ""
    return val


_WINDOWS_UIA_URL_PS_SCRIPT = r"""
$ErrorActionPreference = 'SilentlyContinue'
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; public static class PerlaWin32 { [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow(); }'
$hwnd = [PerlaWin32]::GetForegroundWindow()
if ($hwnd -eq [IntPtr]::Zero) { exit 0 }
$win = [System.Windows.Automation.AutomationElement]::FromHandle($hwnd)
if ($null -eq $win) { exit 0 }
$cond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::Edit
)
$edits = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)
foreach ($el in $edits) {
    $name = ($el.Current.Name + '').ToLowerInvariant()
    $aid = ($el.Current.AutomationId + '').ToLowerInvariant()
    if ($name -match 'address|url|search with' -or $aid -match 'urlbar|address|omnibox') {
        $pat = $null
        if ($el.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$pat)) {
            $val = $pat.Current.Value
            if ($val) { Write-Output $val; exit 0 }
        }
    }
}
"""


def _get_windows_browser_url(timeout: float = 1.5) -> str:
    """Read the focused Windows browser address-bar URL via lightweight .NET UIAutomationClient."""
    if sys.platform != "win32":
        return ""
    run_kwargs: dict[str, object] = {
        "capture_output": True,
        "text": True,
        "timeout": max(0.3, float(timeout)),
    }
    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if create_no_window:
        run_kwargs["creationflags"] = create_no_window
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-Command",
                _WINDOWS_UIA_URL_PS_SCRIPT,
            ],
            **run_kwargs,  # type: ignore[arg-type]
        )
        if proc.returncode != 0:
            return ""
        for line in (proc.stdout or "").splitlines():
            url = _normalize_browser_url(line)
            if url:
                return url
    except Exception as e:
        logger.debug("Windows browser URL UIA read failed: %s", e)
    return ""


def get_active_browser_tab(
    frontmost_app: str = "",
    *,
    only_if_frontmost: bool = False,
) -> tuple[str, str, str]:
    """
    Return (browser_name, tab_title, tab_url).
    Prefers `frontmost_app` if it is a browser; when `only_if_frontmost=True`, ONLY inspects
    the frontmost app if it is actually a browser (preventing background-browser cross-contamination).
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
                    tab_url = _get_windows_browser_url(timeout=1.5)
                    return browser_name, page_title or win_title, tab_url
        return "", "", ""

    if only_if_frontmost:
        if not is_browser_app(frontmost_app):
            return "", "", ""
        if frontmost_app in ("Firefox", "Mozilla Firefox", "Firefox Developer Edition", "Zen Browser", "Opera", "Vivaldi"):
            win_title = get_frontmost_window_title()
            return frontmost_app, win_title, ""
        title, url = _read_browser_tab(frontmost_app)
        if not title:
            title = get_frontmost_window_title()
        return frontmost_app, title, url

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
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", "Get-Clipboard"],
            capture_output=True,
            text=True,
            timeout=timeout,
            **win_no_window_kwargs(),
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


def _macos_clipboard_has_non_text_data() -> bool:
    """Return True if macOS clipboard contains non-text data (images, PDFs, files) that pbcopy would clobber."""
    if sys.platform != "darwin":
        return False
    info = _run_osascript("clipboard info", timeout=1.0).lower()
    if not info:
        return False
    return any(tok in info for tok in ("pngf", "tiff", "jpeg", "gif", "pdf ", "furl", "hfs ", "picture", "rtfd"))


def read_selected_or_clipboard(max_chars: int = 2800) -> tuple[str, str]:
    """
    Grab currently highlighted text (if macOS Accessibility is enabled, using non-destructive
    clipboard save/restore) or gracefully fall back to the existing clipboard text.

    Avoids clobbering non-text clipboard contents (images, files, PDFs).

    Returns:
        (snippet, source) where source is "selection", "clipboard", or "".
    """
    previous_clip = read_clipboard()

    if sys.platform == "darwin" and has_accessibility_permission():
        if not _macos_clipboard_has_non_text_data():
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
    """Collect active app, browser tab, YouTube transcript, webpage article, or selected/clipboard snippet."""
    app = get_frontmost_app()
    ctx = ActiveContext(app_name=app, context_kind=kind)

    if kind == "video":
        browser, title, url = get_active_browser_tab(frontmost_app=app)
        if browser and not ctx.app_name:
            ctx.app_name = browser
        ctx.tab_title = _clean_snippet(title, max_chars=240)
        ctx.tab_url = url.strip()
        video_id = extract_youtube_video_id(ctx.tab_url)
        if video_id:
            transcript = fetch_youtube_transcript(video_id)
            if transcript:
                ctx.snippet = transcript
                ctx.snippet_source = "youtube_transcript"
        return ctx

    if kind == "page":
        browser, title, url = get_active_browser_tab(frontmost_app=app)
        if browser and not ctx.app_name:
            ctx.app_name = browser
        ctx.tab_title = _clean_snippet(title, max_chars=240)
        ctx.tab_url = url.strip()
        if ctx.tab_url:
            if is_sensitive_url(ctx.tab_url):
                ctx.privacy_blocked = True
                ctx.privacy_note = (
                    "Sensitive/private domain detected — skipped fetching webpage body for privacy."
                )
            else:
                body = fetch_webpage_text(ctx.tab_url)
                if body:
                    ctx.snippet = body
                    ctx.snippet_source = "webpage"
        return ctx

    if kind == "rewrite":
        snippet, source = read_selected_or_clipboard()
        ctx.snippet = snippet
        ctx.snippet_source = source
        return ctx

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
    """Build a crisp single-line prompt enriched with local, webpage, YouTube, or rewrite context."""
    if ctx.context_kind == "rewrite":
        request = _clean_snippet(user_text or "Rewrite this politely.", max_chars=600)
        rewrite_parts: list[str] = []
        if ctx.app_name:
            rewrite_parts.append(f"App: {_clean_snippet(ctx.app_name, max_chars=120)}")
        if ctx.snippet:
            rewrite_parts.append(f"Original: {_clean_snippet(ctx.snippet, max_chars=2800)}")
        if not rewrite_parts:
            return request
        header = " | ".join(rewrite_parts)
        return (
            f"[Draft-First Rewrite — {header}] Request: {request} "
            "Reply with ONLY the polished text ready to copy; never auto-send."
        )

    parts: list[str] = []
    if ctx.app_name:
        parts.append(f"App: {ctx.app_name}")
    if ctx.tab_title or ctx.tab_url:
        tab_str = " — ".join(p for p in (ctx.tab_title, ctx.tab_url) if p)
        parts.append(f"Active Tab: {tab_str}")
    if ctx.privacy_blocked:
        parts.append(f"Privacy: {ctx.privacy_note or 'Sensitive URL skipped for privacy.'}")
    if ctx.snippet:
        source_labels = {
            "selection": "Selected Text",
            "youtube_transcript": "YouTube Transcript",
            "webpage": "Webpage Text",
        }
        snippet_label = source_labels.get(ctx.snippet_source, "Clipboard")
        parts.append(f"{snippet_label}: {ctx.snippet}")

    request = _clean_snippet(user_text or "Explain this context clearly.", max_chars=600)
    if not parts:
        return request
    header = " | ".join(parts)
    label = "Windows Context" if sys.platform == "win32" else "Mac Context"
    return f"[{label} — {header}] User request: {request}"
