"""3-Tier Self-Healing Scroll & Tab Drift Anchor Engine for Perla Visual Tutor.

Keeps Perla's floating pointer & highlight boxes locked onto live UI elements even across
page scrolls, browser zooms, window moves, or tab/app switches:

- **Step 0 — Tab / App Switch Guard (~10ms)**:
  Detects if the user switched away from the target `app` or browser `tab_url` and returns
  `status="app_switched"` or `status="tab_switched"` so guided tours auto-pause cleanly instead
  of drawing ghost pointers over Slack or another tab.
- **Tier 1 — Browser DOM / Scroll Delta (`Chrome` / `Safari` AppleScript `execute javascript`)**:
  Safely JSON-escapes `dom_selector` (zero JS/AppleScript injection risk!), reads
  `getBoundingClientRect()` + `scrollY` + browser chrome toolbar height, maps to exact macOS
  CoreGraphics top-left screen coordinates, and optionally calls `scrollIntoView` when off-screen
  (`status="scrolled_into_view"`).
- **Tier 2 — macOS `AXUIElement` Accessibility Lookup**:
  Resolves live `(AXPosition, AXSize)` matching `(ax_role, ax_title)` within the target app.
- **Tier 3 — Apple Vision ROI OCR Re-Grounding (`anchor_text`)**:
  Runs fast on-device Vision OCR on a localized ROI band and fuzzy-matches `anchor_text`
  (case-insensitive substring / `SequenceMatcher >= 0.72`) to snap `(x, y, box)` back onto text
  after scrolling or reflow.
- **Tier 4 — Window-Relative / Static Fallback**:
  Falls back to `resolve_window_bounds(wid)` + `(rel_x, rel_y)` or static `(fallback_x, fallback_y,
  fallback_box)` with `status="fallback"`.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import difflib
import json
import logging
import math
import re
import struct
import subprocess
import sys
import tempfile
import urllib.parse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

from perla.ui.guided_tour import (
    MAX_BOX_DIM,
    MIN_BOX_DIM,
    resolve_window_bounds,
)
from perla.utils.context import (
    get_active_browser_tab,
    get_frontmost_app,
    is_browser_app,
)
from perla.vision.capture import _get_macos_active_window_id
from perla.vision.screen_watcher import OCRTextBox, run_local_vision_ocr

logger = logging.getLogger(__name__)

MAX_SELECTOR_LEN = 512
DEFAULT_OCR_FUZZY_THRESHOLD = 0.72
DEFAULT_ROI_HALF_WIDTH = 360.0
DEFAULT_ROI_HALF_HEIGHT = 320.0
DEFAULT_OCR_BOX_PAD = 12.0
DEFAULT_FULL_SCAN_BOUNDS: tuple[float, float, float, float] = (0.0, 0.0, 1440.0, 900.0)

_CHROMIUM_BROWSERS: frozenset[str] = frozenset(
    {"Google Chrome", "Brave Browser", "Microsoft Edge", "Arc"}
)
_SAFARI_BROWSERS: frozenset[str] = frozenset({"Safari"})
_APP_ALIASES: dict[str, str] = {
    "chrome": "google chrome",
    "google chrome": "google chrome",
    "brave": "brave browser",
    "brave browser": "brave browser",
    "edge": "microsoft edge",
    "microsoft edge": "microsoft edge",
    "code": "visual studio code",
    "vscode": "visual studio code",
    "vs code": "visual studio code",
}


@dataclass
class StepAnchor:
    """Extended V3 step anchor supporting window-relative, DOM, AXUIElement, and OCR re-grounding."""

    wid: Optional[int] = None
    app: str = ""
    tab_url: str = ""
    rel_x: Optional[float] = None
    rel_y: Optional[float] = None
    rel_w: Optional[float] = None
    rel_h: Optional[float] = None
    dom_selector: str = ""
    scroll_y_at_capture: Optional[float] = None
    ax_role: str = ""
    ax_title: str = ""
    anchor_text: str = ""

    @classmethod
    def from_dict(cls, raw: Optional[dict[str, Any]]) -> Optional["StepAnchor"]:
        if not isinstance(raw, dict):
            return None

        def _opt_int(val: Any) -> Optional[int]:
            if val is None or isinstance(val, bool):
                return None
            try:
                iv = int(val)
                return iv if 0 < iv <= 0xFFFFFFFF else None
            except (TypeError, ValueError):
                return None

        def _opt_float(val: Any) -> Optional[float]:
            if val is None or isinstance(val, bool):
                return None
            try:
                fv = float(val)
                return fv if math.isfinite(fv) else None
            except (TypeError, ValueError):
                return None

        return cls(
            wid=_opt_int(raw.get("wid")),
            app=str(raw.get("app") or "").strip(),
            tab_url=str(raw.get("tab_url") or "").strip(),
            rel_x=_opt_float(raw.get("rel_x")),
            rel_y=_opt_float(raw.get("rel_y")),
            rel_w=_opt_float(raw.get("rel_w")),
            rel_h=_opt_float(raw.get("rel_h")),
            dom_selector=str(raw.get("dom_selector") or "").strip(),
            scroll_y_at_capture=_opt_float(raw.get("scroll_y_at_capture")),
            ax_role=str(raw.get("ax_role") or "").strip(),
            ax_title=str(raw.get("ax_title") or "").strip(),
            anchor_text=str(raw.get("anchor_text") or "").strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.wid is not None:
            out["wid"] = self.wid
        if self.app:
            out["app"] = self.app
        if self.tab_url:
            out["tab_url"] = self.tab_url
        if self.rel_x is not None:
            out["rel_x"] = self.rel_x
        if self.rel_y is not None:
            out["rel_y"] = self.rel_y
        if self.rel_w is not None:
            out["rel_w"] = self.rel_w
        if self.rel_h is not None:
            out["rel_h"] = self.rel_h
        if self.dom_selector:
            out["dom_selector"] = self.dom_selector
        if self.scroll_y_at_capture is not None:
            out["scroll_y_at_capture"] = self.scroll_y_at_capture
        if self.ax_role:
            out["ax_role"] = self.ax_role
        if self.ax_title:
            out["ax_title"] = self.ax_title
        if self.anchor_text:
            out["anchor_text"] = self.anchor_text
        return out


@dataclass(frozen=True)
class AnchorResolution:
    """Resolved live pointer target coordinates and drift/switch diagnostics."""

    x: float
    y: float
    box: Optional[tuple[float, float]] = None
    status: str = "ok"  # "ok" | "scrolled_into_view" | "tab_switched" | "app_switched" | "fallback"
    source: str = "fallback"  # "dom" | "dom_scroll" | "ax" | "ocr" | "window_relative" | "static" | "guard"
    tab_mismatch_app: str = ""
    tab_mismatch_url: str = ""


# ---------------------------------------------------------------------------
# Helpers: Normalization, URL/App Matching, Safe JS Selector Escaping
# ---------------------------------------------------------------------------

def _clamp_box(w: float, h: float) -> Optional[tuple[float, float]]:
    if not (math.isfinite(w) and math.isfinite(h)) or w <= 0.0 or h <= 0.0:
        return None
    return (
        round(max(MIN_BOX_DIM, min(MAX_BOX_DIM, float(w))), 2),
        round(max(MIN_BOX_DIM, min(MAX_BOX_DIM, float(h))), 2),
    )


def _normalize_app_name(name: str) -> str:
    clean = re.sub(r"\s+", " ", (name or "").strip()).lower()
    return _APP_ALIASES.get(clean, clean)


def _apps_match(expected_app: str, active_app: str) -> bool:
    exp = _normalize_app_name(expected_app)
    act = _normalize_app_name(active_app)
    if not exp:
        return True
    if not act:
        return False
    return exp == act or exp in act or act in exp


def _normalize_host_and_path(url: str) -> tuple[str, str]:
    raw = (url or "").strip()
    if not raw:
        return "", ""
    candidate = raw if "://" in raw else f"https://{raw}"
    try:
        parsed = urllib.parse.urlparse(candidate)
    except Exception:
        return "", ""
    host = (parsed.hostname or "").lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    path = (parsed.path or "/").rstrip("/") or "/"
    return host, path


def urls_match(expected_url: str, current_url: str) -> bool:
    """Match URLs by normalized host + path prefix (ignoring `www.`, query noise, and hash)."""
    exp_host, exp_path = _normalize_host_and_path(expected_url)
    cur_host, cur_path = _normalize_host_and_path(current_url)
    if not exp_host:
        return True
    if not cur_host or exp_host != cur_host:
        return False
    if exp_path == "/":
        return True
    return cur_path == exp_path or cur_path.startswith(exp_path + "/")


def sanitize_dom_selector(dom_selector: str) -> str:
    """Validate and strip control characters from a CSS selector before JSON escaping."""
    if not isinstance(dom_selector, str):
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]", "", dom_selector).strip()
    if not cleaned or len(cleaned) > MAX_SELECTOR_LEN:
        return ""
    return cleaned


def build_dom_rect_js(dom_selector: str, *, auto_scroll: bool = True) -> Optional[str]:
    """Build injection-safe JS to read element rect & optionally scroll it into view.

    Uses `json.dumps(selector)` so quotes, backslashes, newlines, template literals, and
    closing tags can NEVER break out of the JS string literal.
    """
    selector = sanitize_dom_selector(dom_selector)
    if not selector:
        return None
    escaped_selector = json.dumps(selector)
    scroll_flag = "true" if auto_scroll else "false"
    return (
        "(function(){"
        f"var sel={escaped_selector};"
        "var el=null;"
        "try{el=document.querySelector(sel);}catch(e){return JSON.stringify({found:false,error:'invalid_selector'});}"
        "if(!el){return JSON.stringify({found:false});}"
        "var r=el.getBoundingClientRect();"
        "var scrolled=false;"
        f"var autoScroll={scroll_flag};"
        "var off=(r.top<0||r.bottom>window.innerHeight||r.left<0||r.right>window.innerWidth);"
        "if(autoScroll&&off&&typeof el.scrollIntoView==='function'){"
        "el.scrollIntoView({behavior:'instant',block:'center',inline:'nearest'});"
        "r=el.getBoundingClientRect();"
        "scrolled=true;"
        "}"
        "return JSON.stringify({"
        "found:true,"
        "left:r.left,top:r.top,right:r.right,bottom:r.bottom,"
        "width:r.width,height:r.height,"
        "scrollY:window.scrollY||0,scrollX:window.scrollX||0,"
        "innerWidth:window.innerWidth||0,innerHeight:window.innerHeight||0,"
        "outerWidth:window.outerWidth||0,outerHeight:window.outerHeight||0,"
        "screenX:(typeof window.screenX==='number'?window.screenX:0),"
        "screenY:(typeof window.screenY==='number'?window.screenY:0),"
        "scrolledIntoView:scrolled"
        "});"
        "})();"
    )


def map_dom_rect_to_screen(
    dom_data: dict[str, Any],
    window_bounds: Optional[tuple[float, float, float, float]] = None,
) -> Optional[tuple[float, float, Optional[tuple[float, float]]]]:
    """Map browser viewport DOM rect to macOS CoreGraphics top-left screen coordinates `(cx, cy, box)`."""
    if not isinstance(dom_data, dict) or not dom_data.get("found"):
        return None
    try:
        left = float(dom_data["left"])
        top = float(dom_data["top"])
        width = float(dom_data["width"])
        height = float(dom_data["height"])
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (left, top, width, height)) or width <= 0.0 or height <= 0.0:
        return None

    inner_h = float(dom_data.get("innerHeight") or 0.0)
    outer_h = float(dom_data.get("outerHeight") or 0.0)

    if window_bounds is not None and len(window_bounds) == 4:
        win_x, win_y, _win_w, win_h = (float(v) for v in window_bounds)
        if outer_h > inner_h > 0.0:
            chrome_top = outer_h - inner_h
        elif win_h > inner_h > 0.0:
            chrome_top = win_h - inner_h
        else:
            chrome_top = 0.0
    else:
        win_x = float(dom_data.get("screenX") or 0.0)
        win_y = float(dom_data.get("screenY") or 0.0)
        chrome_top = max(0.0, outer_h - inner_h) if (outer_h > inner_h > 0.0) else 0.0

    screen_left = win_x + left
    screen_top = win_y + chrome_top + top
    cx = round(screen_left + width / 2.0, 2)
    cy = round(screen_top + height / 2.0, 2)
    return (cx, cy, _clamp_box(width, height))


# ---------------------------------------------------------------------------
# Tier 1 Default macOS Browser AppleScript Execution (argv-safe)
# ---------------------------------------------------------------------------

def _default_macos_dom_query(
    browser_app: str,
    dom_selector: str,
    auto_scroll: bool,
    timeout: float = 1.5,
) -> Optional[dict[str, Any]]:
    """Execute injection-safe DOM query JS in Chrome/Brave/Edge/Arc/Safari via `osascript` argv."""
    if sys.platform != "darwin":
        return None
    js_code = build_dom_rect_js(dom_selector, auto_scroll=auto_scroll)
    if not js_code:
        return None

    if browser_app in _CHROMIUM_BROWSERS:
        applescript = (
            "on run argv\n"
            "  set appName to item 1 of argv\n"
            "  set jsCode to item 2 of argv\n"
            "  tell application appName\n"
            "    return execute active tab of front window javascript jsCode\n"
            "  end tell\n"
            "end run"
        )
    elif browser_app in _SAFARI_BROWSERS:
        applescript = (
            "on run argv\n"
            "  set appName to item 1 of argv\n"
            "  set jsCode to item 2 of argv\n"
            "  tell application appName\n"
            "    return do JavaScript jsCode in current tab of front window\n"
            "  end tell\n"
            "end run"
        )
    else:
        return None

    try:
        proc = subprocess.run(
            ["osascript", "-e", applescript, browser_app, js_code],
            capture_output=True,
            text=True,
            timeout=max(0.2, float(timeout)),
            check=False,
        )
        if proc.returncode != 0 or not (proc.stdout or "").strip():
            return None
        parsed = json.loads(proc.stdout.strip())
        return parsed if isinstance(parsed, dict) else None
    except Exception as exc:
        logger.debug("Browser DOM query failed for %s: %s", browser_app, exc)
        return None


# ---------------------------------------------------------------------------
# Tier 2 Default macOS AXUIElement Accessibility Lookup
# ---------------------------------------------------------------------------

class _AXCGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _AXCGSize(ctypes.Structure):
    _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]


def _default_macos_ax_lookup(
    app_name: str,
    ax_role: str,
    ax_title: str,
    window_bounds: Optional[tuple[float, float, float, float]] = None,
) -> Optional[tuple[float, float, float, float]]:
    """Query macOS `AXUIElement` tree for an element matching `(ax_role, ax_title)`.

    Tries PyObjC `ApplicationServices` first, then falls back to ctypes `ApplicationServices`.
    Returns `(x, y, w, h)` in top-left screen coordinates, or `None` when unavailable.
    """
    del window_bounds
    if sys.platform != "darwin" or (not ax_role and not ax_title):
        return None

    role_target = ax_role.strip().lower()
    title_target = ax_title.strip().lower()

    # 1. Fast PyObjC path if installed
    try:
        import ApplicationServices as AS  # type: ignore[import-not-found]
        from AppKit import NSWorkspace  # type: ignore[import-not-found]

        pid = -1
        ws = NSWorkspace.sharedWorkspace()
        if app_name:
            target_low = _normalize_app_name(app_name)
            for running in ws.runningApplications() or []:
                rname = _normalize_app_name(str(running.localizedName() or ""))
                if rname == target_low or target_low in rname:
                    pid = int(running.processIdentifier())
                    break
        if pid <= 0:
            front = ws.frontmostApplication()
            pid = int(front.processIdentifier()) if front is not None else -1
        if pid <= 0:
            return None

        app_el = AS.AXUIElementCreateApplication(pid)
        queue: deque[tuple[Any, int]] = deque([(app_el, 0)])
        visited = 0
        max_nodes = 250
        max_depth = 8

        while queue and visited < max_nodes:
            el, depth = queue.popleft()
            visited += 1

            err_r, role_val = AS.AXUIElementCopyAttributeValue(el, "AXRole", None)
            el_role = str(role_val or "").strip().lower() if err_r == 0 and role_val else ""

            el_texts: list[str] = []
            for attr in ("AXTitle", "AXDescription", "AXValue"):
                err_t, t_val = AS.AXUIElementCopyAttributeValue(el, attr, None)
                if err_t == 0 and isinstance(t_val, str) and t_val.strip():
                    el_texts.append(t_val.strip().lower())

            role_ok = (not role_target) or (el_role == role_target)
            title_ok = (not title_target) or any(title_target in t for t in el_texts)
            if role_ok and title_ok and (el_role or el_texts):
                err_p, pos_val = AS.AXUIElementCopyAttributeValue(el, "AXPosition", None)
                err_s, size_val = AS.AXUIElementCopyAttributeValue(el, "AXSize", None)
                if err_p == 0 and err_s == 0 and pos_val is not None and size_val is not None:
                    ok_p, pt = AS.AXValueGetValue(pos_val, AS.kAXValueCGPointType, None)
                    ok_s, sz = AS.AXValueGetValue(size_val, AS.kAXValueCGSizeType, None)
                    if ok_p and ok_s and float(sz.width) > 0 and float(sz.height) > 0:
                        return (float(pt.x), float(pt.y), float(sz.width), float(sz.height))

            if depth < max_depth:
                for child_attr in ("AXFocusedWindow", "AXWindows", "AXChildren"):
                    err_c, children = AS.AXUIElementCopyAttributeValue(el, child_attr, None)
                    if err_c != 0 or children is None:
                        continue
                    if isinstance(children, (list, tuple)):
                        for ch in children[:40]:
                            queue.append((ch, depth + 1))
                    else:
                        queue.append((children, depth + 1))
        return None
    except ImportError:
        pass
    except Exception as exc:
        logger.debug("PyObjC AX lookup failed: %s", exc)

    # 2. Lightweight ctypes check (fails gracefully without accessibility or if unavailable)
    try:
        as_path = (
            ctypes.util.find_library("ApplicationServices")
            or "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        as_lib = ctypes.CDLL(as_path)
        as_lib.AXIsProcessTrusted.restype = ctypes.c_bool
        if not bool(as_lib.AXIsProcessTrusted()):
            return None
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Tier 3 — Apple Vision ROI OCR Fuzzy Re-Grounding
# ---------------------------------------------------------------------------

def _normalize_match_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def _text_similarity_score(target: str, candidate: str) -> float:
    """Compute fuzzy match score in `[0.0, 1.0]` combining exact, substring, and SequenceMatcher."""
    t = _normalize_match_text(target)
    c = _normalize_match_text(candidate)
    if not t or not c:
        return 0.0
    if t == c:
        return 1.0
    if t in c:
        # High confidence substring match (e.g. target "ROCE" inside "ROCE 63.0 %")
        coverage = len(t) / float(len(c))
        return round(0.85 + 0.14 * min(1.0, coverage), 4)
    if c in t and len(c) >= max(3, int(len(t) * 0.6)):
        coverage = len(c) / float(len(t))
        return round(0.75 + 0.15 * min(1.0, coverage), 4)

    direct = difflib.SequenceMatcher(None, t, c).ratio()
    # Also check token window overlap when candidate is a longer OCR line
    t_tokens = t.split()
    c_tokens = c.split()
    best_win = direct
    if len(c_tokens) > len(t_tokens) and len(t_tokens) >= 1:
        win_len = len(t_tokens)
        for i in range(len(c_tokens) - win_len + 1):
            window = " ".join(c_tokens[i : i + win_len])
            ratio = difflib.SequenceMatcher(None, t, window).ratio()
            if ratio > best_win:
                best_win = ratio
    return round(best_win, 4)


def fuzzy_match_ocr_boxes(
    anchor_text: str,
    boxes: Sequence[OCRTextBox],
    *,
    expected_xy: Optional[tuple[float, float]] = None,
    min_ratio: float = DEFAULT_OCR_FUZZY_THRESHOLD,
) -> Optional[OCRTextBox]:
    """Find the best matching `OCRTextBox` for `anchor_text` with score `>= min_ratio`."""
    if not anchor_text or not boxes:
        return None
    threshold = max(0.0, min(1.0, float(min_ratio)))
    scored: list[tuple[float, float, OCRTextBox]] = []
    for box in boxes:
        score = _text_similarity_score(anchor_text, box.text)
        if score >= threshold:
            if expected_xy is not None:
                cx, cy = box.center
                dist = math.hypot(cx - expected_xy[0], cy - expected_xy[1])
            else:
                dist = 0.0
            scored.append((score, -dist, box))
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return scored[0][2]


def _read_png_dimensions(path: Path) -> Optional[tuple[int, int]]:
    """Read `(width, height)` directly from a PNG IHDR header with zero dependencies."""
    try:
        with path.open("rb") as fh:
            header = fh.read(24)
        if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR":
            w, h = struct.unpack(">II", header[16:24])
            if w > 0 and h > 0:
                return (int(w), int(h))
    except OSError:
        pass
    return None


def _query_macos_display_metrics() -> Optional[tuple[float, float, float]]:
    """Return `(logical_w, logical_h, backing_scale)` for the macOS main display via CoreGraphics."""
    if sys.platform != "darwin":
        return None
    try:
        cg_path = (
            ctypes.util.find_library("CoreGraphics")
            or "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        )
        cg = ctypes.CDLL(cg_path)
        cg.CGMainDisplayID.restype = ctypes.c_uint32
        cg.CGDisplayCopyDisplayMode.argtypes = [ctypes.c_uint32]
        cg.CGDisplayCopyDisplayMode.restype = ctypes.c_void_p
        cg.CGDisplayModeGetPixelWidth.argtypes = [ctypes.c_void_p]
        cg.CGDisplayModeGetPixelWidth.restype = ctypes.c_size_t
        cg.CGDisplayModeGetWidth.argtypes = [ctypes.c_void_p]
        cg.CGDisplayModeGetWidth.restype = ctypes.c_size_t
        cg.CGDisplayModeGetHeight.argtypes = [ctypes.c_void_p]
        cg.CGDisplayModeGetHeight.restype = ctypes.c_size_t
        cg.CGDisplayModeRelease.argtypes = [ctypes.c_void_p]
        cg.CGDisplayModeRelease.restype = None

        did = cg.CGMainDisplayID()
        mode = cg.CGDisplayCopyDisplayMode(did)
        if not mode:
            return None
        try:
            logical_w = float(cg.CGDisplayModeGetWidth(mode))
            logical_h = float(cg.CGDisplayModeGetHeight(mode))
            pixel_w = float(cg.CGDisplayModeGetPixelWidth(mode))
        finally:
            cg.CGDisplayModeRelease(mode)
        if logical_w > 0.0 and logical_h > 0.0 and pixel_w > 0.0:
            scale = pixel_w / logical_w
            if math.isfinite(scale) and scale >= 1.0:
                return (logical_w, logical_h, round(scale, 4))
    except Exception:
        pass
    return None


def get_display_scale_factor() -> float:
    """Return macOS Retina backing scale factor (e.g. `2.0` on Retina, `1.0` otherwise)."""
    metrics = _query_macos_display_metrics()
    if metrics is not None:
        return metrics[2]
    return 1.0


def scale_ocr_boxes_to_logical(
    boxes: Sequence[OCRTextBox],
    roi: tuple[float, float, float, float],
    *,
    image_size: Optional[tuple[int, int]] = None,
    backing_scale: Optional[float] = None,
) -> list[OCRTextBox]:
    """Convert raw ROI image-pixel OCR boxes to logical screen coordinates (handling 2x Retina)."""
    rx, ry, rw, rh = (float(roi[0]), float(roi[1]), max(1.0, float(roi[2])), max(1.0, float(roi[3])))
    scale_x = 1.0
    scale_y = 1.0

    if image_size is not None and len(image_size) == 2 and image_size[0] > 0 and image_size[1] > 0:
        sx = float(image_size[0]) / rw
        sy = float(image_size[1]) / rh
        if sx >= 0.9 and sy >= 0.9 and abs(sx - sy) <= 0.15:
            scale_x, scale_y = sx, sy
        elif backing_scale is not None and math.isfinite(backing_scale) and backing_scale >= 1.0:
            scale_x = scale_y = float(backing_scale)
        elif sx > 0.0 and sy > 0.0:
            scale_x, scale_y = sx, sy
    elif backing_scale is not None and math.isfinite(backing_scale) and backing_scale >= 1.0:
        scale_x = scale_y = float(backing_scale)

    out: list[OCRTextBox] = []
    for b in boxes:
        out.append(
            OCRTextBox(
                text=b.text,
                x=round(rx + b.x / scale_x, 2),
                y=round(ry + b.y / scale_y, 2),
                w=round(b.w / scale_x, 2),
                h=round(b.h / scale_y, 2),
                confidence=b.confidence,
            )
        )
    return out


def _default_ocr_roi_capture(roi: tuple[float, float, float, float]) -> list[OCRTextBox]:
    """Capture a screen ROI on macOS and run on-device Vision OCR, returning logical screen-coord boxes."""
    if sys.platform != "darwin":
        return []
    rx, ry, rw, rh = (float(roi[0]), float(roi[1]), max(10.0, float(roi[2])), max(10.0, float(roi[3])))
    rect_arg = f"{int(round(rx))},{int(round(ry))},{int(round(rw))},{int(round(rh))}"
    with tempfile.TemporaryDirectory(prefix="perla_anchor_ocr_") as tmp_dir:
        out_png = Path(tmp_dir) / "roi.png"
        try:
            proc = subprocess.run(
                ["screencapture", "-R", rect_arg, "-x", str(out_png)],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode != 0 or not out_png.is_file():
                return []
            img_size = _read_png_dimensions(out_png)
            backing_scale = get_display_scale_factor()
            local_boxes = run_local_vision_ocr(out_png, roi=None, timeout=1.5)
            return scale_ocr_boxes_to_logical(
                local_boxes,
                (rx, ry, rw, rh),
                image_size=img_size,
                backing_scale=backing_scale,
            )
        except Exception as exc:
            logger.debug("ROI OCR capture failed: %s", exc)
            return []


# ---------------------------------------------------------------------------
# SelfHealingAnchorTracker — Step 0 + Tiers 1..4
# ---------------------------------------------------------------------------

class SelfHealingAnchorTracker:
    """3-Tier Self-Healing Scroll & Tab Drift Anchor Engine (+ Step 0 Guard & Tier 4 Fallback)."""

    def __init__(
        self,
        *,
        active_app_fn: Optional[Callable[[], str]] = None,
        browser_tab_fn: Optional[Callable[[str], tuple[str, str, str]]] = None,
        window_bounds_fn: Optional[Callable[[int], Optional[tuple[float, float, float, float]]]] = None,
        dom_query_fn: Optional[Callable[[str, str, bool], Optional[dict[str, Any]]]] = None,
        ax_lookup_fn: Optional[
            Callable[
                [str, str, str, Optional[tuple[float, float, float, float]]],
                Optional[tuple[float, float, float, float]],
            ]
        ] = None,
        ocr_fn: Optional[Callable[[tuple[float, float, float, float]], list[OCRTextBox]]] = None,
        ocr_min_ratio: float = DEFAULT_OCR_FUZZY_THRESHOLD,
        ocr_box_pad: Optional[float] = None,
    ) -> None:
        self._active_app_fn = active_app_fn or get_frontmost_app
        self._browser_tab_fn = browser_tab_fn or (
            lambda app: get_active_browser_tab(frontmost_app=app, only_if_frontmost=True)
        )
        self._window_bounds_fn = window_bounds_fn or resolve_window_bounds
        self._dom_query_fn = dom_query_fn or _default_macos_dom_query
        self._ax_lookup_fn = ax_lookup_fn or _default_macos_ax_lookup
        self._ocr_fn = ocr_fn or _default_ocr_roi_capture
        self._ocr_min_ratio = max(0.3, min(1.0, float(ocr_min_ratio)))
        self._ocr_box_pad = (
            max(0.0, float(ocr_box_pad))
            if ocr_box_pad is not None and math.isfinite(float(ocr_box_pad))
            else None
        )

    def _compute_window_relative(
        self,
        anchor: StepAnchor,
        window_bounds: Optional[tuple[float, float, float, float]],
        fallback_x: float,
        fallback_y: float,
        fallback_box: Optional[tuple[float, float]],
    ) -> Optional[tuple[float, float, Optional[tuple[float, float]]]]:
        if window_bounds is None or anchor.rel_x is None or anchor.rel_y is None:
            return None
        wx, wy, ww, wh = (float(v) for v in window_bounds)
        if not all(math.isfinite(v) for v in (wx, wy, ww, wh)) or ww <= 0.0 or wh <= 0.0:
            return None
        rx, ry = float(anchor.rel_x), float(anchor.rel_y)
        live_x = (wx + rx * ww) if (0.0 <= rx <= 1.0) else (wx + rx)
        live_y = (wy + ry * wh) if (0.0 <= ry <= 1.0) else (wy + ry)
        if not (math.isfinite(live_x) and math.isfinite(live_y)):
            return None

        live_box = fallback_box
        if anchor.rel_w is not None and anchor.rel_h is not None:
            rw, rh = float(anchor.rel_w), float(anchor.rel_h)
            bw = (rw * ww) if (0.0 < rw <= 1.0) else rw
            bh = (rh * wh) if (0.0 < rh <= 1.0) else rh
            clamped = _clamp_box(bw, bh)
            if clamped is not None:
                live_box = clamped
        return (round(live_x, 2), round(live_y, 2), live_box)

    def resolve(
        self,
        anchor: Optional[Union[StepAnchor, dict[str, Any]]],
        *,
        fallback_x: float = 0.0,
        fallback_y: float = 0.0,
        fallback_box: Optional[tuple[float, float]] = None,
        auto_scroll: bool = True,
    ) -> AnchorResolution:
        """Resolve live `(x, y, box)` across Step 0 Guard and Tiers 1 → 2 → 3 → 4."""
        fx = float(fallback_x)
        fy = float(fallback_y)
        fbox = _clamp_box(fallback_box[0], fallback_box[1]) if fallback_box else None

        parsed_anchor: Optional[StepAnchor]
        if isinstance(anchor, StepAnchor):
            parsed_anchor = anchor
        elif isinstance(anchor, dict):
            parsed_anchor = StepAnchor.from_dict(anchor)
        else:
            parsed_anchor = None

        if parsed_anchor is None:
            return AnchorResolution(
                x=fx,
                y=fy,
                box=fbox,
                status="fallback",
                source="static",
            )

        # --------------------------------------------------------------
        # Step 0 — Tab / App Switch Guard (~10ms)
        # --------------------------------------------------------------
        current_app = ""
        current_url = ""
        if parsed_anchor.app or parsed_anchor.tab_url or parsed_anchor.dom_selector:
            try:
                current_app = (self._active_app_fn() or "").strip()
            except Exception as exc:
                logger.debug("Active app lookup failed: %s", exc)
                current_app = ""

        if parsed_anchor.app and current_app and not _apps_match(parsed_anchor.app, current_app):
            return AnchorResolution(
                x=fx,
                y=fy,
                box=fbox,
                status="app_switched",
                source="guard",
                tab_mismatch_app=current_app,
                tab_mismatch_url="",
            )

        if parsed_anchor.tab_url:
            if current_app and not is_browser_app(current_app):
                return AnchorResolution(
                    x=fx,
                    y=fy,
                    box=fbox,
                    status="app_switched",
                    source="guard",
                    tab_mismatch_app=current_app,
                    tab_mismatch_url="",
                )
            try:
                browser, _title, tab_url = self._browser_tab_fn(current_app or parsed_anchor.app)
                current_url = (tab_url or "").strip()
                if browser and not current_app:
                    current_app = browser
            except Exception as exc:
                logger.debug("Browser tab lookup failed: %s", exc)
                current_url = ""

            if current_url and not urls_match(parsed_anchor.tab_url, current_url):
                return AnchorResolution(
                    x=fx,
                    y=fy,
                    box=fbox,
                    status="tab_switched",
                    source="guard",
                    tab_mismatch_app=current_app,
                    tab_mismatch_url=current_url,
                )

        # Resolve window bounds once for Tiers 1, 2, 3, and 4
        window_bounds: Optional[tuple[float, float, float, float]] = None
        if parsed_anchor.wid is not None:
            try:
                wb = self._window_bounds_fn(int(parsed_anchor.wid))
                if wb is not None and len(wb) == 4:
                    window_bounds = tuple(float(v) for v in wb)  # type: ignore[assignment]
            except Exception as exc:
                logger.debug("Window bounds lookup failed: %s", exc)

        win_rel = self._compute_window_relative(parsed_anchor, window_bounds, fx, fy, fbox)
        expected_x = win_rel[0] if win_rel is not None else fx
        expected_y = win_rel[1] if win_rel is not None else fy

        # --------------------------------------------------------------
        # Tier 1 — Browser DOM / Scroll Delta
        # --------------------------------------------------------------
        target_browser = current_app or parsed_anchor.app
        if parsed_anchor.dom_selector and (
            is_browser_app(target_browser) or self._dom_query_fn is not _default_macos_dom_query
        ):
            try:
                dom_data = self._dom_query_fn(
                    target_browser or "Google Chrome",
                    parsed_anchor.dom_selector,
                    bool(auto_scroll),
                )
            except Exception as exc:
                logger.debug("Tier 1 DOM query failed: %s", exc)
                dom_data = None

            if isinstance(dom_data, dict) and dom_data.get("found"):
                mapped = map_dom_rect_to_screen(dom_data, window_bounds=window_bounds)
                if mapped is not None:
                    mx, my, mbox = mapped
                    scrolled = bool(dom_data.get("scrolledIntoView"))
                    return AnchorResolution(
                        x=mx,
                        y=my,
                        box=mbox or fbox,
                        status="scrolled_into_view" if scrolled else "ok",
                        source="dom_scroll" if scrolled else "dom",
                    )

        # --------------------------------------------------------------
        # Tier 2 — macOS AXUIElement Accessibility Lookup
        # --------------------------------------------------------------
        if parsed_anchor.ax_role or parsed_anchor.ax_title:
            try:
                ax_rect = self._ax_lookup_fn(
                    target_browser or parsed_anchor.app,
                    parsed_anchor.ax_role,
                    parsed_anchor.ax_title,
                    window_bounds,
                )
            except Exception as exc:
                logger.debug("Tier 2 AXUIElement lookup failed: %s", exc)
                ax_rect = None

            if ax_rect is not None and len(ax_rect) == 4:
                ax_x, ax_y, ax_w, ax_h = (float(v) for v in ax_rect)
                if all(math.isfinite(v) for v in (ax_x, ax_y, ax_w, ax_h)) and ax_w > 0.0 and ax_h > 0.0:
                    return AnchorResolution(
                        x=round(ax_x + ax_w / 2.0, 2),
                        y=round(ax_y + ax_h / 2.0, 2),
                        box=_clamp_box(ax_w, ax_h) or fbox,
                        status="ok",
                        source="ax",
                    )

        # --------------------------------------------------------------
        # Tier 3 — Apple Vision ROI + Full-Window OCR Re-Grounding (`anchor_text`)
        # --------------------------------------------------------------
        if parsed_anchor.anchor_text:
            scan_window_bounds = window_bounds
            if (
                scan_window_bounds is None
                and sys.platform == "darwin"
                and self._ocr_fn is _default_ocr_roi_capture
            ):
                active_wid = _get_macos_active_window_id()
                if active_wid is not None:
                    try:
                        wb = self._window_bounds_fn(int(active_wid))
                        if wb is not None and len(wb) == 4:
                            scan_window_bounds = tuple(float(v) for v in wb)  # type: ignore[assignment]
                    except Exception:
                        pass

            if scan_window_bounds is not None:
                full_window_roi = scan_window_bounds
            elif sys.platform == "darwin" and self._ocr_fn is _default_ocr_roi_capture:
                metrics = _query_macos_display_metrics()
                full_window_roi = (
                    (0.0, 0.0, metrics[0], metrics[1])
                    if metrics is not None
                    else DEFAULT_FULL_SCAN_BOUNDS
                )
            else:
                full_window_roi = DEFAULT_FULL_SCAN_BOUNDS

            has_rel = parsed_anchor.rel_x is not None and parsed_anchor.rel_y is not None
            has_expected_xy = has_rel or (fx != 0.0 or fy != 0.0)
            match_expected_xy: Optional[tuple[float, float]] = (
                (expected_x, expected_y) if has_expected_xy else None
            )

            rois_to_scan: list[tuple[tuple[float, float, float, float], bool]] = []
            if has_rel:
                local_x = max(0.0, expected_x - DEFAULT_ROI_HALF_WIDTH)
                local_y = max(0.0, expected_y - DEFAULT_ROI_HALF_HEIGHT)
                local_w = DEFAULT_ROI_HALF_WIDTH * 2.0
                local_h = DEFAULT_ROI_HALF_HEIGHT * 2.0
                if scan_window_bounds is not None:
                    wx, wy, ww, wh = scan_window_bounds
                    x0 = max(wx, local_x)
                    y0 = max(wy, local_y)
                    x1 = min(wx + ww, local_x + local_w)
                    y1 = min(wy + wh, local_y + local_h)
                    if x1 > x0 + 20.0 and y1 > y0 + 20.0:
                        local_roi = (x0, y0, x1 - x0, y1 - y0)
                    else:
                        local_roi = scan_window_bounds
                else:
                    local_roi = (local_x, local_y, local_w, local_h)
                rois_to_scan.append((local_roi, False))
                if full_window_roi != local_roi:
                    rois_to_scan.append((full_window_roi, True))
            else:
                # Newly revealed inside-tab elements (`rel_x is None`) scan the full window directly
                rois_to_scan.append((full_window_roi, False))

            best: Optional[OCRTextBox] = None
            used_full_window_fallback = False
            for roi_cand, is_fallback_scan in rois_to_scan:
                try:
                    ocr_boxes = list(self._ocr_fn(roi_cand) or [])
                except Exception as exc:
                    logger.debug("Tier 3 OCR re-grounding failed: %s", exc)
                    ocr_boxes = []
                matched = fuzzy_match_ocr_boxes(
                    parsed_anchor.anchor_text,
                    ocr_boxes,
                    expected_xy=match_expected_xy,
                    min_ratio=self._ocr_min_ratio,
                )
                if matched is not None and matched.w > 0.0 and matched.h > 0.0:
                    best = matched
                    used_full_window_fallback = is_fallback_scan
                    break

            if best is not None:
                cx, cy = best.center
                if self._ocr_box_pad is not None:
                    pad = self._ocr_box_pad
                elif used_full_window_fallback or (
                    not has_rel and (fbox is None or (fx == 0.0 and fy == 0.0))
                ):
                    pad = DEFAULT_OCR_BOX_PAD
                else:
                    pad = 0.0
                return AnchorResolution(
                    x=cx,
                    y=cy,
                    box=_clamp_box(best.w + pad, best.h + pad) or fbox,
                    status="ok",
                    source="ocr",
                )

        # --------------------------------------------------------------
        # Tier 4 — Window-Relative / Static Fallback
        # --------------------------------------------------------------
        if win_rel is not None:
            return AnchorResolution(
                x=win_rel[0],
                y=win_rel[1],
                box=win_rel[2],
                status="fallback",
                source="window_relative",
            )

        return AnchorResolution(
            x=fx,
            y=fy,
            box=fbox,
            status="fallback",
            source="static",
        )


__all__ = [
    "AnchorResolution",
    "DEFAULT_OCR_BOX_PAD",
    "DEFAULT_OCR_FUZZY_THRESHOLD",
    "SelfHealingAnchorTracker",
    "StepAnchor",
    "build_dom_rect_js",
    "fuzzy_match_ocr_boxes",
    "get_display_scale_factor",
    "map_dom_rect_to_screen",
    "sanitize_dom_selector",
    "scale_ocr_boxes_to_logical",
    "urls_match",
]
