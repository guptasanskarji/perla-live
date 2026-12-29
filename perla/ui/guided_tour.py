"""Perla Synced Interactive Guided Teaching Engine (V2 — Tier 1 + Tier 2).

Synchronizes Visual Pointer + Optional Real Click + Spoken Voice in exact lockstep so Perla can
guide the user across any macOS app or website, click tabs/buttons live when requested, narrate
each step while visibly pointing at it, support interactive pill controls (`Explain`/`Aur Deep`,
`Next`, `Prev`, `Pause`/`Resume`, `Ask`, `Stop`, and micro-quizzes), hover-paused auto-advance,
window-relative drift protection, active tour context JSON for Hold ⌥Space, and immediate
interruption on cancel signal, SIGINT/SIGTERM, or human mouse override.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import inspect
import json
import logging
import math
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from perla.config import load_config, resolve_default_config_path
from perla.ui.pointer import (
    DEFAULT_GLIDE_S,
    MAX_BADGE_CHARS,
    MAX_GLIDE_S,
    MAX_LABEL_CHARS,
    MIN_GLIDE_S,
    PerlaPointerOverlay,
    _clamp_float,
    _sanitize_text,
    _validate_coord,
    normalize_pointer_style,
)

logger = logging.getLogger(__name__)

DEFAULT_BADGE = "PERLA · TEACH MODE"
DEFAULT_WAIT_AFTER_CLICK_S = 0.8
DEFAULT_PAUSE_AFTER_S = 1.0
DEFAULT_NO_TTS_WAIT_S = 2.0
DEFAULT_HUMAN_OVERRIDE_PX = 40.0
DEFAULT_MOUSE_POLL_INTERVAL_S = 0.05
DEFAULT_CONTEXT_FILE = "~/.perla/active_tour_context.json"

STEP_POINTER_DURATION_S = 120.0
MAX_GLIDE_WAIT_S = 0.8
MIN_WAIT_S = 0.0
MAX_WAIT_S = 15.0
MAX_SPEECH_CHARS = 2400
MAX_GUIDED_STEPS = 20

MIN_BOX_DIM = 10.0
MAX_BOX_DIM = 4000.0
MIN_DIM_BACKDROP = 0.0
MAX_DIM_BACKDROP = 0.55
MAX_QUIZ_OPTIONS = 4
MAX_QUIZ_TEXT_CHARS = 180
MAX_QUIZ_OPTION_CHARS = 64
ASK_LISTENING_LABEL = "Listening... Hold ⌥Space to ask, then click ▶ Resume"

# macOS CoreGraphics mouse & window constants
_CG_EVENT_LEFT_MOUSE_DOWN = 1
_CG_EVENT_LEFT_MOUSE_UP = 2
_CG_EVENT_MOUSE_MOVED = 5
_CG_MOUSE_BUTTON_LEFT = 0
_CG_HID_EVENT_TAP = 0
_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY = 1
_CG_WINDOW_LIST_OPTION_INCLUDING_WINDOW = 8
_CF_STRING_ENCODING_UTF8 = 0x08000100
_CF_NUMBER_SINT64_TYPE = 4

_TTS_SECRETS_FALLBACK_KEYS: tuple[str, ...] = (
    "PERLA_TTS_ENGINE",
    "PERLA_TTS_VOICE",
    "PERLA_QWEN3_MODEL",
    "PERLA_QWEN3_VOICE",
    "PERLA_QWEN3_DUAL_SCRIPT_HINGLISH",
    "PERLA_QWEN3_STREAMING_INTERVAL",
)


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _CGRect(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("w", ctypes.c_double),
        ("h", ctypes.c_double),
    ]


_CG_LOCK = threading.Lock()
_CG_LIBS: Optional[tuple[Any, Any]] = None
_CG_INIT_ATTEMPTED = False


def _load_macos_cg_libs() -> Optional[tuple[Any, Any]]:
    """Lazily load CoreGraphics + CoreFoundation via ctypes on macOS."""
    global _CG_LIBS, _CG_INIT_ATTEMPTED
    if sys.platform != "darwin":
        return None
    with _CG_LOCK:
        if _CG_INIT_ATTEMPTED:
            return _CG_LIBS
        _CG_INIT_ATTEMPTED = True
        try:
            cg_path = (
                ctypes.util.find_library("CoreGraphics")
                or "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
            )
            cf_path = (
                ctypes.util.find_library("CoreFoundation")
                or "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
            )
            cg = ctypes.CDLL(cg_path)
            cf = ctypes.CDLL(cf_path)

            cg.CGEventCreate.argtypes = [ctypes.c_void_p]
            cg.CGEventCreate.restype = ctypes.c_void_p
            cg.CGEventGetLocation.argtypes = [ctypes.c_void_p]
            cg.CGEventGetLocation.restype = _CGPoint
            cg.CGEventCreateMouseEvent.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                _CGPoint,
                ctypes.c_uint32,
            ]
            cg.CGEventCreateMouseEvent.restype = ctypes.c_void_p
            cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
            cg.CGEventPost.restype = None

            cg.CGWindowListCopyWindowInfo.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
            cg.CGWindowListCopyWindowInfo.restype = ctypes.c_void_p
            cg.CGRectMakeWithDictionaryRepresentation.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_CGRect),
            ]
            cg.CGRectMakeWithDictionaryRepresentation.restype = ctypes.c_bool

            cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
            cf.CFArrayGetCount.restype = ctypes.c_long
            cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
            cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
            cf.CFStringCreateWithCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_uint32,
            ]
            cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            cf.CFDictionaryGetValue.restype = ctypes.c_void_p
            cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
            cf.CFNumberGetValue.restype = ctypes.c_bool
            cf.CFRelease.argtypes = [ctypes.c_void_p]
            cf.CFRelease.restype = None

            _CG_LIBS = (cg, cf)
        except Exception as exc:
            logger.debug("CoreGraphics ctypes unavailable: %s", exc)
            _CG_LIBS = None
        return _CG_LIBS


def get_mouse_position() -> Optional[tuple[float, float]]:
    """Return current global top-left macOS cursor `(x, y)` via Quartz, or `None` if unavailable."""
    libs = _load_macos_cg_libs()
    if libs is None:
        return None
    cg, cf = libs
    ev = None
    try:
        ev = cg.CGEventCreate(None)
        if not ev:
            return None
        pt = cg.CGEventGetLocation(ev)
        x, y = float(pt.x), float(pt.y)
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return (x, y)
    except Exception as exc:
        logger.debug("Failed to read mouse position: %s", exc)
        return None
    finally:
        if ev:
            try:
                cf.CFRelease(ev)
            except Exception:
                pass


def resolve_window_bounds(wid: int) -> Optional[tuple[float, float, float, float]]:
    """Return live top-left screen bounds `(x, y, w, h)` for macOS window ID `wid`, or `None`."""
    if sys.platform != "darwin":
        return None
    if isinstance(wid, bool) or not isinstance(wid, int) or wid <= 0 or wid > 0xFFFFFFFF:
        return None

    # Fast path if PyObjC Quartz is installed
    try:
        import Quartz  # type: ignore[import-not-found]

        info_list = Quartz.CGWindowListCopyWindowInfo(
            _CG_WINDOW_LIST_OPTION_INCLUDING_WINDOW,
            wid,
        )
        if info_list:
            for item in info_list:
                if int(item.get("kCGWindowNumber", -1)) == wid:
                    b = item.get("kCGWindowBounds") or {}
                    x = float(b.get("X", float("nan")))
                    y = float(b.get("Y", float("nan")))
                    w = float(b.get("Width", float("nan")))
                    h = float(b.get("Height", float("nan")))
                    if all(math.isfinite(v) for v in (x, y, w, h)) and w > 0.0 and h > 0.0:
                        return (x, y, w, h)
    except Exception:
        pass

    libs = _load_macos_cg_libs()
    if libs is None:
        return None
    cg, cf = libs

    k_num = cf.CFStringCreateWithCString(None, b"kCGWindowNumber", _CF_STRING_ENCODING_UTF8)
    k_bnd = cf.CFStringCreateWithCString(None, b"kCGWindowBounds", _CF_STRING_ENCODING_UTF8)
    if not k_num or not k_bnd:
        if k_num:
            cf.CFRelease(k_num)
        if k_bnd:
            cf.CFRelease(k_bnd)
        return None

    try:
        for opt, rel_wid in (
            (_CG_WINDOW_LIST_OPTION_INCLUDING_WINDOW, wid),
            (_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY, 0),
        ):
            arr = cg.CGWindowListCopyWindowInfo(opt, rel_wid)
            if not arr:
                continue
            try:
                count = int(cf.CFArrayGetCount(arr))
                for i in range(count):
                    d = cf.CFArrayGetValueAtIndex(arr, i)
                    if not d:
                        continue
                    wn = cf.CFDictionaryGetValue(d, k_num)
                    val = ctypes.c_int64(0)
                    if wn and cf.CFNumberGetValue(wn, _CF_NUMBER_SINT64_TYPE, ctypes.byref(val)):
                        if int(val.value) != wid:
                            continue
                        bd = cf.CFDictionaryGetValue(d, k_bnd)
                        rect = _CGRect()
                        if bd and cg.CGRectMakeWithDictionaryRepresentation(bd, ctypes.byref(rect)):
                            x, y, w, h = (
                                float(rect.x),
                                float(rect.y),
                                float(rect.w),
                                float(rect.h),
                            )
                            if all(math.isfinite(v) for v in (x, y, w, h)) and w > 0.0 and h > 0.0:
                                return (x, y, w, h)
            finally:
                cf.CFRelease(arr)
    except Exception as exc:
        logger.debug("resolve_window_bounds(%s) failed: %s", wid, exc)
    finally:
        cf.CFRelease(k_num)
        cf.CFRelease(k_bnd)
    return None


def _perform_click_via_swift(cx: float, cy: float) -> bool:
    """Fallback macOS left-click via Swift CoreGraphics if ctypes cannot load Quartz."""
    swift = shutil.which("swift")
    if not swift:
        return False
    script = (
        "import CoreGraphics; import Foundation; "
        "let x = Double(CommandLine.arguments[1])!; "
        "let y = Double(CommandLine.arguments[2])!; "
        "let pt = CGPoint(x: x, y: y); "
        "if let mv = CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left) { mv.post(tap: .cghidEventTap) }; "
        "usleep(20000); "
        "if let dn = CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown, mouseCursorPosition: pt, mouseButton: .left) { dn.post(tap: .cghidEventTap) }; "
        "usleep(25000); "
        "if let up = CGEvent(mouseEventSource: nil, mouseType: .leftMouseUp, mouseCursorPosition: pt, mouseButton: .left) { up.post(tap: .cghidEventTap) }"
    )
    try:
        res = subprocess.run(
            [swift, "-e", script, f"{cx:.2f}", f"{cy:.2f}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return res.returncode == 0
    except Exception as exc:
        logger.warning("Swift click fallback failed: %s", exc)
        return False


def perform_safe_click(
    x: float,
    y: float,
    *,
    smooth_steps: int = 8,
    step_delay: float = 0.012,
    cancel_event: Optional[threading.Event] = None,
    override_px: float = DEFAULT_HUMAN_OVERRIDE_PX,
    override_event: Optional[threading.Event] = None,
) -> bool:
    """Smoothly move cursor to `(x, y)` and perform a left-click on macOS via Quartz CoreGraphics.

    Validates coordinates strictly (rejects NaN, Inf, bools, and out-of-range values).
    Aborts the click cleanly if the user physically fights the cursor (> `override_px`) mid-glide.
    Returns `False` cleanly on non-macOS platforms or invalid coordinates.
    """
    if sys.platform != "darwin":
        return False

    cx = _validate_coord(x)
    cy = _validate_coord(y)
    if cx is None or cy is None:
        logger.warning("Rejected invalid click coordinates: x=%r, y=%r", x, y)
        return False

    if cancel_event is not None and cancel_event.is_set():
        return False

    libs = _load_macos_cg_libs()
    if libs is None:
        return _perform_click_via_swift(cx, cy)

    cg, cf = libs

    def _post_mouse_event(event_type: int, px: float, py: float) -> bool:
        ev = cg.CGEventCreateMouseEvent(
            None,
            event_type,
            _CGPoint(px, py),
            _CG_MOUSE_BUTTON_LEFT,
        )
        if not ev:
            return False
        try:
            cg.CGEventPost(_CG_HID_EVENT_TAP, ev)
            return True
        finally:
            try:
                cf.CFRelease(ev)
            except Exception:
                pass

    try:
        steps = max(1, min(30, int(smooth_steps)))
        delay = max(0.0, min(0.1, float(step_delay)))
        guard_px = max(1.0, float(override_px))
        start_pos = get_mouse_position()
        if start_pos is not None and steps > 1:
            sx, sy = start_pos
            prev_expected = (sx, sy)
            for i in range(1, steps):
                if cancel_event is not None and cancel_event.is_set():
                    return False
                if i >= 2:
                    actual_pos = get_mouse_position()
                    if actual_pos is not None:
                        drift = math.hypot(
                            actual_pos[0] - prev_expected[0],
                            actual_pos[1] - prev_expected[1],
                        )
                        if drift > guard_px:
                            logger.info(
                                "Aborting active click glide: user moved cursor %.1fpx (> %.1fpx)",
                                drift,
                                guard_px,
                            )
                            if override_event is not None:
                                override_event.set()
                            return False
                t = i / float(steps)
                # Smooth ease-out cubic interpolation
                eased = 1.0 - (1.0 - t) ** 3
                ix = sx + (cx - sx) * eased
                iy = sy + (cy - sy) * eased
                _post_mouse_event(_CG_EVENT_MOUSE_MOVED, ix, iy)
                prev_expected = (ix, iy)
                if delay > 0.0:
                    if cancel_event is not None:
                        if cancel_event.wait(delay):
                            return False
                    else:
                        time.sleep(delay)

        if cancel_event is not None and cancel_event.is_set():
            return False

        if not _post_mouse_event(_CG_EVENT_MOUSE_MOVED, cx, cy):
            return False
        if cancel_event is not None:
            if cancel_event.wait(0.02):
                return False
        else:
            time.sleep(0.02)

        if not _post_mouse_event(_CG_EVENT_LEFT_MOUSE_DOWN, cx, cy):
            return False
        time.sleep(0.025)
        if not _post_mouse_event(_CG_EVENT_LEFT_MOUSE_UP, cx, cy):
            return False
        return True
    except Exception as exc:
        logger.warning("CoreGraphics click at (%.1f, %.1f) failed: %s", cx, cy, exc)
        return False


def _parse_bool(value: Any, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    raw = str(value).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off", ""):
        return False
    return default


def _normalize_box(raw: Any) -> Optional[tuple[float, float]]:
    """Validate and clamp a `(width, height)` bounding box to `[10..4000]`."""
    if raw is None:
        return None
    w_raw: Any = None
    h_raw: Any = None
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        w_raw, h_raw = raw[0], raw[1]
    elif isinstance(raw, dict):
        w_raw = raw.get("w", raw.get("width"))
        h_raw = raw.get("h", raw.get("height"))
    else:
        return None
    if isinstance(w_raw, bool) or isinstance(h_raw, bool) or w_raw is None or h_raw is None:
        return None
    try:
        w = float(w_raw)
        h = float(h_raw)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(w) and math.isfinite(h)) or w <= 0.0 or h <= 0.0:
        return None
    return (
        round(max(MIN_BOX_DIM, min(MAX_BOX_DIM, w)), 2),
        round(max(MIN_BOX_DIM, min(MAX_BOX_DIM, h)), 2),
    )


def _normalize_check_question(raw: Any) -> Optional[dict[str, Any]]:
    """Validate and sanitize a Tier 2 micro-quiz payload."""
    if not isinstance(raw, dict):
        return None
    question = _sanitize_text(raw.get("question"), MAX_QUIZ_TEXT_CHARS)
    raw_options = raw.get("options")
    if not question or not isinstance(raw_options, list):
        return None
    options = [
        _sanitize_text(opt, MAX_QUIZ_OPTION_CHARS)
        for opt in raw_options[:MAX_QUIZ_OPTIONS]
        if opt is not None and _sanitize_text(opt, MAX_QUIZ_OPTION_CHARS)
    ]
    if len(options) < 2:
        return None
    raw_correct = raw.get("correct_index", 0)
    if isinstance(raw_correct, bool):
        return None
    try:
        correct_index = int(raw_correct)
    except (TypeError, ValueError):
        return None
    if correct_index < 0 or correct_index >= len(options):
        return None
    feedback_correct = _sanitize_text(
        raw.get("feedback_correct") or "Bilkul sahi!",
        MAX_SPEECH_CHARS,
    )
    feedback_wrong = _sanitize_text(
        raw.get("feedback_wrong") or "Close try! Let's review this once more.",
        MAX_SPEECH_CHARS,
    )
    return {
        "question": question,
        "options": options,
        "correct_index": correct_index,
        "feedback_correct": feedback_correct,
        "feedback_wrong": feedback_wrong,
    }


def _normalize_anchor(raw: Any) -> Optional[dict[str, Any]]:
    """Validate a Tier 2 window-relative drift-protection anchor dict."""
    if not isinstance(raw, dict):
        return None
    raw_wid = raw.get("wid")
    if isinstance(raw_wid, bool) or raw_wid is None:
        return None
    try:
        wid = int(raw_wid)
    except (TypeError, ValueError):
        return None
    if wid <= 0 or wid > 0xFFFFFFFF:
        return None

    rx_raw = raw.get("rel_x")
    ry_raw = raw.get("rel_y")
    if isinstance(rx_raw, bool) or isinstance(ry_raw, bool) or rx_raw is None or ry_raw is None:
        return None
    try:
        rel_x = float(rx_raw)
        rel_y = float(ry_raw)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(rel_x) and math.isfinite(rel_y)):
        return None

    anchor: dict[str, Any] = {"wid": wid, "rel_x": rel_x, "rel_y": rel_y}
    rw_raw = raw.get("rel_w")
    rh_raw = raw.get("rel_h")
    if (
        rw_raw is not None
        and rh_raw is not None
        and not isinstance(rw_raw, bool)
        and not isinstance(rh_raw, bool)
    ):
        try:
            rel_w = float(rw_raw)
            rel_h = float(rh_raw)
            if math.isfinite(rel_w) and math.isfinite(rel_h) and rel_w > 0.0 and rel_h > 0.0:
                anchor["rel_w"] = rel_w
                anchor["rel_h"] = rel_h
        except (TypeError, ValueError):
            pass
    return anchor


def resolve_step_coordinates(
    step: "GuidedStep",
    window_bounds_fn: Optional[Callable[[int], Optional[tuple[float, float, float, float]]]],
) -> tuple[float, float, Optional[tuple[float, float]]]:
    """Compute live screen `(x, y, box)` using `step.anchor` if window bounds can be resolved."""
    if not step.anchor or window_bounds_fn is None:
        return (step.x, step.y, step.box)
    try:
        bounds = window_bounds_fn(int(step.anchor["wid"]))
    except Exception:
        bounds = None
    if bounds is None or len(bounds) != 4:
        return (step.x, step.y, step.box)

    wx, wy, ww, wh = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
    if not all(math.isfinite(v) for v in (wx, wy, ww, wh)) or ww <= 0.0 or wh <= 0.0:
        return (step.x, step.y, step.box)

    rel_x = float(step.anchor["rel_x"])
    rel_y = float(step.anchor["rel_y"])
    live_x_raw = (wx + rel_x * ww) if (0.0 <= rel_x <= 1.0) else (wx + rel_x)
    live_y_raw = (wy + rel_y * wh) if (0.0 <= rel_y <= 1.0) else (wy + rel_y)

    live_x = _validate_coord(live_x_raw)
    live_y = _validate_coord(live_y_raw)
    if live_x is None or live_y is None:
        return (step.x, step.y, step.box)

    live_box = step.box
    if "rel_w" in step.anchor and "rel_h" in step.anchor:
        rel_w = float(step.anchor["rel_w"])
        rel_h = float(step.anchor["rel_h"])
        bw = (rel_w * ww) if (0.0 < rel_w <= 1.0) else rel_w
        bh = (rel_h * wh) if (0.0 < rel_h <= 1.0) else rel_h
        resolved_box = _normalize_box((bw, bh))
        if resolved_box is not None:
            live_box = resolved_box

    return (round(live_x, 2), round(live_y, 2), live_box)


@dataclass
class GuidedStep:
    """Single synchronized visual + optional click + voice teaching step (V1 & V2 compatible)."""

    x: float
    y: float
    badge: str = DEFAULT_BADGE
    label: str = ""
    speech: str = ""
    click: bool = False
    wait_after_click: float = DEFAULT_WAIT_AFTER_CLICK_S
    pause_after: float = DEFAULT_PAUSE_AFTER_S
    style: str = ""
    glide: float = DEFAULT_GLIDE_S
    # V2 Interactive Visual Tutor fields (all optional & backward-compatible)
    id: str = ""
    explain_layers: list[str] = field(default_factory=list)
    explain_labels: list[str] = field(default_factory=list)
    box: Optional[tuple[float, float]] = None
    dim_backdrop: float = 0.0
    check_question: Optional[dict[str, Any]] = None
    anchor: Optional[dict[str, Any]] = None
    wait_for_user: bool = False

    def __post_init__(self) -> None:
        self.click = _parse_bool(self.click, default=False)
        default_style = "pilot" if self.click else "teach"
        self.style = normalize_pointer_style(self.style, default=default_style)
        self.wait_after_click = _clamp_float(
            self.wait_after_click,
            default=DEFAULT_WAIT_AFTER_CLICK_S,
            low=MIN_WAIT_S,
            high=MAX_WAIT_S,
        )
        self.pause_after = _clamp_float(
            self.pause_after,
            default=DEFAULT_PAUSE_AFTER_S,
            low=MIN_WAIT_S,
            high=MAX_WAIT_S,
        )
        self.glide = _clamp_float(
            self.glide,
            default=DEFAULT_GLIDE_S,
            low=MIN_GLIDE_S,
            high=MAX_GLIDE_S,
        )
        self.badge = _sanitize_text(self.badge, MAX_BADGE_CHARS)
        self.label = _sanitize_text(self.label, MAX_LABEL_CHARS)
        self.speech = _sanitize_text(self.speech, MAX_SPEECH_CHARS)
        self.id = _sanitize_text(self.id, 64)

        if isinstance(self.explain_layers, (list, tuple)):
            self.explain_layers = [
                cleaned
                for item in self.explain_layers
                if item is not None
                and (cleaned := _sanitize_text(item, MAX_SPEECH_CHARS))
            ]
        else:
            self.explain_layers = []

        if isinstance(self.explain_labels, (list, tuple)):
            self.explain_labels = [
                _sanitize_text(item, MAX_LABEL_CHARS) if item is not None else ""
                for item in self.explain_labels
            ]
        else:
            self.explain_labels = []

        self.box = _normalize_box(self.box)
        self.dim_backdrop = _clamp_float(
            self.dim_backdrop,
            default=0.0,
            low=MIN_DIM_BACKDROP,
            high=MAX_DIM_BACKDROP,
        )
        self.check_question = _normalize_check_question(self.check_question)
        self.anchor = _normalize_anchor(self.anchor)
        self.wait_for_user = _parse_bool(self.wait_for_user, default=False)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Optional[GuidedStep]:
        """Validate and construct a `GuidedStep` from a raw dict; returns `None` if invalid."""
        if not isinstance(raw, dict):
            return None
        cx = _validate_coord(raw.get("x"))
        cy = _validate_coord(raw.get("y"))
        if cx is None or cy is None:
            return None
        badge_val = raw.get("badge")
        badge = DEFAULT_BADGE if badge_val is None else str(badge_val)

        layers: list[str] = []
        raw_layers = raw.get("explain_layers")
        if isinstance(raw_layers, list):
            layers = [str(item) for item in raw_layers if item is not None and str(item).strip()]
        if not layers:
            if raw.get("deep_explain") is not None and str(raw.get("deep_explain")).strip():
                layers.append(str(raw["deep_explain"]))
            if raw.get("extra_deep_explain") is not None and str(raw.get("extra_deep_explain")).strip():
                layers.append(str(raw["extra_deep_explain"]))

        raw_exp_labels = raw.get("explain_labels")
        exp_labels = (
            ["" if item is None else str(item) for item in raw_exp_labels]
            if isinstance(raw_exp_labels, list)
            else []
        )

        return cls(
            x=round(cx, 2),
            y=round(cy, 2),
            badge=badge,
            label="" if raw.get("label") is None else str(raw.get("label")),
            speech="" if raw.get("speech") is None else str(raw.get("speech")),
            click=_parse_bool(raw.get("click"), default=False),
            wait_after_click=raw.get("wait_after_click", DEFAULT_WAIT_AFTER_CLICK_S),
            pause_after=raw.get("pause_after", DEFAULT_PAUSE_AFTER_S),
            style="" if raw.get("style") is None else str(raw.get("style")),
            glide=raw.get("glide", DEFAULT_GLIDE_S),
            id="" if raw.get("id") is None else str(raw.get("id")),
            explain_layers=layers,
            explain_labels=exp_labels,
            box=raw.get("box"),
            dim_backdrop=raw.get("dim_backdrop", 0.0),
            check_question=raw.get("check_question"),
            anchor=raw.get("anchor"),
            wait_for_user=_parse_bool(raw.get("wait_for_user"), default=False),
        )


def normalize_guided_steps(steps: Sequence[GuidedStep | dict[str, Any]]) -> list[GuidedStep]:
    """Validate, sanitize, auto-ID, and cap (<= 20) guided teaching steps."""
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        return []
    normalized: list[GuidedStep] = []
    for item in steps:
        if len(normalized) >= MAX_GUIDED_STEPS:
            break
        if isinstance(item, GuidedStep):
            cx = _validate_coord(item.x)
            cy = _validate_coord(item.y)
            if cx is None or cy is None:
                logger.warning("Skipping GuidedStep with invalid coords: x=%r, y=%r", item.x, item.y)
                continue
            step_id = item.id or f"step_{len(normalized) + 1}"
            normalized.append(
                GuidedStep(
                    x=round(cx, 2),
                    y=round(cy, 2),
                    badge=item.badge,
                    label=item.label,
                    speech=item.speech,
                    click=item.click,
                    wait_after_click=item.wait_after_click,
                    pause_after=item.pause_after,
                    style=item.style,
                    glide=item.glide,
                    id=step_id,
                    explain_layers=list(item.explain_layers),
                    explain_labels=list(item.explain_labels),
                    box=item.box,
                    dim_backdrop=item.dim_backdrop,
                    check_question=dict(item.check_question) if item.check_question else None,
                    anchor=dict(item.anchor) if item.anchor else None,
                    wait_for_user=item.wait_for_user,
                )
            )
        elif isinstance(item, dict):
            parsed = GuidedStep.from_dict(item)
            if parsed is None:
                logger.warning("Skipping invalid step dict: %r", item)
                continue
            if not parsed.id:
                parsed.id = f"step_{len(normalized) + 1}"
            normalized.append(parsed)
    return normalized


@dataclass
class GuidedTourResult:
    """Outcome summary returned by `GuidedTeachingRunner.run_steps`."""

    completed: bool
    completed_steps: int
    total_steps: int
    interrupted_at: Optional[int] = None
    reason: str = "completed"


def _atomic_write_json(target_path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(target_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(str(tmp_path), str(target))
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def write_tour_state(
    state_file: str | Path,
    *,
    last_completed_step: Optional[int],
    total_steps: int,
    completed: bool,
    interrupted_at: Optional[int],
    reason: str,
) -> None:
    """Atomically write a JSON checkpoint for resuming a guided tour after interruption."""
    next_step = (last_completed_step + 1) if last_completed_step is not None else 0
    payload = {
        "last_completed_step": last_completed_step,
        "next_step": min(next_step, max(0, total_steps)),
        "total_steps": int(total_steps),
        "completed": bool(completed),
        "interrupted_at": interrupted_at,
        "reason": str(reason),
        "updated_at": round(time.time(), 3),
    }
    _atomic_write_json(state_file, payload)


def write_active_tour_context(
    context_file: str | Path,
    *,
    active: bool,
    step_index: Optional[int] = None,
    total_steps: int = 0,
    step_id: str = "",
    badge: str = "",
    label: str = "",
    speech: str = "",
    x: Optional[float] = None,
    y: Optional[float] = None,
    box: Optional[tuple[float, float]] = None,
    paused: bool = False,
    explain_depth: int = 0,
) -> None:
    """Atomically write active guided tour step context JSON for `live_pty.py` / Hold ⌥Space."""
    if not active:
        _atomic_write_json(
            context_file,
            {
                "active": False,
                "updated_at": round(time.time(), 3),
            },
        )
        return
    payload: dict[str, Any] = {
        "active": True,
        "step_index": step_index,
        "total_steps": int(total_steps),
        "step_id": step_id,
        "badge": badge,
        "label": label,
        "speech": speech,
        "x": x,
        "y": y,
        "box": list(box) if box is not None else None,
        "paused": bool(paused),
        "explain_depth": int(explain_depth),
        "updated_at": round(time.time(), 3),
    }
    _atomic_write_json(context_file, payload)


def load_tour_state(state_file: str | Path) -> Optional[dict[str, Any]]:
    """Read a previously written tour checkpoint JSON file, or `None` if absent/invalid."""
    target = Path(state_file).expanduser()
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def get_resume_index(state_file: str | Path) -> int:
    """Return the exact next step index to resume from a checkpoint file (0 if none)."""
    state = load_tour_state(state_file)
    if not state:
        return 0
    last = state.get("last_completed_step")
    if isinstance(last, int) and not isinstance(last, bool) and last >= 0:
        return last + 1
    return 0


def _accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == kwarg or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _filter_supported_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter `kwargs` to those accepted by `fn` (passes all if `fn` accepts `**kwargs`)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


class _MacOSSaySpeaker:
    """Adapter around `MacOSFallbackTTS` matching the guided tour speaker interface."""

    def __init__(self, voice: str = "Lekha", rate: int = 200) -> None:
        self.voice = voice
        self.rate = int(rate)

    def speak(self, text: str, *, cancel_event: Optional[threading.Event] = None) -> bool:
        from perla.tts.macos_fallback import MacOSFallbackTTS

        return MacOSFallbackTTS.speak(
            text,
            voice=self.voice,
            rate=self.rate,
            cancel_event=cancel_event,
        )

    def stop(self) -> None:
        from perla.tts.macos_fallback import MacOSFallbackTTS

        MacOSFallbackTTS.stop()

    def close(self) -> None:
        self.stop()


class GuidedTeachingRunner:
    """Step-by-step live teaching engine synchronizing Pointer + Optional Click + Voice."""

    def __init__(
        self,
        pointer: Optional[PerlaPointerOverlay] = None,
        tts_engine: Any = None,
        playback: Any = None,
        click_fn: Optional[Callable[[float, float], bool]] = None,
        cancel_event: Optional[threading.Event] = None,
        allow_clicks: bool = True,
        *,
        mouse_pos_fn: Optional[Callable[[], Optional[tuple[float, float]]]] = None,
        human_override_px: float = DEFAULT_HUMAN_OVERRIDE_PX,
        mouse_poll_interval_s: float = DEFAULT_MOUSE_POLL_INTERVAL_S,
        state_file: Optional[str | Path] = None,
        on_step_start: Optional[Callable[[int, GuidedStep], None]] = None,
        on_step_complete: Optional[Callable[[int, GuidedStep], None]] = None,
        no_tts_wait_s: float = DEFAULT_NO_TTS_WAIT_S,
        interactive: bool = False,
        pace: str = "auto",
        on_dynamic_explain: Optional[Callable[[int, GuidedStep, int], Optional[str]]] = None,
        on_ask_hook: Optional[Callable[[int, GuidedStep], None]] = None,
        show_ask: bool = False,
        context_file: Optional[str | Path] = None,
        window_bounds_fn: Optional[Callable[[int], Optional[tuple[float, float, float, float]]]] = None,
    ) -> None:
        self._owns_pointer = pointer is None
        self.pointer: PerlaPointerOverlay = pointer if pointer is not None else PerlaPointerOverlay()
        self.tts_engine = tts_engine
        self.playback = playback
        self._click_fn: Callable[[float, float], bool] = (
            click_fn if click_fn is not None else perform_safe_click
        )
        self.cancel_event: threading.Event = (
            cancel_event if cancel_event is not None else threading.Event()
        )
        self.allow_clicks = bool(allow_clicks)
        # Only read physical macOS mouse cursor automatically when using real click_fn on macOS.
        if mouse_pos_fn is not None:
            self._mouse_pos_fn: Optional[Callable[[], Optional[tuple[float, float]]]] = mouse_pos_fn
        elif click_fn is None and sys.platform == "darwin":
            self._mouse_pos_fn = get_mouse_position
        else:
            self._mouse_pos_fn = None
        self.human_override_px = max(1.0, float(human_override_px))
        self._mouse_poll_interval_s = max(0.01, min(0.25, float(mouse_poll_interval_s)))
        self.state_file = Path(state_file).expanduser() if state_file is not None else None
        self.on_step_start = on_step_start
        self.on_step_complete = on_step_complete
        self.no_tts_wait_s = max(0.0, float(no_tts_wait_s))

        # V2 Interactive Visual Tutor options
        self.interactive = bool(interactive)
        self.pace = "manual" if str(pace or "auto").strip().lower() == "manual" else "auto"
        self.on_dynamic_explain = on_dynamic_explain
        self.on_ask_hook = on_ask_hook
        self.context_file = Path(context_file).expanduser() if context_file is not None else None
        self.show_ask = bool(show_ask) or (
            self.interactive and (on_ask_hook is not None or self.context_file is not None)
        )
        if window_bounds_fn is not None:
            self._window_bounds_fn: Optional[
                Callable[[int], Optional[tuple[float, float, float, float]]]
            ] = window_bounds_fn
        elif sys.platform == "darwin":
            self._window_bounds_fn = resolve_window_bounds
        else:
            self._window_bounds_fn = None

        # Dual-cancel + interactive IPC state
        self._speech_cancel_event = threading.Event()
        self._action_queue: "queue.Queue[dict[str, Any]]" = queue.Queue()
        self._step_lock = threading.Lock()
        self._current_step_index: Optional[int] = None
        self._pill_lock = threading.Lock()
        self._pill_bounds: Optional[tuple[float, float, float, float]] = None
        self._pill_hovered: bool = False

        self._last_placed_mouse: Optional[tuple[float, float]] = None
        self._suppress_mouse_override = False
        self._abort_lock = threading.Lock()
        self._abort_reason: Optional[str] = None

    @property
    def aborted_reason(self) -> Optional[str]:
        """Return the recorded abort reason (`'cancelled'`, `'mouse_override'`, or `'user_stopped'`), if any."""
        with self._abort_lock:
            return self._abort_reason

    def _set_abort_reason(self, reason: str) -> None:
        with self._abort_lock:
            if self._abort_reason is None:
                self._abort_reason = reason

    def _clear_abort_reason(self) -> None:
        with self._abort_lock:
            self._abort_reason = None

    def cancel(self) -> None:
        """Request immediate full-tour cancellation and stop active audio playback."""
        self._set_abort_reason("cancelled")
        self._speech_cancel_event.set()
        self.cancel_event.set()
        self._stop_audio_quietly()

    def _stop_audio_quietly(self) -> None:
        if self.playback is not None and hasattr(self.playback, "stop"):
            try:
                self.playback.stop()
            except Exception:
                pass
        if self.tts_engine is not None and hasattr(self.tts_engine, "stop"):
            try:
                self.tts_engine.stop()
            except Exception:
                pass

    def _handle_pointer_event(self, payload: Any) -> None:
        """Receive parsed JSON events/actions from the native interactive pointer overlay."""
        if not isinstance(payload, dict):
            return

        event_type = str(payload.get("event") or "").strip().lower()
        if event_type == "pill_bounds":
            try:
                bx = float(payload["x"])
                by = float(payload["y"])
                bw = float(payload["w"])
                bh = float(payload["h"])
                if all(math.isfinite(v) for v in (bx, by, bw, bh)) and bw > 0.0 and bh > 0.0:
                    with self._pill_lock:
                        self._pill_bounds = (bx, by, bw, bh)
            except (KeyError, TypeError, ValueError):
                pass
            return

        if event_type == "pill_hover":
            with self._pill_lock:
                self._pill_hovered = bool(payload.get("hovered"))
            return

        action = str(payload.get("action") or "").strip().lower()
        if not action:
            return

        if action == "stop":
            self._set_abort_reason("user_stopped")
            self._speech_cancel_event.set()
            self.cancel_event.set()
            self._action_queue.put(dict(payload))
            self._stop_audio_quietly()
            return

        if action in ("next", "prev", "explain", "pause", "resume", "ask", "quiz_answer"):
            raw_step = payload.get("step_index")
            if raw_step is not None and not isinstance(raw_step, bool):
                try:
                    payload_step_idx = int(raw_step)
                except (TypeError, ValueError):
                    payload_step_idx = None
                if payload_step_idx is not None:
                    with self._step_lock:
                        cur_idx = self._current_step_index
                    if cur_idx is not None and payload_step_idx != cur_idx:
                        # Drop stale action immediately BEFORE enqueueing or interrupting audio
                        return
            self._action_queue.put(dict(payload))
            if action != "resume":
                # Per-utterance barge-in ONLY — never sets `self.cancel_event`!
                self._speech_cancel_event.set()
                self._stop_audio_quietly()

    def _is_pill_hovered(self) -> bool:
        with self._pill_lock:
            if self._pill_hovered:
                return True
        getter = getattr(self.pointer, "is_pill_hovered", None)
        if callable(getter):
            try:
                return bool(getter())
            except Exception:
                return False
        return False

    def _get_pill_bounds(self) -> Optional[tuple[float, float, float, float]]:
        with self._pill_lock:
            if self._pill_bounds is not None:
                return self._pill_bounds
        getter = getattr(self.pointer, "get_pill_bounds", None)
        if callable(getter):
            try:
                raw = getter()
                if isinstance(raw, (list, tuple)) and len(raw) == 4:
                    vals = tuple(float(v) for v in raw)
                    if all(math.isfinite(v) for v in vals):
                        return vals  # type: ignore[return-value]
                if isinstance(raw, dict):
                    vals = (float(raw["x"]), float(raw["y"]), float(raw["w"]), float(raw["h"]))
                    if all(math.isfinite(v) for v in vals):
                        return vals
            except Exception:
                return None
        return None

    def _is_point_inside_pill(self, x: float, y: float) -> bool:
        bounds = self._get_pill_bounds()
        if bounds is None:
            return False
        bx, by, bw, bh = bounds
        return (bx <= x <= bx + bw) and (by <= y <= by + bh)

    def _read_mouse_position(self) -> Optional[tuple[float, float]]:
        if self._mouse_pos_fn is None:
            return None
        try:
            current = self._mouse_pos_fn()
        except Exception:
            return None
        if current is None or len(current) != 2:
            return None
        cx, cy = float(current[0]), float(current[1])
        if not (math.isfinite(cx) and math.isfinite(cy)):
            return None
        return (cx, cy)

    def _interruptible_wait(self, seconds: float) -> bool:
        """Wait up to `seconds`; return `True` if cancelled or mouse override triggered."""
        reason = self._check_abort_reason()
        if reason is not None:
            self._set_abort_reason(reason)
            return True
        wait_s = max(0.0, float(seconds))
        if wait_s <= 0.0:
            return False
        if self.interactive or self._mouse_pos_fn is None or self._last_placed_mouse is None:
            if self.cancel_event.wait(wait_s):
                self._set_abort_reason("cancelled")
                return True
            return False

        deadline = time.monotonic() + wait_s
        poll_s = self._mouse_poll_interval_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                reason = self._check_abort_reason()
                if reason is not None:
                    self._set_abort_reason(reason)
                    return True
                return False
            if self.cancel_event.wait(min(poll_s, remaining)):
                self._set_abort_reason("cancelled")
                return True
            if self._is_human_mouse_override():
                self._set_abort_reason("mouse_override")
                return True

    def _interactive_wait_for_glide_or_action(self, seconds: float) -> str:
        """Wait up to `seconds` in interactive mode; wakes immediately on tour cancel or pill action.

        Returns `'elapsed'`, `'tour_cancelled'`, or `'action'`.
        """
        if self.cancel_event.is_set():
            return "tour_cancelled"
        if not self._action_queue.empty() or self._speech_cancel_event.is_set():
            return "action"
        wait_s = max(0.0, float(seconds))
        if wait_s <= 0.0:
            return "elapsed"
        deadline = time.monotonic() + wait_s
        poll_s = 0.02
        while True:
            if self.cancel_event.is_set():
                return "tour_cancelled"
            if not self._action_queue.empty() or self._speech_cancel_event.is_set():
                return "action"
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return "elapsed"
            if self._speech_cancel_event.wait(min(poll_s, remaining)):
                return "tour_cancelled" if self.cancel_event.is_set() else "action"

    def _is_human_mouse_override(self) -> bool:
        """Return True if the user moved the physical mouse > `human_override_px` (non-interactive mode only)."""
        if self.interactive:
            return False
        if self._suppress_mouse_override or self._mouse_pos_fn is None or self._last_placed_mouse is None:
            return False
        if self._is_pill_hovered():
            return False
        current = self._read_mouse_position()
        if current is None:
            return False
        cx, cy = current
        if self._is_point_inside_pill(cx, cy):
            return False
        lx, ly = self._last_placed_mouse
        return math.hypot(cx - lx, cy - ly) > self.human_override_px

    def _check_abort_reason(self) -> Optional[str]:
        existing = self.aborted_reason
        if existing is not None:
            return existing
        if self.cancel_event.is_set():
            return "cancelled"
        if self._is_human_mouse_override():
            return "mouse_override"
        return None

    def _invoke_click(
        self,
        x: float,
        y: float,
        *,
        click_override_event: Optional[threading.Event] = None,
    ) -> bool:
        self._suppress_mouse_override = True
        try:
            kwargs: dict[str, Any] = {}
            if _accepts_kwarg(self._click_fn, "cancel_event"):
                kwargs["cancel_event"] = (
                    self._speech_cancel_event if self.interactive else self.cancel_event
                )
            if _accepts_kwarg(self._click_fn, "override_px"):
                kwargs["override_px"] = self.human_override_px
            if click_override_event is not None and _accepts_kwarg(self._click_fn, "override_event"):
                kwargs["override_event"] = click_override_event
            return bool(self._click_fn(x, y, **kwargs))  # type: ignore[call-arg]
        finally:
            self._suppress_mouse_override = False

    def _play_samples(
        self,
        samples: Any,
        sample_rate: int,
        *,
        step_cancel: threading.Event,
    ) -> bool:
        pb = self.playback
        if pb is None:
            return not (step_cancel.is_set() or self.cancel_event.is_set())
        if hasattr(pb, "play_audio"):
            fn = pb.play_audio
            res = (
                fn(samples, sample_rate, cancel_event=step_cancel)
                if _accepts_kwarg(fn, "cancel_event")
                else fn(samples, sample_rate)
            )
            return False if res is False else (not (step_cancel.is_set() or self.cancel_event.is_set()))
        if hasattr(pb, "play_pcm"):
            fn = pb.play_pcm
            res = (
                fn(samples, sample_rate, cancel_event=step_cancel)
                if _accepts_kwarg(fn, "cancel_event")
                else fn(samples, sample_rate)
            )
            return False if res is False else (not (step_cancel.is_set() or self.cancel_event.is_set()))
        if hasattr(pb, "play"):
            pb.play(samples, sample_rate, blocking=True)
            return not (step_cancel.is_set() or self.cancel_event.is_set())
        return not (step_cancel.is_set() or self.cancel_event.is_set())

    def _dispatch_tts_playback(
        self,
        text: str,
        *,
        step_cancel: threading.Event,
        step_label: str = "",
    ) -> bool:
        """Synthesize and play `text` using `self.tts_engine` + `self.playback`, passing `step_cancel`."""
        tts = self.tts_engine
        pb = self.playback
        try:
            # 1. Streaming TTS + streaming PCM playback (Qwen3 / Edge + AudioPlayback)
            if (
                hasattr(tts, "synthesize_stream")
                and pb is not None
                and hasattr(pb, "play_pcm_stream")
            ):
                synth_stream = tts.synthesize_stream
                chunks = (
                    synth_stream(text, cancel_event=step_cancel)
                    if _accepts_kwarg(synth_stream, "cancel_event")
                    else synth_stream(text)
                )
                play_stream = pb.play_pcm_stream
                res = (
                    play_stream(chunks, cancel_event=step_cancel)
                    if _accepts_kwarg(play_stream, "cancel_event")
                    else play_stream(chunks)
                )
                if step_cancel.is_set() or self.cancel_event.is_set() or res is False:
                    return False
                return True

            # 2. Batch TTS + playback (`play_audio` / `play_pcm` / `play`)
            if hasattr(tts, "synthesize") and pb is not None:
                synth = tts.synthesize
                out = (
                    synth(text, cancel_event=step_cancel)
                    if _accepts_kwarg(synth, "cancel_event")
                    else synth(text)
                )
                if step_cancel.is_set() or self.cancel_event.is_set():
                    return False
                if isinstance(out, tuple) and len(out) >= 2:
                    samples, sr = out[0], int(out[1])
                else:
                    samples, sr = out, 24000
                return self._play_samples(samples, sr, step_cancel=step_cancel)

            # 3. Streaming TTS with non-streaming playback (`play_audio` / `play_pcm` / `play`)
            if hasattr(tts, "synthesize_stream") and pb is not None:
                synth_stream = tts.synthesize_stream
                chunks = (
                    synth_stream(text, cancel_event=step_cancel)
                    if _accepts_kwarg(synth_stream, "cancel_event")
                    else synth_stream(text)
                )
                parts: list[np.ndarray] = []
                sr = 24000
                for item in chunks:
                    if step_cancel.is_set() or self.cancel_event.is_set():
                        return False
                    if isinstance(item, tuple) and len(item) >= 2:
                        arr, sr = np.asarray(item[0], dtype=np.float32), int(item[1])
                    else:
                        arr = np.asarray(item, dtype=np.float32)
                    if arr.size > 0:
                        parts.append(arr.reshape(-1))
                if step_cancel.is_set() or self.cancel_event.is_set():
                    return False
                if parts:
                    combined = parts[0] if len(parts) == 1 else np.concatenate(parts)
                    return self._play_samples(combined, sr, step_cancel=step_cancel)
                return True

            # 4. Direct speaker interface (e.g. macOS `say` adapter)
            if hasattr(tts, "speak"):
                speak_fn = tts.speak
                res = (
                    speak_fn(text, cancel_event=step_cancel)
                    if _accepts_kwarg(speak_fn, "cancel_event")
                    else speak_fn(text)
                )
                if step_cancel.is_set() or self.cancel_event.is_set() or res is False:
                    return False
                return True
        except Exception as exc:
            logger.warning("Guided tour speech failed on step (%s): %s", step_label or "step", exc)
            return not (step_cancel.is_set() or self.cancel_event.is_set())

        return not (step_cancel.is_set() or self.cancel_event.is_set())

    def _speak_step(self, step: GuidedStep) -> bool:
        """Speak `step.speech` synchronously with barge-in cancel & live mouse-override monitoring.

        Used in non-interactive mode. Returns `True` if finished cleanly, `False` if cancelled or
        interrupted by mouse override.
        """
        abort_reason = self._check_abort_reason()
        if abort_reason is not None:
            self._set_abort_reason(abort_reason)
            return False

        if self.tts_engine is None:
            return not self._interruptible_wait(self.no_tts_wait_s)

        text = (step.speech or "").strip()
        if not text:
            return self._check_abort_reason() is None

        # When mouse monitoring is active, run a lightweight daemon monitor (~50ms poll)
        # that immediately trips `step_cancel` and halts playback mid-sentence on >40px movement.
        use_mouse_monitor = (
            not self.interactive
            and self._mouse_pos_fn is not None
            and self._last_placed_mouse is not None
        )
        step_cancel: threading.Event = threading.Event() if use_mouse_monitor else self.cancel_event
        monitor_stop: Optional[threading.Event] = None
        monitor_thread: Optional[threading.Thread] = None

        if use_mouse_monitor:
            monitor_stop = threading.Event()

            def _monitor_loop() -> None:
                assert monitor_stop is not None
                while not monitor_stop.is_set():
                    if self.cancel_event.is_set():
                        self._set_abort_reason("cancelled")
                        step_cancel.set()
                        self._stop_audio_quietly()
                        return
                    if self._is_human_mouse_override():
                        self._set_abort_reason("mouse_override")
                        step_cancel.set()
                        self._stop_audio_quietly()
                        return
                    monitor_stop.wait(self._mouse_poll_interval_s)

            monitor_thread = threading.Thread(
                target=_monitor_loop,
                name="perla-guided-mouse-monitor",
                daemon=True,
            )
            monitor_thread.start()

        try:
            ok = self._dispatch_tts_playback(text, step_cancel=step_cancel, step_label=step.label)
            if not ok:
                return False
            return self._check_abort_reason() is None
        finally:
            if monitor_stop is not None:
                monitor_stop.set()
            if monitor_thread is not None:
                monitor_thread.join(timeout=0.5)

    def _speak_text_interactive(self, text: str, *, step_label: str = "") -> str:
        """Speak `text` in interactive mode with dual-cancel (`cancel_event` vs `_speech_cancel_event`).

        Returns `'completed'`, `'speech_barged'`, or `'tour_cancelled'`.
        """
        if self.cancel_event.is_set():
            return "tour_cancelled"
        if self._speech_cancel_event.is_set() or not self._action_queue.empty():
            return "speech_barged"

        if self.tts_engine is None:
            wait_res = self._interactive_wait_for_glide_or_action(self.no_tts_wait_s)
            if wait_res == "tour_cancelled":
                return "tour_cancelled"
            if wait_res == "action":
                return "speech_barged"
            return "completed"

        cleaned = (text or "").strip()
        if not cleaned:
            return "completed"

        # Bridge external `self.cancel_event` (e.g. SIGINT) to `_speech_cancel_event` promptly
        watcher_stop = threading.Event()

        def _forward_tour_cancel() -> None:
            while not watcher_stop.is_set():
                if self.cancel_event.is_set():
                    self._speech_cancel_event.set()
                    self._stop_audio_quietly()
                    return
                watcher_stop.wait(0.02)

        watcher = threading.Thread(
            target=_forward_tour_cancel,
            name="perla-guided-cancel-bridge",
            daemon=True,
        )
        watcher.start()
        try:
            ok = self._dispatch_tts_playback(
                cleaned,
                step_cancel=self._speech_cancel_event,
                step_label=step_label,
            )
            if self.cancel_event.is_set():
                return "tour_cancelled"
            if self._speech_cancel_event.is_set() or not ok:
                return "speech_barged"
            return "completed"
        finally:
            watcher_stop.set()
            watcher.join(timeout=0.3)

    def _compute_explain_btn_title(self, step: GuidedStep, depth: int) -> str:
        max_depth = len(step.explain_layers)
        has_more = (depth < max_depth) or (self.on_dynamic_explain is not None)
        if depth <= 0:
            return "Explain"
        return "Aur Deep" if has_more else "Explained ✓"

    def _point_interactive(
        self,
        step: GuidedStep,
        *,
        idx: int,
        total_steps: int,
        live_x: float,
        live_y: float,
        live_box: Optional[tuple[float, float]],
        speaking: bool,
        paused: bool,
        depth: int,
        label: str,
        auto_advance_s: float,
        quiz: Optional[dict[str, Any]],
    ) -> None:
        v2_kwargs: dict[str, Any] = {
            "label": label,
            "badge": step.badge,
            "duration": 0.0,
            "style": step.style,
            "glide": step.glide,
            "interactive": True,
            "step_id": step.id,
            "step_index": idx,
            "total_steps": total_steps,
            "box": list(live_box) if live_box is not None else None,
            "dim_backdrop": step.dim_backdrop,
            "speaking": speaking,
            "paused": paused,
            "explain_depth": depth,
            "max_explain_depth": len(step.explain_layers),
            "explain_btn_title": self._compute_explain_btn_title(step, depth),
            "allow_dynamic_explain": self.on_dynamic_explain is not None,
            "has_prev": idx > 0,
            "has_next": idx < (total_steps - 1),
            "auto_advance_s": round(max(0.0, float(auto_advance_s)), 3),
            "show_ask": self.show_ask,
            "quiz": quiz,
        }
        filtered = _filter_supported_kwargs(self.pointer.point, v2_kwargs)
        self.pointer.point(live_x, live_y, **filtered)

    def _update_pill_interactive(
        self,
        step: GuidedStep,
        *,
        idx: int,
        total_steps: int,
        speaking: bool,
        paused: bool,
        depth: int,
        label: str,
        auto_advance_s: float,
        quiz: Optional[dict[str, Any]],
        explain_btn_title_override: Optional[str] = None,
    ) -> None:
        update_fn = getattr(self.pointer, "update_pill", None)
        if not callable(update_fn):
            return
        title = (
            explain_btn_title_override
            if explain_btn_title_override is not None
            else self._compute_explain_btn_title(step, depth)
        )
        pill_kwargs: dict[str, Any] = {
            "step_id": step.id,
            "step_index": idx,
            "badge": step.badge,
            "label": label,
            "speaking": speaking,
            "paused": paused,
            "explain_depth": depth,
            "max_explain_depth": len(step.explain_layers),
            "explain_btn_title": title,
            "allow_dynamic_explain": self.on_dynamic_explain is not None,
            "has_prev": idx > 0,
            "has_next": idx < (total_steps - 1),
            "auto_advance_s": round(max(0.0, float(auto_advance_s)), 3),
            "show_ask": self.show_ask,
            "quiz": quiz,
        }
        filtered = _filter_supported_kwargs(update_fn, pill_kwargs)
        try:
            update_fn(**filtered)
        except Exception as exc:
            logger.debug("pointer.update_pill failed: %s", exc)

    def _save_state(
        self,
        *,
        last_completed_step: Optional[int],
        total_steps: int,
        completed: bool,
        interrupted_at: Optional[int],
        reason: str,
    ) -> None:
        if self.state_file is None:
            return
        try:
            write_tour_state(
                self.state_file,
                last_completed_step=last_completed_step,
                total_steps=total_steps,
                completed=completed,
                interrupted_at=interrupted_at,
                reason=reason,
            )
        except Exception as exc:
            logger.warning("Failed to write guided tour checkpoint %s: %s", self.state_file, exc)

    def _save_context(
        self,
        *,
        active: bool,
        step: Optional[GuidedStep] = None,
        step_index: Optional[int] = None,
        total_steps: int = 0,
        live_x: Optional[float] = None,
        live_y: Optional[float] = None,
        live_box: Optional[tuple[float, float]] = None,
        paused: bool = False,
        explain_depth: int = 0,
        label: Optional[str] = None,
    ) -> None:
        if self.context_file is None:
            return
        try:
            if not active or step is None:
                write_active_tour_context(self.context_file, active=False)
            else:
                write_active_tour_context(
                    self.context_file,
                    active=True,
                    step_index=step_index,
                    total_steps=total_steps,
                    step_id=step.id,
                    badge=step.badge,
                    label=step.label if label is None else label,
                    speech=step.speech,
                    x=step.x if live_x is None else live_x,
                    y=step.y if live_y is None else live_y,
                    box=step.box if live_box is None else live_box,
                    paused=paused,
                    explain_depth=explain_depth,
                )
        except Exception as exc:
            logger.warning("Failed to write active tour context %s: %s", self.context_file, exc)

    def _drain_action_queue(self) -> None:
        while True:
            try:
                self._action_queue.get_nowait()
            except queue.Empty:
                return

    def _drain_stale_actions(self, current_idx: int) -> None:
        """Drop any queued non-stop actions whose `step_index` does not match `current_idx`."""
        kept: list[dict[str, Any]] = []
        while True:
            try:
                item = self._action_queue.get_nowait()
            except queue.Empty:
                break
            act = str(item.get("action") or "").strip().lower()
            raw_step = item.get("step_index")
            if act == "stop" or raw_step is None or isinstance(raw_step, bool):
                kept.append(item)
                continue
            try:
                if int(raw_step) == current_idx:
                    kept.append(item)
            except (TypeError, ValueError):
                kept.append(item)
        for item in kept:
            self._action_queue.put(item)

    def _run_steps_interactive(
        self,
        normalized: list[GuidedStep],
        *,
        start: int,
    ) -> GuidedTourResult:
        """Interactive Tier 1 + Tier 2 state machine with dual-cancel, Explain layers, Quiz & Ask."""
        total_steps = len(normalized)
        completed_indices: set[int] = set(range(start))
        last_completed_step: Optional[int] = (start - 1) if start > 0 else None
        self._clear_abort_reason()
        self._speech_cancel_event.clear()
        self._drain_action_queue()
        with self._pill_lock:
            self._pill_bounds = None
            self._pill_hovered = False

        set_cb = getattr(self.pointer, "set_event_callback", None)
        registered_cb = False
        if callable(set_cb):
            try:
                set_cb(self._handle_pointer_event)
                registered_cb = True
            except Exception as exc:
                logger.debug("pointer.set_event_callback failed: %s", exc)

        result: Optional[GuidedTourResult] = None
        idx = start

        try:
            while 0 <= idx < total_steps:
                if self.cancel_event.is_set():
                    reason = self.aborted_reason or "cancelled"
                    self._set_abort_reason(reason)
                    result = GuidedTourResult(
                        completed=False,
                        completed_steps=len(completed_indices),
                        total_steps=total_steps,
                        interrupted_at=idx,
                        reason=reason,
                    )
                    return result

                step = normalized[idx]
                live_x, live_y, live_box = resolve_step_coordinates(step, self._window_bounds_fn)

                with self._step_lock:
                    self._current_step_index = idx
                self._drain_stale_actions(idx)

                depth = 0
                paused = False
                current_label = step.label
                quiz_state: Optional[dict[str, Any]] = (
                    dict(step.check_question) if step.check_question is not None else None
                )
                quiz_answered = False
                step_completed_notified = False
                if self._action_queue.empty():
                    self._speech_cancel_event.clear()

                def _mark_step_completed() -> None:
                    nonlocal last_completed_step, step_completed_notified
                    completed_indices.add(idx)
                    if last_completed_step is None or idx > last_completed_step:
                        last_completed_step = idx
                    self._save_state(
                        last_completed_step=last_completed_step,
                        total_steps=total_steps,
                        completed=(len(completed_indices) >= total_steps),
                        interrupted_at=None,
                        reason="in_progress" if len(completed_indices) < total_steps else "completed",
                    )
                    if not step_completed_notified:
                        step_completed_notified = True
                        if self.on_step_complete is not None:
                            try:
                                self.on_step_complete(idx, step)
                            except Exception:
                                pass

                if self.on_step_start is not None:
                    try:
                        self.on_step_start(idx, step)
                    except Exception:
                        pass

                self._save_context(
                    active=True,
                    step=step,
                    step_index=idx,
                    total_steps=total_steps,
                    live_x=live_x,
                    live_y=live_y,
                    live_box=live_box,
                    paused=False,
                    explain_depth=0,
                    label=current_label,
                )

                # Show interactive persistent pill (duration=0.0 -> stays open until hidden)
                self._point_interactive(
                    step,
                    idx=idx,
                    total_steps=total_steps,
                    live_x=live_x,
                    live_y=live_y,
                    live_box=live_box,
                    speaking=bool(step.speech or self.tts_engine is None),
                    paused=False,
                    depth=0,
                    label=current_label,
                    auto_advance_s=0.0,
                    quiz=quiz_state,
                )

                # Wait for pointer glide (interruptible by cancel or interactive click)
                glide_res = self._interactive_wait_for_glide_or_action(min(step.glide, MAX_GLIDE_WAIT_S))
                if glide_res == "tour_cancelled":
                    reason = self.aborted_reason or "cancelled"
                    self._set_abort_reason(reason)
                    result = GuidedTourResult(
                        completed=False,
                        completed_steps=len(completed_indices),
                        total_steps=total_steps,
                        interrupted_at=idx,
                        reason=reason,
                    )
                    return result

                # Optional real left-click before narrating (unless already interrupted by an action)
                if glide_res == "elapsed" and step.click and self.allow_clicks:
                    clicked = self._invoke_click(live_x, live_y)
                    if clicked:
                        pos = self._read_mouse_position()
                        self._last_placed_mouse = pos if pos is not None else (live_x, live_y)
                    if self.cancel_event.is_set():
                        reason = self.aborted_reason or "cancelled"
                        self._set_abort_reason(reason)
                        result = GuidedTourResult(
                            completed=False,
                            completed_steps=len(completed_indices),
                            total_steps=total_steps,
                            interrupted_at=idx,
                            reason=reason,
                        )
                        return result
                    if clicked and step.wait_after_click > 0.0:
                        click_wait = self._interactive_wait_for_glide_or_action(step.wait_after_click)
                        if click_wait == "tour_cancelled":
                            reason = self.aborted_reason or "cancelled"
                            self._set_abort_reason(reason)
                            result = GuidedTourResult(
                                completed=False,
                                completed_steps=len(completed_indices),
                                total_steps=total_steps,
                                interrupted_at=idx,
                                reason=reason,
                            )
                            return result

                # Initial narration (if no pill action already queued during glide/click)
                if self._action_queue.empty() and not self._speech_cancel_event.is_set():
                    speak_res = self._speak_text_interactive(step.speech, step_label=step.label)
                    if speak_res == "tour_cancelled":
                        reason = self.aborted_reason or "cancelled"
                        self._set_abort_reason(reason)
                        result = GuidedTourResult(
                            completed=False,
                            completed_steps=len(completed_indices),
                            total_steps=total_steps,
                            interrupted_at=idx,
                            reason=reason,
                        )
                        return result
                    if speak_res == "completed":
                        _mark_step_completed()

                # Interactive post-narration & action loop for step `idx`
                next_idx: Optional[int] = None
                while next_idx is None:
                    if self.cancel_event.is_set():
                        reason = self.aborted_reason or "cancelled"
                        self._set_abort_reason(reason)
                        result = GuidedTourResult(
                            completed=False,
                            completed_steps=len(completed_indices),
                            total_steps=total_steps,
                            interrupted_at=idx,
                            reason=reason,
                        )
                        return result

                    action_payload: Optional[dict[str, Any]] = None
                    try:
                        action_payload = self._action_queue.get_nowait()
                    except queue.Empty:
                        action_payload = None

                    if action_payload is None:
                        has_unanswered_quiz = quiz_state is not None and not quiz_answered
                        can_auto_advance = (
                            not paused
                            and self.pace == "auto"
                            and not step.wait_for_user
                            and not has_unanswered_quiz
                        )
                        auto_s = step.pause_after if can_auto_advance else 0.0
                        self._update_pill_interactive(
                            step,
                            idx=idx,
                            total_steps=total_steps,
                            speaking=False,
                            paused=paused,
                            depth=depth,
                            label=current_label,
                            auto_advance_s=auto_s,
                            quiz=quiz_state,
                        )
                        self._save_context(
                            active=True,
                            step=step,
                            step_index=idx,
                            total_steps=total_steps,
                            live_x=live_x,
                            live_y=live_y,
                            live_box=live_box,
                            paused=paused,
                            explain_depth=depth,
                            label=current_label,
                        )

                        if can_auto_advance:
                            # Hover-paused auto-advance countdown
                            target_s = max(0.0, float(step.pause_after))
                            elapsed_s = 0.0
                            poll_s = 0.025
                            last_tick = time.monotonic()
                            while elapsed_s < target_s or self._is_pill_hovered():
                                if self.cancel_event.is_set():
                                    break
                                rem = max(0.005, target_s - elapsed_s) if elapsed_s < target_s else poll_s
                                try:
                                    action_payload = self._action_queue.get(timeout=min(poll_s, rem))
                                    break
                                except queue.Empty:
                                    now = time.monotonic()
                                    dt = max(0.0, now - last_tick)
                                    last_tick = now
                                    if not self._is_pill_hovered():
                                        elapsed_s += dt
                            if self.cancel_event.is_set():
                                continue
                            if action_payload is None:
                                _mark_step_completed()
                                next_idx = idx + 1
                                break
                        else:
                            # Manual pace / paused / wait_for_user / quiz pending: wait for an action
                            while action_payload is None and not self.cancel_event.is_set():
                                try:
                                    action_payload = self._action_queue.get(timeout=0.05)
                                except queue.Empty:
                                    continue
                            if self.cancel_event.is_set():
                                continue

                    assert action_payload is not None
                    act = str(action_payload.get("action") or "").strip().lower()
                    act_step = action_payload.get("step_index")
                    if (
                        act != "stop"
                        and act_step is not None
                        and not isinstance(act_step, bool)
                    ):
                        try:
                            if int(act_step) != idx:
                                # Ignore stale action from a previous step
                                continue
                        except (TypeError, ValueError):
                            pass

                    if act == "stop":
                        self._set_abort_reason("user_stopped")
                        self.cancel_event.set()
                        result = GuidedTourResult(
                            completed=False,
                            completed_steps=len(completed_indices),
                            total_steps=total_steps,
                            interrupted_at=idx,
                            reason="user_stopped",
                        )
                        return result

                    if act == "next":
                        _mark_step_completed()
                        next_idx = idx + 1
                        break

                    if act == "prev":
                        next_idx = max(0, idx - 1)
                        break

                    if act == "pause":
                        paused = True
                        self._speech_cancel_event.clear()
                        self._update_pill_interactive(
                            step,
                            idx=idx,
                            total_steps=total_steps,
                            speaking=False,
                            paused=True,
                            depth=depth,
                            label=current_label,
                            auto_advance_s=0.0,
                            quiz=quiz_state,
                        )
                        self._save_context(
                            active=True,
                            step=step,
                            step_index=idx,
                            total_steps=total_steps,
                            live_x=live_x,
                            live_y=live_y,
                            live_box=live_box,
                            paused=True,
                            explain_depth=depth,
                            label=current_label,
                        )
                        continue

                    if act == "resume":
                        paused = False
                        if current_label == ASK_LISTENING_LABEL:
                            current_label = step.label
                        self._speech_cancel_event.clear()
                        self._save_context(
                            active=True,
                            step=step,
                            step_index=idx,
                            total_steps=total_steps,
                            live_x=live_x,
                            live_y=live_y,
                            live_box=live_box,
                            paused=False,
                            explain_depth=depth,
                            label=current_label,
                        )
                        continue

                    if act == "ask":
                        paused = True
                        current_label = ASK_LISTENING_LABEL
                        self._speech_cancel_event.clear()
                        self._save_context(
                            active=True,
                            step=step,
                            step_index=idx,
                            total_steps=total_steps,
                            live_x=live_x,
                            live_y=live_y,
                            live_box=live_box,
                            paused=True,
                            explain_depth=depth,
                            label=current_label,
                        )
                        self._update_pill_interactive(
                            step,
                            idx=idx,
                            total_steps=total_steps,
                            speaking=False,
                            paused=True,
                            depth=depth,
                            label=current_label,
                            auto_advance_s=0.0,
                            quiz=quiz_state,
                        )
                        if self.on_ask_hook is not None:
                            try:
                                self.on_ask_hook(idx, step)
                            except Exception as exc:
                                logger.warning("on_ask_hook failed on step %d: %s", idx, exc)
                        continue

                    if act == "explain":
                        next_depth = depth + 1
                        explain_text = ""
                        if next_depth <= len(step.explain_layers):
                            explain_text = step.explain_layers[next_depth - 1]
                        elif self.on_dynamic_explain is not None:
                            try:
                                dyn = self.on_dynamic_explain(idx, step, next_depth)
                                explain_text = _sanitize_text(dyn, MAX_SPEECH_CHARS) if dyn else ""
                            except Exception as exc:
                                logger.warning("on_dynamic_explain failed: %s", exc)
                                explain_text = ""

                        if explain_text:
                            depth = next_depth
                            if 0 <= (depth - 1) < len(step.explain_labels) and step.explain_labels[depth - 1]:
                                current_label = step.explain_labels[depth - 1]
                            paused = False
                            self._save_context(
                                active=True,
                                step=step,
                                step_index=idx,
                                total_steps=total_steps,
                                live_x=live_x,
                                live_y=live_y,
                                live_box=live_box,
                                paused=False,
                                explain_depth=depth,
                                label=current_label,
                            )
                            self._update_pill_interactive(
                                step,
                                idx=idx,
                                total_steps=total_steps,
                                speaking=True,
                                paused=False,
                                depth=depth,
                                label=current_label,
                                auto_advance_s=0.0,
                                quiz=quiz_state,
                            )
                            if self._action_queue.empty():
                                self._speech_cancel_event.clear()
                                exp_res = self._speak_text_interactive(
                                    explain_text,
                                    step_label=current_label or step.label,
                                )
                                if exp_res == "tour_cancelled":
                                    reason = self.aborted_reason or "cancelled"
                                    self._set_abort_reason(reason)
                                    result = GuidedTourResult(
                                        completed=False,
                                        completed_steps=len(completed_indices),
                                        total_steps=total_steps,
                                        interrupted_at=idx,
                                        reason=reason,
                                    )
                                    return result
                                self._update_pill_interactive(
                                    step,
                                    idx=idx,
                                    total_steps=total_steps,
                                    speaking=False,
                                    paused=paused,
                                    depth=depth,
                                    label=current_label,
                                    auto_advance_s=0.0,
                                    quiz=quiz_state,
                                )
                        else:
                            self._speech_cancel_event.clear()
                            self._update_pill_interactive(
                                step,
                                idx=idx,
                                total_steps=total_steps,
                                speaking=False,
                                paused=paused,
                                depth=depth,
                                label=current_label,
                                auto_advance_s=0.0,
                                quiz=quiz_state,
                                explain_btn_title_override="Explained ✓",
                            )
                        continue

                    if act == "quiz_answer":
                        if quiz_state is not None:
                            choice = action_payload.get("choice_index")
                            options = quiz_state.get("options") or []
                            if (
                                isinstance(choice, int)
                                and not isinstance(choice, bool)
                                and 0 <= choice < len(options)
                            ):
                                paused = False
                                is_correct = choice == int(quiz_state["correct_index"])
                                fb_text = (
                                    quiz_state["feedback_correct"]
                                    if is_correct
                                    else quiz_state["feedback_wrong"]
                                )
                                quiz_answered = True
                                quiz_state = {
                                    **quiz_state,
                                    "feedback": {
                                        "selected": choice,
                                        "correct": is_correct,
                                        "text": fb_text,
                                    },
                                }
                                self._update_pill_interactive(
                                    step,
                                    idx=idx,
                                    total_steps=total_steps,
                                    speaking=bool(fb_text),
                                    paused=paused,
                                    depth=depth,
                                    label=current_label,
                                    auto_advance_s=0.0,
                                    quiz=quiz_state,
                                )
                                if fb_text and self._action_queue.empty():
                                    self._speech_cancel_event.clear()
                                    fb_res = self._speak_text_interactive(
                                        fb_text,
                                        step_label=current_label or step.label,
                                    )
                                    if fb_res == "tour_cancelled":
                                        reason = self.aborted_reason or "cancelled"
                                        self._set_abort_reason(reason)
                                        result = GuidedTourResult(
                                            completed=False,
                                            completed_steps=len(completed_indices),
                                            total_steps=total_steps,
                                            interrupted_at=idx,
                                            reason=reason,
                                        )
                                        return result
                                self._update_pill_interactive(
                                    step,
                                    idx=idx,
                                    total_steps=total_steps,
                                    speaking=False,
                                    paused=paused,
                                    depth=depth,
                                    label=current_label,
                                    auto_advance_s=0.0,
                                    quiz=quiz_state,
                                )
                        continue

                idx = next_idx if next_idx is not None else (idx + 1)

            result = GuidedTourResult(
                completed=True,
                completed_steps=len(completed_indices),
                total_steps=total_steps,
                interrupted_at=None,
                reason="completed",
            )
            return result
        finally:
            with self._step_lock:
                self._current_step_index = None
            if registered_cb and callable(set_cb):
                try:
                    set_cb(None)
                except Exception:
                    pass
            self._save_context(active=False)
            if result is None or not result.completed:
                self._stop_audio_quietly()
            try:
                self.pointer.hide()
            except Exception:
                pass
            if result is not None:
                self._save_state(
                    last_completed_step=last_completed_step,
                    total_steps=total_steps,
                    completed=result.completed,
                    interrupted_at=result.interrupted_at,
                    reason=result.reason,
                )

    def run_steps(
        self,
        steps: Sequence[GuidedStep | dict[str, Any]],
        *,
        start_index: int = 0,
    ) -> GuidedTourResult:
        """Execute a synchronized guided teaching tour from `start_index`."""
        normalized = normalize_guided_steps(steps)
        total_steps = len(normalized)
        if total_steps == 0:
            result = GuidedTourResult(
                completed=False,
                completed_steps=0,
                total_steps=0,
                interrupted_at=None,
                reason="no_valid_steps",
            )
            self._save_state(
                last_completed_step=None,
                total_steps=0,
                completed=False,
                interrupted_at=None,
                reason=result.reason,
            )
            return result

        start = max(0, int(start_index))
        if start >= total_steps:
            result = GuidedTourResult(
                completed=True,
                completed_steps=total_steps,
                total_steps=total_steps,
                interrupted_at=None,
                reason="already_completed",
            )
            self._save_state(
                last_completed_step=total_steps - 1,
                total_steps=total_steps,
                completed=True,
                interrupted_at=None,
                reason=result.reason,
            )
            return result

        if self.interactive:
            return self._run_steps_interactive(normalized, start=start)

        completed_steps = start
        last_completed_step: Optional[int] = (start - 1) if start > 0 else None
        self._clear_abort_reason()
        self._last_placed_mouse = self._read_mouse_position()
        result: Optional[GuidedTourResult] = None

        try:
            for idx in range(start, total_steps):
                step = normalized[idx]
                live_x, live_y, live_box = resolve_step_coordinates(step, self._window_bounds_fn)

                # 1. Check cancellation or human mouse override before starting step
                abort_reason = self._check_abort_reason()
                if abort_reason is not None:
                    self._set_abort_reason(abort_reason)
                    result = GuidedTourResult(
                        completed=False,
                        completed_steps=completed_steps,
                        total_steps=total_steps,
                        interrupted_at=idx,
                        reason=abort_reason,
                    )
                    return result

                if self.on_step_start is not None:
                    try:
                        self.on_step_start(idx, step)
                    except Exception:
                        pass

                self._save_context(
                    active=True,
                    step=step,
                    step_index=idx,
                    total_steps=total_steps,
                    live_x=live_x,
                    live_y=live_y,
                    live_box=live_box,
                    paused=False,
                    explain_depth=0,
                )

                # 2. Show persistent glowing Perla Pointer throughout the entire narration
                self.pointer.point(
                    live_x,
                    live_y,
                    label=step.label,
                    badge=step.badge,
                    duration=STEP_POINTER_DURATION_S,
                    style=step.style,
                    glide=step.glide,
                )

                # 3. Wait for pointer glide animation to land on target
                glide_wait = min(step.glide, MAX_GLIDE_WAIT_S)
                if self._interruptible_wait(glide_wait):
                    reason = self._check_abort_reason() or "cancelled"
                    self._set_abort_reason(reason)
                    result = GuidedTourResult(
                        completed=False,
                        completed_steps=completed_steps,
                        total_steps=total_steps,
                        interrupted_at=idx,
                        reason=reason,
                    )
                    return result

                # 4. Optional real left-click before narrating the new screen state
                if step.click and self.allow_clicks:
                    abort_reason = self._check_abort_reason()
                    if abort_reason is not None:
                        self._set_abort_reason(abort_reason)
                        result = GuidedTourResult(
                            completed=False,
                            completed_steps=completed_steps,
                            total_steps=total_steps,
                            interrupted_at=idx,
                            reason=abort_reason,
                        )
                        return result

                    click_override = threading.Event()
                    clicked = self._invoke_click(live_x, live_y, click_override_event=click_override)
                    if clicked:
                        pos = self._read_mouse_position()
                        self._last_placed_mouse = pos if pos is not None else (live_x, live_y)
                    elif not self.cancel_event.is_set() and (
                        click_override.is_set() or self._is_human_mouse_override()
                    ):
                        self._set_abort_reason("mouse_override")
                        result = GuidedTourResult(
                            completed=False,
                            completed_steps=completed_steps,
                            total_steps=total_steps,
                            interrupted_at=idx,
                            reason="mouse_override",
                        )
                        return result

                    if self.cancel_event.is_set():
                        self._set_abort_reason("cancelled")
                        result = GuidedTourResult(
                            completed=False,
                            completed_steps=completed_steps,
                            total_steps=total_steps,
                            interrupted_at=idx,
                            reason=self.aborted_reason or "cancelled",
                        )
                        return result

                    if step.wait_after_click > 0.0 and self._interruptible_wait(step.wait_after_click):
                        reason = self._check_abort_reason() or "cancelled"
                        self._set_abort_reason(reason)
                        result = GuidedTourResult(
                            completed=False,
                            completed_steps=completed_steps,
                            total_steps=total_steps,
                            interrupted_at=idx,
                            reason=reason,
                        )
                        return result

                # 5. Speak synchronized narration (blocks until finished, barge-in cancel, or mouse override)
                if not self._speak_step(step):
                    reason = self._check_abort_reason() or "cancelled"
                    self._set_abort_reason(reason)
                    result = GuidedTourResult(
                        completed=False,
                        completed_steps=completed_steps,
                        total_steps=total_steps,
                        interrupted_at=idx,
                        reason=reason,
                    )
                    return result

                # Step has fully pointed, optionally clicked, and spoken -> checkpoint progress
                completed_steps = idx + 1
                last_completed_step = idx
                self._save_state(
                    last_completed_step=last_completed_step,
                    total_steps=total_steps,
                    completed=(completed_steps >= total_steps),
                    interrupted_at=None,
                    reason="in_progress" if completed_steps < total_steps else "completed",
                )
                if self.on_step_complete is not None:
                    try:
                        self.on_step_complete(idx, step)
                    except Exception:
                        pass

                # 6. Natural breath pause before gliding to next step
                if step.pause_after > 0.0 and self._interruptible_wait(step.pause_after):
                    if idx + 1 < total_steps:
                        reason = self._check_abort_reason() or "cancelled"
                        self._set_abort_reason(reason)
                        result = GuidedTourResult(
                            completed=False,
                            completed_steps=completed_steps,
                            total_steps=total_steps,
                            interrupted_at=idx + 1,
                            reason=reason,
                        )
                        return result

            result = GuidedTourResult(
                completed=True,
                completed_steps=completed_steps,
                total_steps=total_steps,
                interrupted_at=None,
                reason="completed",
            )
            return result
        finally:
            self._save_context(active=False)
            if result is None or not result.completed:
                self._stop_audio_quietly()
            try:
                self.pointer.hide()
            except Exception:
                pass
            if result is not None:
                self._save_state(
                    last_completed_step=last_completed_step,
                    total_steps=total_steps,
                    completed=result.completed,
                    interrupted_at=result.interrupted_at,
                    reason=result.reason,
                )

    def close(self) -> None:
        """Stop owned pointer overlay (if created internally)."""
        if self._owns_pointer:
            try:
                self.pointer.stop()
            except Exception:
                pass

    def __enter__(self) -> GuidedTeachingRunner:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _seed_voice_overrides_from_secrets() -> None:
    """Seed TTS overrides from `~/.perla/secrets.env` matching `live_pty.py`."""
    try:
        from perla.live_pty import _load_voice_overrides_from_secrets_env

        _load_voice_overrides_from_secrets_env()
        return
    except Exception:
        pass
    try:
        from perla.brain.providers import load_secrets_env

        secrets = load_secrets_env()
        for key in _TTS_SECRETS_FALLBACK_KEYS:
            val = (secrets.get(key) or "").strip()
            if val:
                os.environ.setdefault(key, val)
    except Exception:
        pass


def create_tts_and_playback(
    mode: str = "auto",
    *,
    config_path: Optional[str | Path] = None,
) -> tuple[Any, Any]:
    """Instantiate `(tts_engine, playback)` for guided teaching CLI mode.

    Modes:
      - `none`: `(None, None)`
      - `say`: macOS built-in `say` fallback
      - `edge`: `EdgeTTSEngine` + `AudioPlayback`
      - `qwen3`: `Qwen3TTSEngine` + `AudioPlayback`
      - `auto`: reads `~/.perla/secrets.env` + `config.yaml` -> `Qwen3TTSEngine` if configured,
        falling back cleanly to `EdgeTTSEngine` -> macOS `say`.
    """
    choice = (mode or "auto").strip().lower()
    if choice == "none":
        return None, None

    _seed_voice_overrides_from_secrets()
    cfg_file = Path(config_path) if config_path is not None else resolve_default_config_path()
    cfg = load_config(cfg_file)

    if choice == "say":
        if sys.platform == "darwin":
            return _MacOSSaySpeaker(voice=cfg.tts.macos_voice, rate=cfg.tts.macos_rate), None
        return None, None

    from perla.audio.playback import AudioPlayback

    def _try_qwen3() -> Optional[tuple[Any, Any]]:
        try:
            from perla.tts.qwen3_tts import Qwen3TTSEngine

            engine = Qwen3TTSEngine(
                model=cfg.tts.qwen3_model,
                voice=cfg.tts.qwen3_voice,
                instruct=cfg.tts.qwen3_instruct,
                lang_code=cfg.tts.qwen3_lang,
                idle_unload_seconds=cfg.tts.qwen3_idle_unload_seconds,
                streaming_interval=cfg.tts.qwen3_streaming_interval,
                dual_script_hinglish=cfg.tts.qwen3_dual_script_hinglish,
                temperature=cfg.tts.qwen3_temperature,
                top_p=cfg.tts.qwen3_top_p,
                repetition_penalty=cfg.tts.qwen3_repetition_penalty,
            )
            if engine.load():
                return engine, AudioPlayback()
        except Exception as exc:
            logger.warning("Qwen3-TTS unavailable for guided tour: %s", exc)
        return None

    def _try_edge() -> Optional[tuple[Any, Any]]:
        try:
            from perla.tts.edge_tts_engine import EdgeTTSEngine

            engine = EdgeTTSEngine(
                voice=cfg.tts.edge_voice,
                rate=cfg.tts.edge_rate,
            )
            engine.load()
            return engine, AudioPlayback()
        except Exception as exc:
            logger.warning("Edge TTS unavailable for guided tour: %s", exc)
        return None

    if choice == "qwen3":
        pair = _try_qwen3()
        if pair is not None:
            return pair
        return None, None

    if choice == "edge":
        pair = _try_edge()
        if pair is not None:
            return pair
        return None, None

    # choice == "auto"
    active_engine = (cfg.tts.engine or "edge").strip().lower()
    if active_engine == "qwen3":
        pair = _try_qwen3()
        if pair is not None:
            return pair

    pair = _try_edge()
    if pair is not None:
        return pair

    if sys.platform == "darwin":
        return _MacOSSaySpeaker(voice=cfg.tts.macos_voice, rate=cfg.tts.macos_rate), None
    return None, None


def _load_steps_from_cli_args(args: argparse.Namespace) -> Optional[list[dict[str, Any]]]:
    raw_text: Optional[str] = None
    if args.steps_json is not None:
        raw_text = args.steps_json
    elif args.steps_file is not None:
        path = Path(args.steps_file).expanduser()
        if not path.is_file():
            print(f"Error: --steps-file not found: {path}", file=sys.stderr)
            return None
        try:
            raw_text = path.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"Error: could not read --steps-file {path}: {exc}", file=sys.stderr)
            return None
    else:
        print("Error: either --steps-json or --steps-file is required.", file=sys.stderr)
        return None

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        print(f"Error: invalid steps JSON: {exc}", file=sys.stderr)
        return None

    if isinstance(parsed, dict) and isinstance(parsed.get("steps"), list):
        parsed = parsed["steps"]

    if not isinstance(parsed, list) or not parsed:
        print("Error: steps payload must be a non-empty JSON array of step objects.", file=sys.stderr)
        return None
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m perla.ui.guided_tour",
        description="Run Perla's synchronized visual pointer + optional click + voice guided teaching tour.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--steps-json",
        type=str,
        default=None,
        help="JSON array of guided teaching step objects.",
    )
    source.add_argument(
        "--steps-file",
        type=str,
        default=None,
        help="Path to a JSON file containing a step array (or {'steps': [...]}).",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=None,
        help="Zero-based step index to start/resume from (defaults to 0, or checkpoint when --resume is set).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from last_completed_step + 1 stored in --state-file when --start-index is omitted.",
    )
    clicks_group = parser.add_mutually_exclusive_group()
    clicks_group.add_argument(
        "--allow-clicks",
        dest="allow_clicks",
        action="store_true",
        default=True,
        help="Allow real clicks for steps with click=true (default).",
    )
    clicks_group.add_argument(
        "--no-clicks",
        dest="allow_clicks",
        action="store_false",
        help="Disable all real clicks (visual spotlight + voice only).",
    )
    interactive_group = parser.add_mutually_exclusive_group()
    interactive_group.add_argument(
        "--interactive",
        dest="interactive",
        action="store_true",
        default=False,
        help="Enable Interactive Visual Tutor V2 controls (Explain/Next/Prev/Pause/Ask/Quiz).",
    )
    interactive_group.add_argument(
        "--no-interactive",
        dest="interactive",
        action="store_false",
        help="Run non-interactive click-through guided tour (default).",
    )
    parser.add_argument(
        "--pace",
        type=str,
        default="auto",
        choices=("auto", "manual"),
        help="Interactive pacing mode: 'auto' (hover-paused countdown) or 'manual' (wait for Next).",
    )
    parser.add_argument(
        "--tts",
        type=str,
        default="auto",
        choices=("auto", "qwen3", "edge", "say", "none"),
        help="TTS engine selection (default: auto).",
    )
    parser.add_argument(
        "--state-file",
        type=str,
        default=None,
        help="Optional JSON checkpoint file saving last_completed_step for resume.",
    )
    parser.add_argument(
        "--context-file",
        type=str,
        default=None,
        help="Active step context JSON path (defaults to ~/.perla/active_tour_context.json when --interactive).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to Perla config.yaml.",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help="Optional Perla repo base directory containing ui/perla-pointer.",
    )
    return parser


def _make_signal_handler(cancel_event: threading.Event) -> Callable[[int, Any], None]:
    """Build a signal-safe SIGINT/SIGTERM handler that ONLY sets `cancel_event`.

    Never acquires playback or pointer locks synchronously inside signal context to avoid
    self-deadlocking if a signal arrives while the main thread holds a non-reentrant Lock.
    """

    def _handle_signal(_signum: int, _frame: Any) -> None:
        cancel_event.set()

    return _handle_signal


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    raw_steps = _load_steps_from_cli_args(args)
    if raw_steps is None:
        return 2

    if args.start_index is not None:
        start_index = max(0, int(args.start_index))
    elif args.resume and args.state_file:
        start_index = get_resume_index(args.state_file)
    else:
        start_index = 0

    interactive = bool(args.interactive)
    context_file = (
        args.context_file
        if args.context_file is not None
        else (DEFAULT_CONTEXT_FILE if interactive else None)
    )

    cancel_event = threading.Event()
    base_dir = Path(args.base_dir) if args.base_dir else None
    pointer = PerlaPointerOverlay(base_dir=base_dir)
    tts_engine, playback = create_tts_and_playback(args.tts, config_path=args.config)

    runner = GuidedTeachingRunner(
        pointer=pointer,
        tts_engine=tts_engine,
        playback=playback,
        cancel_event=cancel_event,
        allow_clicks=bool(args.allow_clicks),
        state_file=args.state_file,
        interactive=interactive,
        pace=args.pace,
        context_file=context_file,
    )

    prev_sigint: Any = None
    prev_sigterm: Any = None
    installed_signals = False
    if threading.current_thread() is threading.main_thread():
        _handle_signal = _make_signal_handler(cancel_event)

        try:
            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _handle_signal)
            if hasattr(signal, "SIGTERM"):
                prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, _handle_signal)
            installed_signals = True
        except Exception:
            installed_signals = False

    try:
        result = runner.run_steps(raw_steps, start_index=start_index)
        print(json.dumps(asdict(result), ensure_ascii=False))
        if result.reason == "no_valid_steps":
            return 2
        if result.interrupted_at is not None:
            return 130
        return 0 if result.completed else 1
    finally:
        if installed_signals:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
                if hasattr(signal, "SIGTERM") and prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
        if playback is not None and hasattr(playback, "stop"):
            try:
                playback.stop()
            except Exception:
                pass
        if tts_engine is not None and hasattr(tts_engine, "close"):
            try:
                tts_engine.close()
            except Exception:
                pass
        try:
            pointer.stop()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
