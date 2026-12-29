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
import collections
import ctypes
import ctypes.util
import inspect
import json
import logging
import math
import os
import queue
import re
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
    """Validate a Tier 2 window-relative or V3 self-healing `StepAnchor` dict/object."""
    if hasattr(raw, "to_dict") and callable(raw.to_dict):
        try:
            raw = raw.to_dict()
        except Exception:
            return None
    if not isinstance(raw, dict):
        return None

    anchor: dict[str, Any] = {}

    # Optional macOS window ID (`wid`)
    wid: Optional[int] = None
    raw_wid = raw.get("wid")
    if not isinstance(raw_wid, bool) and raw_wid is not None:
        try:
            iv = int(raw_wid)
            if 0 < iv <= 0xFFFFFFFF:
                wid = iv
        except (TypeError, ValueError):
            pass

    # Optional window-relative coordinates (`rel_x`, `rel_y`, `rel_w`, `rel_h`)
    has_win_rel = False
    rx_raw = raw.get("rel_x")
    ry_raw = raw.get("rel_y")
    if (
        wid is not None
        and not isinstance(rx_raw, bool)
        and not isinstance(ry_raw, bool)
        and rx_raw is not None
        and ry_raw is not None
    ):
        try:
            rel_x = float(rx_raw)
            rel_y = float(ry_raw)
            if math.isfinite(rel_x) and math.isfinite(rel_y):
                anchor["wid"] = wid
                anchor["rel_x"] = rel_x
                anchor["rel_y"] = rel_y
                has_win_rel = True
        except (TypeError, ValueError):
            pass

    if has_win_rel:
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

    # V3 self-healing StepAnchor fields
    v3_str_limits = (
        ("app", 128),
        ("tab_url", 512),
        ("dom_selector", 512),
        ("ax_role", 128),
        ("ax_title", 256),
        ("anchor_text", 256),
    )
    has_v3_field = False
    for key, max_len in v3_str_limits:
        val = _sanitize_text(raw.get(key), max_len)
        if val:
            anchor[key] = val
            has_v3_field = True

    scroll_raw = raw.get("scroll_y_at_capture")
    if scroll_raw is not None and not isinstance(scroll_raw, bool):
        try:
            sv = float(scroll_raw)
            if math.isfinite(sv):
                anchor["scroll_y_at_capture"] = sv
        except (TypeError, ValueError):
            pass

    if has_v3_field and wid is not None and "wid" not in anchor:
        anchor["wid"] = wid

    if not has_win_rel and not has_v3_field:
        return None
    return anchor


def resolve_step_coordinates(
    step: "GuidedStep",
    window_bounds_fn: Optional[Callable[[int], Optional[tuple[float, float, float, float]]]],
) -> tuple[float, float, Optional[tuple[float, float]]]:
    """Compute live screen `(x, y, box)` using `step.anchor` if window bounds can be resolved."""
    if (
        not step.anchor
        or window_bounds_fn is None
        or "wid" not in step.anchor
        or "rel_x" not in step.anchor
        or "rel_y" not in step.anchor
    ):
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


DEFAULT_PREFETCH_MAX_SLOTS = 4
DEFAULT_PREFETCH_MAX_BYTES = 2_621_440  # ~2.5 MB
DEFAULT_PREFETCH_IDLE_DELAY_S = 0.12
DEFAULT_CFI_HIGH_THRESHOLD = 0.65
DEFAULT_CFI_FLOW_THRESHOLD = 0.15
DEFAULT_PREREQ_ELO_THRESHOLD = 950.0
DEFAULT_SCREEN_CHANGE_POLL_S = 0.25
DEFAULT_SCREEN_CHANGE_SETTLE_S = 0.6
DEFAULT_SCREEN_CHANGE_THRESHOLD = 0.04
DEFAULT_SCREEN_CHANGE_TIMEOUT_S = 45.0
DEFAULT_ANCHOR_RETRY_DELAY_S = 0.8


def format_concise_visual_cue(label: str, speech: str, max_chars: int = 90) -> str:
    """Dual-Coding Anti-Redundancy helper keeping pill labels crisp and scannable.

    Preserves concise user-provided labels untouched, while condensing omitted or overly verbose
    (`> 110` chars copying `speech`) labels into a tight visual anchor (`<= max_chars`).
    """
    cap = max(20, int(max_chars))
    lbl = _sanitize_text(label, MAX_LABEL_CHARS)
    sp = _sanitize_text(speech, MAX_SPEECH_CHARS)

    def _condense(text: str) -> str:
        clean = _sanitize_text(text, MAX_SPEECH_CHARS)
        if not clean:
            return ""
        # Prefer first natural sentence or clause if already crisp
        parts = re.split(r"(?<=[.!?।])\s+|(?:\s+[—–-]\s+)", clean, maxsplit=1)
        candidate = parts[0].strip() if parts else clean
        if len(candidate) <= cap:
            return candidate
        cut = candidate[: max(1, cap - 1)]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0].rstrip(" ,;:-")
        return f"{cut}…"

    if not lbl:
        return _condense(sp) if sp else ""

    if len(lbl) > 110 and sp:
        lbl_low = lbl.lower()
        sp_low = sp.lower()
        prefix_copy = lbl_low[:60] in sp_low
        lbl_words = set(re.findall(r"[a-z0-9]+", lbl_low))
        sp_words = set(re.findall(r"[a-z0-9]+", sp_low))
        overlap = (len(lbl_words & sp_words) / max(1, len(lbl_words))) if lbl_words else 0.0
        if prefix_copy or overlap >= 0.70:
            return _condense(lbl)

    return lbl


def _normalize_annotations(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, (list, tuple)):
        return []
    return [dict(item) for item in raw if isinstance(item, dict)]


def _normalize_feynman_check(raw: Any) -> Optional[dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    prompt = _sanitize_text(raw.get("prompt"), MAX_QUIZ_TEXT_CHARS)
    if not prompt:
        return None
    duration_s = _clamp_float(raw.get("duration_s", 25.0), default=25.0, low=1.0, high=120.0)
    raw_points = raw.get("expected_points")
    points: list[str] = []
    if isinstance(raw_points, (list, tuple)):
        points = [
            cleaned
            for p in raw_points[:8]
            if p is not None and (cleaned := _sanitize_text(p, MAX_LABEL_CHARS))
        ]
    return {
        "prompt": prompt,
        "duration_s": round(duration_s, 2),
        "expected_points": points,
    }


@dataclass
class GuidedBeat:
    """Sub-step audio/visual beat for mid-sentence pointer gliding and live annotations."""

    speech: str
    x: Optional[float] = None
    y: Optional[float] = None
    box: Optional[tuple[float, float]] = None
    label: Optional[str] = None
    annotations: list[dict[str, Any]] = field(default_factory=list)
    glide: float = 0.35
    pause_after_ms: int = 120

    def __post_init__(self) -> None:
        self.speech = _sanitize_text(self.speech, MAX_SPEECH_CHARS)
        vx = _validate_coord(self.x) if self.x is not None else None
        vy = _validate_coord(self.y) if self.y is not None else None
        self.x = round(vx, 2) if vx is not None else None
        self.y = round(vy, 2) if vy is not None else None
        self.box = _normalize_box(self.box)
        self.label = _sanitize_text(self.label, MAX_LABEL_CHARS) if self.label is not None else None
        self.annotations = _normalize_annotations(self.annotations)
        self.glide = _clamp_float(self.glide, default=0.35, low=MIN_GLIDE_S, high=MAX_GLIDE_S)
        if isinstance(self.pause_after_ms, bool):
            self.pause_after_ms = 120
        else:
            try:
                self.pause_after_ms = max(0, min(5000, int(self.pause_after_ms)))
            except (TypeError, ValueError):
                self.pause_after_ms = 120

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Optional["GuidedBeat"]:
        if not isinstance(raw, dict):
            return None
        speech = _sanitize_text(raw.get("speech"), MAX_SPEECH_CHARS)
        if not speech:
            return None
        return cls(
            speech=speech,
            x=raw.get("x"),
            y=raw.get("y"),
            box=raw.get("box"),
            label=None if raw.get("label") is None else str(raw.get("label")),
            annotations=raw.get("annotations") or [],
            glide=raw.get("glide", 0.35),
            pause_after_ms=raw.get("pause_after_ms", 120),
        )


def _normalize_beats(raw: Any) -> list[GuidedBeat]:
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[GuidedBeat] = []
    for item in raw:
        if isinstance(item, GuidedBeat):
            if item.speech:
                out.append(
                    GuidedBeat(
                        speech=item.speech,
                        x=item.x,
                        y=item.y,
                        box=item.box,
                        label=item.label,
                        annotations=[dict(a) for a in item.annotations],
                        glide=item.glide,
                        pause_after_ms=item.pause_after_ms,
                    )
                )
        elif isinstance(item, dict):
            parsed = GuidedBeat.from_dict(item)
            if parsed is not None:
                out.append(parsed)
    return out


@dataclass
class GuidedStep:
    """Single synchronized visual + optional click + voice teaching step (V1, V2 & V3 compatible)."""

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
    # V3 Sync, Mentor & Study Mode fields (all optional & backward-compatible)
    beats: list[GuidedBeat] = field(default_factory=list)
    annotations: list[dict[str, Any]] = field(default_factory=list)
    concept_id: str = ""
    pillar: str = ""
    memory_trick: str = ""
    challenge_mode: str = ""
    feynman_check: Optional[dict[str, Any]] = None
    # Hands-On Co-Pilot Step Loop fields (all optional & 100% backward-compatible)
    wait_for_screen_change: bool = False
    expected_url_contains: str = ""
    require_anchor_match: bool = False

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

        self.beats = _normalize_beats(self.beats)
        self.annotations = _normalize_annotations(self.annotations)
        self.concept_id = _sanitize_text(self.concept_id, 64)
        self.pillar = _sanitize_text(self.pillar, 64)
        self.memory_trick = _sanitize_text(self.memory_trick, MAX_LABEL_CHARS)
        raw_cm = _sanitize_text(self.challenge_mode, 24).lower()
        self.challenge_mode = "predict" if raw_cm == "predict" else ""
        self.feynman_check = _normalize_feynman_check(self.feynman_check)
        self.wait_for_screen_change = _parse_bool(self.wait_for_screen_change, default=False)
        self.expected_url_contains = _sanitize_text(self.expected_url_contains, 256)
        self.require_anchor_match = _parse_bool(self.require_anchor_match, default=False)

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
            beats=raw.get("beats") or [],
            annotations=raw.get("annotations") or [],
            concept_id="" if raw.get("concept_id") is None else str(raw.get("concept_id")),
            pillar="" if raw.get("pillar") is None else str(raw.get("pillar")),
            memory_trick="" if raw.get("memory_trick") is None else str(raw.get("memory_trick")),
            challenge_mode="" if raw.get("challenge_mode") is None else str(raw.get("challenge_mode")),
            feynman_check=raw.get("feynman_check"),
            wait_for_screen_change=_parse_bool(raw.get("wait_for_screen_change"), default=False),
            expected_url_contains=""
            if raw.get("expected_url_contains") is None
            else str(raw.get("expected_url_contains")),
            require_anchor_match=_parse_bool(raw.get("require_anchor_match"), default=False),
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
                    beats=list(item.beats),
                    annotations=[dict(a) for a in item.annotations],
                    concept_id=item.concept_id,
                    pillar=item.pillar,
                    memory_trick=item.memory_trick,
                    challenge_mode=item.challenge_mode,
                    feynman_check=dict(item.feynman_check) if item.feynman_check else None,
                    wait_for_screen_change=item.wait_for_screen_change,
                    expected_url_contains=item.expected_url_contains,
                    require_anchor_match=item.require_anchor_match,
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


class AudioPrefetchCache:
    """MLX-safe bounded 4-slot LRU PCM cache with post-synthesis idle-window background prefetching.

    NEVER overlaps background synthesis with foreground `tts_engine` synthesis:
    - Foreground calls `mark_foreground_start()` before synthesizing, which sets `prefetch_cancel`
      and waits for any in-flight background synthesis to release the TTS lock.
    - The instant foreground synthesis finishes (`StopIteration` / return), foreground calls
      `mark_foreground_synthesis_done(jobs)` to populate the cache while audio plays out.
    """

    def __init__(
        self,
        tts_engine: Any,
        *,
        max_slots: int = DEFAULT_PREFETCH_MAX_SLOTS,
        max_bytes: int = DEFAULT_PREFETCH_MAX_BYTES,
        idle_delay_s: float = DEFAULT_PREFETCH_IDLE_DELAY_S,
    ) -> None:
        self.tts_engine = tts_engine
        self.max_slots = max(1, int(max_slots))
        self.max_bytes = max(65536, int(max_bytes))
        self.idle_delay_s = max(0.0, float(idle_delay_s))

        self.prefetch_cancel = threading.Event()
        self._lock = threading.Lock()
        self._cache: "collections.OrderedDict[tuple[str, str, int], tuple[np.ndarray, int]]" = (
            collections.OrderedDict()
        )
        self._cached_bytes: int = 0
        self._foreground_active = threading.Event()
        self._bg_synthesizing = threading.Event()
        self._bg_idle = threading.Event()
        self._bg_idle.set()
        self._work_cond = threading.Condition()
        self._pending_jobs: list[tuple[tuple[str, str, int], str]] = []
        self._generation: int = 0
        self._closed: bool = False
        self._worker_stop: bool = False
        self._worker: Optional[threading.Thread] = None

        self.hits: int = 0
        self.misses: int = 0
        self.prefetched: int = 0

    @property
    def is_synthesizing(self) -> bool:
        return self._bg_synthesizing.is_set()

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)

    def get(self, key: tuple[str, str, int]) -> Optional[tuple[np.ndarray, int]]:
        with self._lock:
            val = self._cache.get(key)
            if val is not None:
                self._cache.move_to_end(key)
                self.hits += 1
                return val
            self.misses += 1
            return None

    def put(self, key: tuple[str, str, int], pcm: np.ndarray, sample_rate: int) -> bool:
        arr = np.ascontiguousarray(np.asarray(pcm, dtype=np.float32).reshape(-1))
        if arr.size == 0 or arr.nbytes > self.max_bytes:
            return False
        sr = max(1, int(sample_rate))
        with self._lock:
            prev = self._cache.pop(key, None)
            if prev is not None:
                self._cached_bytes -= prev[0].nbytes
            self._cache[key] = (arr, sr)
            self._cached_bytes += arr.nbytes
            while (len(self._cache) > self.max_slots or self._cached_bytes > self.max_bytes) and len(
                self._cache
            ) > 1:
                _, evicted = self._cache.popitem(last=False)
                self._cached_bytes -= evicted[0].nbytes
            return True

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._cached_bytes = 0

    def _ensure_worker_locked(self) -> None:
        if (self._worker is not None and self._worker.is_alive()) or self._closed:
            return
        self._worker_stop = False
        t = threading.Thread(
            target=self._worker_loop,
            name="perla-audio-prefetch",
            daemon=True,
        )
        self._worker = t
        t.start()

    def mark_foreground_start(self, *, timeout: float = 2.0) -> None:
        """Mark foreground synthesis active and preempt any running background prefetch."""
        self._foreground_active.set()
        self.cancel_and_wait(timeout=timeout)

    def mark_foreground_ended_without_schedule(self) -> None:
        """Clear foreground active flag on abort/error without starting new prefetch."""
        self._foreground_active.clear()

    def mark_foreground_synthesis_done(
        self,
        jobs: Sequence[tuple[tuple[str, str, int], str]],
    ) -> None:
        """Signal that foreground synthesis finished; schedule idle-window prefetch jobs."""
        self._foreground_active.clear()
        self.schedule(jobs)

    def schedule(self, jobs: Sequence[tuple[tuple[str, str, int], str]]) -> None:
        if self._closed or self.tts_engine is None:
            return
        filtered: list[tuple[tuple[str, str, int], str]] = []
        with self._lock:
            for key, text in jobs:
                cleaned = (text or "").strip()
                if cleaned and key not in self._cache:
                    filtered.append((key, cleaned))
        if not filtered:
            return
        with self._work_cond:
            if self._closed:
                return
            self.prefetch_cancel.clear()
            self._generation += 1
            self._pending_jobs = filtered
            self._ensure_worker_locked()
            self._work_cond.notify_all()

    def cancel(self) -> None:
        """Immediately signal background prefetcher to stop and drop queued jobs."""
        self.prefetch_cancel.set()
        with self._work_cond:
            self._generation += 1
            self._pending_jobs.clear()
            self._work_cond.notify_all()

    def cancel_and_wait(self, *, timeout: float = 2.0) -> bool:
        """Cancel background prefetch and wait until TTS engine is idle."""
        self.cancel()
        return self._bg_idle.wait(timeout=max(0.05, float(timeout)))

    def stop_worker(self, *, timeout: float = 1.0) -> None:
        """Cancel pending prefetch and cleanly stop/join the worker thread (respawnable later)."""
        self.prefetch_cancel.set()
        with self._work_cond:
            self._worker_stop = True
            self._generation += 1
            self._pending_jobs.clear()
            worker = self._worker
            self._worker = None
            self._work_cond.notify_all()
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=max(0.05, float(timeout)))

    def close(self, *, timeout: float = 1.0) -> None:
        with self._work_cond:
            self._closed = True
        self.stop_worker(timeout=timeout)

    def _synthesize_to_pcm(
        self,
        text: str,
        *,
        cancel_event: threading.Event,
    ) -> Optional[tuple[np.ndarray, int]]:
        tts = self.tts_engine
        if tts is None or cancel_event.is_set():
            return None
        try:
            if hasattr(tts, "synthesize_stream"):
                synth_stream = tts.synthesize_stream
                chunks = (
                    synth_stream(text, cancel_event=cancel_event)
                    if _accepts_kwarg(synth_stream, "cancel_event")
                    else synth_stream(text)
                )
                parts: list[np.ndarray] = []
                sr = 24000
                total_bytes = 0
                try:
                    for item in chunks:
                        if cancel_event.is_set() or self._foreground_active.is_set():
                            return None
                        if isinstance(item, tuple) and len(item) >= 2:
                            arr = np.asarray(item[0], dtype=np.float32).reshape(-1)
                            sr = max(1, int(item[1]))
                        else:
                            arr = np.asarray(item, dtype=np.float32).reshape(-1)
                        if arr.size > 0:
                            total_bytes += arr.nbytes
                            if total_bytes > self.max_bytes:
                                return None
                            parts.append(arr)
                finally:
                    if hasattr(chunks, "close"):
                        try:
                            chunks.close()
                        except Exception:
                            pass
                if cancel_event.is_set() or self._foreground_active.is_set() or not parts:
                    return None
                pcm = parts[0] if len(parts) == 1 else np.concatenate(parts)
                return (np.ascontiguousarray(pcm, dtype=np.float32), sr)

            if hasattr(tts, "synthesize"):
                synth = tts.synthesize
                out = (
                    synth(text, cancel_event=cancel_event)
                    if _accepts_kwarg(synth, "cancel_event")
                    else synth(text)
                )
                if cancel_event.is_set() or self._foreground_active.is_set():
                    return None
                if isinstance(out, tuple) and len(out) >= 2:
                    pcm_arr = np.asarray(out[0], dtype=np.float32).reshape(-1)
                    sr = max(1, int(out[1]))
                else:
                    pcm_arr = np.asarray(out, dtype=np.float32).reshape(-1)
                    sr = 24000
                if pcm_arr.size == 0 or pcm_arr.nbytes > self.max_bytes:
                    return None
                return (np.ascontiguousarray(pcm_arr, dtype=np.float32), sr)
        except Exception as exc:
            logger.debug("Speculative audio prefetch skipped: %s", exc)
        return None

    def _worker_loop(self) -> None:
        while True:
            with self._work_cond:
                while (
                    not self._closed
                    and not self._worker_stop
                    and (
                        not self._pending_jobs
                        or self._foreground_active.is_set()
                        or self.prefetch_cancel.is_set()
                    )
                ):
                    self._work_cond.wait(timeout=0.2)
                if self._closed or self._worker_stop:
                    return
                gen = self._generation
                jobs = list(self._pending_jobs)
                self._pending_jobs.clear()

            if self.idle_delay_s > 0.0:
                if self.prefetch_cancel.wait(self.idle_delay_s):
                    continue
                if (
                    self._closed
                    or self._worker_stop
                    or self._foreground_active.is_set()
                    or gen != self._generation
                ):
                    continue

            for key, text in jobs:
                if (
                    self._closed
                    or self._worker_stop
                    or self.prefetch_cancel.is_set()
                    or self._foreground_active.is_set()
                    or gen != self._generation
                ):
                    break
                with self._lock:
                    if key in self._cache:
                        continue
                self._bg_idle.clear()
                self._bg_synthesizing.set()
                try:
                    res = self._synthesize_to_pcm(text, cancel_event=self.prefetch_cancel)
                finally:
                    self._bg_synthesizing.clear()
                    self._bg_idle.set()

                if (
                    res is not None
                    and not self.prefetch_cancel.is_set()
                    and not self._foreground_active.is_set()
                    and gen == self._generation
                ):
                    pcm, sr = res
                    if self.put(key, pcm, sr):
                        self.prefetched += 1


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
    beat_index: int = 0,
    beat_speech: str = "",
    concept_id: str = "",
    lesson_topic: str = "",
    doubt_mode: bool = False,
    pid: Optional[int] = None,
    speaking: bool = False,
) -> None:
    """Atomically write active guided tour step context JSON for `live_pty.py` / Hold ⌥Space."""
    eff_pid = os.getpid() if pid is None else int(pid)
    if not active:
        _atomic_write_json(
            context_file,
            {
                "active": False,
                "pid": eff_pid,
                "speaking": False,
                "updated_at": round(time.time(), 3),
            },
        )
        return
    payload: dict[str, Any] = {
        "active": True,
        "pid": eff_pid,
        "speaking": bool(speaking),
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
        "beat_index": int(beat_index),
        "beat_speech": beat_speech,
        "concept_id": concept_id,
        "lesson_topic": lesson_topic,
        "doubt_mode": bool(doubt_mode),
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
        # V3 Sync, Prefetch, Mentor & Adaptive Pacing options
        lesson_id: str = "",
        lesson_topic: str = "",
        lesson_url: str = "",
        lesson_app_name: str = "",
        mentor_store: Optional[Any] = None,
        mentor_vault_sync: Optional[Any] = None,
        handoff_file: Optional[str | Path] = None,
        anchor_tracker: Optional[Any] = None,
        on_feynman_capture: Optional[
            Callable[[int, GuidedStep, dict[str, Any]], Optional[dict[str, Any]]]
        ] = None,
        enable_prefetch: bool = True,
        prefetch_idle_delay_s: float = DEFAULT_PREFETCH_IDLE_DELAY_S,
        # Hands-On Co-Pilot screen-change & live verification options
        screen_state_fn: Optional[Callable[[], dict[str, Any]]] = None,
        screen_change_poll_s: float = DEFAULT_SCREEN_CHANGE_POLL_S,
        screen_change_settle_s: float = DEFAULT_SCREEN_CHANGE_SETTLE_S,
        screen_change_threshold: float = DEFAULT_SCREEN_CHANGE_THRESHOLD,
        screen_change_timeout_s: float = DEFAULT_SCREEN_CHANGE_TIMEOUT_S,
        anchor_retry_delay_s: float = DEFAULT_ANCHOR_RETRY_DELAY_S,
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

        # V3 Unified Study Sync options
        self.lesson_id = _sanitize_text(lesson_id, 96)
        self.lesson_topic = _sanitize_text(lesson_topic, 160)
        self.lesson_url = _sanitize_text(lesson_url, 512)
        self.lesson_app_name = _sanitize_text(lesson_app_name, 96)
        self.mentor_store = mentor_store
        self.mentor_vault_sync = mentor_vault_sync
        self.handoff_file = Path(handoff_file).expanduser() if handoff_file is not None else None
        self.anchor_tracker = anchor_tracker
        self.on_feynman_capture = on_feynman_capture
        self.enable_prefetch = bool(enable_prefetch)
        self._has_custom_screen_state_fn: bool = screen_state_fn is not None
        self._screen_state_fn: Callable[[], dict[str, Any]] = (
            screen_state_fn if screen_state_fn is not None else self._default_read_screen_state
        )
        self.screen_change_poll_s = max(0.01, min(5.0, float(screen_change_poll_s)))
        self.screen_change_settle_s = max(0.0, min(5.0, float(screen_change_settle_s)))
        self.screen_change_threshold = max(0.001, min(1.0, float(screen_change_threshold)))
        self.screen_change_timeout_s = max(0.1, float(screen_change_timeout_s))
        self.anchor_retry_delay_s = max(0.0, min(5.0, float(anchor_retry_delay_s)))
        self._last_screen_state_url: Optional[str] = None
        can_prefetch = (
            self.enable_prefetch
            and self.tts_engine is not None
            and (
                hasattr(self.tts_engine, "synthesize_stream")
                or hasattr(self.tts_engine, "synthesize")
            )
            and self.playback is not None
        )
        self._prefetch_cache: Optional[AudioPrefetchCache] = (
            AudioPrefetchCache(
                self.tts_engine,
                idle_delay_s=prefetch_idle_delay_s,
            )
            if can_prefetch
            else None
        )

        # Dual-cancel + interactive IPC state
        self._speech_cancel_event = threading.Event()
        self._action_queue: "queue.Queue[dict[str, Any]]" = queue.Queue()
        self._step_lock = threading.Lock()
        self._current_step_index: Optional[int] = None
        self._current_step_obj: Optional[GuidedStep] = None
        self._current_total_steps: int = 0
        self._current_beat_index: int = 0
        self._current_beat_speech: str = ""
        self._current_explain_depth: int = 0
        self._current_live_coords: tuple[Optional[float], Optional[float], Optional[tuple[float, float]]] = (
            None,
            None,
            None,
        )
        self._current_annotations: list[dict[str, Any]] = []
        self._pill_lock = threading.Lock()
        self._pill_bounds: Optional[tuple[float, float, float, float]] = None
        self._pill_hovered: bool = False

        # V3 Adaptive CFI pacing, Doubt Mode & Session telemetry
        self.explain_clicks: int = 0
        self.prev_rewinds: int = 0
        self.quiz_wrong_or_doubts: int = 0
        self.manual_pauses: int = 0
        self.steps_seen: int = 0
        self.adaptive_mode: str = "balanced"
        self.prereq_detour_hint: Optional[dict[str, Any]] = None
        self._doubt_active = threading.Event()
        self._doubt_mode_event = self._doubt_active
        self._doubt_resume_event = threading.Event()
        self._doubt_resume_event.set()
        self._doubt_repeat_beat: bool = False
        self._context_write_lock = threading.Lock()
        self._session_weak_points: list[str] = []
        self._logged_deep_explain_steps: set[int] = set()
        self._steps_snapshot_json: str = ""
        self._tour_start_ts: float = time.time()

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
        self._doubt_resume_event.set()
        if self._prefetch_cache is not None:
            self._prefetch_cache.cancel()
        self._stop_audio_quietly()

    # ------------------------------------------------------------------
    # V3 Cognitive Friction Index (CFI) & Adaptive Pacing
    # ------------------------------------------------------------------

    def compute_cognitive_friction_index(self) -> float:
        """Compute Cognitive Friction Index (0.0..1.0) from per-tour learner struggle signals."""
        denom = float(max(1, self.steps_seen))
        explain_rate = min(1.0, self.explain_clicks / denom)
        prev_rate = min(1.0, self.prev_rewinds / denom)
        wrong_or_doubt_rate = min(1.0, self.quiz_wrong_or_doubts / denom)
        pause_rate = min(1.0, self.manual_pauses / denom)
        cfi = (
            0.35 * explain_rate
            + 0.25 * prev_rate
            + 0.25 * wrong_or_doubt_rate
            + 0.15 * pause_rate
        )
        return round(max(0.0, min(1.0, cfi)), 4)

    def _check_prereq_detour_hint(self, step: Optional[GuidedStep]) -> Optional[dict[str, Any]]:
        if self.mentor_store is None or step is None or not step.concept_id:
            return None
        get_prereqs = getattr(self.mentor_store, "get_prerequisites", None)
        if not callable(get_prereqs):
            return None
        try:
            prereqs = get_prereqs(step.concept_id) or []
            for pr in prereqs:
                if not isinstance(pr, dict):
                    continue
                elo = float(pr.get("elo_mastery", 1000.0))
                if elo < DEFAULT_PREREQ_ELO_THRESHOLD:
                    return {
                        "concept_id": str(pr.get("id") or pr.get("concept_id") or ""),
                        "title": str(pr.get("title") or pr.get("id") or ""),
                        "elo_mastery": round(elo, 1),
                    }
        except Exception as exc:
            logger.debug("Prerequisite detour lookup failed: %s", exc)
        return None

    def get_effective_pause_after(
        self,
        base_pause: float,
        step: Optional[GuidedStep] = None,
    ) -> float:
        """Adjust `pause_after` based on live Cognitive Friction Index (CFI)."""
        base = max(0.0, float(base_pause))
        cfi = self.compute_cognitive_friction_index()
        if cfi >= DEFAULT_CFI_HIGH_THRESHOLD:
            self.adaptive_mode = "slow_analogy"
            hint = self._check_prereq_detour_hint(step)
            if hint is not None:
                self.prereq_detour_hint = hint
            return round(min(MAX_WAIT_S, base + 1.5), 3)
        if cfi <= DEFAULT_CFI_FLOW_THRESHOLD and self.steps_seen >= 2 and self.quiz_wrong_or_doubts == 0:
            self.adaptive_mode = "senior_flow"
            return round(min(base, max(0.5, base - 0.4)), 3)
        self.adaptive_mode = "balanced"
        return round(base, 3)

    # ------------------------------------------------------------------
    # V3 Bidirectional Doubt Mode (in-process voice interrupt / resume)
    # ------------------------------------------------------------------

    @property
    def is_in_doubt(self) -> bool:
        """Return True while the tour is paused inside Bidirectional Doubt Mode."""
        return self._doubt_active.is_set()

    def doubt_pause(self) -> dict[str, Any]:
        """Immediately pause active narration & freeze current (step, beat, depth) for a doubt."""
        self.quiz_wrong_or_doubts += 1
        self._doubt_active.set()
        self._doubt_resume_event.clear()
        self._doubt_repeat_beat = False
        self._speech_cancel_event.set()
        if self._prefetch_cache is not None:
            self._prefetch_cache.cancel()
        self._stop_audio_quietly()

        with self._step_lock:
            step_idx = self._current_step_index
            step_obj = self._current_step_obj
            total_steps = self._current_total_steps
            beat_idx = self._current_beat_index
            beat_speech = self._current_beat_speech
            depth = self._current_explain_depth
            lx, ly, lbox = self._current_live_coords
            active_anns = [dict(a) for a in self._current_annotations]

        concept_id = step_obj.concept_id if step_obj is not None else ""
        # Switch pointer/pill into amber Doubt Mode immediately
        update_fn = getattr(self.pointer, "update_pill", None)
        if callable(update_fn):
            pill_kw = _filter_supported_kwargs(
                update_fn,
                {
                    "style": "doubt",
                    "doubt_mode": True,
                    "paused": True,
                    "speaking": False,
                    "auto_advance_s": 0.0,
                },
            )
            try:
                update_fn(**pill_kw)
            except Exception as exc:
                logger.debug("doubt_pause update_pill failed: %s", exc)
        if step_obj is not None and lx is not None and ly is not None:
            pt_payload: dict[str, Any] = {
                "label": format_concise_visual_cue(step_obj.label, beat_speech or step_obj.speech),
                "badge": step_obj.badge,
                "duration": 0.0 if self.interactive else STEP_POINTER_DURATION_S,
                "style": "doubt",
                "glide": 0.15,
                "interactive": self.interactive,
                "paused": True,
                "speaking": False,
                "doubt_mode": True,
                "box": list(lbox) if lbox is not None else None,
            }
            if active_anns:
                pt_payload["annotations"] = active_anns
            pt_kw = _filter_supported_kwargs(self.pointer.point, pt_payload)
            try:
                self.pointer.point(lx, ly, **pt_kw)
            except Exception as exc:
                logger.debug("doubt_pause pointer.point failed: %s", exc)

        self._save_context(
            active=True,
            step=step_obj,
            step_index=step_idx,
            total_steps=total_steps,
            live_x=lx,
            live_y=ly,
            live_box=lbox,
            paused=True,
            explain_depth=depth,
            beat_index=beat_idx,
            beat_speech=beat_speech,
            doubt_mode=True,
        )
        if step_obj is not None:
            self._record_mentor_weak_point(
                step_obj,
                pattern=f"Doubt raised on {step_obj.label or step_obj.id}",
                evidence=(beat_speech or step_obj.speech)[:180],
                severity=2,
            )

        self._action_queue.put({"action": "doubt_pause"})
        return {
            "step_index": step_idx,
            "beat_index": beat_idx,
            "explain_depth": depth,
            "concept_id": concept_id,
            "beat_speech": beat_speech,
            "doubt_mode": True,
        }

    def doubt_resume(self, repeat_last_beat: bool = False) -> None:
        """Restore teaching style and resume cleanly from the exact interrupted beat."""
        self._doubt_repeat_beat = bool(repeat_last_beat)
        self._doubt_active.clear()
        self._doubt_resume_event.set()

        with self._step_lock:
            step_idx = self._current_step_index
            step_obj = self._current_step_obj
            total_steps = self._current_total_steps
            beat_idx = self._current_beat_index
            beat_speech = self._current_beat_speech
            depth = self._current_explain_depth
            lx, ly, lbox = self._current_live_coords

        restore_style = step_obj.style if step_obj is not None else "teach"
        update_fn = getattr(self.pointer, "update_pill", None)
        if callable(update_fn):
            pill_kw = _filter_supported_kwargs(
                update_fn,
                {
                    "style": restore_style,
                    "doubt_mode": False,
                    "paused": False,
                },
            )
            try:
                update_fn(**pill_kw)
            except Exception as exc:
                logger.debug("doubt_resume update_pill failed: %s", exc)
        if step_obj is not None:
            self._save_context(
                active=True,
                step=step_obj,
                step_index=step_idx,
                total_steps=total_steps,
                live_x=lx,
                live_y=ly,
                live_box=lbox,
                paused=False,
                explain_depth=depth,
                beat_index=beat_idx,
                beat_speech=beat_speech,
                doubt_mode=False,
            )

        self._action_queue.put(
            {"action": "doubt_resume", "repeat_last_beat": bool(repeat_last_beat)}
        )

    # ------------------------------------------------------------------
    # V3 MentorStore, Annotations, Anchor Tracker & Handoff Helpers
    # ------------------------------------------------------------------

    def _send_annotations(self, annotations: list[dict[str, Any]]) -> None:
        copied = [dict(a) for a in annotations]
        with self._step_lock:
            self._current_annotations = copied
        fn = getattr(self.pointer, "update_annotations", None)
        if not callable(fn):
            return
        try:
            fn(list(copied))
        except Exception as exc:
            logger.debug("pointer.update_annotations failed: %s", exc)

    def _resolve_mentor_concept_id(self, step: GuidedStep) -> str:
        raw = (step.concept_id or "").strip()
        if raw:
            slug = re.sub(r"[^a-z0-9._-]+", "_", raw.lower()).strip("._-")
            # Preserve explicit dot-namespaced slugs (e.g. 'db.mvcc_isolation', 'fin.roce_vs_roe')
            # directly so new lesson concepts don't get hijacked by unrelated FTS fallback matches.
            if re.match(r"^[a-z]{2,12}\.[a-z0-9_]{2,48}$", slug):
                return slug
            if self.mentor_store is not None:
                resolver = getattr(self.mentor_store, "resolve_concept_id", None)
                if callable(resolver):
                    try:
                        resolved, _mode = resolver(raw, step.label or step.speech[:80])
                        if resolved:
                            return str(resolved)
                    except Exception:
                        pass
            if slug and len(slug) >= 2:
                return slug
        base = re.sub(r"[^a-z0-9_]+", "_", (step.id or step.label or "step").lower()).strip("_")
        return f"tour.{base or 'concept'}"

    def _ensure_mentor_card_for_step(self, step: GuidedStep) -> tuple[Optional[int], str]:
        cid = self._resolve_mentor_concept_id(step)
        if self.mentor_store is None:
            return None, cid
        try:
            list_cards = getattr(self.mentor_store, "list_cards", None)
            if callable(list_cards):
                existing = list_cards(concept_id=cid)
                if existing:
                    return int(existing[0]["id"]), cid
            create_card = getattr(self.mentor_store, "create_card", None)
            if callable(create_card):
                q_prompt = (
                    step.check_question["question"]
                    if step.check_question and step.check_question.get("question")
                    else (step.label or step.speech[:140] or f"Explain {cid}")
                )
                mental_model = step.memory_trick or step.label or step.speech[:160] or cid
                created = create_card(
                    concept_id=cid,
                    prompt=q_prompt,
                    expected_points=[mental_model],
                    mental_model=mental_model,
                    memory_trick=step.memory_trick,
                    source="study",
                )
                return int(created["id"]), cid
        except Exception as exc:
            logger.warning("MentorStore card ensure failed for %s: %s", cid, exc)
        return None, cid

    def _record_mentor_weak_point(
        self,
        step: GuidedStep,
        *,
        pattern: str,
        evidence: str = "",
        severity: int = 2,
    ) -> None:
        clean_pat = _sanitize_text(pattern, 200)
        if clean_pat and clean_pat not in self._session_weak_points:
            self._session_weak_points.append(clean_pat)
        if self.mentor_store is None:
            return
        log_wp = getattr(self.mentor_store, "log_weak_point", None)
        if not callable(log_wp):
            return
        cid = self._resolve_mentor_concept_id(step)
        try:
            log_wp(
                cid,
                clean_pat or f"Struggle on {step.label or step.id}",
                evidence=_sanitize_text(evidence, 240),
                severity=severity,
                create_card=True,
            )
        except Exception as exc:
            logger.warning("MentorStore.log_weak_point failed: %s", exc)

    def _record_mentor_quiz_review(
        self,
        step: GuidedStep,
        *,
        is_correct: bool,
        depth: int,
        quiz_state: dict[str, Any],
        choice_index: int,
    ) -> None:
        options = quiz_state.get("options") or []
        selected_opt = str(options[choice_index]) if 0 <= choice_index < len(options) else ""
        correct_idx = int(quiz_state.get("correct_index", 0))
        correct_opt = str(options[correct_idx]) if 0 <= correct_idx < len(options) else ""
        if self.mentor_store is not None:
            card_id, _cid = self._ensure_mentor_card_for_step(step)
            record_fn = getattr(self.mentor_store, "record_review", None)
            if card_id is not None and callable(record_fn):
                rating = 3 if is_correct else 1
                try:
                    record_fn(
                        card_id,
                        rating,
                        channel="visual_tour",
                        hints_used=depth,
                        user_answer_brief=selected_opt,
                        error_pattern="" if is_correct else f"Chose '{selected_opt}' instead of '{correct_opt}'",
                    )
                except Exception as exc:
                    logger.warning("MentorStore.record_review failed: %s", exc)
        if not is_correct:
            self._record_mentor_weak_point(
                step,
                pattern=f"Quiz miss: {quiz_state.get('question', step.label or step.id)}",
                evidence=f"Chose '{selected_opt}' instead of '{correct_opt}'",
                severity=2,
            )

    def _save_mentor_lesson_checkpoint(
        self,
        *,
        step_index: int,
        beat_index: int,
        explain_depth: int,
        completed: bool,
        fallback_topic: str = "",
    ) -> None:
        if self.mentor_store is None:
            return
        save_fn = getattr(self.mentor_store, "save_lesson_checkpoint", None)
        if not callable(save_fn):
            return
        lid = self.lesson_id or f"lesson_{int(self._tour_start_ts)}"
        topic = self.lesson_topic or fallback_topic or lid
        try:
            save_fn(
                lid,
                topic=topic,
                app_name=self.lesson_app_name,
                url=self.lesson_url,
                steps_json=self._steps_snapshot_json,
                step_index=step_index,
                beat_index=beat_index,
                explain_depth=explain_depth,
                cognitive_load_score=self.compute_cognitive_friction_index(),
                completed=completed,
            )
        except Exception as exc:
            logger.warning("MentorStore.save_lesson_checkpoint failed: %s", exc)

    def _write_study_handoff_and_sync(
        self,
        normalized: list[GuidedStep],
        result: Optional[GuidedTourResult],
    ) -> None:
        if self.handoff_file is not None and normalized:
            topic = self.lesson_topic or normalized[0].badge or self.lesson_id or "Visual Lesson"
            completed_steps = result.completed_steps if result is not None else 0
            total_steps = result.total_steps if result is not None else len(normalized)
            reason = result.reason if result is not None else "interrupted"
            cfi = self.compute_cognitive_friction_index()
            concepts = [
                s.concept_id or s.label or s.id
                for s in normalized[: max(1, completed_steps or 1)]
                if (s.concept_id or s.label or s.id)
            ]
            tricks = [s.memory_trick for s in normalized if s.memory_trick]
            trick_line = " | ".join(tricks[:3]) if tricks else "Active recall + visual anchoring"
            weak_line = (
                "; ".join(self._session_weak_points[:4])
                if self._session_weak_points
                else "None — solid mastery!"
            )
            lines = [
                f"# Perla Study Recap — {topic}",
                f"- **Progress:** {completed_steps}/{total_steps} steps ({reason}) · Mode: {self.adaptive_mode} (CFI {cfi:.2f})",
                f"- **Concepts:** {', '.join(concepts[:6])}",
                f"- **Yaad Rakhne Ka Trick:** {trick_line}",
                f"- **Weak Points / Next Drill:** {weak_line}",
            ]
            try:
                target = self.handoff_file
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.")
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fh.write("\n".join(lines) + "\n")
                    os.replace(str(tmp_path), str(target))
                finally:
                    tmp_path.unlink(missing_ok=True)
            except Exception as exc:
                logger.warning("Failed to write handoff recap %s: %s", self.handoff_file, exc)

        if self.mentor_vault_sync is not None:
            sync_fn = getattr(self.mentor_vault_sync, "sync_all", None)
            if callable(sync_fn):
                try:
                    sync_fn()
                except Exception as exc:
                    logger.warning("MentorVaultSync.sync_all failed: %s", exc)

    def _default_read_screen_state(self, *, need_thumb: bool = True) -> dict[str, Any]:
        """Lightweight macOS screen-state reader: active browser URL (~10ms) + privacy-gated tiny thumb."""
        if sys.platform != "darwin":
            return {"url": "", "thumb": None}

        app_name = ""
        window_title = ""
        tab_title = ""
        tab_url = ""
        try:
            from perla.utils.context import (
                get_active_browser_tab,
                get_frontmost_app,
                get_frontmost_window_title,
                is_browser_app,
            )

            app_name = get_frontmost_app() or ""
            window_title = get_frontmost_window_title() or ""
            if is_browser_app(app_name):
                browser, tab_title, tab_url = get_active_browser_tab(
                    frontmost_app=app_name,
                    only_if_frontmost=True,
                )
                if browser:
                    app_name = browser
        except Exception as exc:
            logger.debug("Active browser tab read failed: %s", exc)

        clean_url = (tab_url or "").strip()
        eff_title = (
            " | ".join(p for p in dict.fromkeys([tab_title.strip(), window_title.strip()]) if p)
            or app_name
        )

        # Strictly enforce Vision Privacy Guard BEFORE any pixel capture
        try:
            from perla.vision.privacy import check_vision_privacy

            decision = check_vision_privacy(
                app_name=app_name,
                window_title=eff_title,
                tab_url=clean_url,
            )
            if not decision.allowed:
                return {"url": "", "thumb": None, "privacy_blocked": True}
        except Exception as exc:
            logger.debug("Vision privacy check failed, skipping pixel capture: %s", exc)
            return {"url": clean_url, "thumb": None}

        # URL-only callers (e.g. `_wait_for_expected_url`) NEVER spawn screencapture/sips
        if not need_thumb:
            self._last_screen_state_url = clean_url
            return {"url": clean_url, "thumb": None}

        # Fast path: if URL already changed from previous poll, skip screencapture (~10ms total!)
        prev_url = self._last_screen_state_url
        self._last_screen_state_url = clean_url
        if prev_url and clean_url and clean_url != prev_url:
            return {"url": clean_url, "thumb": None}

        thumb_bytes: Optional[bytes] = None
        tmp_dir = tempfile.mkdtemp(prefix="perla_sc_thumb_")
        raw_png = Path(tmp_dir) / "raw.png"
        small_png = Path(tmp_dir) / "thumb.png"
        try:
            proc = subprocess.run(
                ["screencapture", "-x", str(raw_png)],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0 and raw_png.is_file() and raw_png.stat().st_size > 0:
                if shutil.which("sips"):
                    s_proc = subprocess.run(
                        ["sips", "-z", "90", "160", str(raw_png), "--out", str(small_png)],
                        capture_output=True,
                        text=True,
                        timeout=1.5,
                        check=False,
                    )
                    if s_proc.returncode == 0 and small_png.is_file():
                        thumb_bytes = small_png.read_bytes()
                if thumb_bytes is None:
                    thumb_bytes = raw_png.read_bytes()
        except Exception as exc:
            logger.debug("Screen-change thumbnail capture failed: %s", exc)
        finally:
            for p in (small_png, raw_png):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            except OSError:
                pass

        return {"url": clean_url, "thumb": thumb_bytes}

    def _read_screen_state(self, *, need_thumb: bool = True) -> dict[str, Any]:
        try:
            if not self._has_custom_screen_state_fn:
                raw = self._default_read_screen_state(need_thumb=need_thumb)
            elif _accepts_kwarg(self._screen_state_fn, "need_thumb"):
                raw = self._screen_state_fn(need_thumb=need_thumb)  # type: ignore[call-arg]
            else:
                raw = self._screen_state_fn()
        except Exception as exc:
            logger.debug("screen_state_fn failed: %s", exc)
            return {"url": "", "thumb": None}
        if not isinstance(raw, dict):
            return {"url": "", "thumb": None}
        return {
            "url": str(raw.get("url") or "").strip(),
            "thumb": raw.get("thumb"),
            "privacy_blocked": bool(raw.get("privacy_blocked", False)),
        }

    @staticmethod
    def _compute_screen_thumb_delta(prev_thumb: Any, curr_thumb: Any) -> float:
        if prev_thumb is None or curr_thumb is None:
            return 0.0
        try:
            from perla.vision.screen_watcher import compute_frame_delta

            return float(compute_frame_delta(prev_thumb, curr_thumb))
        except Exception as exc:
            logger.debug("compute_frame_delta failed: %s", exc)
            return 0.0

    def _wait_for_expected_url(
        self,
        step: GuidedStep,
        *,
        idx: int,
        total_steps: int,
        pill_visible: bool = True,
    ) -> tuple[str, Optional[dict[str, Any]]]:
        """Guard a step with `expected_url_contains` before highlighting so Perla never points at the wrong page."""
        expected = (step.expected_url_contains or "").strip()
        if not expected:
            return ("matched", None)
        if sys.platform != "darwin" and not self._has_custom_screen_state_fn:
            return ("matched", None)

        state = self._read_screen_state(need_thumb=False)
        curr_url = str(state.get("url") or "").strip()
        if expected.lower() in curr_url.lower():
            return ("matched", None)

        prompt_label = f"Open page ({expected}) to continue, or click Next →"
        if not pill_visible or idx == 0:
            self._point_interactive(
                step,
                idx=idx,
                total_steps=total_steps,
                live_x=step.x,
                live_y=step.y,
                live_box=None,
                speaking=False,
                paused=False,
                depth=0,
                label=prompt_label,
                auto_advance_s=0.0,
                quiz=None,
                annotations=[],
            )
        else:
            self._update_pill_interactive(
                step,
                idx=idx,
                total_steps=total_steps,
                speaking=False,
                paused=False,
                depth=0,
                label=prompt_label,
                auto_advance_s=0.0,
                quiz=None,
            )

        deadline = time.monotonic() + self.screen_change_timeout_s
        while time.monotonic() < deadline:
            if self.cancel_event.is_set():
                return ("tour_cancelled", None)
            poll_end = min(deadline, time.monotonic() + self.screen_change_poll_s)
            while time.monotonic() < poll_end:
                if self.cancel_event.is_set():
                    return ("tour_cancelled", None)
                rem = max(0.005, min(0.025, poll_end - time.monotonic()))
                try:
                    act_item = self._action_queue.get(timeout=rem)
                except queue.Empty:
                    continue
                act_name = str(act_item.get("action") or "").strip().lower()
                if act_name in ("stop", "prev", "next"):
                    return ("action", act_item)
                # Hold on non-navigation actions (pause/explain/ask/doubt_pause) so they never bypass URL guard
                self._speech_cancel_event.clear()
                continue
            state = self._read_screen_state(need_thumb=False)
            curr_url = str(state.get("url") or "").strip()
            if expected.lower() in curr_url.lower():
                settle_deadline = time.monotonic() + self.screen_change_settle_s
                while time.monotonic() < settle_deadline:
                    if self.cancel_event.is_set():
                        return ("tour_cancelled", None)
                    rem = max(0.005, min(0.025, settle_deadline - time.monotonic()))
                    try:
                        act_item = self._action_queue.get(timeout=rem)
                    except queue.Empty:
                        continue
                    act_name = str(act_item.get("action") or "").strip().lower()
                    if act_name in ("stop", "prev", "next"):
                        return ("action", act_item)
                    self._speech_cancel_event.clear()
                    continue
                if self.cancel_event.is_set():
                    return ("tour_cancelled", None)
                return ("matched", None)

        return ("timeout", None)

    def _wait_for_user_screen_change(
        self,
        step: GuidedStep,
        *,
        idx: int,
        total_steps: int,
        depth: int,
        current_label: str,
        quiz_state: Optional[dict[str, Any]],
        baseline_state: dict[str, Any],
        expected_next_url: str = "",
    ) -> tuple[str, Optional[dict[str, Any]]]:
        """Hands-on Co-Pilot wait: detects live URL change or pixel delta >= threshold, waking instantly on pill actions."""
        base_cue = (current_label or step.label or "").strip()
        wait_cue = (
            f"{base_cue} · Tum yahan click karo! (or Next →)"
            if base_cue
            else "Tum yahan click karo! (or Next →)"
        )
        self._update_pill_interactive(
            step,
            idx=idx,
            total_steps=total_steps,
            speaking=False,
            paused=False,
            depth=depth,
            label=wait_cue,
            auto_advance_s=0.0,
            quiz=quiz_state,
        )
        with self._step_lock:
            lx, ly, lbox = self._current_live_coords
        self._save_context(
            active=True,
            step=step,
            step_index=idx,
            total_steps=total_steps,
            live_x=lx,
            live_y=ly,
            live_box=lbox,
            paused=False,
            explain_depth=depth,
            label=wait_cue,
            doubt_mode=False,
            speaking=False,
        )

        baseline_url = str(baseline_state.get("url") or "").strip()
        baseline_thumb = baseline_state.get("thumb")
        next_url_sub = (expected_next_url or "").strip().lower()
        deadline = time.monotonic() + self.screen_change_timeout_s

        while True:
            if self.cancel_event.is_set():
                return ("tour_cancelled", None)
            try:
                act_item = self._action_queue.get_nowait()
                return ("action", act_item)
            except queue.Empty:
                pass

            curr = self._read_screen_state()
            curr_url = str(curr.get("url") or "").strip()
            curr_thumb = curr.get("thumb")

            if not baseline_url and curr_url and not next_url_sub:
                baseline_url = curr_url
            if baseline_thumb is None and curr_thumb is not None:
                baseline_thumb = curr_thumb

            url_changed = bool(curr_url and baseline_url and curr_url != baseline_url)
            if (
                not url_changed
                and next_url_sub
                and curr_url
                and (next_url_sub in curr_url.lower())
                and (next_url_sub not in baseline_url.lower())
            ):
                url_changed = True

            pixel_changed = False
            if not url_changed and baseline_thumb is not None and curr_thumb is not None:
                delta = self._compute_screen_thumb_delta(baseline_thumb, curr_thumb)
                if delta >= self.screen_change_threshold:
                    pixel_changed = True

            if (url_changed or pixel_changed) and next_url_sub and curr_url:
                if next_url_sub not in curr_url.lower():
                    url_changed = False
                    pixel_changed = False

            if url_changed or pixel_changed:
                settle_deadline = time.monotonic() + self.screen_change_settle_s
                while time.monotonic() < settle_deadline:
                    if self.cancel_event.is_set():
                        return ("tour_cancelled", None)
                    rem = max(0.005, min(0.025, settle_deadline - time.monotonic()))
                    try:
                        act_item = self._action_queue.get(timeout=rem)
                        return ("action", act_item)
                    except queue.Empty:
                        continue
                if self.cancel_event.is_set():
                    return ("tour_cancelled", None)
                try:
                    act_item = self._action_queue.get_nowait()
                    return ("action", act_item)
                except queue.Empty:
                    pass
                return ("screen_changed", None)

            if time.monotonic() >= deadline:
                return ("timeout", None)

            poll_end = min(deadline, time.monotonic() + self.screen_change_poll_s)
            while time.monotonic() < poll_end:
                if self.cancel_event.is_set():
                    return ("tour_cancelled", None)
                rem = max(0.005, min(0.025, poll_end - time.monotonic()))
                try:
                    act_item = self._action_queue.get(timeout=rem)
                    return ("action", act_item)
                except queue.Empty:
                    continue

    def _resolve_step_target(
        self,
        step: GuidedStep,
    ) -> tuple[float, float, Optional[tuple[float, float]], Optional[dict[str, Any]]]:
        """Resolve live `(x, y, box)` via `anchor_tracker` (if provided) or `window_bounds_fn`.

        Returns `(live_x, live_y, live_box, mismatch_info)` where `mismatch_info` is non-None
        when `anchor_tracker` detects `status in ('tab_switched', 'app_switched')`, or
        `status == 'anchor_not_found'` when `step.require_anchor_match=True` still falls back
        after retrying once (`anchor_retry_delay_s`).
        """
        if self.anchor_tracker is not None and callable(getattr(self.anchor_tracker, "resolve", None)):
            try:
                res = self.anchor_tracker.resolve(
                    step.anchor,
                    fallback_x=step.x,
                    fallback_y=step.y,
                    fallback_box=step.box,
                )
                status = str(getattr(res, "status", "") or "").strip().lower()
                if status in ("tab_switched", "app_switched"):
                    mismatch = {
                        "status": status,
                        "app": str(getattr(res, "tab_mismatch_app", "") or ""),
                        "url": str(getattr(res, "tab_mismatch_url", "") or ""),
                    }
                    return (step.x, step.y, step.box, mismatch)

                anchor_text = str((step.anchor or {}).get("anchor_text") or "").strip()
                if step.require_anchor_match and anchor_text and status == "fallback":
                    # Retry once after brief settle delay (new page/section may still be loading/scrolling)
                    if self.interactive:
                        wait_res = self._interactive_wait_for_glide_or_action(
                            self.anchor_retry_delay_s
                        )
                        if wait_res == "tour_cancelled":
                            return (step.x, step.y, step.box, None)
                    else:
                        if self._interruptible_wait(self.anchor_retry_delay_s):
                            return (step.x, step.y, step.box, None)

                    res = self.anchor_tracker.resolve(
                        step.anchor,
                        fallback_x=step.x,
                        fallback_y=step.y,
                        fallback_box=step.box,
                    )
                    status = str(getattr(res, "status", "") or "").strip().lower()
                    if status in ("tab_switched", "app_switched"):
                        mismatch = {
                            "status": status,
                            "app": str(getattr(res, "tab_mismatch_app", "") or ""),
                            "url": str(getattr(res, "tab_mismatch_url", "") or ""),
                        }
                        return (step.x, step.y, step.box, mismatch)
                    if status == "fallback":
                        return (
                            step.x,
                            step.y,
                            step.box,
                            {
                                "status": "anchor_not_found",
                                "anchor_text": anchor_text,
                            },
                        )

                rx = _validate_coord(getattr(res, "x", step.x))
                ry = _validate_coord(getattr(res, "y", step.y))
                rbox = _normalize_box(getattr(res, "box", step.box))
                return (
                    round(rx, 2) if rx is not None else step.x,
                    round(ry, 2) if ry is not None else step.y,
                    rbox if rbox is not None else step.box,
                    None,
                )
            except Exception as exc:
                logger.debug("anchor_tracker.resolve failed: %s", exc)
        lx, ly, lbox = resolve_step_coordinates(step, self._window_bounds_fn)
        return (lx, ly, lbox, None)

    def _build_prefetch_jobs(
        self,
        normalized: list[GuidedStep],
        idx: int,
        *,
        current_depth: int = 0,
    ) -> list[tuple[tuple[str, str, int], str]]:
        """Build priority-ordered speculative prefetch jobs for the post-synthesis idle window."""
        jobs: list[tuple[tuple[str, str, int], str]] = []
        if 0 <= idx < len(normalized):
            cur = normalized[idx]
            # Priority 1: Next explain layer (`explain_layers[0]` at depth 0)
            if current_depth < len(cur.explain_layers):
                jobs.append(((cur.id, "explain", current_depth + 1), cur.explain_layers[current_depth]))
            # Priority 2: Next step's speech (or first beat)
            if idx + 1 < len(normalized):
                nxt = normalized[idx + 1]
                if nxt.beats:
                    jobs.append(((nxt.id, "beat", 0), nxt.beats[0].speech))
                elif nxt.speech:
                    jobs.append(((nxt.id, "speech", 0), nxt.speech))
            # Priority 3: Micro-quiz feedback clips
            if cur.check_question:
                fc = cur.check_question.get("feedback_correct") or ""
                fw = cur.check_question.get("feedback_wrong") or ""
                if fc:
                    jobs.append(((cur.id, "quiz_correct", 0), str(fc)))
                if fw:
                    jobs.append(((cur.id, "quiz_wrong", 0), str(fw)))
        return jobs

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

        if action in (
            "next",
            "prev",
            "explain",
            "pause",
            "resume",
            "ask",
            "quiz_answer",
            "feynman_done",
            "reveal",
        ):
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
        cache_key: Optional[tuple[str, str, int]] = None,
        prefetch_jobs: Optional[list[tuple[tuple[str, str, int], str]]] = None,
    ) -> bool:
        """Synthesize and play `text` using `self.tts_engine` + `self.playback`, passing `step_cancel`."""
        tts = self.tts_engine
        pb = self.playback
        pcache = self._prefetch_cache

        # 0. Check MLX-safe speculative prefetch cache for 0ms synthesis latency hit
        if pcache is not None and pb is not None:
            if cache_key is not None:
                cached = pcache.get(cache_key)
                if cached is not None:
                    pcm, sr = cached
                    if prefetch_jobs:
                        pcache.mark_foreground_synthesis_done(prefetch_jobs)
                    if hasattr(pb, "play_pcm_stream"):
                        play_stream = pb.play_pcm_stream
                        res = (
                            play_stream(iter([(pcm, sr)]), cancel_event=step_cancel)
                            if _accepts_kwarg(play_stream, "cancel_event")
                            else play_stream(iter([(pcm, sr)]))
                        )
                        if step_cancel.is_set() or self.cancel_event.is_set() or res is False:
                            return False
                        return True
                    return self._play_samples(pcm, sr, step_cancel=step_cancel)
            # Cache miss OR unkeyed foreground synthesis (`cache_key is None`):
            # ALWAYS preempt any active background prefetch BEFORE touching TTS engine!
            pcache.mark_foreground_start()

        synthesis_scheduled = False
        try:
            # 1. Streaming TTS + streaming PCM playback (Qwen3 / Edge + AudioPlayback)
            if (
                hasattr(tts, "synthesize_stream")
                and pb is not None
                and hasattr(pb, "play_pcm_stream")
            ):
                synth_stream = tts.synthesize_stream
                raw_chunks = (
                    synth_stream(text, cancel_event=step_cancel)
                    if _accepts_kwarg(synth_stream, "cancel_event")
                    else synth_stream(text)
                )

                def _monitored_chunks() -> Any:
                    nonlocal synthesis_scheduled
                    try:
                        for item in raw_chunks:
                            yield item
                    finally:
                        if hasattr(raw_chunks, "close"):
                            try:
                                raw_chunks.close()
                            except Exception:
                                pass
                    # Foreground synthesis finished cleanly -> trigger idle-window prefetch!
                    if (
                        pcache is not None
                        and not step_cancel.is_set()
                        and not self.cancel_event.is_set()
                    ):
                        synthesis_scheduled = True
                        if prefetch_jobs:
                            pcache.mark_foreground_synthesis_done(prefetch_jobs)
                        else:
                            pcache.mark_foreground_ended_without_schedule()

                chunks = _monitored_chunks() if pcache is not None else raw_chunks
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
                if pcache is not None:
                    synthesis_scheduled = True
                    if prefetch_jobs:
                        pcache.mark_foreground_synthesis_done(prefetch_jobs)
                    else:
                        pcache.mark_foreground_ended_without_schedule()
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
                if pcache is not None:
                    synthesis_scheduled = True
                    if prefetch_jobs:
                        pcache.mark_foreground_synthesis_done(prefetch_jobs)
                    else:
                        pcache.mark_foreground_ended_without_schedule()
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
        finally:
            if pcache is not None and not synthesis_scheduled:
                pcache.mark_foreground_ended_without_schedule()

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

    def _speak_text_interactive(
        self,
        text: str,
        *,
        step_label: str = "",
        cache_key: Optional[tuple[str, str, int]] = None,
        prefetch_jobs: Optional[list[tuple[tuple[str, str, int], str]]] = None,
    ) -> str:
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
                cache_key=cache_key,
                prefetch_jobs=prefetch_jobs,
            )
            if self.cancel_event.is_set():
                return "tour_cancelled"
            if self._speech_cancel_event.is_set() or not ok:
                return "speech_barged"
            return "completed"
        finally:
            watcher_stop.set()
            watcher.join(timeout=0.3)

    def _apply_beat_visuals(
        self,
        step: GuidedStep,
        *,
        idx: int,
        beat_idx: int,
        beat: GuidedBeat,
        total_steps: int,
        live_x: float,
        live_y: float,
        live_box: Optional[tuple[float, float]],
        depth: int,
        paused: bool,
        quiz_state: Optional[dict[str, Any]],
        base_annotations: list[dict[str, Any]],
    ) -> None:
        bx = beat.x if beat.x is not None else live_x
        by = beat.y if beat.y is not None else live_y
        bbox = beat.box if beat.box is not None else live_box
        beat_label = (
            beat.label
            if beat.label is not None and beat.label != ""
            else format_concise_visual_cue(step.label, beat.speech)
        )
        merged_anns = [*base_annotations, *beat.annotations]
        with self._step_lock:
            self._current_beat_index = beat_idx
            self._current_beat_speech = beat.speech
            self._current_live_coords = (bx, by, bbox)
            if merged_anns:
                self._current_annotations = [dict(a) for a in merged_anns]

        if self.interactive:
            self._point_interactive(
                step,
                idx=idx,
                total_steps=total_steps,
                live_x=bx,
                live_y=by,
                live_box=bbox,
                speaking=True,
                paused=paused,
                depth=depth,
                label=beat_label,
                auto_advance_s=0.0,
                quiz=quiz_state,
                glide_override=beat.glide,
                annotations=merged_anns if merged_anns else None,
            )
            self._update_pill_interactive(
                step,
                idx=idx,
                total_steps=total_steps,
                speaking=True,
                paused=paused,
                depth=depth,
                label=beat_label,
                auto_advance_s=0.0,
                quiz=quiz_state,
                highlight_phrase=beat.label or "",
            )
        else:
            pt_payload: dict[str, Any] = {
                "label": beat_label,
                "badge": step.badge,
                "duration": STEP_POINTER_DURATION_S,
                "style": step.style,
                "glide": beat.glide,
                "box": list(bbox) if bbox is not None else None,
            }
            if merged_anns:
                pt_payload["annotations"] = [dict(a) for a in merged_anns]
            pt_kw = _filter_supported_kwargs(self.pointer.point, pt_payload)
            self.pointer.point(bx, by, **pt_kw)

        if merged_anns:
            self._send_annotations(merged_anns)

        self._save_context(
            active=True,
            step=step,
            step_index=idx,
            total_steps=total_steps,
            live_x=bx,
            live_y=by,
            live_box=bbox,
            paused=paused,
            explain_depth=depth,
            label=beat_label,
            beat_index=beat_idx,
            beat_speech=beat.speech,
            doubt_mode=self._doubt_active.is_set(),
            speaking=not paused,
        )

    def _speak_step_beats(
        self,
        step: GuidedStep,
        *,
        idx: int,
        total_steps: int,
        live_x: float,
        live_y: float,
        live_box: Optional[tuple[float, float]],
        depth: int,
        paused: bool,
        quiz_state: Optional[dict[str, Any]],
        base_annotations: list[dict[str, Any]],
        normalized: list[GuidedStep],
        start_beat_idx: int = 0,
    ) -> str:
        """Speak sub-step `step.beats` with hardware sample-index marker sync or clean fallback."""
        beats = step.beats
        if not beats or start_beat_idx >= len(beats):
            return "completed"

        step_cancel = self._speech_cancel_event if self.interactive else self.cancel_event
        tts = self.tts_engine
        pb = self.playback
        pcache = self._prefetch_cache
        prefetch_jobs = self._build_prefetch_jobs(normalized, idx, current_depth=depth)

        # Path A: Hardware-synced `_TurnAudioStream` with sample-index markers
        begin_turn_fn = getattr(pb, "begin_turn_stream", None) if pb is not None else None
        if (
            callable(begin_turn_fn)
            and tts is not None
            and (hasattr(tts, "synthesize_stream") or hasattr(tts, "synthesize"))
        ):
            turn_stream = None
            try:
                turn_stream = (
                    begin_turn_fn(cancel_event=step_cancel)
                    if _accepts_kwarg(begin_turn_fn, "cancel_event")
                    else begin_turn_fn()
                )
            except Exception as exc:
                logger.debug("begin_turn_stream unavailable, falling back to sequential beats: %s", exc)
                turn_stream = None

            if (
                turn_stream is not None
                and hasattr(turn_stream, "schedule_marker")
                and hasattr(turn_stream, "feed_clause")
            ):
                if pcache is not None:
                    pcache.mark_foreground_start()
                aborted = False
                try:
                    for b_idx in range(start_beat_idx, len(beats)):
                        if self.cancel_event.is_set() or step_cancel.is_set():
                            aborted = True
                            break
                        beat = beats[b_idx]
                        pre_shift_ms = min(140.0, float(beat.glide) * 300.0)

                        def _make_reach_cb(
                            _bi: int = b_idx,
                            _b: GuidedBeat = beat,
                        ) -> Callable[[], None]:
                            def _on_reach() -> None:
                                if self.cancel_event.is_set() or step_cancel.is_set():
                                    return
                                self._apply_beat_visuals(
                                    step,
                                    idx=idx,
                                    beat_idx=_bi,
                                    beat=_b,
                                    total_steps=total_steps,
                                    live_x=live_x,
                                    live_y=live_y,
                                    live_box=live_box,
                                    depth=depth,
                                    paused=paused,
                                    quiz_state=quiz_state,
                                    base_annotations=base_annotations,
                                )

                            return _on_reach

                        # Build chunk iterator for this beat (checking prefetch cache first)
                        beat_key = (step.id, "beat", b_idx)
                        cached = pcache.get(beat_key) if pcache is not None else None
                        if cached is not None:
                            chunk_iter: Any = iter([cached])
                        elif hasattr(tts, "synthesize_stream"):
                            synth_stream = tts.synthesize_stream
                            chunk_iter = (
                                synth_stream(beat.speech, cancel_event=step_cancel)
                                if _accepts_kwarg(synth_stream, "cancel_event")
                                else synth_stream(beat.speech)
                            )
                        else:
                            synth = tts.synthesize
                            out = (
                                synth(beat.speech, cancel_event=step_cancel)
                                if _accepts_kwarg(synth, "cancel_event")
                                else synth(beat.speech)
                            )
                            if isinstance(out, tuple) and len(out) >= 2:
                                chunk_iter = iter([(out[0], int(out[1]))])
                            else:
                                chunk_iter = iter([(out, 24000)])

                        prev_pause_ms = (
                            beats[b_idx - 1].pause_after_ms if b_idx > start_beat_idx else 0
                        )
                        feed_kw = _filter_supported_kwargs(
                            turn_stream.feed_clause,
                            {
                                "cancel_event": step_cancel,
                                "pause_ms": prev_pause_ms,
                                "on_playback_reach": _make_reach_cb(),
                                "marker_pre_shift_ms": pre_shift_ms,
                            },
                        )
                        ok = turn_stream.feed_clause(chunk_iter, **feed_kw)
                        if not ok or self.cancel_event.is_set() or step_cancel.is_set():
                            aborted = True
                            break

                    if not aborted and pcache is not None:
                        if prefetch_jobs:
                            pcache.mark_foreground_synthesis_done(prefetch_jobs)
                        else:
                            pcache.mark_foreground_ended_without_schedule()
                finally:
                    if aborted and pcache is not None:
                        pcache.mark_foreground_ended_without_schedule()
                    try:
                        turn_stream.finish(aborted=aborted or self.cancel_event.is_set() or step_cancel.is_set())
                    except Exception:
                        pass

                if self.cancel_event.is_set():
                    return "tour_cancelled"
                if aborted or step_cancel.is_set():
                    return "speech_barged"
                return "completed"

        # Path B: Clean sequential fallback for mock/simple playback or no-TTS mode
        for b_idx in range(start_beat_idx, len(beats)):
            if self.cancel_event.is_set():
                return "tour_cancelled"
            if self.interactive and (self._speech_cancel_event.is_set() or not self._action_queue.empty()):
                return "speech_barged"
            beat = beats[b_idx]
            self._apply_beat_visuals(
                step,
                idx=idx,
                beat_idx=b_idx,
                beat=beat,
                total_steps=total_steps,
                live_x=live_x,
                live_y=live_y,
                live_box=live_box,
                depth=depth,
                paused=paused,
                quiz_state=quiz_state,
                base_annotations=base_annotations,
            )
            is_last_beat = b_idx == (len(beats) - 1)
            beat_prefetch = prefetch_jobs if is_last_beat else None
            if self.interactive:
                res = self._speak_text_interactive(
                    beat.speech,
                    step_label=beat.label or step.label,
                    cache_key=(step.id, "beat", b_idx),
                    prefetch_jobs=beat_prefetch,
                )
                if res != "completed":
                    return res
            else:
                if self.tts_engine is None:
                    if self._interruptible_wait(self.no_tts_wait_s):
                        return "tour_cancelled"
                elif beat.speech:
                    ok = self._dispatch_tts_playback(
                        beat.speech,
                        step_cancel=self.cancel_event,
                        step_label=beat.label or step.label,
                        cache_key=(step.id, "beat", b_idx),
                        prefetch_jobs=beat_prefetch,
                    )
                    if not ok:
                        return "tour_cancelled"

            if not is_last_beat and beat.pause_after_ms > 0:
                pause_s = beat.pause_after_ms / 1000.0
                if self.interactive:
                    wres = self._interactive_wait_for_glide_or_action(pause_s)
                    if wres == "tour_cancelled":
                        return "tour_cancelled"
                    if wres == "action":
                        return "speech_barged"
                else:
                    if self._interruptible_wait(pause_s):
                        return "tour_cancelled"

        return "completed"

    def _run_feynman_checkin(
        self,
        step: GuidedStep,
        *,
        idx: int,
        total_steps: int,
        depth: int,
        current_label: str,
        quiz_state: Optional[dict[str, Any]],
    ) -> str:
        """Run a Voice Feynman Check-In after a step, restoring the pill cleanly afterward."""
        cfg = step.feynman_check
        if not cfg:
            return "completed"
        duration_s = float(cfg.get("duration_s", 25.0))
        prompt = str(cfg.get("prompt") or "Explain this concept in your own words!")
        self._update_pill_interactive(
            step,
            idx=idx,
            total_steps=total_steps,
            speaking=False,
            paused=False,
            depth=depth,
            label=prompt,
            auto_advance_s=0.0,
            quiz=quiz_state,
            feynman_mode=True,
            feynman_remaining_s=duration_s,
        )
        try:
            if self.on_feynman_capture is not None:
                try:
                    eval_res = self.on_feynman_capture(idx, step, dict(cfg))
                except Exception as exc:
                    logger.warning("on_feynman_capture failed on step %d: %s", idx, exc)
                    eval_res = None
                if isinstance(eval_res, dict):
                    raw_rating = eval_res.get("rating")
                    if isinstance(raw_rating, int) and not isinstance(raw_rating, bool):
                        rating = max(1, min(4, raw_rating))
                        if rating <= 2:
                            self.quiz_wrong_or_doubts += 1
                        if self.mentor_store is not None:
                            card_id, _cid = self._ensure_mentor_card_for_step(step)
                            record_fn = getattr(self.mentor_store, "record_review", None)
                            if card_id is not None and callable(record_fn):
                                try:
                                    record_fn(
                                        card_id,
                                        rating,
                                        channel="visual_tour",
                                        hints_used=depth,
                                        missing_points=eval_res.get("missing_points") or [],
                                        error_pattern=str(eval_res.get("error_pattern") or ""),
                                        user_answer_brief=str(
                                            eval_res.get("transcript") or eval_res.get("summary") or ""
                                        ),
                                    )
                                except Exception as exc:
                                    logger.warning("Feynman MentorStore.record_review failed: %s", exc)
                        if rating <= 2:
                            err_pat = str(eval_res.get("error_pattern") or "")
                            if not err_pat and eval_res.get("missing_points"):
                                err_pat = f"Feynman missed: {eval_res['missing_points'][0]}"
                            if err_pat:
                                self._record_mentor_weak_point(
                                    step,
                                    pattern=err_pat,
                                    evidence=str(eval_res.get("transcript") or "")[:180],
                                    severity=2,
                                )
                    fb_speech = str(eval_res.get("feedback_speech") or "").strip()
                    if fb_speech and not self.cancel_event.is_set():
                        self._speech_cancel_event.clear()
                        sp_res = self._speak_text_interactive(fb_speech, step_label=current_label or step.label)
                        if sp_res == "tour_cancelled":
                            return "tour_cancelled"
                return "tour_cancelled" if self.cancel_event.is_set() else "completed"

            # No capture callback: wait cleanly for feynman_done / next / stop or timeout
            deadline = time.monotonic() + duration_s
            while time.monotonic() < deadline and not self.cancel_event.is_set():
                rem = max(0.01, min(0.05, deadline - time.monotonic()))
                try:
                    item = self._action_queue.get(timeout=rem)
                except queue.Empty:
                    continue
                act = str(item.get("action") or "").strip().lower()
                if act == "stop":
                    self._set_abort_reason("user_stopped")
                    self.cancel_event.set()
                    return "tour_cancelled"
                if act in ("feynman_done", "next"):
                    return "completed"
                # Re-queue unrelated actions for main loop
                self._action_queue.put(item)
                return "completed"
            return "tour_cancelled" if self.cancel_event.is_set() else "completed"
        finally:
            self._update_pill_interactive(
                step,
                idx=idx,
                total_steps=total_steps,
                speaking=False,
                paused=False,
                depth=depth,
                label=current_label,
                auto_advance_s=0.0,
                quiz=quiz_state,
                feynman_mode=False,
                feynman_remaining_s=0.0,
            )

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
        style_override: Optional[str] = None,
        glide_override: Optional[float] = None,
        annotations: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        v2_kwargs: dict[str, Any] = {
            "label": label,
            "badge": step.badge,
            "duration": 0.0,
            "style": style_override if style_override is not None else step.style,
            "glide": glide_override if glide_override is not None else step.glide,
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
        if annotations is not None:
            copied_anns = [dict(a) for a in annotations]
            v2_kwargs["annotations"] = copied_anns
            with self._step_lock:
                self._current_annotations = list(copied_anns)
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
        style_override: Optional[str] = None,
        highlight_phrase: Optional[str] = None,
        doubt_mode: Optional[bool] = None,
        feynman_mode: Optional[bool] = None,
        feynman_remaining_s: Optional[float] = None,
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
        if style_override is not None:
            pill_kwargs["style"] = style_override
        if highlight_phrase is not None:
            pill_kwargs["highlight_phrase"] = highlight_phrase
        if doubt_mode is not None:
            pill_kwargs["doubt_mode"] = bool(doubt_mode)
        if feynman_mode is not None:
            pill_kwargs["feynman_mode"] = bool(feynman_mode)
        if feynman_remaining_s is not None:
            pill_kwargs["feynman_remaining_s"] = round(max(0.0, float(feynman_remaining_s)), 2)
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
        beat_index: Optional[int] = None,
        beat_speech: Optional[str] = None,
        doubt_mode: bool = False,
        speaking: bool = False,
    ) -> None:
        if self.context_file is None:
            return
        with self._context_write_lock:
            try:
                if not active or step is None:
                    write_active_tour_context(
                        self.context_file,
                        active=False,
                        pid=os.getpid(),
                        speaking=False,
                    )
                else:
                    eff_doubt = bool(doubt_mode or self._doubt_active.is_set())
                    eff_paused = bool(paused or eff_doubt)
                    eff_speaking = bool(speaking and not eff_paused)
                    b_idx = self._current_beat_index if beat_index is None else int(beat_index)
                    b_speech = self._current_beat_speech if beat_speech is None else str(beat_speech)
                    write_active_tour_context(
                        self.context_file,
                        active=True,
                        pid=os.getpid(),
                        speaking=eff_speaking,
                        step_index=step_index,
                        total_steps=total_steps,
                        step_id=step.id,
                        badge=step.badge,
                        label=step.label if label is None else label,
                        speech=step.speech,
                        x=step.x if live_x is None else live_x,
                        y=step.y if live_y is None else live_y,
                        box=step.box if live_box is None else live_box,
                        paused=eff_paused,
                        explain_depth=explain_depth,
                        beat_index=b_idx,
                        beat_speech=b_speech,
                        concept_id=step.concept_id,
                        lesson_topic=self.lesson_topic or step.badge,
                        doubt_mode=eff_doubt,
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
        """Interactive Tier 1 + Tier 2 + V3 state machine with beats, prefetch, CFI, doubt, Feynman & Mentor sync."""
        total_steps = len(normalized)
        completed_indices: set[int] = set(range(start))
        last_completed_step: Optional[int] = (start - 1) if start > 0 else None
        self._clear_abort_reason()
        self._speech_cancel_event.clear()
        self._drain_action_queue()
        self._doubt_active.clear()
        self._doubt_resume_event.set()
        self._logged_deep_explain_steps.clear()
        self._session_weak_points.clear()
        self._tour_start_ts = time.time()
        try:
            self._steps_snapshot_json = json.dumps([asdict(s) for s in normalized], ensure_ascii=False)
        except Exception:
            self._steps_snapshot_json = ""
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
        pill_shown = False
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
                with self._step_lock:
                    prev_annotations = bool(self._current_annotations)
                    self._current_step_index = idx
                    self._current_step_obj = step
                    self._current_total_steps = total_steps
                    self._current_beat_index = 0
                    self._current_beat_speech = step.beats[0].speech if step.beats else step.speech
                    self._current_explain_depth = 0
                    self._current_annotations = []
                self._drain_stale_actions(idx)
                if self._action_queue.empty():
                    self._speech_cancel_event.clear()

                # Optional pre-step URL guard so Perla waits if user is still on the previous page
                url_guard_timed_out = False
                if step.expected_url_contains:
                    if prev_annotations:
                        self._send_annotations([])
                        prev_annotations = False
                    url_outcome, url_action = self._wait_for_expected_url(
                        step,
                        idx=idx,
                        total_steps=total_steps,
                        pill_visible=pill_shown,
                    )
                    if not pill_shown and url_outcome != "matched":
                        pill_shown = True
                    if url_outcome == "tour_cancelled":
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
                    if url_outcome == "action" and url_action is not None:
                        u_act = str(url_action.get("action") or "").strip().lower()
                        if u_act == "stop":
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
                        if u_act == "prev":
                            self.prev_rewinds += 1
                            idx = max(0, idx - 1)
                            continue
                    elif url_outcome == "timeout":
                        url_guard_timed_out = True

                live_x, live_y, live_box, anchor_mismatch = self._resolve_step_target(step)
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

                self.steps_seen += 1

                depth = 0
                anchor_not_found = (
                    anchor_mismatch is not None
                    and anchor_mismatch.get("status") == "anchor_not_found"
                )
                paused = anchor_mismatch is not None or url_guard_timed_out
                doubt_mode = False
                current_label = (
                    format_concise_visual_cue(step.label, step.speech)
                    if (len(step.label) > 110 and step.speech)
                    else step.label
                )
                if anchor_not_found and anchor_mismatch is not None:
                    missing_txt = anchor_mismatch.get("anchor_text") or step.label or step.id
                    current_label = f"Scroll down / open tab to see {missing_txt}, then click Next →"
                elif anchor_mismatch is not None:
                    mm_target = anchor_mismatch.get("app") or anchor_mismatch.get("url") or "another window"
                    current_label = (
                        f"Paused ({anchor_mismatch['status']}: {mm_target}) — return & click ▶ Resume"
                    )
                elif url_guard_timed_out:
                    current_label = (
                        f"Open page ({step.expected_url_contains}) to continue, then click ▶ Resume"
                    )
                quiz_state: Optional[dict[str, Any]] = (
                    dict(step.check_question) if step.check_question is not None else None
                )
                quiz_answered = False
                feynman_done = False
                occlusion_active = (
                    step.challenge_mode == "predict"
                    and live_box is not None
                    and not anchor_not_found
                )
                occlusion_revealed = False
                step_completed_notified = False
                beats_completed = not bool(step.beats)
                screen_change_timed_out = False
                step_baseline_screen: Optional[dict[str, Any]] = None
                if step.wait_for_screen_change:
                    self._last_screen_state_url = None
                    step_baseline_screen = self._read_screen_state()

                with self._step_lock:
                    self._current_live_coords = (live_x, live_y, live_box)

                base_annotations = [dict(a) for a in step.annotations]
                occlusion_ann: Optional[dict[str, Any]] = None
                if occlusion_active and live_box is not None:
                    occlusion_ann = {
                        "type": "occlusion",
                        "id": f"occ_{step.id}",
                        "x": live_x,
                        "y": live_y,
                        "w": live_box[0],
                        "h": live_box[1],
                        "prompt": "Predict?",
                        "revealed": False,
                    }
                initial_annotations: list[dict[str, Any]] = (
                    [*base_annotations, occlusion_ann]
                    if occlusion_ann is not None
                    else list(base_annotations)
                )

                def _reveal_occlusion(is_correct: bool = True) -> None:
                    nonlocal occlusion_revealed
                    if not occlusion_active or occlusion_revealed or occlusion_ann is None:
                        return
                    occlusion_revealed = True
                    rev_occ = {**occlusion_ann, "revealed": True}
                    stamp = {
                        "type": "stamp",
                        "id": f"stamp_{step.id}",
                        "kind": "green_flag" if is_correct else "red_flag",
                        "x": live_x,
                        "y": live_y,
                        "text": "GREEN FLAG" if is_correct else "RED FLAG",
                    }
                    self._send_annotations([*base_annotations, rev_occ, stamp])

                def _mark_step_completed() -> None:
                    nonlocal last_completed_step, step_completed_notified
                    completed_indices.add(idx)
                    if last_completed_step is None or idx > last_completed_step:
                        last_completed_step = idx
                    is_all_done = len(completed_indices) >= total_steps
                    self._save_state(
                        last_completed_step=last_completed_step,
                        total_steps=total_steps,
                        completed=is_all_done,
                        interrupted_at=None,
                        reason="in_progress" if not is_all_done else "completed",
                    )
                    self._save_mentor_lesson_checkpoint(
                        step_index=idx,
                        beat_index=self._current_beat_index,
                        explain_depth=depth,
                        completed=is_all_done,
                        fallback_topic=step.badge,
                    )
                    if not step_completed_notified:
                        step_completed_notified = True
                        if self.on_step_complete is not None:
                            try:
                                self.on_step_complete(idx, step)
                            except Exception:
                                pass

                will_speak_initial = bool(
                    not paused
                    and (
                        step.speech
                        or step.beats
                        or step.wait_for_screen_change
                        or self.tts_engine is None
                    )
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
                    explain_depth=0,
                    label=current_label,
                    beat_index=0,
                    beat_speech=step.beats[0].speech if step.beats else step.speech,
                    doubt_mode=False,
                    speaking=will_speak_initial,
                )

                if self.on_step_start is not None:
                    try:
                        self.on_step_start(idx, step)
                    except Exception:
                        pass

                # Show interactive persistent pill (duration=0.0 -> stays open until hidden).
                # ALWAYS explicitly pass `annotations=initial_annotations` (including `[]` when empty!)
                # so Window A arrows/stamps from previous steps never linger on subsequent steps.
                if anchor_not_found:
                    if idx == 0 or not pill_shown:
                        self._point_interactive(
                            step,
                            idx=idx,
                            total_steps=total_steps,
                            live_x=live_x,
                            live_y=live_y,
                            live_box=None,
                            speaking=False,
                            paused=True,
                            depth=0,
                            label=current_label,
                            auto_advance_s=0.0,
                            quiz=quiz_state,
                            annotations=[],
                        )
                        pill_shown = True
                    else:
                        # Avoid silently jumping the pointer onto bogus fallback coords when pill is already visible
                        self._update_pill_interactive(
                            step,
                            idx=idx,
                            total_steps=total_steps,
                            speaking=False,
                            paused=True,
                            depth=0,
                            label=current_label,
                            auto_advance_s=0.0,
                            quiz=quiz_state,
                        )
                    self._send_annotations([])
                else:
                    self._point_interactive(
                        step,
                        idx=idx,
                        total_steps=total_steps,
                        live_x=live_x,
                        live_y=live_y,
                        live_box=live_box,
                        speaking=will_speak_initial,
                        paused=paused,
                        depth=0,
                        label=current_label,
                        auto_advance_s=0.0,
                        quiz=quiz_state,
                        annotations=initial_annotations,
                    )
                    pill_shown = True

                    # Emit initial step annotations (including predict-mode occlusion veil before question),
                    # and explicitly clear stale Window A annotations when previous step had annotations.
                    if occlusion_ann is not None:
                        self._send_annotations([*base_annotations, occlusion_ann])
                    elif base_annotations and not step.beats:
                        self._send_annotations(base_annotations)
                    elif prev_annotations:
                        self._send_annotations([])

                # Wait for pointer glide (interruptible by cancel or interactive click)
                glide_res = (
                    "elapsed"
                    if paused
                    else self._interactive_wait_for_glide_or_action(min(step.glide, MAX_GLIDE_WAIT_S))
                )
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

                # Optional real left-click before narrating (unless paused or interrupted by an action)
                if not paused and glide_res == "elapsed" and step.click and self.allow_clicks:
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

                # Initial narration (sub-step beats OR single speech, unless paused or already barged)
                initial_narrated = False
                if not paused and self._action_queue.empty() and not self._speech_cancel_event.is_set():
                    initial_narrated = True
                    if step.beats:
                        speak_res = self._speak_step_beats(
                            step,
                            idx=idx,
                            total_steps=total_steps,
                            live_x=live_x,
                            live_y=live_y,
                            live_box=live_box,
                            depth=depth,
                            paused=paused,
                            quiz_state=quiz_state,
                            base_annotations=(
                                [*base_annotations, occlusion_ann]
                                if (occlusion_ann is not None and not occlusion_revealed)
                                else base_annotations
                            ),
                            normalized=normalized,
                            start_beat_idx=0,
                        )
                        if speak_res == "completed":
                            beats_completed = True
                    else:
                        prefetch_jobs = self._build_prefetch_jobs(normalized, idx, current_depth=0)
                        step_speech = step.speech or (
                            "Tum yahan click karo!" if step.wait_for_screen_change else ""
                        )
                        speak_res = self._speak_text_interactive(
                            step_speech,
                            step_label=step.label,
                            cache_key=(step.id, "speech", 0),
                            prefetch_jobs=prefetch_jobs,
                        )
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
                    if self._doubt_active.is_set():
                        paused = True
                        doubt_mode = True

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

                    if self._doubt_active.is_set():
                        paused = True
                        doubt_mode = True

                    action_payload: Optional[dict[str, Any]] = None
                    try:
                        action_payload = self._action_queue.get_nowait()
                    except queue.Empty:
                        action_payload = None

                    if action_payload is None:
                        # Trigger Voice Feynman Check-In once narration & quiz are complete
                        has_unanswered_quiz = quiz_state is not None and not quiz_answered
                        if (
                            step.feynman_check is not None
                            and not feynman_done
                            and not paused
                            and not doubt_mode
                            and not has_unanswered_quiz
                        ):
                            feynman_done = True
                            feyn_res = self._run_feynman_checkin(
                                step,
                                idx=idx,
                                total_steps=total_steps,
                                depth=depth,
                                current_label=current_label,
                                quiz_state=quiz_state,
                            )
                            if feyn_res == "tour_cancelled":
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
                            continue

                        if (
                            step.wait_for_screen_change
                            and not paused
                            and not doubt_mode
                            and not has_unanswered_quiz
                            and not screen_change_timed_out
                        ):
                            next_exp_url = (
                                normalized[idx + 1].expected_url_contains
                                if (idx + 1) < total_steps
                                else ""
                            )
                            sc_outcome, sc_action = self._wait_for_user_screen_change(
                                step,
                                idx=idx,
                                total_steps=total_steps,
                                depth=depth,
                                current_label=current_label,
                                quiz_state=quiz_state,
                                baseline_state=step_baseline_screen or {"url": "", "thumb": None},
                                expected_next_url=next_exp_url,
                            )
                            if sc_outcome == "tour_cancelled":
                                continue
                            if sc_outcome == "screen_changed":
                                if occlusion_active and not occlusion_revealed:
                                    _reveal_occlusion(is_correct=True)
                                _mark_step_completed()
                                next_idx = idx + 1
                                break
                            if sc_outcome == "action" and sc_action is not None:
                                action_payload = sc_action
                            else:
                                screen_change_timed_out = True
                                continue
                        else:
                            can_auto_advance = (
                                not paused
                                and not doubt_mode
                                and self.pace == "auto"
                                and not step.wait_for_user
                                and not step.wait_for_screen_change
                                and not has_unanswered_quiz
                            )
                            effective_pause = self.get_effective_pause_after(step.pause_after, step)
                            auto_s = effective_pause if can_auto_advance else 0.0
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
                                doubt_mode=doubt_mode,
                                style_override="doubt" if doubt_mode else None,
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
                                doubt_mode=doubt_mode,
                            )

                            if can_auto_advance:
                                # Hover-paused auto-advance countdown (adapted by CFI)
                                target_s = max(0.0, float(effective_pause))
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
                                    if occlusion_active and not occlusion_revealed:
                                        _reveal_occlusion(is_correct=True)
                                    _mark_step_completed()
                                    next_idx = idx + 1
                                    break
                            else:
                                # Manual pace / paused / doubt / wait_for_user / quiz pending: wait for action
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
                        act not in ("stop", "doubt_pause", "doubt_resume")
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
                        if occlusion_active and not occlusion_revealed:
                            _reveal_occlusion(is_correct=True)
                        _mark_step_completed()
                        next_idx = idx + 1
                        break

                    if act == "prev":
                        self.prev_rewinds += 1
                        next_idx = max(0, idx - 1)
                        break

                    if act == "reveal":
                        _reveal_occlusion(is_correct=True)
                        self._speech_cancel_event.clear()
                        continue

                    if act == "doubt_pause":
                        paused = True
                        doubt_mode = True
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
                            style_override="doubt",
                            doubt_mode=True,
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
                            doubt_mode=True,
                        )
                        continue

                    if act == "doubt_resume" or (act == "resume" and doubt_mode):
                        repeat_last = bool(action_payload.get("repeat_last_beat", False))
                        paused = False
                        doubt_mode = False
                        self._doubt_active.clear()
                        self._doubt_resume_event.set()
                        self._speech_cancel_event.clear()
                        if current_label == ASK_LISTENING_LABEL:
                            current_label = step.label
                        with self._step_lock:
                            resume_anns = [dict(a) for a in self._current_annotations]
                        self._point_interactive(
                            step,
                            idx=idx,
                            total_steps=total_steps,
                            live_x=live_x,
                            live_y=live_y,
                            live_box=live_box,
                            speaking=False,
                            paused=False,
                            depth=depth,
                            label=current_label,
                            auto_advance_s=0.0,
                            quiz=quiz_state,
                            style_override=step.style,
                            annotations=resume_anns if resume_anns else None,
                        )
                        self._update_pill_interactive(
                            step,
                            idx=idx,
                            total_steps=total_steps,
                            speaking=False,
                            paused=False,
                            depth=depth,
                            label=current_label,
                            auto_advance_s=0.0,
                            quiz=quiz_state,
                            style_override=step.style,
                            doubt_mode=False,
                        )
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
                            doubt_mode=False,
                            speaking=bool(
                                (step.beats and (not beats_completed or repeat_last))
                                or (repeat_last and step.speech)
                            ),
                        )
                        # Resume interrupted beats (or repeat last beat/speech if requested)
                        if step.beats and (not beats_completed or repeat_last):
                            resume_b = max(0, min(len(step.beats) - 1, self._current_beat_index))
                            speak_res = self._speak_step_beats(
                                step,
                                idx=idx,
                                total_steps=total_steps,
                                live_x=live_x,
                                live_y=live_y,
                                live_box=live_box,
                                depth=depth,
                                paused=False,
                                quiz_state=quiz_state,
                                base_annotations=base_annotations,
                                normalized=normalized,
                                start_beat_idx=resume_b,
                            )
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
                                beats_completed = True
                                _mark_step_completed()
                        elif repeat_last and step.speech:
                            sp_res = self._speak_text_interactive(step.speech, step_label=step.label)
                            if sp_res == "tour_cancelled":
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
                        continue

                    if act == "pause":
                        self.manual_pauses += 1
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
                        was_anchor_paused = (
                            current_label.startswith("Paused (")
                            or current_label.startswith("Scroll down / open tab to see ")
                            or current_label.startswith("Open page (")
                        )
                        paused = False
                        if current_label == ASK_LISTENING_LABEL or was_anchor_paused:
                            current_label = step.label
                        self._speech_cancel_event.clear()
                        if was_anchor_paused and not initial_narrated:
                            live_x, live_y, live_box, _mm = self._resolve_step_target(step)
                            with self._step_lock:
                                self._current_live_coords = (live_x, live_y, live_box)
                            self._point_interactive(
                                step,
                                idx=idx,
                                total_steps=total_steps,
                                live_x=live_x,
                                live_y=live_y,
                                live_box=live_box,
                                speaking=bool(step.speech or step.beats),
                                paused=False,
                                depth=depth,
                                label=current_label,
                                auto_advance_s=0.0,
                                quiz=quiz_state,
                                annotations=initial_annotations,
                            )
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
                            speaking=bool(
                                was_anchor_paused
                                and not initial_narrated
                                and (step.speech or step.beats)
                            ),
                        )
                        if was_anchor_paused and not initial_narrated:
                            initial_narrated = True
                            if step.beats:
                                sp_res = self._speak_step_beats(
                                    step,
                                    idx=idx,
                                    total_steps=total_steps,
                                    live_x=live_x,
                                    live_y=live_y,
                                    live_box=live_box,
                                    depth=depth,
                                    paused=False,
                                    quiz_state=quiz_state,
                                    base_annotations=base_annotations,
                                    normalized=normalized,
                                    start_beat_idx=0,
                                )
                                if sp_res == "completed":
                                    beats_completed = True
                            else:
                                sp_res = self._speak_text_interactive(
                                    step.speech,
                                    step_label=step.label,
                                    cache_key=(step.id, "speech", 0),
                                    prefetch_jobs=self._build_prefetch_jobs(normalized, idx, current_depth=0),
                                )
                            if sp_res == "tour_cancelled":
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
                            if sp_res == "completed":
                                _mark_step_completed()
                        continue

                    if act == "ask":
                        self.quiz_wrong_or_doubts += 1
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
                        self._record_mentor_weak_point(
                            step,
                            pattern=f"Doubt raised on {step.label or step.id}",
                            evidence=step.speech[:180],
                            severity=2,
                        )
                        if self.on_ask_hook is not None:
                            try:
                                self.on_ask_hook(idx, step)
                            except Exception as exc:
                                logger.warning("on_ask_hook failed on step %d: %s", idx, exc)
                        continue

                    if act == "explain":
                        self.explain_clicks += 1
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
                            with self._step_lock:
                                self._current_explain_depth = depth
                            if depth >= 2 and idx not in self._logged_deep_explain_steps:
                                self._logged_deep_explain_steps.add(idx)
                                self._record_mentor_weak_point(
                                    step,
                                    pattern=f"Needed deep explanation (depth {depth}): {step.label or step.id}",
                                    evidence=step.speech[:180],
                                    severity=2,
                                )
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
                                speaking=True,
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
                                next_prefetch = self._build_prefetch_jobs(
                                    normalized, idx, current_depth=depth
                                )
                                exp_res = self._speak_text_interactive(
                                    explain_text,
                                    step_label=current_label or step.label,
                                    cache_key=(step.id, "explain", depth),
                                    prefetch_jobs=next_prefetch,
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
                                if not is_correct:
                                    self.quiz_wrong_or_doubts += 1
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
                                # Reveal occlusion + green/red flag stamp in predict challenge mode
                                if occlusion_active and not occlusion_revealed:
                                    _reveal_occlusion(is_correct=is_correct)
                                # Record FSRS-6 review + Elo + weak point on MentorStore
                                self._record_mentor_quiz_review(
                                    step,
                                    is_correct=is_correct,
                                    depth=depth,
                                    quiz_state=quiz_state,
                                    choice_index=choice,
                                )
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
                                    fb_key = (
                                        step.id,
                                        "quiz_correct" if is_correct else "quiz_wrong",
                                        0,
                                    )
                                    fb_res = self._speak_text_interactive(
                                        fb_text,
                                        step_label=current_label or step.label,
                                        cache_key=fb_key,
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
            if self._prefetch_cache is not None:
                self._prefetch_cache.stop_worker(timeout=1.0)
            with self._step_lock:
                self._current_step_index = None
                self._current_step_obj = None
                self._current_annotations = []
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
                ckpt_step = (
                    result.interrupted_at
                    if result.interrupted_at is not None
                    else (last_completed_step if last_completed_step is not None else 0)
                )
                self._save_mentor_lesson_checkpoint(
                    step_index=ckpt_step,
                    beat_index=self._current_beat_index,
                    explain_depth=self._current_explain_depth,
                    completed=result.completed,
                    fallback_topic=normalized[0].badge if normalized else "",
                )
                self._write_study_handoff_and_sync(normalized, result)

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
        self._tour_start_ts = time.time()
        try:
            self._steps_snapshot_json = json.dumps([asdict(s) for s in normalized], ensure_ascii=False)
        except Exception:
            self._steps_snapshot_json = ""
        result: Optional[GuidedTourResult] = None

        try:
            for idx in range(start, total_steps):
                step = normalized[idx]
                live_x, live_y, live_box, anchor_mismatch = self._resolve_step_target(step)
                if anchor_mismatch is not None:
                    mm_reason = anchor_mismatch["status"]
                    self._set_abort_reason(mm_reason)
                    result = GuidedTourResult(
                        completed=False,
                        completed_steps=completed_steps,
                        total_steps=total_steps,
                        interrupted_at=idx,
                        reason=mm_reason,
                    )
                    return result

                self.steps_seen += 1
                with self._step_lock:
                    prev_annotations = bool(self._current_annotations)
                    self._current_step_index = idx
                    self._current_step_obj = step
                    self._current_total_steps = total_steps
                    self._current_beat_index = 0
                    self._current_beat_speech = step.beats[0].speech if step.beats else step.speech
                    self._current_explain_depth = 0
                    self._current_live_coords = (live_x, live_y, live_box)
                    self._current_annotations = []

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
                    speaking=bool(step.speech or step.beats or self.tts_engine is None),
                )

                if self.on_step_start is not None:
                    try:
                        self.on_step_start(idx, step)
                    except Exception:
                        pass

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
                if step.beats:
                    beat_res = self._speak_step_beats(
                        step,
                        idx=idx,
                        total_steps=total_steps,
                        live_x=live_x,
                        live_y=live_y,
                        live_box=live_box,
                        depth=0,
                        paused=False,
                        quiz_state=None,
                        base_annotations=[dict(a) for a in step.annotations],
                        normalized=normalized,
                        start_beat_idx=0,
                    )
                    spoke_ok = beat_res == "completed"
                else:
                    if step.annotations:
                        self._send_annotations([dict(a) for a in step.annotations])
                    elif prev_annotations:
                        self._send_annotations([])
                    spoke_ok = self._speak_step(step)
                if not spoke_ok:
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
                self._save_mentor_lesson_checkpoint(
                    step_index=idx,
                    beat_index=self._current_beat_index,
                    explain_depth=0,
                    completed=(completed_steps >= total_steps),
                    fallback_topic=step.badge,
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
            if self._prefetch_cache is not None:
                self._prefetch_cache.stop_worker(timeout=1.0)
            with self._step_lock:
                self._current_step_index = None
                self._current_step_obj = None
                self._current_annotations = []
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
                ckpt_step = (
                    result.interrupted_at
                    if result.interrupted_at is not None
                    else (last_completed_step if last_completed_step is not None else 0)
                )
                self._save_mentor_lesson_checkpoint(
                    step_index=ckpt_step,
                    beat_index=self._current_beat_index,
                    explain_depth=0,
                    completed=result.completed,
                    fallback_topic=normalized[0].badge if normalized else "",
                )
                self._write_study_handoff_and_sync(normalized, result)

    def close(self) -> None:
        """Stop prefetch worker and owned pointer overlay (if created internally)."""
        if self._prefetch_cache is not None:
            try:
                self._prefetch_cache.close()
            except Exception:
                pass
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
        help="Active step context JSON path (defaults to ~/.perla/active_tour_context.json; pass '' to disable).",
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
    if args.context_file is None:
        context_file: Optional[str | Path] = Path.home() / ".perla" / "active_tour_context.json"
    elif str(args.context_file).strip() == "":
        context_file = None
    else:
        context_file = args.context_file

    cancel_event = threading.Event()
    base_dir = Path(args.base_dir) if args.base_dir else None
    pointer = PerlaPointerOverlay(base_dir=base_dir)
    tts_engine: Any = None
    playback: Any = None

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
        if context_file is not None:
            try:
                write_active_tour_context(
                    context_file,
                    active=True,
                    step_index=start_index,
                    total_steps=len(raw_steps),
                    pid=os.getpid(),
                    speaking=True,
                )
            except Exception as exc:
                logger.warning("Failed to write initial active tour context %s: %s", context_file, exc)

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

        result = runner.run_steps(raw_steps, start_index=start_index)
        print(json.dumps(asdict(result), ensure_ascii=False))
        if result.reason == "no_valid_steps":
            return 2
        if result.interrupted_at is not None:
            return 130
        return 0 if result.completed else 1
    finally:
        if context_file is not None:
            try:
                write_active_tour_context(
                    context_file,
                    active=False,
                    pid=os.getpid(),
                    speaking=False,
                )
            except Exception:
                pass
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
