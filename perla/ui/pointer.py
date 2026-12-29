"""Native macOS click-through Visual Teaching Spotlight, Interactive Tutor Pill & Pilot Pointer overlay bridge."""

from __future__ import annotations

import argparse
import atexit
import json
import logging
import math
import re
import shutil
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable, Optional

from perla.ui.hud import resolve_ui_asset
from perla.utils.subprocess_utils import close_proc_pipes, win_no_window_kwargs

logger = logging.getLogger(__name__)

ALLOWED_POINTER_STYLES: frozenset[str] = frozenset({"teach", "spotlight", "pilot", "doubt"})
VALID_STYLES: frozenset[str] = ALLOWED_POINTER_STYLES
DEFAULT_POINTER_STYLE = "teach"

MIN_DURATION_S = 0.2
MAX_DURATION_S = 30.0
DEFAULT_DURATION_S = 4.5

MIN_GLIDE_S = 0.05
MAX_GLIDE_S = 3.0
DEFAULT_GLIDE_S = 0.65

MAX_DIM_BACKDROP = 0.55
MAX_AUTO_ADVANCE_S = 60.0
MAX_FEYNMAN_REMAINING_S = 300.0

MAX_BADGE_CHARS = 64
MAX_LABEL_CHARS = 180
MAX_INTERACTIVE_LABEL_CHARS = 420
MAX_STEP_ID_CHARS = 64
MAX_EXPLAIN_BTN_CHARS = 32
MAX_HIGHLIGHT_PHRASE_CHARS = 120
MAX_QUIZ_TEXT_CHARS = 180
MAX_QUIZ_OPTION_CHARS = 64
MAX_QUIZ_OPTIONS = 4
MAX_TOUR_STEPS = 12

MAX_ANNOTATIONS = 16
MAX_ANNOTATION_TEXT_CHARS = 80
MIN_OCCLUSION_DIM = 16.0
MAX_OCCLUSION_DIM = 2048.0
MAX_OCCLUSION_COUNTDOWN_S = 120.0
ALLOWED_ANNOTATION_TYPES: frozenset[str] = frozenset({"connector", "badge_pin", "stamp", "occlusion"})
ALLOWED_ANNOTATION_COLORS: frozenset[str] = frozenset({"amber", "red", "cyan", "green", "violet"})
ALLOWED_STAMP_KINDS: frozenset[str] = frozenset({"green_flag", "red_flag", "warning"})

COORD_MIN = -32768.0
COORD_MAX = 32768.0

_CTRL_NEWLINE_RE = re.compile(r"[\r\n\t]+")
_CTRL_STRIP_RE = re.compile(r"[\x00-\x1f\x7f]")
_UNSET: Any = object()


def _sanitize_text(value: Any, max_len: int) -> str:
    """Strip ASCII control characters, normalize whitespace, and clip to `max_len`."""
    if value is None:
        return ""
    text = str(value)
    text = _CTRL_NEWLINE_RE.sub(" ", text)
    text = _CTRL_STRIP_RE.sub("", text).strip()
    if len(text) > max_len:
        text = text[:max_len].rstrip()
    return text


def _validate_coord(value: Any) -> Optional[float]:
    """Validate and clamp a screen coordinate; reject bools, non-numbers, NaN, and Inf."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return max(COORD_MIN, min(COORD_MAX, num))


def _clamp_float(value: Any, *, default: float, low: float, high: float) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(low, min(high, num))


def _validate_nonneg_int(value: Any, *, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = int(value)
    except (TypeError, ValueError):
        return default
    return max(0, num)


def _validate_optional_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_box(box: Any) -> Optional[list[float]]:
    """Validate and sanitize a `(width, height)` bounding highlight box."""
    if not isinstance(box, (tuple, list)) or len(box) < 2:
        return None
    raw_w, raw_h = box[0], box[1]
    if isinstance(raw_w, bool) or isinstance(raw_h, bool):
        return None
    try:
        bw = float(raw_w)
        bh = float(raw_h)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(bw) and math.isfinite(bh)):
        return None
    if bw <= 2.0 or bh <= 2.0:
        return None
    return [round(min(bw, 4096.0), 2), round(min(bh, 4096.0), 2)]


def _sanitize_quiz(quiz: Any) -> Optional[dict[str, Any]]:
    """Validate and sanitize a Tier 2 micro-quiz payload for the interactive tutor card."""
    if not isinstance(quiz, dict):
        return None
    clean: dict[str, Any] = {}
    if quiz.get("question") is not None:
        clean["question"] = _sanitize_text(quiz.get("question"), MAX_QUIZ_TEXT_CHARS)
    raw_opts = quiz.get("options")
    if isinstance(raw_opts, list):
        opts = [
            _sanitize_text(opt, MAX_QUIZ_OPTION_CHARS)
            for opt in raw_opts[:MAX_QUIZ_OPTIONS]
            if _sanitize_text(opt, MAX_QUIZ_OPTION_CHARS)
        ]
        clean["options"] = opts
    raw_fb = quiz.get("feedback")
    if isinstance(raw_fb, dict):
        fb: dict[str, Any] = {}
        sel = _validate_optional_int(raw_fb.get("selected"))
        if sel is not None and sel >= 0:
            fb["selected"] = sel
        if "correct" in raw_fb and isinstance(raw_fb.get("correct"), bool):
            fb["correct"] = raw_fb["correct"]
        if raw_fb.get("text") is not None:
            fb["text"] = _sanitize_text(raw_fb.get("text"), MAX_QUIZ_TEXT_CHARS)
        if fb:
            clean["feedback"] = fb
    return clean if clean else None


def _validate_positive_dim(value: Any, *, low: float, high: float) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num <= 0.0:
        return None
    return max(low, min(high, num))


def _normalize_annotation_color(value: Any, *, default: str = "cyan") -> str:
    raw = str(value or "").strip().lower()
    if raw in ALLOWED_ANNOTATION_COLORS:
        return raw
    return default


def _normalize_stamp_kind(value: Any) -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        return "green_flag"
    if raw in ALLOWED_STAMP_KINDS:
        return raw
    return "warning"


def _sanitize_annotations(annotations: Any) -> list[dict[str, Any]]:
    """Validate, sanitize, and cap (<=16) V3 on-screen live annotations."""
    if not isinstance(annotations, (list, tuple)) or not annotations:
        return []

    cleaned: list[dict[str, Any]] = []
    for raw in annotations[:64]:
        if len(cleaned) >= MAX_ANNOTATIONS:
            break
        if not isinstance(raw, dict):
            continue
        ann_type = str(raw.get("type") or "").strip().lower()
        if ann_type not in ALLOWED_ANNOTATION_TYPES:
            continue

        if ann_type == "connector":
            raw_from = raw.get("from")
            raw_to = raw.get("to")
            if (
                not isinstance(raw_from, (list, tuple))
                or len(raw_from) < 2
                or not isinstance(raw_to, (list, tuple))
                or len(raw_to) < 2
            ):
                continue
            fx = _validate_coord(raw_from[0])
            fy = _validate_coord(raw_from[1])
            tx = _validate_coord(raw_to[0])
            ty = _validate_coord(raw_to[1])
            if fx is None or fy is None or tx is None or ty is None:
                continue
            cleaned.append(
                {
                    "type": "connector",
                    "from": [round(fx, 2), round(fy, 2)],
                    "to": [round(tx, 2), round(ty, 2)],
                    "label": _sanitize_text(raw.get("label"), MAX_ANNOTATION_TEXT_CHARS),
                    "color": _normalize_annotation_color(raw.get("color"), default="amber"),
                    "animated": bool(raw.get("animated", True)),
                }
            )
        elif ann_type == "badge_pin":
            cx = _validate_coord(raw.get("x"))
            cy = _validate_coord(raw.get("y"))
            if cx is None or cy is None:
                continue
            num = _validate_nonneg_int(raw.get("number"), default=1)
            num = max(1, min(99, num))
            cleaned.append(
                {
                    "type": "badge_pin",
                    "x": round(cx, 2),
                    "y": round(cy, 2),
                    "number": num,
                    "text": _sanitize_text(raw.get("text"), MAX_ANNOTATION_TEXT_CHARS),
                    "color": _normalize_annotation_color(raw.get("color"), default="cyan"),
                }
            )
        elif ann_type == "stamp":
            cx = _validate_coord(raw.get("x"))
            cy = _validate_coord(raw.get("y"))
            if cx is None or cy is None:
                continue
            cleaned.append(
                {
                    "type": "stamp",
                    "x": round(cx, 2),
                    "y": round(cy, 2),
                    "kind": _normalize_stamp_kind(raw.get("kind")),
                    "text": _sanitize_text(raw.get("text"), MAX_ANNOTATION_TEXT_CHARS),
                }
            )
        elif ann_type == "occlusion":
            cx = _validate_coord(raw.get("x"))
            cy = _validate_coord(raw.get("y"))
            bw = _validate_positive_dim(raw.get("w"), low=MIN_OCCLUSION_DIM, high=MAX_OCCLUSION_DIM)
            bh = _validate_positive_dim(raw.get("h"), low=MIN_OCCLUSION_DIM, high=MAX_OCCLUSION_DIM)
            if cx is None or cy is None or bw is None or bh is None:
                continue
            cd_s = _clamp_float(
                raw.get("countdown_s"),
                default=0.0,
                low=0.0,
                high=MAX_OCCLUSION_COUNTDOWN_S,
            )
            cleaned.append(
                {
                    "type": "occlusion",
                    "x": round(cx, 2),
                    "y": round(cy, 2),
                    "w": round(bw, 2),
                    "h": round(bh, 2),
                    "prompt": _sanitize_text(raw.get("prompt"), MAX_ANNOTATION_TEXT_CHARS),
                    "revealed": bool(raw.get("revealed", False)),
                    "countdown_s": round(cd_s, 2),
                }
            )

    return cleaned


def normalize_pointer_style(value: Any, *, default: str = DEFAULT_POINTER_STYLE) -> str:
    """Normalize and allow-list a pointer visual style ('teach', 'spotlight', 'pilot', or 'doubt')."""
    raw = str(value or "").strip().lower()
    if raw in ALLOWED_POINTER_STYLES:
        return raw
    return default


def normalize_tour_steps(
    steps: Any,
    *,
    default_style: str = DEFAULT_POINTER_STYLE,
) -> list[dict[str, Any]]:
    """Validate, sanitize, and cap (<=12) multi-step tour payloads."""
    if not isinstance(steps, list) or not steps:
        return []

    base_style = normalize_pointer_style(default_style)
    normalized: list[dict[str, Any]] = []
    for raw in steps[:MAX_TOUR_STEPS]:
        if not isinstance(raw, dict):
            continue
        cx = _validate_coord(raw.get("x"))
        cy = _validate_coord(raw.get("y"))
        if cx is None or cy is None:
            continue
        step_style = normalize_pointer_style(raw.get("style"), default=base_style)
        step_duration = _clamp_float(
            raw.get("duration"),
            default=4.0,
            low=MIN_DURATION_S,
            high=MAX_DURATION_S,
        )
        step_glide = _clamp_float(
            raw.get("glide"),
            default=0.70,
            low=MIN_GLIDE_S,
            high=MAX_GLIDE_S,
        )
        normalized.append(
            {
                "x": round(cx, 2),
                "y": round(cy, 2),
                "badge": _sanitize_text(raw.get("badge"), MAX_BADGE_CHARS),
                "label": _sanitize_text(raw.get("label"), MAX_LABEL_CHARS),
                "duration": round(step_duration, 3),
                "style": step_style,
                "glide": round(step_glide, 3),
            }
        )
    return normalized


def _terminate_proc(proc: Any, *, send_quit: bool = False) -> None:
    """Cleanly stop a pointer subprocess and close its IPC pipes."""
    if proc is None:
        return
    try:
        if send_quit and proc.poll() is None and proc.stdin is not None:
            try:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
            except Exception:
                pass
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=0.8)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.8)
                except Exception:
                    pass
    finally:
        close_proc_pipes(proc)


def _finalize_proc_box(box: dict[str, Any]) -> None:
    """GC / atexit finalizer that reaps an un-detached pointer helper without retaining `self`."""
    if box.get("detached"):
        return
    proc = box.get("proc")
    box["proc"] = None
    if proc is not None:
        _terminate_proc(proc, send_quit=True)


_normalize_style = normalize_pointer_style


class PerlaPointerOverlay:
    """
    Lazy-started bidirectional controller for the native macOS pointer & interactive tutor overlay (`ui/perla-pointer`).

    - Zero RAM / zero subprocesses until the first `point()` or `tour()` call.
    - Thread-safe subprocess lifecycle and bidirectional newline-delimited JSON IPC (stdin commands + stdout events).
    - Tracks live interactive pill bounds (`get_pill_bounds()`) and hover state (`is_pill_hovered()`).
    - Automatically recovers from a broken pipe by restarting the overlay once.
    - Cross-platform safe: returns `False` cleanly on non-macOS or when the binary is unavailable.
    """

    def __init__(
        self,
        base_dir: Optional[Path] = None,
        auto_compile: bool = False,
        oneshot: bool = False,
        on_event: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.base_dir = (
            Path(base_dir)
            if base_dir is not None
            else Path(__file__).resolve().parent.parent.parent
        )
        self.auto_compile = bool(auto_compile)
        self.oneshot = bool(oneshot)
        self.binary_path = self.base_dir / "ui" / "perla-pointer"
        self._proc: Optional[subprocess.Popen[str]] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._on_event: Optional[Callable[[dict[str, Any]], None]] = on_event
        self._pill_bounds: Optional[dict[str, float]] = None
        self._pill_hovered: bool = False
        self._detached: bool = False
        self._atexit_registered: bool = False
        self._proc_box: dict[str, Any] = {"proc": None, "detached": False}
        self._finalizer: Optional[weakref.finalize] = None

    def set_event_callback(self, cb: Optional[Callable[[dict[str, Any]], None]]) -> None:
        """Register or replace the callback invoked for every NDJSON event emitted by `ui/perla-pointer`."""
        with self._state_lock:
            self._on_event = cb

    def get_pill_bounds(self) -> Optional[dict[str, float]]:
        """Return the latest floating interactive pill screen bounds `{x, y, w, h}` in top-left CG coords, or `None`."""
        with self._state_lock:
            return dict(self._pill_bounds) if self._pill_bounds is not None else None

    def is_pill_hovered(self) -> bool:
        """Return True while the mouse cursor is hovering over the interactive tutor pill."""
        with self._state_lock:
            return self._pill_hovered

    def _clear_pill_state(self) -> None:
        with self._state_lock:
            self._pill_hovered = False
            self._pill_bounds = None

    def _handle_stdout_payload(self, payload: dict[str, Any]) -> None:
        event_name = payload.get("event")
        with self._state_lock:
            if event_name == "pill_bounds":
                bx = _validate_coord(payload.get("x"))
                by = _validate_coord(payload.get("y"))
                bw = _validate_coord(payload.get("w"))
                bh = _validate_coord(payload.get("h"))
                if bx is not None and by is not None and bw is not None and bh is not None and bw > 0 and bh > 0:
                    self._pill_bounds = {"x": bx, "y": by, "w": bw, "h": bh}
            elif event_name == "pill_hover":
                self._pill_hovered = bool(payload.get("hovered", False))
            cb = self._on_event

        if cb is not None:
            try:
                cb(payload)
            except Exception as exc:
                logger.warning("Pointer overlay event callback error: %s", exc, exc_info=True)

    def _read_events(self, proc: Any) -> None:
        """Daemon reader thread parsing NDJSON action/event lines from `ui/perla-pointer` stdout."""
        stdout = getattr(proc, "stdout", None)
        if stdout is None:
            return
        try:
            for raw_line in stdout:
                if isinstance(raw_line, bytes):
                    line = raw_line.decode("utf-8", errors="replace").strip()
                else:
                    line = str(raw_line).strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("Ignoring malformed pointer overlay stdout line: %r", line[:120])
                    continue
                if isinstance(payload, dict):
                    self._handle_stdout_payload(payload)
        except (ValueError, OSError):
            # Pipe closed during shutdown
            pass
        except Exception as exc:
            logger.debug("Pointer overlay event reader stopped: %s", exc)

    def _register_cleanup_once(self) -> None:
        if self._atexit_registered:
            return
        self._atexit_registered = True
        self._finalizer = weakref.finalize(self, _finalize_proc_box, self._proc_box)
        ref = weakref.ref(self)

        def _cleanup() -> None:
            inst = ref()
            if inst is not None and not inst._detached:
                try:
                    inst.stop()
                except Exception:
                    pass

        atexit.register(_cleanup)

    def _resolve_existing_binary(self) -> Optional[Path]:
        if sys.platform != "darwin":
            return None
        if self.binary_path.is_file():
            return self.binary_path
        return resolve_ui_asset("perla-pointer", base_dir=self.base_dir)

    def _compile_binary(self) -> Optional[Path]:
        if sys.platform != "darwin":
            return None
        src = resolve_ui_asset("PerlaPointer.swift", base_dir=self.base_dir)
        swiftc = shutil.which("swiftc")
        if src is None or not swiftc:
            return None
        target = self.binary_path
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(
                [swiftc, "-O", str(src), "-o", str(target)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if res.returncode == 0 and target.is_file():
                logger.info("Compiled Perla pointer overlay at %s", target)
                return target
            logger.warning(
                "Failed to compile PerlaPointer.swift (rc=%s): %s",
                res.returncode,
                (res.stderr or "").strip()[:300],
            )
        except Exception as exc:
            logger.warning("Error compiling PerlaPointer.swift: %s", exc)
        return None

    def _resolve_binary(self) -> Optional[Path]:
        existing = self._resolve_existing_binary()
        if existing is not None:
            return existing
        if self.auto_compile:
            return self._compile_binary()
        return None

    def is_available(self) -> bool:
        """Return True if the native pointer overlay binary can be launched on this host."""
        return self._resolve_existing_binary() is not None

    def _cleanup_proc_locked(self, *, send_quit: bool = False) -> Optional[threading.Thread]:
        proc = self._proc
        reader = self._reader_thread
        self._proc = None
        self._reader_thread = None
        self._proc_box["proc"] = None
        self._clear_pill_state()
        if proc is not None:
            _terminate_proc(proc, send_quit=send_quit)
        return reader

    def _ensure_started_locked(self) -> bool:
        proc = self._proc
        if proc is not None and proc.poll() is None and proc.stdin is not None:
            return True
        if proc is not None:
            self._cleanup_proc_locked(send_quit=False)

        binary = self._resolve_binary()
        if binary is None:
            return False

        cmd = [str(binary), "--oneshot"] if self.oneshot else [str(binary)]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                **win_no_window_kwargs(),
            )
            self._proc = proc
            self._detached = False
            self._proc_box["proc"] = proc
            self._proc_box["detached"] = False
            if getattr(proc, "stdout", None) is not None:
                reader = threading.Thread(
                    target=self._read_events,
                    args=(proc,),
                    name="perla-pointer-ipc",
                    daemon=True,
                )
                reader.start()
                self._reader_thread = reader
            else:
                self._reader_thread = None
            self._register_cleanup_once()
            logger.info("Perla pointer overlay started (pid=%s, oneshot=%s)", proc.pid, self.oneshot)
            return True
        except Exception as exc:
            logger.warning("Failed to start Perla pointer overlay: %s", exc)
            self._proc = None
            self._reader_thread = None
            self._proc_box["proc"] = None
            return False

    def _send_command(self, payload: dict[str, Any], *, auto_start: bool = True) -> bool:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._lock:
            if not auto_start:
                if self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
                    return False
            else:
                if not self._ensure_started_locked():
                    return False

            for attempt in range(2):
                proc = self._proc
                if proc is None or proc.stdin is None:
                    return False
                try:
                    proc.stdin.write(line)
                    proc.stdin.flush()
                    return True
                except (BrokenPipeError, OSError, ValueError) as exc:
                    logger.debug("Pointer overlay IPC write failed (attempt %d): %s", attempt + 1, exc)
                    self._cleanup_proc_locked(send_quit=False)
                    if not auto_start or attempt == 1:
                        return False
                    if not self._ensure_started_locked():
                        return False
        return False

    def point(
        self,
        x: float,
        y: float,
        *,
        label: str = "",
        badge: str = "",
        duration: float = DEFAULT_DURATION_S,
        style: str = DEFAULT_POINTER_STYLE,
        glide: float = DEFAULT_GLIDE_S,
        interactive: bool = False,
        step_id: str = "",
        step_index: Optional[int] = None,
        total_steps: Optional[int] = None,
        box: Optional[tuple[float, float]] = None,
        dim_backdrop: float = 0.0,
        speaking: bool = False,
        paused: bool = False,
        explain_depth: int = 0,
        max_explain_depth: int = 0,
        explain_btn_title: str = "Explain",
        allow_dynamic_explain: bool = False,
        has_prev: bool = False,
        has_next: bool = True,
        auto_advance_s: float = 0.0,
        show_ask: bool = False,
        quiz: Optional[dict[str, Any]] = None,
        annotations: Optional[list[dict[str, Any]]] = None,
        doubt_mode: bool = False,
        feynman_mode: bool = False,
        feynman_remaining_s: float = 0.0,
        audio_level: float = 0.0,
        highlight_phrase: str = "",
    ) -> bool:
        """Show the glowing pointer, optional bounding highlight box, and optional interactive tutor pill at `(x, y)`."""
        cx = _validate_coord(x)
        cy = _validate_coord(y)
        if cx is None or cy is None:
            logger.warning("Rejected invalid pointer coordinates: x=%r, y=%r", x, y)
            return False

        is_interactive = bool(interactive)
        clean_style = _normalize_style(style)

        # In interactive mode, duration <= 0 means stay visible until next command or `hide`
        if is_interactive and not isinstance(duration, bool) and duration is not None:
            try:
                raw_dur = float(duration)
            except (TypeError, ValueError):
                raw_dur = DEFAULT_DURATION_S
            if math.isfinite(raw_dur) and raw_dur <= 0.0:
                clean_duration = 0.0
            else:
                clean_duration = _clamp_float(
                    raw_dur,
                    default=DEFAULT_DURATION_S,
                    low=MIN_DURATION_S,
                    high=MAX_DURATION_S,
                )
        else:
            clean_duration = _clamp_float(
                duration,
                default=DEFAULT_DURATION_S,
                low=MIN_DURATION_S,
                high=MAX_DURATION_S,
            )

        clean_glide = _clamp_float(
            glide,
            default=DEFAULT_GLIDE_S,
            low=MIN_GLIDE_S,
            high=MAX_GLIDE_S,
        )
        clean_badge = _sanitize_text(badge, MAX_BADGE_CHARS)
        max_lbl = MAX_INTERACTIVE_LABEL_CHARS if is_interactive else MAX_LABEL_CHARS
        clean_label = _sanitize_text(label, max_lbl)

        payload: dict[str, Any] = {
            "cmd": "point",
            "x": round(cx, 2),
            "y": round(cy, 2),
            "badge": clean_badge,
            "label": clean_label,
            "duration": round(clean_duration, 3),
            "style": clean_style,
            "glide": round(clean_glide, 3),
        }

        clean_box = _normalize_box(box)
        if clean_box is not None:
            payload["box"] = clean_box

        clean_dim = _clamp_float(dim_backdrop, default=0.0, low=0.0, high=MAX_DIM_BACKDROP)
        if clean_dim > 0.0:
            payload["dim_backdrop"] = round(clean_dim, 3)

        if is_interactive:
            payload["interactive"] = True
            payload["step_id"] = _sanitize_text(step_id, MAX_STEP_ID_CHARS)
            idx = _validate_optional_int(step_index)
            if idx is not None and idx >= 0:
                payload["step_index"] = idx
            tot = _validate_optional_int(total_steps)
            if tot is not None and tot > 0:
                payload["total_steps"] = tot
            payload["dim_backdrop"] = round(clean_dim, 3)
            payload["speaking"] = bool(speaking)
            payload["paused"] = bool(paused)
            payload["explain_depth"] = _validate_nonneg_int(explain_depth, default=0)
            payload["max_explain_depth"] = _validate_nonneg_int(max_explain_depth, default=0)
            btn_title = _sanitize_text(explain_btn_title, MAX_EXPLAIN_BTN_CHARS)
            payload["explain_btn_title"] = btn_title or "Explain"
            payload["allow_dynamic_explain"] = bool(allow_dynamic_explain)
            payload["has_prev"] = bool(has_prev)
            payload["has_next"] = bool(has_next)
            payload["auto_advance_s"] = round(
                _clamp_float(auto_advance_s, default=0.0, low=0.0, high=MAX_AUTO_ADVANCE_S),
                3,
            )
            payload["show_ask"] = bool(show_ask)
            clean_quiz = _sanitize_quiz(quiz)
            if clean_quiz is not None:
                payload["quiz"] = clean_quiz
        else:
            # Clear stale interactive pill state when switching back to non-interactive pointer
            self._clear_pill_state()

        # V3 optional fields — omitted when default/empty for 100% V1/V2 backward compatibility
        if annotations is not None:
            payload["annotations"] = _sanitize_annotations(annotations)
        if doubt_mode:
            payload["doubt_mode"] = True
        if feynman_mode:
            payload["feynman_mode"] = True
        clean_feynman_s = _clamp_float(
            feynman_remaining_s,
            default=0.0,
            low=0.0,
            high=MAX_FEYNMAN_REMAINING_S,
        )
        if clean_feynman_s > 0.0 or feynman_mode:
            payload["feynman_remaining_s"] = round(clean_feynman_s, 2)
        clean_audio_level = _clamp_float(audio_level, default=0.0, low=0.0, high=1.0)
        if clean_audio_level > 0.0 or feynman_mode:
            payload["audio_level"] = round(clean_audio_level, 3)
        clean_highlight = _sanitize_text(highlight_phrase, MAX_HIGHLIGHT_PHRASE_CHARS)
        if clean_highlight:
            payload["highlight_phrase"] = clean_highlight

        return self._send_command(payload, auto_start=True)

    def update_pill(
        self,
        *,
        label: Optional[str] = None,
        badge: Optional[str] = None,
        step_id: Optional[str] = None,
        step_index: Optional[int] = None,
        total_steps: Optional[int] = None,
        style: Optional[str] = None,
        speaking: Optional[bool] = None,
        paused: Optional[bool] = None,
        explain_depth: Optional[int] = None,
        max_explain_depth: Optional[int] = None,
        explain_btn_title: Optional[str] = None,
        allow_dynamic_explain: Optional[bool] = None,
        has_prev: Optional[bool] = None,
        has_next: Optional[bool] = None,
        auto_advance_s: Optional[float] = None,
        show_ask: Optional[bool] = None,
        quiz: Any = _UNSET,
        doubt_mode: Optional[bool] = None,
        feynman_mode: Optional[bool] = None,
        feynman_remaining_s: Optional[float] = None,
        audio_level: Optional[float] = None,
        highlight_phrase: Optional[str] = None,
    ) -> bool:
        """Update the interactive tutor pill in-place without restarting the pointer glide animation."""
        payload: dict[str, Any] = {"cmd": "update_pill"}

        if label is not None:
            payload["label"] = _sanitize_text(label, MAX_INTERACTIVE_LABEL_CHARS)
        if badge is not None:
            payload["badge"] = _sanitize_text(badge, MAX_BADGE_CHARS)
        if step_id is not None:
            payload["step_id"] = _sanitize_text(step_id, MAX_STEP_ID_CHARS)
        if step_index is not None:
            idx = _validate_optional_int(step_index)
            if idx is not None and idx >= 0:
                payload["step_index"] = idx
        if total_steps is not None:
            tot = _validate_optional_int(total_steps)
            if tot is not None and tot > 0:
                payload["total_steps"] = tot
        if style is not None:
            payload["style"] = _normalize_style(style)
        if speaking is not None:
            payload["speaking"] = bool(speaking)
        if paused is not None:
            payload["paused"] = bool(paused)
        if explain_depth is not None:
            payload["explain_depth"] = _validate_nonneg_int(explain_depth, default=0)
        if max_explain_depth is not None:
            payload["max_explain_depth"] = _validate_nonneg_int(max_explain_depth, default=0)
        if explain_btn_title is not None:
            btn_title = _sanitize_text(explain_btn_title, MAX_EXPLAIN_BTN_CHARS)
            payload["explain_btn_title"] = btn_title or "Explain"
        if allow_dynamic_explain is not None:
            payload["allow_dynamic_explain"] = bool(allow_dynamic_explain)
        if has_prev is not None:
            payload["has_prev"] = bool(has_prev)
        if has_next is not None:
            payload["has_next"] = bool(has_next)
        if auto_advance_s is not None:
            payload["auto_advance_s"] = round(
                _clamp_float(auto_advance_s, default=0.0, low=0.0, high=MAX_AUTO_ADVANCE_S),
                3,
            )
        if show_ask is not None:
            payload["show_ask"] = bool(show_ask)
        if quiz is not _UNSET:
            payload["quiz"] = None if quiz is None else _sanitize_quiz(quiz)
        if doubt_mode is not None:
            payload["doubt_mode"] = bool(doubt_mode)
        if feynman_mode is not None:
            payload["feynman_mode"] = bool(feynman_mode)
        if feynman_remaining_s is not None:
            payload["feynman_remaining_s"] = round(
                _clamp_float(feynman_remaining_s, default=0.0, low=0.0, high=MAX_FEYNMAN_REMAINING_S),
                2,
            )
        if audio_level is not None:
            payload["audio_level"] = round(
                _clamp_float(audio_level, default=0.0, low=0.0, high=1.0),
                3,
            )
        if highlight_phrase is not None:
            payload["highlight_phrase"] = _sanitize_text(highlight_phrase, MAX_HIGHLIGHT_PHRASE_CHARS)

        if len(payload) <= 1:
            return False
        return self._send_command(payload, auto_start=False)

    def update_annotations(self, annotations: list[dict[str, Any]]) -> bool:
        """Update Window A live annotations in-place without restarting pointer glide or disrupting Window B."""
        payload: dict[str, Any] = {
            "cmd": "update_annotations",
            "annotations": _sanitize_annotations(annotations),
        }
        return self._send_command(payload, auto_start=False)

    def tour(
        self,
        steps: list[dict[str, Any]],
        *,
        style: str = DEFAULT_POINTER_STYLE,
    ) -> bool:
        """Run a multi-step smoothly gliding visual spotlight walkthrough (capped at 12 steps)."""
        default_style = normalize_pointer_style(style)
        normalized_steps = normalize_tour_steps(steps, default_style=default_style)
        if not normalized_steps:
            return False

        self._clear_pill_state()
        payload: dict[str, Any] = {
            "cmd": "tour",
            "style": default_style,
            "steps": normalized_steps,
        }
        return self._send_command(payload, auto_start=True)

    def hide(self) -> bool:
        """Smoothly hide the active pointer overlay and clear interactive pill state."""
        self._clear_pill_state()
        return self._send_command({"cmd": "hide"}, auto_start=False)

    def detach(self) -> None:
        """Close stdin cleanly without sending quit/killing so a `--oneshot` helper finishes rendering."""
        with self._lock:
            proc = self._proc
            self._proc = None
            self._reader_thread = None
            self._detached = True
            self._proc_box["proc"] = None
            self._proc_box["detached"] = True
            self._clear_pill_state()
            if proc is not None and proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

    def stop(self) -> None:
        """Cleanly terminate the native pointer overlay helper and close IPC pipes."""
        with self._lock:
            reader = self._cleanup_proc_locked(send_quit=True)
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=0.5)

    close = stop

    def __enter__(self) -> PerlaPointerOverlay:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m perla.ui.pointer",
        description="Display Perla's click-through visual teaching spotlight & pilot pointer overlay.",
    )
    parser.add_argument("--x", type=float, default=None, help="Target screen X coordinate (top-left origin).")
    parser.add_argument("--y", type=float, default=None, help="Target screen Y coordinate (top-left origin).")
    parser.add_argument("--label", type=str, default="", help="Floating callout pill label text.")
    parser.add_argument("--badge", type=str, default="", help="Floating callout pill header badge text.")
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION_S,
        help="Display duration in seconds (0.2-30.0).",
    )
    parser.add_argument(
        "--glide",
        type=float,
        default=DEFAULT_GLIDE_S,
        help="Glide animation duration in seconds (0.05-3.0).",
    )
    parser.add_argument(
        "--style",
        type=str,
        default=DEFAULT_POINTER_STYLE,
        choices=sorted(ALLOWED_POINTER_STYLES),
        help="Visual theme style (teach, spotlight, pilot, or doubt).",
    )
    parser.add_argument(
        "--tour-json",
        type=str,
        default=None,
        help="JSON array of step dicts [{x, y, label, badge, duration, style, glide}, ...].",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help="Optional Perla repo base directory containing ui/perla-pointer.",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Exit immediately after sending the command instead of waiting for display duration.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    base_dir = Path(args.base_dir) if args.base_dir else None
    overlay = PerlaPointerOverlay(base_dir=base_dir, oneshot=bool(args.no_wait))

    try:
        if args.tour_json is not None:
            try:
                parsed = json.loads(args.tour_json)
            except json.JSONDecodeError as exc:
                print(f"Error: invalid --tour-json: {exc}", file=sys.stderr)
                return 2
            if not isinstance(parsed, list) or not parsed:
                print("Error: --tour-json must be a non-empty JSON array of step objects.", file=sys.stderr)
                return 2
            ok = overlay.tour(parsed, style=args.style)
            if not ok:
                print("Error: could not display pointer tour (overlay unavailable or invalid steps).", file=sys.stderr)
                return 1
            if args.no_wait:
                overlay.detach()
            else:
                total_wait = sum(
                    _clamp_float(
                        s.get("duration") if isinstance(s, dict) else None,
                        default=4.0,
                        low=MIN_DURATION_S,
                        high=MAX_DURATION_S,
                    )
                    for s in parsed[:MAX_TOUR_STEPS]
                    if isinstance(s, dict)
                    and _validate_coord(s.get("x")) is not None
                    and _validate_coord(s.get("y")) is not None
                )
                time.sleep(total_wait + 0.45)
            return 0

        if args.x is None or args.y is None:
            parser.error("Either --tour-json or both --x and --y are required.")

        ok = overlay.point(
            args.x,
            args.y,
            label=args.label,
            badge=args.badge,
            duration=args.duration,
            style=args.style,
            glide=args.glide,
        )
        if not ok:
            print("Error: could not display pointer (overlay unavailable or invalid coordinates).", file=sys.stderr)
            return 1
        if args.no_wait:
            overlay.detach()
        else:
            wait_s = _clamp_float(
                args.duration,
                default=DEFAULT_DURATION_S,
                low=MIN_DURATION_S,
                high=MAX_DURATION_S,
            )
            time.sleep(wait_s + 0.45)
        return 0
    finally:
        overlay.stop()


if __name__ == "__main__":
    raise SystemExit(main())
