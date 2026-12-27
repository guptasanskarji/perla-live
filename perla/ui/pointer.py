"""Native macOS click-through Visual Teaching Spotlight & Pilot Pointer overlay bridge."""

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
from typing import Any, Optional

from perla.ui.hud import resolve_ui_asset
from perla.utils.subprocess_utils import close_proc_pipes, win_no_window_kwargs

logger = logging.getLogger(__name__)

ALLOWED_POINTER_STYLES: frozenset[str] = frozenset({"teach", "spotlight", "pilot"})
DEFAULT_POINTER_STYLE = "teach"

MIN_DURATION_S = 0.2
MAX_DURATION_S = 30.0
DEFAULT_DURATION_S = 4.5

MIN_GLIDE_S = 0.05
MAX_GLIDE_S = 3.0
DEFAULT_GLIDE_S = 0.65

MAX_BADGE_CHARS = 64
MAX_LABEL_CHARS = 180
MAX_TOUR_STEPS = 12

COORD_MIN = -32768.0
COORD_MAX = 32768.0

_CTRL_NEWLINE_RE = re.compile(r"[\r\n\t]+")
_CTRL_STRIP_RE = re.compile(r"[\x00-\x1f\x7f]")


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


def normalize_pointer_style(value: Any, *, default: str = DEFAULT_POINTER_STYLE) -> str:
    """Normalize and allow-list a pointer visual style ('teach', 'spotlight', or 'pilot')."""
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
    Lazy-started controller for the native macOS click-through pointer overlay (`ui/perla-pointer`).

    - Zero RAM / zero subprocesses until the first `point()` or `tour()` call.
    - Thread-safe subprocess lifecycle and newline-delimited JSON IPC on stdin.
    - Automatically recovers from a broken pipe by restarting the overlay once.
    - Cross-platform safe: returns `False` cleanly on non-macOS or when the binary is unavailable.
    """

    def __init__(
        self,
        base_dir: Optional[Path] = None,
        auto_compile: bool = False,
        oneshot: bool = False,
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
        self._lock = threading.Lock()
        self._detached: bool = False
        self._atexit_registered: bool = False
        self._proc_box: dict[str, Any] = {"proc": None, "detached": False}
        self._finalizer: Optional[weakref.finalize] = None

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

    def _cleanup_proc_locked(self, *, send_quit: bool = False) -> None:
        proc = self._proc
        self._proc = None
        self._proc_box["proc"] = None
        if proc is None:
            return
        _terminate_proc(proc, send_quit=send_quit)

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
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                **win_no_window_kwargs(),
            )
            self._detached = False
            self._proc_box["proc"] = self._proc
            self._proc_box["detached"] = False
            self._register_cleanup_once()
            logger.info("Perla pointer overlay started (pid=%s, oneshot=%s)", self._proc.pid, self.oneshot)
            return True
        except Exception as exc:
            logger.warning("Failed to start Perla pointer overlay: %s", exc)
            self._proc = None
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
    ) -> bool:
        """Show the glowing pointer & sonar spotlight at top-left screen coordinates `(x, y)`."""
        cx = _validate_coord(x)
        cy = _validate_coord(y)
        if cx is None or cy is None:
            logger.warning("Rejected invalid pointer coordinates: x=%r, y=%r", x, y)
            return False

        clean_style = _normalize_style(style)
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
        clean_label = _sanitize_text(label, MAX_LABEL_CHARS)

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
        return self._send_command(payload, auto_start=True)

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

        payload: dict[str, Any] = {
            "cmd": "tour",
            "style": default_style,
            "steps": normalized_steps,
        }
        return self._send_command(payload, auto_start=True)

    def hide(self) -> bool:
        """Smoothly hide the active pointer overlay without terminating the helper process."""
        return self._send_command({"cmd": "hide"}, auto_start=False)

    def detach(self) -> None:
        """Close stdin cleanly without sending quit/killing so a `--oneshot` helper finishes rendering."""
        with self._lock:
            proc = self._proc
            self._proc = None
            self._detached = True
            self._proc_box["proc"] = None
            self._proc_box["detached"] = True
            if proc is not None and proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

    def stop(self) -> None:
        """Cleanly terminate the native pointer overlay helper and close IPC pipes."""
        with self._lock:
            self._cleanup_proc_locked(send_quit=True)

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
        help="Visual theme style (teach, spotlight, or pilot).",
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
