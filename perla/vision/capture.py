"""Smart active-window screen capture with max-1280px JPEG q82 downscaling and auto temp cleanup."""

from __future__ import annotations

import ctypes
import io
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _get_macos_active_window_id(timeout: float = 1.5) -> Optional[int]:
    """Return the CGWindowID of the frontmost macOS application window when available."""
    if sys.platform != "darwin":
        return None

    # Fast path: Quartz CGWindowListCopyWindowInfo (if pyobjc Quartz is installed)
    try:
        import Quartz  # type: ignore[import-not-found]
        from AppKit import NSWorkspace  # type: ignore[import-not-found]

        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        front_pid = int(front.processIdentifier()) if front is not None else -1
        if front_pid > 0:
            opts = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
            win_list = Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []
            for win in win_list:
                if (
                    int(win.get("kCGWindowOwnerPID", -1)) == front_pid
                    and int(win.get("kCGWindowLayer", -1)) == 0
                ):
                    wid = int(win.get("kCGWindowNumber", 0))
                    bounds = win.get("kCGWindowBounds") or {}
                    if wid > 0 and float(bounds.get("Width", 0)) >= 80 and float(bounds.get("Height", 0)) >= 80:
                        return wid
    except Exception:
        pass

    # Lightweight AppleScript fallback for front window ID
    script = (
        'tell application "System Events" to set p to name of first application process whose frontmost is true\n'
        'tell application p to return id of front window'
    )
    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            raw = (proc.stdout or "").strip()
            if raw.isdigit() and int(raw) > 0:
                return int(raw)
    except Exception:
        pass
    return None


def _get_windows_foreground_bbox() -> Optional[tuple[int, int, int, int]]:
    """Return (left, top, right, bottom) for the active foreground window on Windows."""
    if sys.platform != "win32":
        return None
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        user32 = windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None

        class _RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long),
            ]

        rect = _RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
        if (rect.right - rect.left) >= 80 and (rect.bottom - rect.top) >= 80:
            return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
    except Exception:
        pass
    return None


def resize_and_encode_image(
    raw_path: Path,
    *,
    max_edge: int = 1280,
    jpeg_quality: int = 82,
    timeout: float = 4.0,
) -> tuple[bytes, str, dict[str, Any]]:
    """Downscale an image file to max ``max_edge`` px longest side and encode as JPEG q82.

    Uses PIL when installed, macOS native ``sips`` as zero-dep fallback, or returns raw PNG bytes
    if neither is available.
    """
    src = Path(raw_path)
    meta: dict[str, Any] = {
        "max_edge": int(max_edge),
        "jpeg_quality": int(jpeg_quality),
        "resized": False,
        "encoder": "raw",
    }

    # 1. Pillow path (works cross-platform on Windows/macOS/Linux when installed)
    try:
        from PIL import Image

        with Image.open(src) as img:
            orig_w, orig_h = img.size
            work = img.convert("RGB")
            if max(orig_w, orig_h) > max_edge:
                work.thumbnail((max_edge, max_edge))
                meta["resized"] = True
            buf = io.BytesIO()
            work.save(buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
            data = buf.getvalue()
            meta["width"], meta["height"] = work.size
            meta["bytes"] = len(data)
            meta["encoder"] = "pillow"
            return data, "image/jpeg", meta
    except ImportError:
        pass
    except Exception as exc:
        logger.debug("Pillow vision resize failed (%s); trying sips/raw fallback", exc)

    # 2. macOS built-in `sips` zero-dependency downscale + JPEG q82
    if sys.platform == "darwin" and shutil.which("sips"):
        jpg_path = src.with_suffix(".jpg")
        try:
            proc = subprocess.run(
                [
                    "sips",
                    "-Z",
                    str(int(max_edge)),
                    "-s",
                    "format",
                    "jpeg",
                    "-s",
                    "formatOptions",
                    str(int(jpeg_quality)),
                    str(src),
                    "--out",
                    str(jpg_path),
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode == 0 and jpg_path.is_file() and jpg_path.stat().st_size > 0:
                data = jpg_path.read_bytes()
                meta["resized"] = True
                meta["bytes"] = len(data)
                meta["encoder"] = "sips"
                return data, "image/jpeg", meta
        except Exception as exc:
            logger.debug("sips vision resize failed (%s); falling back to raw PNG", exc)
        finally:
            if jpg_path.exists():
                try:
                    jpg_path.unlink()
                except OSError:
                    pass

    # 3. Graceful raw PNG fallback
    raw_bytes = src.read_bytes()
    meta["bytes"] = len(raw_bytes)
    meta["encoder"] = "raw_png"
    mime = "image/jpeg" if src.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return raw_bytes, mime, meta


def capture_vision_image(
    *,
    max_edge: int = 1280,
    jpeg_quality: int = 82,
    active_window_first: bool = True,
    timeout: float = 5.0,
) -> tuple[Optional[bytes], str, dict[str, Any]]:
    """Capture active window (fallback to full display), resize to <=1280px JPEG q82, and auto-clean temp files."""
    with tempfile.TemporaryDirectory(prefix="perla_vision_") as tmp_dir:
        raw_path = Path(tmp_dir) / "capture.png"
        capture_scope = "display"

        if sys.platform == "win32":
            bbox = _get_windows_foreground_bbox() if active_window_first else None
            captured = False
            try:
                from PIL import ImageGrab

                if bbox is not None:
                    try:
                        img = ImageGrab.grab(bbox=bbox)
                        img.save(raw_path)
                        capture_scope = "window"
                        captured = raw_path.is_file() and raw_path.stat().st_size > 0
                    except Exception:
                        captured = False
                if not captured:
                    img = ImageGrab.grab()
                    img.save(raw_path)
                    capture_scope = "display"
                    captured = raw_path.is_file() and raw_path.stat().st_size > 0
            except ImportError:
                try:
                    import mss  # type: ignore[import-not-found]
                    import mss.tools  # type: ignore[import-not-found]

                    with mss.mss() as sct:
                        mon = (
                            {
                                "left": bbox[0],
                                "top": bbox[1],
                                "width": bbox[2] - bbox[0],
                                "height": bbox[3] - bbox[1],
                            }
                            if bbox is not None
                            else sct.monitors[1]
                        )
                        shot = sct.grab(mon)
                        mss.tools.to_png(shot.rgb, shot.size, output=str(raw_path))
                        capture_scope = "window" if bbox is not None else "display"
                        captured = raw_path.is_file() and raw_path.stat().st_size > 0
                except Exception as exc:
                    return None, "", {"error": f"Windows vision capture failed (install pillow or mss): {exc}"}
            except Exception as exc:
                return None, "", {"error": f"Windows vision capture failed: {exc}"}

            if not captured:
                return None, "", {"error": "Windows screen capture produced an empty image."}

        elif sys.platform == "darwin":
            captured = False
            if active_window_first:
                wid = _get_macos_active_window_id()
                if wid is not None:
                    try:
                        proc = subprocess.run(
                            ["screencapture", "-l", str(wid), "-x", str(raw_path)],
                            capture_output=True,
                            text=True,
                            timeout=timeout,
                            check=False,
                        )
                        if proc.returncode == 0 and raw_path.is_file() and raw_path.stat().st_size > 0:
                            capture_scope = "window"
                            captured = True
                    except Exception:
                        captured = False

            if not captured:
                try:
                    proc = subprocess.run(
                        ["screencapture", "-x", str(raw_path)],
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                        check=False,
                    )
                except Exception as exc:
                    return None, "", {"error": f"macOS screencapture failed: {exc}"}

                if proc.returncode != 0 or not raw_path.is_file() or raw_path.stat().st_size == 0:
                    err = (proc.stderr or proc.stdout or "").strip()
                    return None, "", {
                        "error": err
                        or "macOS Screen Recording permission off hai. System Settings mein Screen Recording allow kar do."
                    }
                capture_scope = "display"
        else:
            return None, "", {"error": f"Vision screen capture unsupported on platform: {sys.platform}"}

        try:
            data, mime_type, meta = resize_and_encode_image(
                raw_path,
                max_edge=max_edge,
                jpeg_quality=jpeg_quality,
            )
            meta["capture_scope"] = capture_scope
            meta["mime_type"] = mime_type
            return data, mime_type, meta
        except Exception as exc:
            return None, "", {"error": f"Image encoding failed: {exc}"}
