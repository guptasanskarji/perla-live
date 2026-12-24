"""Screen awareness utility: detect screen-inspection voice requests and capture screenshots."""

from __future__ import annotations

import logging
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_SCREEN_TRIGGER_PATTERNS = (
    r"\bscreen\s+dekho\b",
    r"\bscreen\s+dekh\s+lo\b",
    r"\bscreen\s+check\s+karo\b",
    r"\bscreen\s+pe\s+kya\b",
    r"\bscreen\s+par\s+kya\b",
    r"\bcheck\s+(?:my\s+|the\s+)?screen\b",
    r"\blook\s+at\s+(?:my\s+|the\s+)?screen\b",
    r"\bsee\s+(?:my\s+|the\s+)?screen\b",
    r"\bread\s+(?:my\s+|the\s+)?screen\b",
    r"\bwhat(?:'s|s|\s+is)\s+on\s+(?:my\s+|the\s+)?screen\b",
    r"\b(?:yeh|ye|is|this)\s+error\s+dekho\b",
    r"\b(?:yeh|ye|is)\s+error\s+ko\s+(?:samjhao|samjha\s+do|explain\s+karo|batao)\b",
    r"\b(?:yeh|ye|is)\s+error\s+(?:kya\s+hai|ka\s+matlab|kyu|kyon)\b",
    r"\bscreen\s+(?:pe|par)\s+(?:ye\s+|yeh\s+)?error\b",
    r"\b(?:what(?:'s|s|\s+is)|explain)\s+this\s+error\b",
    r"\b(?:take|capture)\s+(?:a\s+)?screenshot\b",
    r"\bscreenshot\s+(?:le|lo|dekho|lekar)\b",
)

_SCREEN_RE = re.compile("|".join(_SCREEN_TRIGGER_PATTERNS), re.IGNORECASE)


def is_screen_request(text: str) -> bool:
    """Return True if the user is asking Perla to look at their screen."""
    if not text or not text.strip():
        return False
    return bool(_SCREEN_RE.search(text))


def _prune_old_screenshots(directory: Path, keep: int = 5) -> None:
    """Keep only the newest `keep` screenshots so disk space stays clean."""
    try:
        files = sorted(
            directory.glob("screen_*.png"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in files[keep:]:
            try:
                old.unlink()
            except OSError:
                pass
    except OSError:
        pass


def capture_screen(
    output_dir: Optional[Path] = None,
    keep_last: int = 5,
    timeout: float = 5.0,
) -> tuple[Optional[Path], Optional[str]]:
    """
    Silently capture the main display (`screencapture -x` on macOS, `PIL.ImageGrab` on Windows).

    Returns:
        (image_path, None) on success, or (None, reason) on failure/missing permission.
    """
    target_dir = output_dir or (Path.home() / ".cache" / "perla" / "screenshots")
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return None, f"Could not create screenshot folder: {e}"

    dest = target_dir / f"screen_{int(time.time() * 1000)}.png"

    if sys.platform == "win32":
        try:
            from PIL import ImageGrab
        except ImportError:
            return None, "Pillow missing hai Windows screenshot ke liye. Install karo: uv pip install pillow"
        try:
            img = ImageGrab.grab()
            img.save(dest)
        except Exception as e:
            if dest.exists():
                try:
                    dest.unlink()
                except OSError:
                    pass
            return None, f"Windows screen capture failed: {e}"

        if not dest.is_file() or dest.stat().st_size == 0:
            if dest.exists():
                try:
                    dest.unlink()
                except OSError:
                    pass
            return None, "Failed to save Windows screenshot."

        _prune_old_screenshots(target_dir, keep=keep_last)
        return dest, None

    try:
        proc = subprocess.run(
            ["screencapture", "-x", str(dest)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError:
        return None, "screencapture command not found on this system."
    except subprocess.TimeoutExpired:
        return None, "Screen capture timed out."
    except Exception as e:
        return None, str(e)

    if proc.returncode != 0 or not dest.is_file() or dest.stat().st_size == 0:
        err = (proc.stderr or proc.stdout or "").strip()
        if dest.exists():
            try:
                dest.unlink()
            except OSError:
                pass
        if "could not create image" in err.lower() or proc.returncode != 0:
            return (
                None,
                "macOS Screen Recording permission off hai. System Settings mein Privacy and Security ke andar Screen Recording mein apna Terminal allow kar do.",
            )
        return None, err or "Failed to capture screen."

    _prune_old_screenshots(target_dir, keep=keep_last)
    return dest, None


def build_screen_prompt(user_text: str, image_path: Path) -> str:
    """Build a single-line prompt referencing the captured screenshot for agy/claude."""
    request = (user_text or "").strip() or "Tell me what is on my screen and highlight anything important."
    return f"Please inspect the screenshot at {image_path} using read_file and answer: {request}"
