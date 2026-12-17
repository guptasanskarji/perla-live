"""Built-in macOS `say` speech fallback."""

from __future__ import annotations

import logging
import subprocess

logger = logging.getLogger(__name__)


class MacOSFallbackTTS:
    """Zero-dependency offline fallback wrapping macOS `/usr/bin/say`."""

    @staticmethod
    def speak(text: str, voice: str = "Lekha", rate: int = 200) -> bool:
        cleaned = (text or "").strip()
        if not cleaned:
            return False
        cmd = ["say"]
        if voice:
            cmd.extend(["-v", voice])
        if rate:
            cmd.extend(["-r", str(int(rate))])
        cmd.append(cleaned)
        try:
            proc = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return proc.returncode == 0
        except OSError as exc:
            logger.warning("macOS say fallback failed: %s", exc)
            return False
