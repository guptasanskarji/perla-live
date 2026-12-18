"""Built-in interruptible macOS `say` speech fallback."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)


class MacOSFallbackTTS:
    """Zero-dependency offline fallback wrapping macOS `/usr/bin/say` with instant barge-in cancel."""

    _lock = threading.Lock()
    _active_proc: Optional[subprocess.Popen[bytes]] = None

    @classmethod
    def _terminate_proc(cls, proc: Optional[subprocess.Popen[bytes]]) -> None:
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.3)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except Exception:
                    pass

    @classmethod
    def stop(cls) -> None:
        """Immediately stop any active macOS `say` speech process."""
        with cls._lock:
            proc = cls._active_proc
            cls._active_proc = None
        cls._terminate_proc(proc)

    @classmethod
    def speak(
        cls,
        text: str,
        voice: str = "Lekha",
        rate: int = 200,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        cleaned = (text or "").strip()
        if not cleaned:
            return False
        if cancel_event is not None and cancel_event.is_set():
            return False

        cls.stop()

        cmd = ["say"]
        if voice:
            cmd.extend(["-v", voice])
        if rate:
            cmd.extend(["-r", str(int(rate))])
        cmd.append(cleaned)

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            logger.warning("macOS say fallback failed: %s", exc)
            return False

        with cls._lock:
            cls._active_proc = proc

        try:
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    cls._terminate_proc(proc)
                    return False
                time.sleep(0.02)
            return proc.returncode == 0
        finally:
            with cls._lock:
                if cls._active_proc is proc:
                    cls._active_proc = None
            cls._terminate_proc(proc)
