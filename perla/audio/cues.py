"""Lightweight WAV audio chime player for wake, send, and error cues."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Optional

from perla.audio.playback import AudioPlayback
from perla.config import CuesConfig
from perla.utils.subprocess_utils import reap_popen_async

logger = logging.getLogger(__name__)


class AudioCues:
    """Resolves and plays short notification chimes without blocking speech output."""

    def __init__(
        self,
        config: CuesConfig,
        playback: Optional[AudioPlayback] = None,
        base_dir: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.playback = playback
        self.base_dir = Path(base_dir) if base_dir is not None else Path.cwd()

    def _resolve(self, rel_or_abs: str) -> Optional[Path]:
        if not rel_or_abs:
            return None
        candidate = Path(rel_or_abs)
        if not candidate.is_absolute():
            candidate = self.base_dir / candidate
        return candidate if candidate.is_file() else None

    def _play_path(self, rel_or_abs: str, blocking: bool = False) -> None:
        if not self.config.enabled:
            return
        path = self._resolve(rel_or_abs)
        if path is None:
            return
        if sys.platform == "darwin":
            try:
                proc = subprocess.Popen(
                    ["afplay", str(path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if blocking:
                    proc.wait(timeout=3.0)
                else:
                    reap_popen_async(proc, timeout=5.0)
            except Exception as exc:
                logger.debug("Cue playback failed for %s: %s", path, exc)
            return

        try:
            player = self.playback or AudioPlayback()
            player.play_file(path, blocking=blocking)
        except Exception as exc:
            logger.debug("Cue playback failed for %s: %s", path, exc)

    def play_wake(self, blocking: bool = False) -> None:
        self._play_path(self.config.wake_detected, blocking=blocking)

    def play_send(self, blocking: bool = False) -> None:
        self._play_path(self.config.sending, blocking=blocking)

    def play_error(self, blocking: bool = False) -> None:
        self._play_path(self.config.error, blocking=blocking)
