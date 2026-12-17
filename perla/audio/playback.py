"""Interruptible macOS `afplay` audio playback for zero-contention Bluetooth & speaker output."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def _write_wav(path: str, samples: np.ndarray, sample_rate: int) -> None:
    arr = np.asarray(samples)
    if arr.dtype != np.int16:
        arr = np.clip(arr.astype(np.float32), -1.0, 1.0)
        pcm = np.rint(arr * 32767.0).astype(np.int16)
    else:
        pcm = arr

    channels = 1 if pcm.ndim == 1 else int(pcm.shape[1])
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


class AudioPlayback:
    """Non-blocking, immediately interruptible WAV playback backed by macOS ``afplay``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._temp_file: Optional[str] = None

    def _cleanup_temp_locked(self) -> None:
        if self._temp_file:
            try:
                os.unlink(self._temp_file)
            except OSError:
                pass
            self._temp_file = None

    @property
    def is_playing(self) -> bool:
        with self._lock:
            if self._proc is None:
                return False
            if self._proc.poll() is None:
                return True
            self._proc = None
            self._cleanup_temp_locked()
            return False

    def play_async(self, samples: np.ndarray, sample_rate: int) -> None:
        """Write samples to a temporary WAV file and start playback asynchronously via ``afplay``."""
        arr = np.asarray(samples)
        if arr.size == 0:
            return

        self.stop()
        fd, tmp_path = tempfile.mkstemp(prefix="perla_tts_", suffix=".wav")
        os.close(fd)
        try:
            _write_wav(tmp_path, arr, sample_rate)
            proc = subprocess.Popen(
                ["afplay", tmp_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with self._lock:
                self._proc = proc
                self._temp_file = tmp_path
        except Exception as exc:
            logger.warning("afplay playback failed: %s", exc)
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def play(self, samples: np.ndarray, sample_rate: int, blocking: bool = True) -> None:
        """Play audio samples, optionally blocking until completion."""
        self.play_async(samples, sample_rate)
        if blocking:
            proc = None
            with self._lock:
                proc = self._proc
            if proc is not None:
                try:
                    proc.wait()
                except Exception:
                    pass
                with self._lock:
                    if self._proc is proc:
                        self._proc = None
                        self._cleanup_temp_locked()

    def play_file(self, path: str | Path, blocking: bool = False) -> None:
        """Play an existing WAV file via ``afplay``."""
        target = Path(path)
        if not target.is_file():
            return
        try:
            proc = subprocess.Popen(
                ["afplay", str(target)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if blocking:
                proc.wait()
        except OSError as exc:
            logger.debug("Failed to play file %s: %s", target, exc)

    def stop(self) -> None:
        """Immediately halt active playback (~2 ms) and delete any temporary WAV file."""
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=0.15)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            self._cleanup_temp_locked()
