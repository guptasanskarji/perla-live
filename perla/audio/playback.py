"""Interruptible audio playback: native macOS `afplay` on Darwin, `sounddevice` on Windows/Linux."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def _to_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples)
    if arr.dtype == np.int16:
        return arr.astype(np.float32) / 32768.0
    return np.clip(arr.astype(np.float32), -1.0, 1.0)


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
    """Non-blocking, immediately interruptible WAV playback (`afplay` on macOS, `sounddevice` elsewhere)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._temp_file: Optional[str] = None
        self._sd_playing: bool = False
        self._sd_end_time: float = 0.0

    def _cleanup_temp_locked(self) -> None:
        if self._temp_file:
            try:
                os.unlink(self._temp_file)
            except OSError:
                pass
            self._temp_file = None

    @property
    def is_playing(self) -> bool:
        if sys.platform == "darwin":
            with self._lock:
                if self._proc is None:
                    return False
                if self._proc.poll() is None:
                    return True
                self._proc = None
                self._cleanup_temp_locked()
                return False

        with self._lock:
            if not self._sd_playing:
                return False
            try:
                import sounddevice as sd

                stream = sd.get_stream()
                active = getattr(stream, "active", None)
                if isinstance(active, bool):
                    if not active:
                        self._sd_playing = False
                        return False
                    return True
            except Exception:
                pass

            if time.monotonic() >= self._sd_end_time:
                self._sd_playing = False
                return False
            return True

    def play_async(self, samples: np.ndarray, sample_rate: int) -> None:
        """Start audio playback asynchronously without blocking."""
        arr = np.asarray(samples)
        if arr.size == 0:
            return

        if sys.platform == "darwin":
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
            return

        self.stop()
        try:
            import sounddevice as sd

            f32 = _to_float32(arr)
            sr = max(1, int(sample_rate))
            duration = float(f32.shape[0]) / float(sr)
            sd.play(f32, samplerate=sr, blocking=False)
            with self._lock:
                self._sd_playing = True
                self._sd_end_time = time.monotonic() + duration
        except Exception as exc:
            logger.warning("sounddevice playback failed: %s", exc)
            with self._lock:
                self._sd_playing = False
                self._sd_end_time = 0.0

    def play(self, samples: np.ndarray, sample_rate: int, blocking: bool = True) -> None:
        """Play audio samples, optionally blocking until completion."""
        if sys.platform == "darwin":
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
            return

        self.play_async(samples, sample_rate)
        if blocking:
            try:
                import sounddevice as sd

                sd.wait()
            except Exception:
                pass
            with self._lock:
                self._sd_playing = False
                self._sd_end_time = 0.0

    def play_file(self, path: str | Path, blocking: bool = False) -> None:
        """Play an existing audio file."""
        target = Path(path)
        if not target.is_file():
            return
        if sys.platform == "darwin":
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
            return

        try:
            import soundfile as sf

            data, sr = sf.read(str(target), dtype="float32")
            if blocking:
                self.play(data, int(sr), blocking=True)
            else:
                self.play_async(data, int(sr))
        except Exception as exc:
            logger.debug("Failed to play file %s via sounddevice: %s", target, exc)

    def stop(self) -> None:
        """Immediately halt active playback (~2 ms) and clean up any temporary WAV file."""
        if sys.platform == "darwin":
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
            return

        with self._lock:
            was_playing = self._sd_playing
            self._sd_playing = False
            self._sd_end_time = 0.0
        if was_playing:
            try:
                import sounddevice as sd

                sd.stop()
            except Exception:
                pass
