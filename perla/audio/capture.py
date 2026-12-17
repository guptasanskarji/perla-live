"""Native-rate microphone audio capture with linear resampling and built-in mic routing."""

from __future__ import annotations

import logging
import queue
import threading
from typing import Optional

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)

_BUILTIN_MIC_KEYWORDS = ("macbook", "built-in", "internal", "mac mini", "mac studio", "imac")


class AudioCapture:
    """Streams audio from macOS CoreAudio at hardware native rate and emits exact 16 kHz chunks."""

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_size: int = 1280,
        device: Optional[int | str] = None,
        prefer_builtin_mic: bool = True,
        max_queue_chunks: int = 200,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.chunk_size = int(chunk_size)
        self.device = device
        self.prefer_builtin_mic = bool(prefer_builtin_mic)

        self._hw_sample_rate: int = self.sample_rate
        self._pending: np.ndarray = np.empty(0, dtype=np.int16)
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue_chunks)
        self._lock = threading.Lock()
        self._stream: Optional[sd.InputStream] = None

    def _resolve_input_device(self) -> Optional[int | str]:
        """Select input device; when ``prefer_builtin_mic`` is set, prefer Mac's built-in mic."""
        if self.device is not None:
            return self.device
        if not self.prefer_builtin_mic:
            return None

        try:
            devices = sd.query_devices()
        except Exception as exc:
            logger.debug("Device query failed: %s", exc)
            return None

        for idx, dev in enumerate(devices):
            if int(dev.get("max_input_channels", 0)) <= 0:
                continue
            name_lower = str(dev.get("name", "")).lower()
            if any(kw in name_lower for kw in _BUILTIN_MIC_KEYWORDS):
                return idx
        return None

    def _push_samples(self, samples: np.ndarray) -> None:
        """Resample incoming int16 mono samples to ``self.sample_rate`` and slice exact chunks."""
        arr = np.asarray(samples, dtype=np.int16).reshape(-1)
        if arr.size == 0:
            return

        if self._hw_sample_rate != self.sample_rate and self._hw_sample_rate > 0:
            target_len = max(1, int(round(arr.size * self.sample_rate / self._hw_sample_rate)))
            src_x = np.linspace(0.0, float(arr.size - 1), num=arr.size, dtype=np.float64)
            dst_x = np.linspace(0.0, float(arr.size - 1), num=target_len, dtype=np.float64)
            resampled = np.interp(dst_x, src_x, arr.astype(np.float64))
            arr = np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)

        with self._lock:
            buf = np.concatenate((self._pending, arr)) if self._pending.size else arr
            offset = 0
            limit = buf.size - self.chunk_size
            while offset <= limit:
                chunk = buf[offset : offset + self.chunk_size].copy()
                offset += self.chunk_size
                try:
                    self._queue.put_nowait(chunk)
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self._queue.put_nowait(chunk)
                    except queue.Full:
                        pass
            self._pending = buf[offset:].copy()

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            logger.debug("Audio input status: %s", status)
        mono = indata[:, 0] if indata.ndim > 1 else indata
        self._push_samples(mono)

    def start(self) -> None:
        """Open and start the CoreAudio InputStream with ``blocksize=0`` for Bluetooth stability."""
        if self._stream is not None:
            return

        dev = self._resolve_input_device()
        hw_rate = self.sample_rate
        try:
            info = sd.query_devices(dev, kind="input")
            default_sr = int(round(float(info.get("default_samplerate", self.sample_rate))))
            if default_sr > 0:
                hw_rate = default_sr
        except Exception as exc:
            logger.debug("Falling back to %d Hz capture rate: %s", self.sample_rate, exc)

        self._hw_sample_rate = hw_rate
        self.drain()
        self._stream = sd.InputStream(
            device=dev,
            samplerate=hw_rate,
            channels=self.channels,
            dtype="int16",
            blocksize=0,
            callback=self._audio_callback,
        )
        self._stream.start()
        logger.info("AudioCapture started (device=%s, hw_rate=%d -> %d Hz)", dev, hw_rate, self.sample_rate)

    def read_chunk(self, timeout: float = 0.0) -> Optional[np.ndarray]:
        """Pop the next fixed-size ``int16`` chunk, or return ``None`` if unavailable."""
        try:
            if timeout > 0:
                return self._queue.get(timeout=timeout)
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def drain(self) -> None:
        """Discard all queued and pending audio samples."""
        with self._lock:
            self._pending = np.empty(0, dtype=np.int16)
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def stop(self) -> None:
        """Stop and close the active input stream cleanly."""
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        self.drain()

    @staticmethod
    def check_microphone() -> tuple[bool, str]:
        """Verify at least one input device is available via PortAudio/CoreAudio."""
        try:
            info = sd.query_devices(kind="input")
            name = str(info.get("name", "Unknown"))
            sr = int(round(float(info.get("default_samplerate", 0))))
            return True, f"{name} ({sr} Hz)"
        except Exception as exc:
            return False, f"No input device available ({exc})"
