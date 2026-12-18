"""Native-rate microphone audio capture with macOS hardware AEC (VoiceProcessingIO) + PortAudio fallback."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)

_BUILTIN_MIC_KEYWORDS = ("macbook", "built-in", "internal", "mac mini", "mac studio", "imac")
_BUILTIN_SPEAKER_KEYWORDS = ("macbook", "built-in", "internal", "speakers")
_DEFAULT_AEC_BINARY = Path(__file__).resolve().parent.parent.parent / "ui" / "perla-aec"


def _query_live_coreaudio_output_device(aec_binary: Optional[Path] = None) -> Optional[str]:
    """Query live macOS CoreAudio default output device name via `perla-aec --check` (0.5s timeout)."""
    if sys.platform != "darwin":
        return None
    binary = Path(aec_binary) if aec_binary is not None else _DEFAULT_AEC_BINARY
    if not (binary.is_file() and os.access(binary, os.X_OK)):
        return None
    try:
        proc = subprocess.run(
            [str(binary), "--check"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=0.5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            data = json.loads(proc.stdout.strip())
            if isinstance(data, dict):
                name = str(data.get("output_device") or "").strip()
                if name:
                    return name
    except Exception:
        return None
    return None


def _is_builtin_speaker_output() -> bool:
    """Return True when default macOS output is built-in MacBook Speakers (where hardware AEC shines)."""
    live_name = _query_live_coreaudio_output_device()
    if live_name:
        return any(kw in live_name.lower() for kw in _BUILTIN_SPEAKER_KEYWORDS)
    try:
        out_dev = sd.default.device[1] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
        info = sd.query_devices(out_dev, kind="output")
        name = str(info.get("name", "")).lower()
        return any(kw in name for kw in _BUILTIN_SPEAKER_KEYWORDS)
    except Exception:
        return True


class AudioCapture:
    """Streams clean 16 kHz mono int16 audio chunks via macOS VoiceProcessingIO AEC or PortAudio fallback."""

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_size: int = 1280,
        device: Optional[int | str] = None,
        prefer_builtin_mic: bool = True,
        hardware_aec: bool = True,
        aec_binary: Optional[Path] = None,
        max_queue_chunks: int = 30,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.chunk_size = int(chunk_size)
        self.device = device
        self.prefer_builtin_mic = bool(prefer_builtin_mic)
        self.hardware_aec = bool(hardware_aec)
        self.aec_binary = Path(aec_binary) if aec_binary is not None else _DEFAULT_AEC_BINARY
        self.max_queue_chunks = int(max_queue_chunks)

        self._hw_sample_rate: int = self.sample_rate
        self._pending: np.ndarray = np.empty(0, dtype=np.int16)
        self._resample_phase: float = 0.0
        self._resample_prev_sample: Optional[float] = None
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=self.max_queue_chunks)
        self._lock = threading.Lock()
        self._queue_lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._stream: Optional[sd.InputStream] = None
        self._aec_proc: Optional[subprocess.Popen[bytes]] = None
        self._aec_thread: Optional[threading.Thread] = None
        self._stop_aec = threading.Event()
        self._aec_exited = threading.Event()
        self._using_hardware_aec: bool = False
        self._started: bool = False
        self._start_ts: float = 0.0
        self._last_chunk_ts: float = 0.0

    @property
    def using_hardware_aec(self) -> bool:
        return self._using_hardware_aec

    @property
    def is_running(self) -> bool:
        """Return True while an active PortAudio stream or live hardware AEC subprocess/reader is running."""
        with self._lifecycle_lock:
            stream = self._stream
            proc = self._aec_proc
            thread = self._aec_thread
        if stream is not None:
            try:
                return bool(getattr(stream, "active", True))
            except Exception:
                return False
        if proc is not None:
            if self._aec_exited.is_set():
                return False
            return proc.poll() is None and thread is not None and thread.is_alive()
        return False

    def is_stalled(self, max_silence_seconds: float = 4.0) -> bool:
        """Return True when capture was started but stopped running or delivered no chunks recently."""
        with self._lifecycle_lock:
            if not self._started:
                return False
            if self._aec_exited.is_set():
                return True
            running = self.is_running
            start_ts = self._start_ts
        if not running:
            return True
        with self._queue_lock:
            last_chunk_ts = self._last_chunk_ts
        ref_ts = max(start_ts, last_chunk_ts)
        if ref_ts <= 0.0:
            return False
        return (time.monotonic() - ref_ts) > max(0.0, float(max_silence_seconds))

    def _enqueue_chunk(self, chunk: np.ndarray) -> None:
        now = time.monotonic()
        with self._queue_lock:
            self._last_chunk_ts = now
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
        """Phase-continuously resample incoming int16 mono samples to `self.sample_rate` and slice chunks."""
        arr = np.asarray(samples, dtype=np.int16).reshape(-1)
        if arr.size == 0:
            return

        with self._lock:
            if self._hw_sample_rate != self.sample_rate and self._hw_sample_rate > 0:
                step = float(self._hw_sample_rate) / float(self.sample_rate)
                n_in = arr.size
                prev = float(arr[0]) if self._resample_prev_sample is None else self._resample_prev_sample
                # Pad one previous sample at index -1 for click-free boundary interpolation
                padded = np.empty(n_in + 1, dtype=np.float64)
                padded[0] = prev
                padded[1:] = arr.astype(np.float64)

                phase = self._resample_phase
                if phase < float(n_in):
                    count = int(np.floor((float(n_in) - phase) / step)) + 1
                    positions = phase + np.arange(count, dtype=np.float64) * step
                    # Guard floating-point rounding right on boundary n_in
                    valid_mask = positions < float(n_in)
                    positions = positions[valid_mask]
                    if positions.size > 0:
                        # Shifted by +1 into `padded` so position 0 -> padded[1], position -0.5 -> between prev & arr[0]
                        p_idx = positions + 1.0
                        idx0 = np.floor(p_idx).astype(np.intp)
                        idx0 = np.clip(idx0, 0, n_in - 1)
                        frac = p_idx - idx0
                        resampled = padded[idx0] * (1.0 - frac) + padded[idx0 + 1] * frac
                        out_arr = np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)
                        self._resample_phase = float(positions[-1] + step) - float(n_in)
                    else:
                        out_arr = np.empty(0, dtype=np.int16)
                        self._resample_phase = phase - float(n_in)
                else:
                    out_arr = np.empty(0, dtype=np.int16)
                    self._resample_phase = phase - float(n_in)
                self._resample_prev_sample = float(arr[-1])
                arr = out_arr

            if arr.size == 0:
                return

            buf = np.concatenate((self._pending, arr)) if self._pending.size else arr
            offset = 0
            limit = buf.size - self.chunk_size
            while offset <= limit:
                chunk = buf[offset : offset + self.chunk_size].copy()
                offset += self.chunk_size
                self._enqueue_chunk(chunk)
            self._pending = buf[offset:].copy()

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            logger.debug("Audio input status: %s", status)
        mono = indata[:, 0] if indata.ndim > 1 else indata
        self._push_samples(mono)

    def _should_use_hardware_aec(self) -> bool:
        if not self.hardware_aec or sys.platform != "darwin":
            return False
        if self.sample_rate != 16000 or self.channels != 1 or self.device is not None:
            return False
        if not (self.aec_binary.is_file() and os.access(self.aec_binary, os.X_OK)):
            return False
        # Keep Bluetooth earbuds in crisp A2DP stereo by using hardware AEC only on built-in speakers
        return _is_builtin_speaker_output()

    def _aec_reader_loop(self, proc: subprocess.Popen[bytes], stop_event: threading.Event) -> None:
        assert proc.stdout is not None
        bytes_per_chunk = self.chunk_size * 2
        raw_buf = bytearray()
        try:
            while not stop_event.is_set():
                data = proc.stdout.read(bytes_per_chunk)
                if not data:
                    break
                raw_buf.extend(data)
                while len(raw_buf) >= bytes_per_chunk:
                    frame = bytes(raw_buf[:bytes_per_chunk])
                    del raw_buf[:bytes_per_chunk]
                    chunk = np.frombuffer(frame, dtype=np.int16).copy()
                    self._enqueue_chunk(chunk)
        except Exception as exc:
            logger.debug("Hardware AEC reader exited: %s", exc)
        finally:
            if not stop_event.is_set():
                rc = proc.poll()
                if rc is None:
                    try:
                        rc = proc.wait(timeout=0.2)
                    except Exception:
                        rc = proc.poll()
                with self._lifecycle_lock:
                    is_current = self._aec_proc is proc
                    if is_current and not stop_event.is_set():
                        self._aec_exited.set()
                if is_current:
                    logger.warning("perla-aec exited unexpectedly (rc=%s)", rc)

    def _start_hardware_aec(self) -> bool:
        """Start native macOS VoiceProcessingIO AEC subprocess. Returns True on success."""
        try:
            proc = subprocess.Popen(
                [str(self.aec_binary)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            # Brief health check so broken binaries immediately fall back to PortAudio
            time.sleep(0.08)
            if proc.poll() is not None:
                logger.warning("perla-aec exited early (rc=%s); falling back to PortAudio", proc.returncode)
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
                for pipe in (proc.stdin, proc.stdout):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
                return False

            stop_event = threading.Event()
            self._stop_aec = stop_event
            self._aec_exited.clear()
            self._aec_proc = proc
            self._hw_sample_rate = self.sample_rate
            self._using_hardware_aec = True
            self._aec_thread = threading.Thread(
                target=self._aec_reader_loop,
                args=(proc, stop_event),
                name="perla-aec-reader",
                daemon=True,
            )
            self._aec_thread.start()
            logger.info("AudioCapture started with macOS VoiceProcessingIO hardware AEC (%s)", self.aec_binary)
            return True
        except Exception as exc:
            logger.warning("Hardware AEC startup failed (%s); falling back to PortAudio", exc)
            self._using_hardware_aec = False
            return False

    def start(self) -> None:
        """Start microphone capture (macOS VoiceProcessingIO hardware AEC when on speakers, else PortAudio)."""
        with self._lifecycle_lock:
            if self.is_running:
                return
            if self._stream is not None or self._aec_proc is not None or self._aec_thread is not None:
                self.stop()

            self.drain()
            self._aec_exited.clear()
            with self._queue_lock:
                self._last_chunk_ts = 0.0
            self._start_ts = time.monotonic()
            if self._should_use_hardware_aec() and self._start_hardware_aec():
                self._started = True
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
            self._using_hardware_aec = False
            stream = sd.InputStream(
                device=dev,
                samplerate=hw_rate,
                channels=self.channels,
                dtype="int16",
                blocksize=0,
                callback=self._audio_callback,
            )
            try:
                self._start_ts = time.monotonic()
                stream.start()
            except Exception:
                try:
                    stream.close()
                except Exception:
                    pass
                self._started = False
                raise
            self._stream = stream
            self._started = True
            logger.info("AudioCapture started via PortAudio (device=%s, hw_rate=%d -> %d Hz)", dev, hw_rate, self.sample_rate)

    def restart(self) -> None:
        """Thread-safely stop and restart audio capture to recover from mute, sleep, or route changes."""
        with self._lifecycle_lock:
            self.stop()
            self.start()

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
            self._resample_phase = 0.0
            self._resample_prev_sample = None
        with self._queue_lock:
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

    def drain_keep_tail(self, keep_chunks: int = 4) -> None:
        """Drain stale queued chunks while keeping only the latest ``keep_chunks`` chunks."""
        keep = max(0, int(keep_chunks))
        if keep == 0:
            self.drain()
            return
        with self._queue_lock:
            chunks: list[np.ndarray] = []
            while True:
                try:
                    chunks.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            for chunk in chunks[-keep:]:
                try:
                    self._queue.put_nowait(chunk)
                except queue.Full:
                    break

    def stop(self) -> None:
        """Stop and close the active AEC subprocess or PortAudio input stream cleanly."""
        with self._lifecycle_lock:
            self._started = False
            self._start_ts = 0.0
            self._stop_aec.set()
            proc = self._aec_proc
            self._aec_proc = None
            self._using_hardware_aec = False
            if proc is not None:
                try:
                    if proc.stdin:
                        proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=0.8)
                except Exception:
                    try:
                        proc.terminate()
                        proc.wait(timeout=0.3)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=0.5)
                        except Exception:
                            pass
                try:
                    if proc.stdout:
                        proc.stdout.close()
                except Exception:
                    pass

            thread = self._aec_thread
            self._aec_thread = None
            if thread is not None and thread.is_alive():
                thread.join(timeout=0.5)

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
            self._aec_exited.clear()
            with self._queue_lock:
                self._last_chunk_ts = 0.0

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


def is_windows_wasapi_available() -> bool:
    """Return True on Windows when optional `pyaudiowpatch` WASAPI loopback support is installed."""
    if sys.platform != "win32":
        return False
    try:
        return importlib.util.find_spec("pyaudiowpatch") is not None
    except Exception:
        return False


def get_windows_loopback_device() -> Optional[dict[str, Any]]:
    """Discover default Windows WASAPI loopback device via optional `pyaudiowpatch` (safe None fallback)."""
    if not is_windows_wasapi_available():
        return None
    pa = None
    try:
        import pyaudiowpatch as pyaudio  # type: ignore[import-not-found]

        pa = pyaudio.PyAudio()
        if hasattr(pa, "get_default_wasapi_loopback"):
            info = pa.get_default_wasapi_loopback()
            return dict(info) if isinstance(info, dict) else None
    except Exception as exc:
        logger.debug("Windows WASAPI loopback discovery unavailable: %s", exc)
    finally:
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass
    return None


def get_windows_comms_input_device() -> Optional[int]:
    """Return preferred Windows communications/microphone-array input device index when present."""
    if sys.platform != "win32":
        return None
    try:
        devices = sd.query_devices()
    except Exception:
        return None
    comms_keywords = ("communications", "microphone array", "headset", "hands-free")
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        name = str(dev.get("name", "")).lower()
        if any(kw in name for kw in comms_keywords):
            return idx
    return None
