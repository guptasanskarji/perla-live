"""Interruptible audio playback: zero-disk sounddevice streaming, gapless DSP & soft barge-in fade."""

from __future__ import annotations

import collections
import inspect
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

from perla.utils.subprocess_utils import reap_popen_async

logger = logging.getLogger(__name__)

_DEFAULT_FADE_OUT_MS = 20.0
_DEFAULT_FADE_IN_MS = 3.0
_DEFAULT_SILENCE_TRIM_DB = -45.0
_DEFAULT_SILENCE_KEEP_MS = 12.0
_DEFAULT_ONSET_RAMP_MS = 5.0
_DEFAULT_TARGET_DBFS = -18.0
_DEFAULT_PEAK_CEILING = 0.92


def _to_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.dtype == np.int16:
        out = arr.astype(np.float32) / 32768.0
    else:
        out = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
        out = np.clip(out, -1.0, 1.0)
    if out.ndim == 2:
        out = out.mean(axis=1, dtype=np.float32)
    elif out.ndim > 2:
        out = out.reshape(-1)
    return out


def _soft_ceiling_limit(samples: np.ndarray, *, peak_ceiling: float = _DEFAULT_PEAK_CEILING) -> np.ndarray:
    """Apply a smooth soft-knee tanh ceiling limiter so peaks never clip or exceed `peak_ceiling`."""
    arr = np.nan_to_num(np.asarray(samples, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
    if arr.size == 0:
        return arr
    ceiling = float(np.clip(peak_ceiling, 0.2, 0.99))
    max_abs = float(np.max(np.abs(arr)))
    if max_abs <= ceiling:
        return arr
    knee = ceiling * 0.75
    headroom = max(1e-4, ceiling - knee)
    mag = np.abs(arr)
    excess = np.maximum(0.0, mag - knee)
    limited_mag = np.where(
        mag <= knee,
        mag,
        knee + headroom * np.tanh(excess / headroom),
    )
    return (np.sign(arr) * limited_mag).astype(np.float32)


def trim_leading_silence(
    samples: np.ndarray,
    sample_rate: int = 24000,
    *,
    threshold_db: float = _DEFAULT_SILENCE_TRIM_DB,
    keep_ms: float = _DEFAULT_SILENCE_KEEP_MS,
    onset_ramp_ms: float = _DEFAULT_ONSET_RAMP_MS,
) -> np.ndarray:
    """Trim excessive leading silence while preserving a 10-15ms onset cushion + smooth ramp."""
    arr = _to_float32(samples).reshape(-1)
    if arr.size == 0:
        return arr
    sr = max(1, int(sample_rate))
    thresh = float(10.0 ** (float(threshold_db) / 20.0))
    above = np.flatnonzero(np.abs(arr) >= thresh)
    if above.size == 0:
        return arr
    keep_samples = max(0, int(round(sr * float(keep_ms) / 1000.0)))
    first_idx = int(above[0])
    if first_idx <= keep_samples:
        return arr
    start = max(0, first_idx - keep_samples)
    trimmed = arr[start:].copy()
    ramp_len = min(trimmed.size, max(0, int(round(sr * float(onset_ramp_ms) / 1000.0))))
    if ramp_len > 1:
        t = np.arange(ramp_len, dtype=np.float32) / float(ramp_len)
        ramp = 0.5 * (1.0 - np.cos(np.pi * t))
        trimmed[:ramp_len] *= ramp.astype(np.float32)
    return trimmed


def normalize_audio_loudness(
    samples: np.ndarray,
    *,
    target_dbfs: float = _DEFAULT_TARGET_DBFS,
    peak_ceiling: float = _DEFAULT_PEAK_CEILING,
    max_gain_db: float = 12.0,
    min_gain_db: float = -12.0,
    silence_floor: float = 1e-4,
) -> np.ndarray:
    """Level audio gently toward `target_dbfs` (~ -18 dBFS) with a peak-safe soft ceiling limiter."""
    arr = _to_float32(samples).reshape(-1)
    if arr.size == 0:
        return arr
    active = arr[np.abs(arr) >= silence_floor]
    ref = active if active.size >= max(16, arr.size // 20) else arr
    rms = float(np.sqrt(np.mean(ref * ref)))
    if rms < silence_floor:
        return arr
    target_rms = float(10.0 ** (float(target_dbfs) / 20.0))
    min_gain = float(10.0 ** (float(min_gain_db) / 20.0))
    max_gain = float(10.0 ** (float(max_gain_db) / 20.0))
    gain = float(np.clip(target_rms / rms, min_gain, max_gain))
    scaled = (arr * gain).astype(np.float32)
    return _soft_ceiling_limit(scaled, peak_ceiling=peak_ceiling)


class _LeadingSilenceTrimmer:
    """Streaming leading-silence trimmer preserving a 10-15ms onset cushion + cosine ramp."""

    def __init__(
        self,
        sample_rate: int = 24000,
        *,
        threshold_db: float = _DEFAULT_SILENCE_TRIM_DB,
        keep_ms: float = _DEFAULT_SILENCE_KEEP_MS,
        onset_ramp_ms: float = _DEFAULT_ONSET_RAMP_MS,
        max_trim_ms: float = 320.0,
    ) -> None:
        self.sample_rate = max(1, int(sample_rate))
        self.thresh = float(10.0 ** (float(threshold_db) / 20.0))
        self.keep_samples = max(0, int(round(self.sample_rate * float(keep_ms) / 1000.0)))
        self.ramp_samples = max(0, int(round(self.sample_rate * float(onset_ramp_ms) / 1000.0)))
        self.max_trim_samples = max(
            self.keep_samples,
            int(round(self.sample_rate * float(max_trim_ms) / 1000.0)),
        )
        self._onset_found = False
        self._trimmed_total = 0
        self._tail = np.zeros(0, dtype=np.float32)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0 or self._onset_found:
            return arr

        above = np.flatnonzero(np.abs(arr) >= self.thresh)
        if above.size == 0:
            self._trimmed_total += arr.size
            if self._trimmed_total >= self.max_trim_samples:
                # Avoid swallowing intentional pure-silence test streams
                self._onset_found = True
                if self._tail.size > 0:
                    out = np.concatenate([self._tail, arr])
                    self._tail = np.zeros(0, dtype=np.float32)
                    return out
                return arr
            if self.keep_samples > 0:
                combined = np.concatenate([self._tail, arr]) if self._tail.size > 0 else arr
                self._tail = combined[-self.keep_samples :].copy()
            return np.zeros(0, dtype=np.float32)

        self._onset_found = True
        first_idx = int(above[0])
        if self._trimmed_total == 0 and first_idx <= self.keep_samples:
            self._tail = np.zeros(0, dtype=np.float32)
            return arr

        combined = np.concatenate([self._tail, arr]) if self._tail.size > 0 else arr
        onset_in_combined = self._tail.size + first_idx
        self._tail = np.zeros(0, dtype=np.float32)
        start = max(0, onset_in_combined - self.keep_samples)
        trimmed = combined[start:].copy()
        ramp_len = min(trimmed.size, self.ramp_samples)
        if ramp_len > 1:
            t = np.arange(ramp_len, dtype=np.float32) / float(ramp_len)
            trimmed[:ramp_len] *= (0.5 * (1.0 - np.cos(np.pi * t))).astype(np.float32)
        return trimmed

    def flush(self) -> np.ndarray:
        if self._onset_found or self._tail.size == 0:
            return np.zeros(0, dtype=np.float32)
        self._onset_found = True
        out = self._tail
        self._tail = np.zeros(0, dtype=np.float32)
        return out


class _RunningLoudnessNormalizer:
    """Smooth per-chunk RMS loudness leveler + peak-safe soft limiter for streaming playback."""

    def __init__(
        self,
        *,
        target_dbfs: float = _DEFAULT_TARGET_DBFS,
        peak_ceiling: float = _DEFAULT_PEAK_CEILING,
        max_gain_db: float = 10.0,
        min_gain_db: float = -12.0,
        smoothing: float = 0.25,
        silence_floor: float = 1e-3,
    ) -> None:
        self.target_rms = float(10.0 ** (float(target_dbfs) / 20.0))
        self.peak_ceiling = float(peak_ceiling)
        self.max_gain = float(10.0 ** (float(max_gain_db) / 20.0))
        self.min_gain = float(10.0 ** (float(min_gain_db) / 20.0))
        self.smoothing = float(np.clip(smoothing, 0.05, 1.0))
        self.silence_floor = float(silence_floor)
        self._gain = 1.0

    def process(self, chunk: np.ndarray) -> np.ndarray:
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return arr
        rms = float(np.sqrt(np.mean(arr * arr)))
        if rms >= self.silence_floor:
            desired = float(np.clip(self.target_rms / rms, self.min_gain, self.max_gain))
            self._gain = (1.0 - self.smoothing) * self._gain + self.smoothing * desired
        scaled = (arr * self._gain).astype(np.float32)
        return _soft_ceiling_limit(scaled, peak_ceiling=self.peak_ceiling)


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


def _supports_callback_output_stream(output_stream_cls: Any, sd_mod: Any) -> bool:
    """Return True when `output_stream_cls` supports callback-driven playback (real sounddevice)."""
    if getattr(sd_mod, "CallbackStop", None) is None:
        return False
    try:
        sig = inspect.signature(output_stream_cls)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == "callback" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _supports_blocksize_kwarg(output_stream_cls: Any) -> bool:
    try:
        sig = inspect.signature(output_stream_cls)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == "blocksize" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


class _CallbackStreamState:
    """Thread-safe bounded PCM buffer shared between producer thread and PortAudio callback.

    Includes a ~20ms raised-cosine fade-out on barge-in/stop (eliminating clicks/pops)
    and a subtle ~3ms fade-in on stream start.
    """

    def __init__(
        self,
        max_samples: int,
        *,
        sample_rate: int = 24000,
        fade_out_ms: float = _DEFAULT_FADE_OUT_MS,
        fade_in_ms: float = _DEFAULT_FADE_IN_MS,
    ) -> None:
        self.cond = threading.Condition()
        self.buf: collections.deque[np.ndarray] = collections.deque()
        self.buf_samples: int = 0
        self.max_samples: int = max(1024, int(max_samples))
        self.sample_rate: int = max(1, int(sample_rate))
        self.fade_out_samples: int = max(1, int(round(self.sample_rate * float(fade_out_ms) / 1000.0)))
        self.fade_in_samples: int = max(0, int(round(self.sample_rate * float(fade_in_ms) / 1000.0)))
        self.samples_emitted: int = 0
        self.last_sample: float = 0.0
        self.fade_hold_sample: float = 0.0
        self.fading_out: bool = False
        self.fade_pos: int = 0
        self.fade_tail: np.ndarray = np.zeros(0, dtype=np.float32)
        self.eof: bool = False
        self.aborted: bool = False
        self.done_event = threading.Event()

    def prepare_fade_locked(self) -> None:
        """Capture up to `fade_out_samples` from queued audio and clear remaining buffer."""
        if self.fading_out:
            return
        self.fading_out = True
        self.fade_pos = 0
        parts: list[np.ndarray] = []
        collected = 0
        while self.buf and collected < self.fade_out_samples:
            head = self.buf.popleft()
            need = self.fade_out_samples - collected
            if head.size <= need:
                parts.append(head)
                collected += head.size
            else:
                parts.append(head[:need].copy())
                collected += need
        self.buf.clear()
        self.buf_samples = 0
        if parts:
            self.fade_tail = parts[0] if len(parts) == 1 else np.concatenate(parts)
            self.fade_hold_sample = float(self.fade_tail[-1])
        else:
            self.fade_tail = np.zeros(0, dtype=np.float32)
            self.fade_hold_sample = self.last_sample

    def abort_and_clear(self) -> None:
        with self.cond:
            self.aborted = True
            if self.samples_emitted > 0 and not self.done_event.is_set():
                self.prepare_fade_locked()
            else:
                self.buf.clear()
                self.buf_samples = 0
            self.cond.notify_all()


def _make_audio_callback(
    state: _CallbackStreamState,
    is_aborted_fn: Callable[[], bool],
    callback_stop_cls: Any,
) -> Callable[[np.ndarray, int, Any, Any], None]:
    """Build a PortAudio output callback with 20ms cosine barge-in fade-out and 3ms onset fade-in."""

    def _audio_callback(outdata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
        abort_now = state.aborted or is_aborted_fn()
        if abort_now:
            with state.cond:
                if state.samples_emitted == 0:
                    state.buf.clear()
                    state.buf_samples = 0
                    outdata.fill(0.0)
                    state.done_event.set()
                    raise callback_stop_cls()
                if not state.fading_out:
                    state.prepare_fade_locked()
                rem = state.fade_out_samples - state.fade_pos
                if rem <= 0:
                    outdata.fill(0.0)
                    state.done_event.set()
                    raise callback_stop_cls()

                take = min(frames, rem)
                idx = np.arange(state.fade_pos, state.fade_pos + take, dtype=np.float32)
                # Raised-cosine envelope smoothly descending from ~1.0 to 0.0 over fade_out_samples
                env = (0.5 * (1.0 + np.cos(np.pi * (idx + 1.0) / float(state.fade_out_samples)))).astype(
                    np.float32
                )
                tail_slice = state.fade_tail[state.fade_pos : state.fade_pos + take]
                if tail_slice.size < take:
                    pad_val = state.fade_hold_sample
                    pad = np.full(take - tail_slice.size, pad_val, dtype=np.float32)
                    src = np.concatenate([tail_slice, pad]) if tail_slice.size > 0 else pad
                else:
                    src = tail_slice

                faded = src * env
                outdata[:take, 0] = faded
                if take < frames:
                    outdata[take:, 0] = 0.0
                state.fade_pos += take
                state.last_sample = float(faded[-1]) if take > 0 else 0.0
                done_fading = state.fade_pos >= state.fade_out_samples
                state.cond.notify_all()

            if done_fading:
                state.done_event.set()
                raise callback_stop_cls()
            return

        filled = 0
        finished = False
        with state.cond:
            if state.aborted or is_aborted_fn():
                if state.samples_emitted == 0:
                    state.buf.clear()
                    state.buf_samples = 0
                    outdata.fill(0.0)
                    state.done_event.set()
                    raise callback_stop_cls()
                state.prepare_fade_locked()
                state.cond.notify_all()
                # Emit first block of cosine fade immediately rather than hard-cutting
                take = min(frames, state.fade_out_samples)
                idx = np.arange(0, take, dtype=np.float32)
                env = (0.5 * (1.0 + np.cos(np.pi * (idx + 1.0) / float(state.fade_out_samples)))).astype(
                    np.float32
                )
                tail_slice = state.fade_tail[:take]
                if tail_slice.size < take:
                    pad = np.full(take - tail_slice.size, state.fade_hold_sample, dtype=np.float32)
                    src = np.concatenate([tail_slice, pad]) if tail_slice.size > 0 else pad
                else:
                    src = tail_slice
                faded = src * env
                outdata[:take, 0] = faded
                if take < frames:
                    outdata[take:, 0] = 0.0
                state.fade_pos = take
                state.last_sample = float(faded[-1]) if take > 0 else 0.0
                if state.fade_pos >= state.fade_out_samples:
                    state.done_event.set()
                    raise callback_stop_cls()
                return

            while filled < frames and state.buf:
                head = state.buf[0]
                need = frames - filled
                avail = head.size
                if avail <= need:
                    outdata[filled : filled + avail, 0] = head
                    state.buf.popleft()
                    filled += avail
                    state.buf_samples -= avail
                else:
                    outdata[filled : filled + need, 0] = head[:need]
                    state.buf[0] = head[need:]
                    filled += need
                    state.buf_samples -= need

            if filled > 0:
                if state.fade_in_samples > 0 and state.samples_emitted < state.fade_in_samples:
                    fi_rem = state.fade_in_samples - state.samples_emitted
                    fi_take = min(filled, fi_rem)
                    fi_idx = np.arange(
                        state.samples_emitted,
                        state.samples_emitted + fi_take,
                        dtype=np.float32,
                    )
                    fi_env = (
                        0.5 * (1.0 - np.cos(np.pi * (fi_idx + 1.0) / float(state.fade_in_samples)))
                    ).astype(np.float32)
                    outdata[:fi_take, 0] *= fi_env
                state.samples_emitted += filled
                state.last_sample = float(outdata[filled - 1, 0])
                state.cond.notify_all()
            if filled < frames:
                outdata[filled:, 0] = 0.0
                if filled == 0:
                    state.last_sample = 0.0
                if state.eof and state.buf_samples == 0:
                    finished = True

        if finished:
            state.done_event.set()
            raise callback_stop_cls()

    return _audio_callback


class _TurnAudioStream:
    """Single persistent callback-driven `OutputStream` spanning consecutive clauses in one turn."""

    def __init__(
        self,
        playback: "AudioPlayback",
        *,
        sample_rate: int,
        my_gen: int,
        call_stop_event: threading.Event,
        output_stream_cls: Any,
        callback_stop_cls: Any,
        supports_blocksize: bool,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        self._pb = playback
        self.sample_rate = max(1, int(sample_rate))
        self._my_gen = my_gen
        self._call_stop_event = call_stop_event
        self._output_stream_cls = output_stream_cls
        self._callback_stop_cls = callback_stop_cls
        self._supports_blocksize = supports_blocksize
        self._cancel_event = cancel_event

        self._stream: Any = None
        self._cb_state: Optional[_CallbackStreamState] = None
        self._closed_streams: list[Any] = []
        self._finished = False
        self._clauses_fed = 0
        self._normalizer = _RunningLoudnessNormalizer()

    def is_aborted(self, extra_cancel: Optional[threading.Event] = None) -> bool:
        return (
            self._call_stop_event.is_set()
            or self._pb._stream_gen != self._my_gen
            or (self._cancel_event is not None and self._cancel_event.is_set())
            or (extra_cancel is not None and extra_cancel.is_set())
        )

    def _open_for_rate(self, target_sr: int) -> bool:
        if self.is_aborted():
            return False
        state = _CallbackStreamState(
            max_samples=max(2048, int(target_sr * 0.6)),
            sample_rate=target_sr,
        )
        cb = _make_audio_callback(state, self.is_aborted, self._callback_stop_cls)
        kwargs: dict[str, Any] = {
            "samplerate": target_sr,
            "channels": 1,
            "dtype": "float32",
            "callback": cb,
        }
        if self._supports_blocksize:
            kwargs["blocksize"] = 256
        new_stream = self._output_stream_cls(**kwargs)
        aborted_before_start = False
        with self._pb._stream_op_lock:
            with self._pb._lock:
                if self.is_aborted():
                    aborted_before_start = True
                else:
                    self._pb._out_stream = new_stream
                    self._pb._active_cb_state = state
                    self._pb._stream_playing = True
        if aborted_before_start:
            try:
                new_stream.close()
            except Exception:
                pass
            return False
        try:
            new_stream.start()
        except Exception:
            with self._pb._stream_op_lock:
                with self._pb._lock:
                    if self._pb._out_stream is new_stream:
                        self._pb._out_stream = None
                        if self._pb._stream_gen == self._my_gen:
                            self._pb._stream_playing = False
                    if self._pb._active_cb_state is state:
                        self._pb._active_cb_state = None
                try:
                    new_stream.close()
                except Exception:
                    pass
            raise
        self._stream = new_stream
        self._cb_state = state
        self.sample_rate = target_sr
        return True

    def _drain_current(self) -> bool:
        target_stream = self._stream
        state = self._cb_state
        if target_stream is None or state is None:
            return not self.is_aborted()
        with state.cond:
            state.eof = True
            rem_samples = state.buf_samples
            state.cond.notify_all()
        drain_budget = max(2.0, (rem_samples / max(1, self.sample_rate)) + 1.5)
        deadline = time.monotonic() + drain_budget
        while not state.done_event.wait(timeout=0.015):
            if self.is_aborted():
                state.abort_and_clear()
                state.done_event.wait(timeout=0.08)
                return False
            if not getattr(target_stream, "active", True):
                break
            if time.monotonic() >= deadline:
                break
        return not self.is_aborted()

    def _close_current(self, *, aborted: bool) -> None:
        target_stream = self._stream
        state = self._cb_state
        self._stream = None
        self._cb_state = None
        if target_stream is None:
            return
        if state is not None and aborted:
            state.abort_and_clear()
            state.done_event.wait(timeout=0.08)
        with self._pb._stream_op_lock:
            if any(s is target_stream for s in self._closed_streams):
                return
            self._closed_streams.append(target_stream)
            with self._pb._lock:
                if self._pb._out_stream is target_stream:
                    self._pb._out_stream = None
                    if self._pb._stream_gen == self._my_gen:
                        self._pb._stream_playing = False
                if state is not None and self._pb._active_cb_state is state:
                    self._pb._active_cb_state = None
            try:
                if aborted:
                    target_stream.abort()
                else:
                    target_stream.stop()
            except Exception:
                pass
            try:
                target_stream.close()
            except Exception:
                pass

    def _push_segment(
        self,
        seg: np.ndarray,
        *,
        on_level: Optional[Callable[[float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        state = self._cb_state
        stream = self._stream
        if state is None or stream is None or seg.size == 0:
            return not self.is_aborted(cancel_event)
        if on_level is not None:
            rms = float(np.sqrt(np.mean(seg * seg)))
            on_level(rms)
        with state.cond:
            while (
                state.buf_samples >= state.max_samples
                and not state.aborted
                and not self.is_aborted(cancel_event)
                and getattr(stream, "active", True)
            ):
                state.cond.wait(timeout=0.015)
            if state.aborted or self.is_aborted(cancel_event):
                return False
            state.buf.append(np.ascontiguousarray(seg, dtype=np.float32))
            state.buf_samples += seg.size
            state.cond.notify_all()
        return True

    def feed_clause(
        self,
        chunk_iter: Iterable[np.ndarray | tuple[np.ndarray, int]],
        *,
        on_level: Optional[Callable[[float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        on_audio_start: Optional[Callable[[], None]] = None,
        trim_silence: bool = True,
        normalize: bool = True,
        inter_clause_pause_ms: float = 55.0,
    ) -> bool:
        """Feed one clause's PCM chunks into the persistent turn stream without closing CoreAudio."""
        if self._finished or self.is_aborted(cancel_event):
            return False

        trimmer: Optional[_LeadingSilenceTrimmer] = None
        sub_block = max(256, int(self.sample_rate * 0.04))
        clause_audio_started = False

        for item in chunk_iter:
            if self.is_aborted(cancel_event):
                return False
            if isinstance(item, tuple) and len(item) >= 2:
                raw_samples = item[0]
                chunk_sr = max(1, int(item[1])) if item[1] else self.sample_rate
            elif isinstance(item, tuple):
                raw_samples = item[0]
                chunk_sr = self.sample_rate
            else:
                raw_samples = item
                chunk_sr = self.sample_rate

            f32 = _to_float32(raw_samples).reshape(-1)
            if f32.size == 0:
                continue

            if trim_silence:
                if trimmer is None or trimmer.sample_rate != chunk_sr:
                    trimmer = _LeadingSilenceTrimmer(sample_rate=chunk_sr)
                f32 = trimmer.process(f32)
                if f32.size == 0:
                    continue

            if self._stream is None or chunk_sr != self.sample_rate:
                if self._stream is not None:
                    if not self._drain_current():
                        return False
                    self._close_current(aborted=False)
                if not self._open_for_rate(chunk_sr):
                    return False
                sub_block = max(256, int(self.sample_rate * 0.04))

            if not clause_audio_started:
                clause_audio_started = True
                if self._clauses_fed > 0 and inter_clause_pause_ms > 0.0:
                    pause_n = int(round(self.sample_rate * float(inter_clause_pause_ms) / 1000.0))
                    if pause_n > 0:
                        if not self._push_segment(
                            np.zeros(pause_n, dtype=np.float32),
                            cancel_event=cancel_event,
                        ):
                            return False
                if on_audio_start is not None:
                    try:
                        on_audio_start()
                    except Exception:
                        pass

            if normalize:
                f32 = self._normalizer.process(f32)

            for start in range(0, f32.size, sub_block):
                if self.is_aborted(cancel_event):
                    return False
                seg = f32[start : start + sub_block]
                if not self._push_segment(seg, on_level=on_level, cancel_event=cancel_event):
                    return False

        if trimmer is not None and not clause_audio_started:
            tail = trimmer.flush()
            if tail.size > 0 and not self.is_aborted(cancel_event):
                if self._stream is None:
                    if not self._open_for_rate(self.sample_rate):
                        return False
                if on_audio_start is not None:
                    try:
                        on_audio_start()
                    except Exception:
                        pass
                if not self._push_segment(tail, on_level=on_level, cancel_event=cancel_event):
                    return False
                clause_audio_started = True

        if clause_audio_started:
            self._clauses_fed += 1
        return not self.is_aborted(cancel_event)

    def finish(
        self,
        *,
        aborted: bool = False,
        on_level: Optional[Callable[[float], None]] = None,
    ) -> bool:
        """Drain remaining audio (unless aborted) and close the persistent output stream once."""
        if self._finished:
            return not aborted
        self._finished = True
        completed = not aborted and not self.is_aborted()
        try:
            if completed and self._stream is not None:
                completed = self._drain_current()
        finally:
            if on_level is not None:
                try:
                    on_level(0.0)
                except Exception:
                    pass
            self._close_current(aborted=not completed)
            with self._pb._lock:
                if self._pb._stream_gen == self._my_gen:
                    self._pb._stream_playing = False
                    if self._pb._active_call_stop is self._call_stop_event:
                        self._pb._active_call_stop = None
        return completed


class AudioPlayback:
    """
    Non-blocking and zero-disk streaming audio playback with instant (<22ms) click-free barge-in.

    - `begin_turn_stream()` opens a single persistent callback-driven `OutputStream` across
      consecutive clauses in a turn (eliminating CoreAudio/WASAPI reopen gaps).
    - `play_pcm_stream()` / `play_pcm()` stream float32 PCM directly via a callback-driven
      `sounddevice.OutputStream` with 20ms cosine barge-in fade-out, leading-silence trim,
      and peak-safe loudness leveling (~ -18 dBFS), with automatic fallback to blocking `.write()`
      and `play_async()` (`afplay`) if needed.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stream_op_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._temp_file: Optional[str] = None
        self._sd_playing: bool = False
        self._sd_end_time: float = 0.0
        self._out_stream: Any = None
        self._active_cb_state: Optional[_CallbackStreamState] = None
        self._stream_playing: bool = False
        self._stream_gen: int = 0
        self._active_call_stop: Optional[threading.Event] = None
        self._stream_stop_event = threading.Event()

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
            if self._stream_playing:
                return True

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

    def begin_turn_stream(
        self,
        sample_rate: int = 24000,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[_TurnAudioStream]:
        """Begin a persistent callback-driven turn stream spanning multiple consecutive clauses.

        Returns None when callback-driven `sounddevice.OutputStream` is unavailable so callers
        can seamlessly fall back to per-clause `play_pcm_stream()`.
        """
        if cancel_event is not None and cancel_event.is_set():
            return None
        try:
            import sounddevice as sd

            output_stream_cls = getattr(sd, "OutputStream", None)
            if output_stream_cls is None or not _supports_callback_output_stream(output_stream_cls, sd):
                return None
            callback_stop_cls = getattr(sd, "CallbackStop", None)
            if callback_stop_cls is None:
                return None
            supports_blocksize = _supports_blocksize_kwarg(output_stream_cls)
        except Exception:
            return None

        self.stop()
        call_stop_event = threading.Event()
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                return None
            self._stream_gen += 1
            my_gen = self._stream_gen
            if self._active_call_stop is not None:
                self._active_call_stop.set()
            self._active_call_stop = call_stop_event
            self._stream_stop_event.clear()

        return _TurnAudioStream(
            self,
            sample_rate=max(1, int(sample_rate)),
            my_gen=my_gen,
            call_stop_event=call_stop_event,
            output_stream_cls=output_stream_cls,
            callback_stop_cls=callback_stop_cls,
            supports_blocksize=supports_blocksize,
            cancel_event=cancel_event,
        )

    def play_pcm_stream(
        self,
        chunk_iter: Iterable[np.ndarray | tuple[np.ndarray, int]],
        sample_rate: int = 24000,
        *,
        on_level: Optional[Callable[[float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        on_audio_start: Optional[Callable[[], None]] = None,
        trim_silence: bool = True,
        normalize: bool = True,
    ) -> bool:
        """
        Stream PCM chunks directly to `sounddevice.OutputStream` with zero disk files.

        Returns True if playback finished uninterrupted, False if interrupted by `stop()` or `cancel_event`.
        Falls back gracefully to `play_async` if `sounddevice.OutputStream` is unavailable.
        """
        if cancel_event is not None and cancel_event.is_set():
            return False

        self.stop()
        sr = max(1, int(sample_rate))
        call_stop_event = threading.Event()
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                return False
            self._stream_gen += 1
            my_gen = self._stream_gen
            if self._active_call_stop is not None:
                self._active_call_stop.set()
            self._active_call_stop = call_stop_event
            self._stream_stop_event.clear()

        def _aborted() -> bool:
            return (
                call_stop_event.is_set()
                or self._stream_gen != my_gen
                or (cancel_event is not None and cancel_event.is_set())
            )

        if _aborted():
            return False

        try:
            import sounddevice as sd

            output_stream_cls = getattr(sd, "OutputStream", None)
            if output_stream_cls is None:
                raise RuntimeError("sounddevice.OutputStream unavailable")
        except Exception:
            output_stream_cls = None

        if output_stream_cls is None:
            return self._fallback_play_chunks(
                chunk_iter,
                sr,
                on_level=on_level,
                cancel_event=cancel_event,
                on_audio_start=on_audio_start,
                call_stop_event=call_stop_event,
                my_gen=my_gen,
            )

        use_callback = _supports_callback_output_stream(output_stream_cls, sd)
        callback_stop_cls = getattr(sd, "CallbackStop", None) if use_callback else None
        supports_blocksize = _supports_blocksize_kwarg(output_stream_cls) if use_callback else False

        active_sr = sr
        sub_block = max(256, int(active_sr * 0.04))
        stream = None
        cb_state: Optional[_CallbackStreamState] = None
        closed_streams: list[Any] = []
        fallback_chunks: list[tuple[np.ndarray, int]] = []
        used_stream = False
        audio_started = False
        trimmer: Optional[_LeadingSilenceTrimmer] = None
        normalizer = _RunningLoudnessNormalizer() if normalize else None

        def _drain_callback_stream(target_stream: Any, state: Optional[_CallbackStreamState], *, sr_val: int) -> bool:
            """Wait for PortAudio callback to drain remaining buffered PCM (or abort with 20ms fade)."""
            if target_stream is None or state is None:
                return not _aborted()
            with state.cond:
                state.eof = True
                rem_samples = state.buf_samples
                state.cond.notify_all()
            drain_budget = max(2.0, (rem_samples / max(1, sr_val)) + 1.5)
            deadline = time.monotonic() + drain_budget
            while not state.done_event.wait(timeout=0.015):
                if _aborted():
                    state.abort_and_clear()
                    state.done_event.wait(timeout=0.08)
                    return False
                if not getattr(target_stream, "active", True):
                    break
                if time.monotonic() >= deadline:
                    break
            return not _aborted()

        def _close_stream_once(
            target_stream: Any,
            *,
            aborted: bool,
            state: Optional[_CallbackStreamState] = None,
        ) -> None:
            """Idempotent sole-owner stream shutdown/close."""
            if target_stream is None:
                return
            if state is not None and aborted:
                state.abort_and_clear()
                state.done_event.wait(timeout=0.08)
            with self._stream_op_lock:
                if any(s is target_stream for s in closed_streams):
                    return
                closed_streams.append(target_stream)
                with self._lock:
                    if self._out_stream is target_stream:
                        self._out_stream = None
                        if self._stream_gen == my_gen:
                            self._stream_playing = False
                    if state is not None and self._active_cb_state is state:
                        self._active_cb_state = None
                try:
                    if aborted:
                        target_stream.abort()
                    else:
                        target_stream.stop()
                except Exception:
                    pass
                try:
                    target_stream.close()
                except Exception:
                    pass

        def _open_stream(target_sr: int) -> tuple[Any, Optional[_CallbackStreamState]]:
            if use_callback and callback_stop_cls is not None:
                state = _CallbackStreamState(
                    max_samples=max(2048, int(target_sr * 0.5)),
                    sample_rate=target_sr,
                )
                audio_cb = _make_audio_callback(state, _aborted, callback_stop_cls)
                kwargs: dict[str, Any] = {
                    "samplerate": target_sr,
                    "channels": 1,
                    "dtype": "float32",
                    "callback": audio_cb,
                }
                if supports_blocksize:
                    kwargs["blocksize"] = 256
                new_stream = output_stream_cls(**kwargs)
                aborted_before_start = False
                with self._stream_op_lock:
                    with self._lock:
                        if _aborted():
                            aborted_before_start = True
                        else:
                            self._out_stream = new_stream
                            self._active_cb_state = state
                            self._stream_playing = True
                if aborted_before_start:
                    try:
                        new_stream.close()
                    except Exception:
                        pass
                    return None, None
                try:
                    new_stream.start()
                except Exception:
                    with self._stream_op_lock:
                        with self._lock:
                            if self._out_stream is new_stream:
                                self._out_stream = None
                                if self._stream_gen == my_gen:
                                    self._stream_playing = False
                            if self._active_cb_state is state:
                                self._active_cb_state = None
                        try:
                            new_stream.close()
                        except Exception:
                            pass
                    raise
                return new_stream, state

            new_stream = output_stream_cls(samplerate=target_sr, channels=1, dtype="float32")
            aborted_before_start = False
            with self._stream_op_lock:
                with self._lock:
                    if _aborted():
                        aborted_before_start = True
                    else:
                        self._out_stream = new_stream
                        self._active_cb_state = None
                        self._stream_playing = True
            if aborted_before_start:
                try:
                    new_stream.close()
                except Exception:
                    pass
                return None, None
            try:
                new_stream.start()
            except Exception:
                with self._stream_op_lock:
                    with self._lock:
                        if self._out_stream is new_stream:
                            self._out_stream = None
                            if self._stream_gen == my_gen:
                                self._stream_playing = False
                    try:
                        new_stream.close()
                    except Exception:
                        pass
                raise
            return new_stream, None

        try:
            for item in chunk_iter:
                if _aborted():
                    return False
                if isinstance(item, tuple) and len(item) >= 2:
                    raw_samples = item[0]
                    chunk_sr = max(1, int(item[1])) if item[1] else active_sr
                elif isinstance(item, tuple):
                    raw_samples = item[0]
                    chunk_sr = active_sr
                else:
                    raw_samples = item
                    chunk_sr = active_sr

                f32 = _to_float32(raw_samples).reshape(-1)
                if f32.size == 0:
                    continue

                if trim_silence:
                    if trimmer is None or trimmer.sample_rate != chunk_sr:
                        trimmer = _LeadingSilenceTrimmer(sample_rate=chunk_sr)
                    f32 = trimmer.process(f32)
                    if f32.size == 0:
                        continue

                if normalizer is not None:
                    f32 = normalizer.process(f32)

                if stream is None or chunk_sr != active_sr:
                    if stream is not None:
                        if cb_state is not None:
                            if not _drain_callback_stream(stream, cb_state, sr_val=active_sr):
                                return False
                        _close_stream_once(stream, aborted=False, state=cb_state)
                        stream = None
                        cb_state = None
                    active_sr = chunk_sr
                    sub_block = max(256, int(active_sr * 0.04))
                    try:
                        stream, cb_state = _open_stream(active_sr)
                        if stream is None:
                            return False
                        used_stream = True
                    except Exception:
                        if not used_stream:
                            fallback_chunks.append((f32, active_sr))
                            raise
                        raise

                for start in range(0, f32.size, sub_block):
                    if _aborted():
                        return False
                    seg = f32[start : start + sub_block]
                    if not audio_started and seg.size > 0:
                        audio_started = True
                        if on_audio_start is not None:
                            try:
                                on_audio_start()
                            except Exception:
                                pass
                    if on_level is not None and seg.size > 0:
                        rms = float(np.sqrt(np.mean(seg**2)))
                        on_level(rms)
                    if cb_state is not None:
                        with cb_state.cond:
                            while (
                                cb_state.buf_samples >= cb_state.max_samples
                                and not cb_state.aborted
                                and not _aborted()
                                and getattr(stream, "active", True)
                            ):
                                cb_state.cond.wait(timeout=0.015)
                            if cb_state.aborted or _aborted():
                                return False
                            cb_state.buf.append(np.ascontiguousarray(seg, dtype=np.float32))
                            cb_state.buf_samples += seg.size
                            cb_state.cond.notify_all()
                    else:
                        stream.write(seg.reshape(-1, 1))

            if trimmer is not None and not audio_started and not _aborted():
                tail = trimmer.flush()
                if tail.size > 0:
                    if stream is None:
                        stream, cb_state = _open_stream(active_sr)
                        if stream is None:
                            return False
                        used_stream = True
                    audio_started = True
                    if on_audio_start is not None:
                        try:
                            on_audio_start()
                        except Exception:
                            pass
                    if cb_state is not None:
                        with cb_state.cond:
                            if not cb_state.aborted and not _aborted():
                                cb_state.buf.append(np.ascontiguousarray(tail, dtype=np.float32))
                                cb_state.buf_samples += tail.size
                                cb_state.cond.notify_all()
                    else:
                        stream.write(tail.reshape(-1, 1))

            if stream is not None and cb_state is not None:
                if not _drain_callback_stream(stream, cb_state, sr_val=active_sr):
                    return False

            return not _aborted()
        except Exception as exc:
            if _aborted():
                return False
            if not used_stream:
                logger.debug("OutputStream unavailable (%s), falling back to play_async", exc)
                # Collect any remaining chunks for fallback playback
                try:
                    for item in chunk_iter:
                        if _aborted():
                            return False
                        if isinstance(item, tuple) and len(item) >= 2:
                            raw_samples, item_sr = item[0], max(1, int(item[1]))
                        elif isinstance(item, tuple):
                            raw_samples, item_sr = item[0], active_sr
                        else:
                            raw_samples, item_sr = item, active_sr
                        arr = _to_float32(raw_samples).reshape(-1)
                        if arr.size > 0:
                            fallback_chunks.append((arr, item_sr))
                except Exception as iter_exc:
                    logger.warning("Streaming PCM chunk iterator failed during fallback: %s", iter_exc)
                    return False
                if fallback_chunks:
                    return self._fallback_play_chunks(
                        fallback_chunks,
                        active_sr,
                        on_level=on_level,
                        cancel_event=cancel_event,
                        on_audio_start=on_audio_start,
                        call_stop_event=call_stop_event,
                        my_gen=my_gen,
                    )
                return False
            logger.warning("Streaming PCM playback error: %s", exc)
            return False
        finally:
            if on_level is not None:
                try:
                    on_level(0.0)
                except Exception:
                    pass
            _close_stream_once(stream, aborted=_aborted(), state=cb_state)
            with self._lock:
                if self._stream_gen == my_gen:
                    self._stream_playing = False
                    if self._active_call_stop is call_stop_event:
                        self._active_call_stop = None
                if cb_state is not None and self._active_cb_state is cb_state:
                    self._active_cb_state = None

    def _fallback_play_chunks(
        self,
        chunk_iter: Iterable[np.ndarray | tuple[np.ndarray, int]],
        sample_rate: int,
        *,
        on_level: Optional[Callable[[float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        on_audio_start: Optional[Callable[[], None]] = None,
        call_stop_event: Optional[threading.Event] = None,
        my_gen: Optional[int] = None,
    ) -> bool:
        parts: list[np.ndarray] = []
        sr = sample_rate

        def _pre_aborted() -> bool:
            if call_stop_event is not None and call_stop_event.is_set():
                return True
            if my_gen is not None and self._stream_gen != my_gen:
                return True
            return self._stream_stop_event.is_set() or (
                cancel_event is not None and cancel_event.is_set()
            )

        for item in chunk_iter:
            if _pre_aborted():
                return False
            if isinstance(item, tuple):
                raw_samples, sr = item[0], int(item[1])
            else:
                raw_samples = item
            arr = _to_float32(raw_samples).reshape(-1)
            if arr.size > 0:
                parts.append(arr)
        if not parts:
            return True
        combined = parts[0] if len(parts) == 1 else np.concatenate(parts)
        self.play_async(combined, sr)
        fb_stop = threading.Event()
        with self._lock:
            self._active_call_stop = fb_stop
            self._stream_stop_event.clear()
        if on_audio_start is not None:
            try:
                on_audio_start()
            except Exception:
                pass
        win = max(1, int(sr * 0.05))
        t_start = time.monotonic()
        while self.is_playing:
            if fb_stop.is_set() or (cancel_event is not None and cancel_event.is_set()):
                self.stop()
                if on_level is not None:
                    on_level(0.0)
                return False
            if on_level is not None and combined.size > 0:
                idx = int((time.monotonic() - t_start) * sr)
                if 0 <= idx < combined.size:
                    seg = combined[idx : min(idx + win, combined.size)]
                    if seg.size > 0:
                        on_level(float(np.sqrt(np.mean(seg**2))))
            time.sleep(0.025)
        if on_level is not None:
            on_level(0.0)
        return not (fb_stop.is_set() or (cancel_event is not None and cancel_event.is_set()))

    def play_pcm(
        self,
        samples: np.ndarray,
        sample_rate: int = 24000,
        *,
        on_level: Optional[Callable[[float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        """Play an in-memory PCM array directly via `play_pcm_stream` (zero temp WAV files)."""
        arr = np.asarray(samples)
        if arr.size == 0:
            return True
        return self.play_pcm_stream(
            [(arr, sample_rate)],
            sample_rate=sample_rate,
            on_level=on_level,
            cancel_event=cancel_event,
        )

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
                else:
                    reap_popen_async(proc, timeout=30.0)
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
        """Immediately halt active playback (~20ms click-free fade) without CoreAudio deadlocks."""
        self._stream_stop_event.set()
        with self._lock:
            self._stream_gen += 1
            if self._active_call_stop is not None:
                self._active_call_stop.set()
            cb_state = self._active_cb_state
            if cb_state is not None:
                self._stream_playing = False
        if cb_state is not None:
            # Callback-driven OutputStream: trigger 20ms cosine fade-out & clear rest of buffer.
            # NEVER call out_stream.abort() from a foreign thread while PortAudio is active.
            cb_state.abort_and_clear()
        else:
            # Legacy blocking `.write()` mode (mock streams without `callback` support)
            with self._stream_op_lock:
                with self._lock:
                    out_stream = self._out_stream
                    self._stream_playing = False
                if out_stream is not None:
                    try:
                        out_stream.abort()
                    except Exception:
                        pass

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
                            proc.wait(timeout=0.5)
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
