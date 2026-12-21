"""Acoustic & semantic end-of-turn detector (`pipecat-ai/smart-turn` ONNX + prosody fallback).

Primary path: loads an INT8 `smart-turn` ONNX model via `onnxruntime.InferenceSession`
when `stt.smart_turn_model_path` exists, preprocessing the trailing ≤8s of 16 kHz audio
into Whisper-compatible 80-bin log-mel features (or raw waveform if the model expects 2-D
input) and returning completion probability `p_complete in [0, 1]`.

Zero-dependency fallback: when no ONNX model file is configured/present, combines real
trailing-audio acoustic features (energy falloff, trailing pause ratio, and voiced pitch
contour slope over the last 1.2s) with Hinglish/English linguistic completeness cues from
`perla.stt.endpointing` to return an accurate `TurnDecision`.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from perla.stt.endpointing import classify_linguistic_turn_cue
from perla.utils.model_provisioner import discover_smart_turn_model_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TurnDecision:
    """End-of-turn prediction emitted by `SmartTurnDetector.predict()`."""

    is_complete: bool
    probability: float
    recommended_silence_s: float
    source: str  # "smart_turn_onnx" | "prosody_heuristic" | "disabled"


def _to_float32_mono(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr[:, 0]
    if arr.dtype == np.int16:
        f32 = arr.astype(np.float32) / 32768.0
    else:
        f32 = arr.astype(np.float32, copy=False).reshape(-1)
        max_abs = float(np.max(np.abs(f32))) if f32.size else 0.0
        if max_abs > 1.5:
            f32 = f32 / 32768.0
    return np.clip(f32, -1.0, 1.0)


def _pad_or_trim_trailing(sig: np.ndarray, target_samples: int) -> np.ndarray:
    """Keep trailing `target_samples` of audio; left-pad with zeros if shorter (Whisper/Smart-Turn convention)."""
    if sig.size >= target_samples:
        return sig[-target_samples:].astype(np.float32, copy=False)
    out = np.zeros(target_samples, dtype=np.float32)
    if sig.size > 0:
        out[-sig.size :] = sig
    return out


def _whisper_log_mel_80(
    sig: np.ndarray,
    sr: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 80,
) -> np.ndarray:
    """Compute Whisper-compatible 80-bin log-mel spectrogram of shape `(1, 80, T)` in pure numpy."""
    if sig.size < n_fft:
        sig = np.pad(sig, (n_fft - sig.size, 0), mode="constant")
    n_frames = 1 + (sig.size - n_fft) // hop_length
    idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop_length
    frames = sig[idx]
    window = np.hanning(n_fft).astype(np.float32)
    spec = np.fft.rfft(frames * window[None, :], n=n_fft, axis=1)
    magnitudes = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)

    # Slaney-like Mel filterbank (0..8000 Hz)
    def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)

    def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
        return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)

    mel_pts = np.linspace(float(_hz_to_mel(0.0)), float(_hz_to_mel(sr / 2.0)), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    n_bins = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left = int(max(0, min(bins[m - 1], n_bins - 1)))
        center = int(max(left + 1, min(bins[m], n_bins - 1)))
        right = int(max(center + 1, min(bins[m + 1], n_bins - 1)))
        if center > left:
            fb[m - 1, left:center] = np.linspace(0.0, 1.0, center - left, endpoint=False, dtype=np.float32)
        if right > center:
            fb[m - 1, center:right] = np.linspace(1.0, 0.0, right - center, endpoint=False, dtype=np.float32)

    mel_spec = np.maximum(magnitudes @ fb.T, 1e-10)
    log_spec = np.log10(mel_spec)
    log_spec = np.maximum(log_spec, float(np.max(log_spec)) - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    # Shape: (1, n_mels, n_frames)
    return log_spec.T[None, :, :].astype(np.float32)


def _extract_acoustic_turn_features(audio: np.ndarray, sr: int = 16000) -> dict[str, float]:
    """Compute trailing 1.2s acoustic turn cues: energy falloff, pause ratio, and pitch slope."""
    sig = _to_float32_mono(audio)
    tail_samples = int(round(1.2 * sr))
    tail = sig[-tail_samples:] if sig.size > tail_samples else sig

    if tail.size < int(0.15 * sr):
        return {
            "energy_falloff": 0.5,
            "pause_ratio": 0.0,
            "pitch_slope": 0.0,
            "has_voice": 0.0,
            "has_voiced_pitch": 0.0,
        }

    # Frame into 25ms windows, 10ms hop
    win = max(160, int(round(0.025 * sr)))
    hop = max(80, int(round(0.010 * sr)))
    n_frames = 1 + (tail.size - win) // hop
    if n_frames < 6:
        return {
            "energy_falloff": 0.5,
            "pause_ratio": 0.0,
            "pitch_slope": 0.0,
            "has_voice": 0.0,
            "has_voiced_pitch": 0.0,
        }

    idx = np.arange(win)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = tail[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_rms = float(np.percentile(rms, 92))
    if peak_rms < 5e-4:
        return {
            "energy_falloff": 0.5,
            "pause_ratio": 1.0,
            "pitch_slope": 0.0,
            "has_voice": 0.0,
            "has_voiced_pitch": 0.0,
        }

    # 1. Final energy falloff: compare last 30% vs preceding 50%
    split_end = max(1, int(round(n_frames * 0.30)))
    split_prev_start = max(0, n_frames - split_end - max(2, int(round(n_frames * 0.50))))
    end_rms = float(np.mean(rms[-split_end:]))
    prev_rms = float(np.mean(rms[split_prev_start : n_frames - split_end])) + 1e-6
    ratio = end_rms / prev_rms
    # Higher energy_falloff (closer to 1.0) means clear energy decay toward the end of the turn
    energy_falloff = float(np.clip(1.0 - ratio, 0.0, 1.0))

    # 2. Pause ratio in the final 0.45s
    last_n = max(2, min(n_frames, int(round(0.45 / 0.010))))
    pause_thresh = max(peak_rms * 0.18, 8e-4)
    pause_ratio = float(np.mean(rms[-last_n:] < pause_thresh))

    # 3. Pitch slope across voiced frames in the trailing window (falling <= 0 -> complete; rising > 0 -> mid-thought)
    min_lag = max(16, int(sr / 420.0))
    max_lag = min(win - 1, int(sr / 75.0))
    pitch_slope = 0.0
    has_voiced_pitch = 0.0
    if max_lag > min_lag:
        active_mask = rms >= pause_thresh
        active_indices = np.nonzero(active_mask)[0]
        if active_indices.size >= 6:
            active_frames = frames[active_indices]
            n_fft = 1
            while n_fft < 2 * win:
                n_fft *= 2
            centered = active_frames - np.mean(active_frames, axis=1, keepdims=True)
            spec = np.fft.rfft(centered, n=n_fft, axis=1)
            acf = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=1)[:, : max_lag + 1]
            norm_acf = acf[:, min_lag : max_lag + 1] / (acf[:, 0:1] + 1e-10)
            peak_lags = np.argmax(norm_acf, axis=1)
            peak_vals = norm_acf[np.arange(len(active_frames)), peak_lags]
            voiced = peak_vals >= 0.40
            if int(np.sum(voiced)) >= 5:
                has_voiced_pitch = 1.0
                lags = (peak_lags[voiced] + min_lag).astype(np.float64)
                log_f0 = np.log2(np.clip(sr / lags, 75.0, 420.0))
                t_norm = np.linspace(0.0, 1.0, log_f0.size, dtype=np.float64)
                # Linear slope in octaves over the voiced tail
                t_mean = float(np.mean(t_norm))
                y_mean = float(np.mean(log_f0))
                denom = float(np.sum((t_norm - t_mean) ** 2)) + 1e-8
                pitch_slope = float(np.sum((t_norm - t_mean) * (log_f0 - y_mean)) / denom)

    return {
        "energy_falloff": energy_falloff,
        "pause_ratio": pause_ratio,
        "pitch_slope": pitch_slope,
        "has_voice": 1.0,
        "has_voiced_pitch": has_voiced_pitch,
    }


def _probability_from_onnx_output(outputs: Any) -> float:
    """Extract completion probability `p_complete in [0, 1]` from ONNX session output."""
    if not outputs:
        return 0.5
    arr = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.5
    if arr.size == 1:
        val = float(arr[0])
        if 0.0 <= val <= 1.0:
            return val
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, val))))
    # 2-class output: [incomplete, complete]
    if arr.size == 2:
        if 0.0 <= arr[0] <= 1.0 and 0.0 <= arr[1] <= 1.0 and abs((arr[0] + arr[1]) - 1.0) < 0.05:
            return float(arr[1])
        m = float(np.max(arr))
        e0 = math.exp(max(-30.0, float(arr[0]) - m))
        e1 = math.exp(max(-30.0, float(arr[1]) - m))
        return e1 / (e0 + e1)
    val = float(arr[-1])
    if 0.0 <= val <= 1.0:
        return val
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, val))))


def _map_probability_to_silence(
    probability: float,
    threshold: float,
    base_short: float,
    base_long: float,
) -> float:
    """Convert turn-completion probability into a recommended end-of-turn silence timeout."""
    short_val = max(0.30, float(base_short))
    long_val = max(short_val, float(base_long))
    p = float(np.clip(probability, 0.0, 1.0))
    thresh = float(np.clip(threshold, 0.1, 0.9))

    if p >= max(thresh + 0.18, 0.75):
        return min(short_val, 0.35)
    if p >= thresh:
        return min(short_val, 0.50)
    if p <= max(0.15, thresh - 0.15):
        return max(long_val, 1.55)
    # Smooth interpolation between short and long wait in the uncertain band
    span = max(1e-6, thresh - max(0.15, thresh - 0.15))
    alpha = (p - max(0.15, thresh - 0.15)) / span
    return float(max(long_val, 1.40) * (1.0 - alpha) + short_val * alpha)


class SmartTurnDetector:
    """Acoustic + semantic end-of-turn detector (`smart-turn` ONNX + zero-dep prosody fallback)."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        model_path: Optional[str | Path] = None,
        base_dir: Optional[Path] = None,
        threshold: float = 0.55,
        sample_rate: int = 16000,
        max_audio_seconds: float = 8.0,
        session_factory: Optional[Callable[[Path], Any]] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.model_path = str(model_path).strip() if model_path else None
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.threshold = float(threshold)
        self.sample_rate = int(sample_rate)
        self.max_audio_seconds = max(2.0, float(max_audio_seconds))
        self._session_factory = session_factory

        self._session: Any = None
        self._input_name: str = ""
        self._input_shape: tuple[Any, ...] = ()
        self._onnx_checked: bool = False
        self._resolved_path: Optional[Path] = None
        self._status_detail: str = "Prosody + Hinglish linguistic fallback active"

    @property
    def onnx_ready(self) -> bool:
        self._ensure_onnx_session()
        return self._session is not None

    @property
    def status_detail(self) -> str:
        self._ensure_onnx_session()
        return self._status_detail

    def _resolve_model_path(self) -> Optional[Path]:
        if self.model_path:
            cand = Path(self.model_path).expanduser()
            if cand.is_file():
                return cand
            if not cand.is_absolute() and self.base_dir is not None:
                rel = self.base_dir / cand
                if rel.is_file():
                    return rel
            return None
        return discover_smart_turn_model_path()

    def _ensure_onnx_session(self) -> Any:
        if self._onnx_checked:
            return self._session
        self._onnx_checked = True

        if not self.enabled:
            self._status_detail = "Disabled (stt.smart_turn_enabled=false)"
            return None

        resolved = self._resolve_model_path()
        if resolved is None:
            self._status_detail = "Zero-dep acoustic + linguistic prosody fallback (no ONNX model configured)"
            return None

        try:
            if self._session_factory is not None:
                sess = self._session_factory(resolved)
            else:
                import onnxruntime as ort  # type: ignore[import-not-found]

                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = 1
                sess_opts.inter_op_num_threads = 1
                sess = ort.InferenceSession(
                    str(resolved),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
            inputs = sess.get_inputs()
            if not inputs:
                raise RuntimeError("ONNX model exposes no inputs")
            self._session = sess
            self._input_name = str(inputs[0].name)
            self._input_shape = tuple(inputs[0].shape or ())
            self._resolved_path = resolved
            self._status_detail = f"Smart Turn ONNX ready ({resolved.name}, threshold={self.threshold:.2f})"
            logger.info("%s", self._status_detail)
        except ImportError:
            self._status_detail = "onnxruntime not installed; using acoustic + linguistic prosody fallback"
            self._session = None
        except Exception as exc:
            self._status_detail = f"Smart Turn ONNX load failed ({exc}); using acoustic + linguistic prosody fallback"
            logger.warning("%s", self._status_detail)
            self._session = None

        return self._session

    def _run_onnx(self, audio: np.ndarray, sr: int) -> Optional[float]:
        sess = self._ensure_onnx_session()
        if sess is None:
            return None

        sig = _to_float32_mono(audio)
        target_samples = int(round(self.max_audio_seconds * sr))
        windowed = _pad_or_trim_trailing(sig, target_samples)

        try:
            rank = len(self._input_shape)
            if rank == 3:
                # Standard pipecat-ai/smart-turn v3.x input: (batch, 80, frames)
                n_mels = int(self._input_shape[1]) if isinstance(self._input_shape[1], int) else 80
                feats = _whisper_log_mel_80(windowed, sr=sr, n_mels=n_mels)
                expected_t = self._input_shape[2] if isinstance(self._input_shape[2], int) else None
                if expected_t is not None and feats.shape[2] != expected_t:
                    if feats.shape[2] > expected_t:
                        feats = feats[:, :, -expected_t:]
                    else:
                        pad_w = expected_t - feats.shape[2]
                        feats = np.pad(feats, ((0, 0), (0, 0), (pad_w, 0)), mode="constant")
                inp = feats
            elif rank == 2:
                expected_n = self._input_shape[1] if isinstance(self._input_shape[1], int) else target_samples
                inp = _pad_or_trim_trailing(sig, expected_n)[None, :]
            else:
                inp = windowed

            outputs = sess.run(None, {self._input_name: inp})
            return float(np.clip(_probability_from_onnx_output(outputs), 0.0, 1.0))
        except Exception as exc:
            logger.debug("Smart Turn ONNX inference failed (%s); falling back to prosody", exc)
            return None

    def _predict_prosody_fallback(
        self,
        audio: np.ndarray,
        sr: int,
        partial_text: str,
        speech_duration: float,
        silence_elapsed: float,
        base_short: float,
        base_long: float,
    ) -> TurnDecision:
        feats = _extract_acoustic_turn_features(audio, sr=sr)
        cue = classify_linguistic_turn_cue(partial_text, speech_duration)
        baseline = base_short if float(speech_duration) < 3.5 else base_long

        # Without a linguistic cue or measurable voiced pitch prosody, preserve exact duration baseline
        if cue == "neutral" and feats["has_voiced_pitch"] < 0.5:
            return TurnDecision(
                is_complete=silence_elapsed >= baseline,
                probability=0.5,
                recommended_silence_s=round(float(baseline), 3),
                source="prosody_heuristic",
            )

        # Base completion logit centered around 0.0 (p = 0.50)
        logit = 0.0

        # Acoustic cues from the trailing 1.2s of audio
        if feats["has_voice"] > 0.5:
            # Clear energy falloff toward end of utterance -> more likely complete
            logit += (feats["energy_falloff"] - 0.35) * 1.6
            # Established trailing pause -> more likely complete
            logit += (feats["pause_ratio"] - 0.25) * 1.4
            # Falling/stable pitch -> complete; strongly rising pitch -> mid-thought continuation
            slope = float(np.clip(feats["pitch_slope"], -0.8, 0.8))
            if slope > 0.12:
                logit -= slope * 2.2
            elif slope < -0.08:
                logit += min(0.6, abs(slope) * 1.4)

        # Pause elapsed bonus (longer silence slightly increases completion confidence)
        if silence_elapsed > 0.0:
            logit += min(0.6, float(silence_elapsed) * 0.45)

        # Linguistic Hinglish/English completeness cues
        if cue == "continuation":
            logit -= 2.0
        elif cue == "complete":
            logit += 1.9

        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
        is_complete = prob >= self.threshold

        rec_silence = _map_probability_to_silence(
            prob,
            threshold=self.threshold,
            base_short=base_short,
            base_long=base_long,
        )
        # Ensure strong linguistic cues always respect crisp/extended bounds
        if cue == "continuation":
            rec_silence = max(rec_silence, max(base_long + 0.35, 1.55))
            is_complete = False
            prob = min(prob, self.threshold - 0.12)
        elif cue == "complete":
            rec_silence = min(rec_silence, min(base_short, 0.48))
            is_complete = True
            prob = max(prob, max(self.threshold + 0.15, 0.72))

        return TurnDecision(
            is_complete=is_complete,
            probability=round(float(np.clip(prob, 0.0, 1.0)), 4),
            recommended_silence_s=round(float(rec_silence), 3),
            source="prosody_heuristic",
        )

    def predict(
        self,
        audio: np.ndarray,
        *,
        sample_rate: Optional[int] = None,
        partial_text: str = "",
        speech_duration: float = 0.0,
        silence_elapsed: float = 0.0,
        base_short: float = 0.80,
        base_long: float = 1.25,
    ) -> TurnDecision:
        """Predict whether the speaker has finished their turn and recommend silence wait."""
        sr = int(sample_rate or self.sample_rate)
        short_val = max(0.30, float(base_short))
        long_val = max(short_val, float(base_long))
        baseline = short_val if float(speech_duration) < 3.5 else long_val

        if not self.enabled:
            return TurnDecision(
                is_complete=silence_elapsed >= baseline,
                probability=0.5,
                recommended_silence_s=baseline,
                source="disabled",
            )

        onnx_prob = self._run_onnx(audio, sr=sr)
        if onnx_prob is not None:
            # Fuse ONNX acoustic probability with strong linguistic continuation veto if present
            cue = classify_linguistic_turn_cue(partial_text, speech_duration)
            adjusted_prob = onnx_prob
            if cue == "continuation":
                adjusted_prob = min(adjusted_prob * 0.65, self.threshold - 0.12)
            is_complete = adjusted_prob >= self.threshold
            rec_silence = _map_probability_to_silence(
                adjusted_prob,
                threshold=self.threshold,
                base_short=short_val,
                base_long=long_val,
            )
            if cue == "continuation":
                rec_silence = max(rec_silence, max(long_val + 0.35, 1.55))
                is_complete = False
            return TurnDecision(
                is_complete=is_complete,
                probability=round(float(adjusted_prob), 4),
                recommended_silence_s=round(float(rec_silence), 3),
                source="smart_turn_onnx",
            )

        return self._predict_prosody_fallback(
            audio=audio,
            sr=sr,
            partial_text=partial_text,
            speech_duration=speech_duration,
            silence_elapsed=silence_elapsed,
            base_short=short_val,
            base_long=long_val,
        )
