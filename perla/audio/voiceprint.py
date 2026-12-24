"""Local Owner Voiceprint Lock (`sherpa-onnx` 3D-Speaker CAM++ + pure-numpy DSP MFCC/pitch fallback).

Stores the owner's L2-normalized voiceprint centroid locally in `~/.perla/voiceprint.npy`
with metadata in `~/.perla/voiceprint.json` (100% offline, zero cloud uploads).
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from perla.utils.model_provisioner import discover_voiceprint_model_path

logger = logging.getLogger(__name__)

DEFAULT_VOICEPRINT_PATH = Path.home() / ".perla" / "voiceprint.npy"
DEFAULT_VOICEPRINTS_DIR = Path.home() / ".perla" / "voiceprints"
_SPEAKER_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


@dataclass(frozen=True)
class VoiceprintResult:
    """Result returned by `OwnerVoiceprintVerifier.verify()`."""

    matched: bool
    score: float
    reason: str
    engine: str = "dsp_mfcc"
    # Embedding of the verified clip (for owner auto-learn); excluded from equality/repr
    embedding: Optional[np.ndarray] = field(default=None, compare=False, repr=False)
    # Best-matching enrolled speaker name (multi-user registry); "" for single-owner verification
    speaker: str = ""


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


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _build_mel_filterbank(n_fft: int, sr: int, n_mels: int = 32, fmin: float = 80.0, fmax: float = 7600.0) -> np.ndarray:
    nyq = sr / 2.0
    fmax_eff = min(fmax, nyq * 0.98)
    mel_pts = np.linspace(float(_hz_to_mel(fmin)), float(_hz_to_mel(fmax_eff)), n_mels + 2)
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
    return fb


def _build_dct_matrix(n_mfcc: int, n_mels: int) -> np.ndarray:
    k = np.arange(n_mfcc, dtype=np.float64)[:, None]
    n = np.arange(n_mels, dtype=np.float64)[None, :]
    scale = math.sqrt(2.0 / n_mels)
    dct = scale * np.cos(math.pi * k * (2.0 * n + 1.0) / (2.0 * n_mels))
    dct[0, :] *= 1.0 / math.sqrt(2.0)
    return dct.astype(np.float32)


def _estimate_frame_pitches(frames: np.ndarray, sr: int) -> tuple[float, float, float]:
    """Estimate median log2-F0, IQR log2-F0, and voiced fraction via normalized autocorrelation."""
    min_lag = max(16, int(sr / 450.0))
    max_lag = min(frames.shape[1] - 1, int(sr / 70.0))
    if max_lag <= min_lag:
        return 0.0, 0.0, 0.0

    # FFT-based autocorrelation for all active frames at once (fast pure numpy)
    n_win = frames.shape[1]
    n_fft = 1
    while n_fft < 2 * n_win:
        n_fft *= 2
    centered = frames - np.mean(frames, axis=1, keepdims=True)
    spec = np.fft.rfft(centered, n=n_fft, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=1)[:, : max_lag + 1]
    energy0 = acf[:, 0] + 1e-10
    norm_acf = acf[:, min_lag : max_lag + 1] / energy0[:, None]

    peak_idx = np.argmax(norm_acf, axis=1)
    peak_val = norm_acf[np.arange(len(frames)), peak_idx]
    voiced_mask = peak_val >= 0.35
    voiced_frac = float(np.mean(voiced_mask))

    if not np.any(voiced_mask):
        return 0.0, 0.0, voiced_frac

    lags = (peak_idx[voiced_mask] + min_lag).astype(np.float64)
    f0_hz = sr / lags
    log_f0 = np.log2(np.clip(f0_hz, 70.0, 450.0))
    med_log_f0 = float(np.median(log_f0))
    q75, q25 = np.percentile(log_f0, [75, 25])
    iqr_log_f0 = float(q75 - q25)
    return med_log_f0, iqr_log_f0, voiced_frac


def extract_dsp_speaker_embedding(audio: np.ndarray, sr: int = 16000) -> Optional[np.ndarray]:
    """Extract a deterministic pure-numpy speaker embedding (MFCC + log-mel shape + delta + pitch).

    Returns an L2-normalized 1-D float32 vector, or `None` if audio is silent / too short.
    """
    sig = _to_float32_mono(audio)
    min_samples = int(max(0.20 * sr, 3200))
    if sig.size < min_samples:
        return None

    sig = sig - float(np.mean(sig))
    rms_all = float(np.sqrt(np.mean(sig * sig)))
    if rms_all < 1e-4:
        return None

    # Normalize amplitude so microphone gain / distance doesn't skew speaker identity
    sig = sig / (rms_all + 1e-8) * 0.1

    # Frame raw signal (for pitch) and pre-emphasized signal (for vocal tract formants / MFCCs)
    win_len = max(256, int(round(0.025 * sr)))
    hop_len = max(80, int(round(0.010 * sr)))
    if sig.size < win_len + hop_len:
        return None

    n_frames = 1 + (sig.size - win_len) // hop_len
    if n_frames < 5:
        return None

    idx = np.arange(win_len)[None, :] + np.arange(n_frames)[:, None] * hop_len
    raw_frames = sig[idx]
    frame_rms = np.sqrt(np.mean(raw_frames * raw_frames, axis=1))
    peak_rms = float(np.percentile(frame_rms, 90))
    if peak_rms < 1e-4:
        return None

    active_mask = frame_rms >= max(peak_rms * 0.20, 1e-4)
    if int(np.sum(active_mask)) < 5:
        return None

    active_raw = raw_frames[active_mask]

    # Pre-emphasis for crisp vocal-tract spectral envelope
    pre = np.empty_like(sig)
    pre[0] = sig[0]
    pre[1:] = sig[1:] - 0.97 * sig[:-1]
    pre_frames = pre[idx][active_mask]

    window = np.hanning(win_len).astype(np.float32)
    windowed = pre_frames * window[None, :]

    n_fft = 1
    while n_fft < win_len:
        n_fft *= 2
    n_fft = max(n_fft, 512)

    spec = np.fft.rfft(windowed, n=n_fft, axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32) / float(n_fft)

    fb = _build_mel_filterbank(n_fft=n_fft, sr=sr, n_mels=32)
    mel_e = np.maximum(power @ fb.T, 1e-10)
    log_mel = np.log(mel_e)

    # Zero-centered coarse spectral envelope (16 bands) captures speaker formant structure
    log_mel_centered = log_mel - np.mean(log_mel, axis=1, keepdims=True)
    coarse_mel = log_mel_centered.reshape(log_mel.shape[0], 16, 2).mean(axis=2)
    coarse_mel_mean = np.mean(coarse_mel, axis=0)

    # MFCCs c1..c19 (drop c0 so amplitude is invariant)
    dct = _build_dct_matrix(n_mfcc=20, n_mels=32)
    mfcc_all = log_mel @ dct.T
    mfcc = mfcc_all[:, 1:20]
    mfcc_mean = np.mean(mfcc, axis=0)
    mfcc_std = np.std(mfcc, axis=0)

    # First-order delta-MFCC std captures speaking articulation dynamics
    if mfcc.shape[0] >= 3:
        delta = mfcc[2:, :12] - mfcc[:-2, :12]
        delta_std = np.std(delta, axis=0)
    else:
        delta_std = np.zeros(12, dtype=np.float32)

    # Pitch (F0) + voicing cues
    med_log_f0, iqr_log_f0, voiced_frac = _estimate_frame_pitches(active_raw, sr=sr)
    if med_log_f0 > 0.0:
        # Neutral speech reference ~165 Hz (log2(165) ≈ 7.366)
        f0_feat = (med_log_f0 - math.log2(165.0)) * 3.0
    else:
        f0_feat = 0.0
    f0_iqr_feat = (iqr_log_f0 - 0.15) * 1.2
    voicing_feat = (voiced_frac - 0.5) * 1.0

    # Spectral centroid & rolloff (centered on neutral human voice)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr).astype(np.float32)
    mag = np.sqrt(power + 1e-12)
    mag_sum = np.sum(mag, axis=1) + 1e-10
    centroid_hz = float(np.mean(np.sum(mag * freqs[None, :], axis=1) / mag_sum))
    cumsum = np.cumsum(power, axis=1)
    thresh_85 = 0.85 * (cumsum[:, -1] + 1e-10)
    rolloff_idx = np.argmax(cumsum >= thresh_85[:, None], axis=1)
    rolloff_hz = float(np.mean(freqs[rolloff_idx]))

    centroid_feat = (centroid_hz - 1600.0) / 800.0
    rolloff_feat = (rolloff_hz - 3200.0) / 1400.0

    # Scale feature blocks so signed formant/MFCC & pitch cues are well-balanced in cosine space
    vec = np.concatenate(
        [
            mfcc_mean * 0.45,
            (mfcc_std - np.mean(mfcc_std)) * 0.25,
            (delta_std - np.mean(delta_std)) * 0.20,
            coarse_mel_mean * 0.65,
            np.array(
                [f0_feat, f0_feat, f0_iqr_feat, voicing_feat, centroid_feat, rolloff_feat],
                dtype=np.float32,
            ),
        ]
    ).astype(np.float32)

    norm = float(np.linalg.norm(vec))
    if norm < 1e-8 or not np.all(np.isfinite(vec)):
        return None
    return vec / norm


def _chmod_dir_private(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass


def _chmod_private(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


class OwnerVoiceprintVerifier:
    """Owner speaker verification using `sherpa-onnx` 3D-Speaker CAM++ when installed or pure-numpy DSP fallback."""

    def __init__(
        self,
        voiceprint_path: str | Path = DEFAULT_VOICEPRINT_PATH,
        *,
        enabled: bool = False,
        threshold: float = 0.72,
        sherpa_model_path: Optional[str | Path] = None,
        sample_rate: int = 16000,
        extractor_factory: Optional[Callable[[Path], Any]] = None,
    ) -> None:
        self.voiceprint_path = Path(voiceprint_path).expanduser()
        self.meta_path = self.voiceprint_path.with_suffix(".json")
        # Original enrollment centroid; auto-learn may never drift too far away from it
        self.anchor_path = self.voiceprint_path.with_name(self.voiceprint_path.stem + "_anchor.npy")
        self.enabled = bool(enabled)
        self.threshold = float(threshold)
        self.sherpa_model_path = str(sherpa_model_path).strip() if sherpa_model_path else None
        self.sample_rate = int(sample_rate)
        self._extractor_factory = extractor_factory

        self._sherpa_extractor: Any = None
        self._sherpa_checked: bool = False
        self._centroid: Optional[np.ndarray] = None
        self._meta: dict[str, Any] = {}

        self._load_cached_voiceprint()

    def _resolve_sherpa_model(self) -> Optional[Path]:
        if self.sherpa_model_path:
            p = Path(self.sherpa_model_path).expanduser()
            return p if p.is_file() else None
        return discover_voiceprint_model_path()

    def _ensure_sherpa_extractor(self) -> Any:
        if self._sherpa_checked:
            return self._sherpa_extractor
        self._sherpa_checked = True
        model_file = self._resolve_sherpa_model()
        if model_file is None:
            return None
        try:
            if self._extractor_factory is not None:
                ext = self._extractor_factory(model_file)
            else:
                import sherpa_onnx  # type: ignore[import-not-found]

                cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(model_file),
                    num_threads=1,
                    provider="cpu",
                )
                ext = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            self._sherpa_extractor = ext
        except ImportError:
            logger.info("sherpa-onnx not installed; using pure-numpy DSP voiceprint fallback")
            self._sherpa_extractor = None
        except Exception as exc:
            logger.warning("sherpa-onnx speaker extractor load failed (%s); using DSP fallback", exc)
            self._sherpa_extractor = None
        return self._sherpa_extractor

    @property
    def active_engine(self) -> str:
        if self._ensure_sherpa_extractor() is not None:
            return "sherpa_campplus"
        return "dsp_mfcc"

    def _extract_sherpa_embedding(self, audio: np.ndarray, sr: int) -> Optional[np.ndarray]:
        ext = self._ensure_sherpa_extractor()
        if ext is None:
            return None
        sig = _to_float32_mono(audio)
        if sig.size < int(0.20 * sr):
            return None
        try:
            stream = ext.create_stream()
            stream.accept_waveform(sr, sig)
            stream.input_finished()
            if hasattr(ext, "is_ready") and not ext.is_ready(stream):
                return None
            raw = ext.compute(stream)
            vec = np.asarray(raw, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if norm < 1e-8 or not np.all(np.isfinite(vec)):
                return None
            return vec / norm
        except Exception as exc:
            logger.debug("sherpa-onnx speaker embedding failed: %s", exc)
            return None

    def extract_embedding(
        self,
        audio: np.ndarray,
        sr: Optional[int] = None,
        *,
        preferred_engine: Optional[str] = None,
    ) -> tuple[Optional[np.ndarray], str]:
        """Extract an L2-normalized speaker embedding using the active (or requested) engine."""
        use_sr = int(sr or self.sample_rate)
        if preferred_engine == "dsp_mfcc":
            return extract_dsp_speaker_embedding(audio, sr=use_sr), "dsp_mfcc"
        if self._ensure_sherpa_extractor() is not None:
            vec = self._extract_sherpa_embedding(audio, sr=use_sr)
            if vec is not None:
                return vec, "sherpa_campplus"
            if preferred_engine == "sherpa_campplus":
                return None, "sherpa_campplus"
        return extract_dsp_speaker_embedding(audio, sr=use_sr), "dsp_mfcc"

    def _load_cached_voiceprint(self) -> None:
        self._centroid = None
        self._meta = {}
        if not self.voiceprint_path.is_file():
            return
        try:
            arr = np.load(self.voiceprint_path)
            vec = np.asarray(arr, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if vec.size > 0 and norm > 1e-8 and np.all(np.isfinite(vec)):
                self._centroid = vec / norm
        except Exception as exc:
            logger.warning("Failed to load voiceprint from %s: %s", self.voiceprint_path, exc)
            self._centroid = None
        if self.meta_path.is_file():
            try:
                loaded = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._meta = loaded
            except Exception:
                self._meta = {}

    def is_enrolled(self) -> bool:
        """Return True if a valid owner voiceprint centroid exists on disk."""
        if not self.voiceprint_path.is_file():
            self._centroid = None
            self._meta = {}
            return False
        if self._centroid is None:
            self._load_cached_voiceprint()
        return self._centroid is not None

    def enroll_from_samples(
        self,
        samples: list[np.ndarray],
        sr: int = 16000,
    ) -> dict[str, Any]:
        """Enroll the owner's voiceprint from 1+ speech samples and persist `.npy` + `.json`."""
        if not samples:
            raise ValueError("At least one voice sample is required for enrollment.")

        embeddings: list[np.ndarray] = []
        used_engine = "dsp_mfcc"
        for sample in samples:
            vec, eng = self.extract_embedding(sample, sr=sr)
            if vec is not None:
                embeddings.append(vec)
                used_engine = eng

        if not embeddings:
            raise ValueError("No valid voiced speech detected in enrollment samples.")

        # Ensure uniform dimension
        dim = embeddings[0].shape[0]
        aligned = [e for e in embeddings if e.shape[0] == dim]
        centroid = np.mean(np.stack(aligned, axis=0), axis=0).astype(np.float32)
        norm = float(np.linalg.norm(centroid))
        if norm < 1e-8:
            raise ValueError("Computed voiceprint centroid had zero norm.")
        centroid = centroid / norm

        self.voiceprint_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.voiceprint_path, centroid)
        _chmod_private(self.voiceprint_path)
        # A fresh enrollment becomes the new auto-learn anchor
        np.save(self.anchor_path, centroid)
        _chmod_private(self.anchor_path)

        meta: dict[str, Any] = {
            "engine": used_engine,
            "dim": int(centroid.shape[0]),
            "sample_count": len(aligned),
            "sample_rate": int(sr),
            "threshold": float(self.threshold),
            "enrolled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        _chmod_private(self.meta_path)

        self._centroid = centroid
        self._meta = meta
        logger.info(
            "Owner voiceprint enrolled (%s, dim=%d, samples=%d) -> %s",
            used_engine,
            centroid.shape[0],
            len(aligned),
            self.voiceprint_path,
        )
        return meta

    def verify(self, audio: np.ndarray, sr: int = 16000) -> VoiceprintResult:
        """Verify an incoming audio clip against the enrolled owner voiceprint."""
        if not self.is_enrolled() or self._centroid is None:
            return VoiceprintResult(matched=False, score=0.0, reason="not_enrolled", engine=self.active_engine)

        sig = _to_float32_mono(audio)
        if sig.size < int(0.20 * sr):
            return VoiceprintResult(matched=False, score=0.0, reason="too_short", engine=self.active_engine)

        stored_engine = str(self._meta.get("engine") or "").strip() or None
        preferred = stored_engine if stored_engine in ("dsp_mfcc", "sherpa_campplus") else None
        vec, eng = self.extract_embedding(audio, sr=sr, preferred_engine=preferred)
        if vec is None:
            return VoiceprintResult(matched=False, score=0.0, reason="silent", engine=eng)

        if vec.shape != self._centroid.shape:
            # Dimension mismatch (e.g., user upgraded from DSP to CAM++ without re-enrolling)
            if eng != "dsp_mfcc":
                fallback_vec = extract_dsp_speaker_embedding(audio, sr=sr)
                if fallback_vec is not None and fallback_vec.shape == self._centroid.shape:
                    vec = fallback_vec
                    eng = "dsp_mfcc"
                else:
                    return VoiceprintResult(matched=False, score=0.0, reason="engine_mismatch", engine=eng)
            else:
                return VoiceprintResult(matched=False, score=0.0, reason="engine_mismatch", engine=eng)

        score = float(np.clip(np.dot(vec, self._centroid), -1.0, 1.0))
        matched = score >= self.threshold
        return VoiceprintResult(
            matched=matched,
            score=score,
            reason="owner_verified" if matched else "speaker_mismatch",
            engine=eng,
            embedding=vec,
        )

    def adapt(self, embedding: np.ndarray, *, rate: float = 0.05, min_anchor_similarity: float = 0.80) -> bool:
        """
        Nudge the stored owner centroid toward a newly verified owner embedding (EMA auto-learn).

        Refuses updates that would move the centroid below `min_anchor_similarity` (cosine) from
        the original enrollment anchor, so a borderline impostor can never slowly take over.
        """
        if not self.is_enrolled() or self._centroid is None:
            return False
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.shape != self._centroid.shape or not np.all(np.isfinite(vec)):
            return False
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            return False
        vec = vec / norm

        anchor = self._centroid
        try:
            if self.anchor_path.is_file():
                loaded = np.asarray(np.load(self.anchor_path), dtype=np.float32).reshape(-1)
                if loaded.shape == self._centroid.shape:
                    anchor = loaded / max(float(np.linalg.norm(loaded)), 1e-8)
            else:
                np.save(self.anchor_path, self._centroid)
                _chmod_private(self.anchor_path)
        except Exception as exc:
            logger.debug("Voiceprint anchor load failed: %s", exc)

        alpha = float(np.clip(rate, 0.0, 1.0))
        updated = (1.0 - alpha) * self._centroid + alpha * vec
        upd_norm = float(np.linalg.norm(updated))
        if upd_norm < 1e-8:
            return False
        updated = (updated / upd_norm).astype(np.float32)
        if float(np.dot(updated, anchor)) < float(min_anchor_similarity):
            return False

        try:
            np.save(self.voiceprint_path, updated)
            _chmod_private(self.voiceprint_path)
            meta = dict(self._meta)
            meta["adapted_count"] = int(meta.get("adapted_count", 0)) + 1
            meta["adapted_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            _chmod_private(self.meta_path)
        except OSError as exc:
            logger.warning("Voiceprint auto-learn save failed: %s", exc)
            return False
        self._centroid = updated
        self._meta = meta
        return True

    def clear_voiceprint(self) -> bool:
        """Delete stored owner voiceprint files from disk."""
        removed = False
        for target in (self.voiceprint_path, self.meta_path, self.anchor_path):
            if target.exists():
                try:
                    target.unlink()
                    removed = True
                except OSError as exc:
                    logger.warning("Failed to remove %s: %s", target, exc)
        self._centroid = None
        self._meta = {}
        return removed

    def _probe_available_engine(self) -> str:
        """Lightweight metadata/spec probe for engine status without initializing ONNX."""
        if self._sherpa_extractor is not None:
            return "sherpa_campplus"
        try:
            sherpa_spec = importlib.util.find_spec("sherpa_onnx")
        except (ValueError, ImportError):
            sherpa_spec = None
        if sherpa_spec is not None and self._resolve_sherpa_model() is not None:
            return "sherpa_campplus"
        return "dsp_mfcc"

    def status_summary(self) -> dict[str, Any]:
        """Return a clean diagnostic summary for CLI, voice command, and local dashboard."""
        enrolled = self.is_enrolled()
        return {
            "enrolled": enrolled,
            "enabled": bool(self.enabled),
            "active": bool(self.enabled and enrolled),
            "engine": str(self._meta.get("engine") or self._probe_available_engine()),
            "threshold": round(float(self.threshold), 3),
            "sample_count": int(self._meta.get("sample_count", 0)) if enrolled else 0,
            "enrolled_at": str(self._meta.get("enrolled_at", "")) if enrolled else "",
            "adapted_count": int(self._meta.get("adapted_count", 0)) if enrolled else 0,
            "path": str(self.voiceprint_path),
        }


def resolve_voiceprints_dir(voiceprints_dir: Optional[str], voiceprint_path: str | Path) -> Path:
    """Configured multi-user profile dir, or `voiceprints/` next to the legacy single voiceprint."""
    if voiceprints_dir and str(voiceprints_dir).strip():
        return Path(str(voiceprints_dir).strip()).expanduser()
    return Path(voiceprint_path).expanduser().parent / "voiceprints"


def normalize_speaker_name(name: str) -> str:
    """Lowercase + validate a speaker profile name (`a-z0-9_-`, max 32 chars)."""
    clean = (name or "").strip().lower().replace(" ", "_")
    if not _SPEAKER_NAME_RE.match(clean):
        raise ValueError(f"Invalid voiceprint name {name!r}: use letters, digits, '_' or '-' (max 32).")
    return clean


class VoiceprintRegistry:
    """
    Multi-user voiceprint lock: one `<name>.npy` profile per person in `~/.perla/voiceprints/`.

    Each clip's speaker embedding is extracted ONCE and scored against every enrolled profile; the
    best match above `threshold` passes and is reported as `VoiceprintResult.speaker`. A legacy
    single-owner `~/.perla/voiceprint.npy` is copied in as `legacy_name` on first use.
    """

    def __init__(
        self,
        voiceprints_dir: str | Path = DEFAULT_VOICEPRINTS_DIR,
        *,
        legacy_path: Optional[str | Path] = DEFAULT_VOICEPRINT_PATH,
        legacy_name: str = "owner",
        enabled: bool = False,
        threshold: float = 0.72,
        sherpa_model_path: Optional[str | Path] = None,
        sample_rate: int = 16000,
        extractor_factory: Optional[Callable[[Path], Any]] = None,
    ) -> None:
        self.voiceprints_dir = Path(voiceprints_dir).expanduser()
        self.legacy_path = Path(legacy_path).expanduser() if legacy_path else None
        self.legacy_name = normalize_speaker_name(legacy_name or "owner")
        self.enabled = bool(enabled)
        self.threshold = float(threshold)
        self.sherpa_model_path = sherpa_model_path
        self.sample_rate = int(sample_rate)
        self._extractor_factory = extractor_factory
        self._profiles: dict[str, OwnerVoiceprintVerifier] = {}
        self._listing: Optional[tuple[tuple[str, int], ...]] = None
        # Embedding-only helper (its own path never exists) so the ONNX model loads once for everyone
        self._extractor = self._make_verifier(self.voiceprints_dir / ".extractor.npy")
        self._migrate_legacy()
        self._refresh()

    def _make_verifier(self, path: Path) -> OwnerVoiceprintVerifier:
        return OwnerVoiceprintVerifier(
            voiceprint_path=path,
            enabled=self.enabled,
            threshold=self.threshold,
            sherpa_model_path=self.sherpa_model_path,
            sample_rate=self.sample_rate,
            extractor_factory=self._extractor_factory,
        )

    def _profile_path(self, name: str) -> Path:
        return self.voiceprints_dir / f"{normalize_speaker_name(name)}.npy"

    def _migrate_legacy(self) -> None:
        """Copy a pre-existing single-owner voiceprint into the registry once (never deletes it)."""
        if self.legacy_path is None or not self.legacy_path.is_file():
            return
        if any(self.voiceprints_dir.glob("*.npy")):
            return
        try:
            self.voiceprints_dir.mkdir(parents=True, exist_ok=True)
            _chmod_dir_private(self.voiceprints_dir)
            dest = self._profile_path(self.legacy_name)
            legacy = OwnerVoiceprintVerifier(voiceprint_path=self.legacy_path)
            for src, dst in (
                (legacy.voiceprint_path, dest),
                (legacy.meta_path, dest.with_suffix(".json")),
                (legacy.anchor_path, dest.with_name(dest.stem + "_anchor.npy")),
            ):
                if src.is_file():
                    shutil.copy2(src, dst)
                    _chmod_private(dst)
            logger.info("Migrated legacy owner voiceprint %s -> %s", self.legacy_path, dest)
        except OSError as exc:
            logger.warning("Legacy voiceprint migration failed: %s", exc)

    def _refresh(self) -> None:
        """Reload profiles when files are added/removed/changed on disk (e.g. enrolled via perla-doctor)."""
        try:
            files = sorted(
                fp
                for fp in self.voiceprints_dir.glob("*.npy")
                if not fp.stem.endswith("_anchor") and not fp.name.startswith(".")
            )
            listing = tuple((fp.stem, fp.stat().st_mtime_ns) for fp in files)
        except OSError:
            files, listing = [], ()
        if listing == self._listing:
            return
        self._listing = listing
        profiles: dict[str, OwnerVoiceprintVerifier] = {}
        for fp in files:
            vp = self._profiles.get(fp.stem)
            if vp is None or vp.voiceprint_path != fp:
                vp = self._make_verifier(fp)
            else:
                vp._load_cached_voiceprint()
            if vp.is_enrolled():
                profiles[fp.stem] = vp
        self._profiles = profiles

    def speakers(self) -> list[str]:
        self._refresh()
        return sorted(self._profiles)

    def is_enrolled(self) -> bool:
        return bool(self.speakers())

    @property
    def active_engine(self) -> str:
        return self._extractor.active_engine

    def enroll(self, name: str, samples: list[np.ndarray], sr: int = 16000) -> dict[str, Any]:
        """Enroll (or re-enroll) one named speaker profile."""
        path = self._profile_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        _chmod_dir_private(path.parent)
        meta = self._make_verifier(path).enroll_from_samples(samples, sr=sr)
        self._listing = None  # force a rescan
        self._refresh()
        return {**meta, "speaker": path.stem}

    def enroll_from_samples(self, samples: list[np.ndarray], sr: int = 16000) -> dict[str, Any]:
        """Single-owner compatible enrollment (enrolls the default owner profile)."""
        return self.enroll(self.legacy_name, samples, sr=sr)

    def clear_voiceprint(self) -> bool:
        """Single-owner compatible clear (removes every profile)."""
        return bool(self.clear())

    def clear(self, name: Optional[str] = None) -> list[str]:
        """Remove one speaker profile (or all when `name` is None); returns removed names."""
        self._refresh()
        targets = [normalize_speaker_name(name)] if name else list(self._profiles)
        removed: list[str] = []
        for target in targets:
            vp = self._profiles.get(target) or self._make_verifier(self._profile_path(target))
            if vp.clear_voiceprint():
                removed.append(target)
        if name is None and self.legacy_path is not None:
            # Also drop the legacy file so it is not migrated back in on next start
            OwnerVoiceprintVerifier(voiceprint_path=self.legacy_path).clear_voiceprint()
        self._listing = None  # force a rescan
        self._refresh()
        return removed

    def verify(self, audio: np.ndarray, sr: int = 16000) -> VoiceprintResult:
        """Score one clip against every enrolled speaker and return the best match."""
        self._refresh()
        engine = self._extractor.active_engine
        if not self._profiles:
            return VoiceprintResult(matched=False, score=0.0, reason="not_enrolled", engine=engine)
        if _to_float32_mono(audio).size < int(0.20 * sr):
            return VoiceprintResult(matched=False, score=0.0, reason="too_short", engine=engine)

        # Prefer the engine most profiles were enrolled with (CAM++ vs DSP embeddings differ in dim)
        engines = [str(vp._meta.get("engine") or "") for vp in self._profiles.values()]
        preferred = max(set(engines), key=engines.count) if engines else None
        preferred = preferred if preferred in ("dsp_mfcc", "sherpa_campplus") else None
        vec, eng = self._extractor.extract_embedding(audio, sr=sr, preferred_engine=preferred)
        if vec is None:
            return VoiceprintResult(matched=False, score=0.0, reason="silent", engine=eng)

        best_name, best_score = "", -1.0
        for name, vp in self._profiles.items():
            centroid = vp._centroid
            if centroid is None or centroid.shape != vec.shape:
                continue
            score = float(np.clip(np.dot(vec, centroid), -1.0, 1.0))
            if score > best_score:
                best_name, best_score = name, score
        if not best_name:
            return VoiceprintResult(matched=False, score=0.0, reason="engine_mismatch", engine=eng)
        matched = best_score >= self.threshold
        return VoiceprintResult(
            matched=matched,
            score=best_score,
            reason="owner_verified" if matched else "speaker_mismatch",
            engine=eng,
            embedding=vec,
            speaker=best_name,
        )

    def adapt(self, embedding: np.ndarray, speaker: str, **kwargs: Any) -> bool:
        """Auto-learn for one speaker only (never mixes voices across profiles)."""
        self._refresh()
        vp = self._profiles.get(speaker)
        if vp is None:
            return False
        ok = vp.adapt(embedding, **kwargs)
        if ok:
            # Our own write changed the file mtime; keep the in-memory profile instead of reloading
            self._listing = tuple(
                (n, self._profile_path(n).stat().st_mtime_ns) for n, _m in (self._listing or ())
            )
        return ok

    def status_summary(self) -> dict[str, Any]:
        self._refresh()
        speakers = []
        for name in sorted(self._profiles):
            st = self._profiles[name].status_summary()
            speakers.append(
                {
                    "name": name,
                    "sample_count": st["sample_count"],
                    "adapted_count": st["adapted_count"],
                    "enrolled_at": st["enrolled_at"],
                    "engine": st["engine"],
                }
            )
        enrolled = bool(speakers)
        return {
            "enrolled": enrolled,
            "enabled": bool(self.enabled),
            "active": bool(self.enabled and enrolled),
            "engine": speakers[0]["engine"] if speakers else self._extractor._probe_available_engine(),
            "threshold": round(float(self.threshold), 3),
            "speakers": speakers,
            "sample_count": sum(sp["sample_count"] for sp in speakers),
            "adapted_count": sum(sp["adapted_count"] for sp in speakers),
            "enrolled_at": max((sp["enrolled_at"] for sp in speakers), default=""),
            "path": str(self.voiceprints_dir),
        }
