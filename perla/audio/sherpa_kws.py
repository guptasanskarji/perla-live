"""Zero-training custom keyword spotter wrapping `sherpa-onnx` KeywordSpotter.

Reads plain-text keywords from `~/.perla/keywords.txt` (creating a starter template
with "Hey Perla", "Perla sleep", and "Stop Perla" if missing) and maps triggered
keywords to structured actions (`"wake"`, `"sleep"`, `"stop"`).

Never fakes readiness: if `sherpa-onnx` is not installed or the ONNX transducer
model directory (`tokens.txt` + encoder/decoder/joiner `.onnx`) is absent, `load()`
returns `False` so Perla gracefully falls back to `openWakeWord` or Silero VAD + Whisper.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_KEYWORDS_PATH = Path.home() / ".perla" / "keywords.txt"
DEFAULT_KWS_CACHE_DIR = Path.home() / ".cache" / "perla"

STARTER_KEYWORDS_TEMPLATE = """# Perla Zero-Training Custom Keywords (sherpa-onnx KWS)
# One keyword per line. Optional `| action` overrides the inferred action (wake, sleep, stop).
# Lines starting with `#` are comments.
Hey Perla
Perla sleep
Stop Perla
"""

_STOP_KEYWORDS = ("stop", "ruko", "chup", "cancel", "abort", "band karo", "bas karo")
_SLEEP_KEYWORDS = ("sleep", "so jao", "soja", "quiet", "standby", "bye")


@dataclass(frozen=True)
class KeywordRule:
    """Single parsed keyword entry from `keywords.txt`."""

    keyword: str
    action: str
    boost: Optional[float] = None
    threshold: Optional[float] = None
    raw_line: str = ""


@dataclass(frozen=True)
class SherpaKWSResult:
    """Structured result emitted by `SherpaKWSDetector.process_frame()`."""

    triggered: bool
    keyword: str = ""
    action: str = ""
    score: float = 0.0


def classify_keyword_action(keyword: str) -> str:
    """Map a triggered keyword phrase to a structured Perla action (`wake`, `sleep`, `stop`)."""
    lower = re.sub(r"[^a-z0-9\s]", " ", (keyword or "").lower())
    lower = " ".join(lower.split())
    if not lower:
        return "wake"
    for token in _STOP_KEYWORDS:
        if token in lower:
            return "stop"
    for token in _SLEEP_KEYWORDS:
        if token in lower:
            return "sleep"
    return "wake"


def ensure_keywords_file(path: str | Path = DEFAULT_KEYWORDS_PATH) -> Path:
    """Ensure the plain-text keywords file exists, writing the starter template if absent."""
    target = Path(path).expanduser()
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(STARTER_KEYWORDS_TEMPLATE, encoding="utf-8")
    return target


def parse_keywords_file(path: str | Path) -> list[KeywordRule]:
    """Parse plain-text or sherpa-onnx annotated lines from `keywords.txt`.

    Supported line formats:
      - `Hey Perla`
      - `Perla sleep | sleep`
      - `▁HEY ▁PER LA :1.5 #0.25 @Hey_Perla`
    """
    target = Path(path).expanduser()
    if not target.is_file():
        return []

    rules: list[KeywordRule] = []
    for raw in target.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        explicit_action: Optional[str] = None
        if "|" in line:
            left, right = line.rsplit("|", 1)
            candidate_action = right.strip().lower()
            if candidate_action in ("wake", "sleep", "stop"):
                explicit_action = candidate_action
                line = left.strip()

        boost: Optional[float] = None
        threshold: Optional[float] = None
        display_label: Optional[str] = None

        m_boost = re.search(r":([0-9]+(?:\.[0-9]+)?)", line)
        if m_boost:
            boost = float(m_boost.group(1))
        m_thresh = re.search(r"#([0-9]+(?:\.[0-9]+)?)", line)
        if m_thresh:
            threshold = float(m_thresh.group(1))
        m_label = re.search(r"@([^\s]+)", line)
        if m_label:
            display_label = m_label.group(1).replace("_", " ").strip()

        # Strip sherpa-onnx inline directives to derive clean keyword text
        cleaned = re.sub(r"[:#@][^\s]+", "", line)
        cleaned = cleaned.replace("▁", " ")
        cleaned = " ".join(cleaned.split()).strip()
        keyword = display_label or cleaned
        if not keyword:
            continue

        action = explicit_action or classify_keyword_action(keyword)
        rules.append(
            KeywordRule(
                keyword=keyword,
                action=action,
                boost=boost,
                threshold=threshold,
                raw_line=raw.strip(),
            )
        )
    return rules


def write_sanitized_keywords_file(
    source_path: str | Path,
    *,
    cache_dir: Optional[Path] = None,
) -> Path:
    """
    Write a sanitized runtime copy of `keywords.txt` stripping `#` comment lines and `| action`
    suffixes so `sherpa_onnx.KeywordSpotter` only receives valid keyword/token entries.
    """
    src = Path(source_path).expanduser()
    sanitized_lines: list[str] = []
    if src.is_file():
        for raw in src.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "|" in line:
                left, right = line.rsplit("|", 1)
                if right.strip().lower() in ("wake", "sleep", "stop"):
                    line = left.strip()
            if line:
                sanitized_lines.append(line)

    target_dir = Path(cache_dir).expanduser() if cache_dir is not None else DEFAULT_KWS_CACHE_DIR
    digest = hashlib.sha1(str(src.resolve(strict=False)).encode("utf-8")).hexdigest()[:12]
    out_path = target_dir / f"sherpa_keywords_{digest}.txt"
    content = ("\n".join(sanitized_lines) + "\n") if sanitized_lines else ""
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, out_path)
        return out_path
    except OSError:
        fallback = src.parent / ".sherpa_keywords_runtime.txt"
        fallback.write_text(content, encoding="utf-8")
        return fallback


def _to_float32_mono(chunk: np.ndarray) -> np.ndarray:
    """Convert int16 or float32 audio to 1-D float32 in [-1.0, 1.0]."""
    arr = np.asarray(chunk)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr[:, 0]
    if arr.dtype == np.int16:
        return arr.astype(np.float32) / 32768.0
    f32 = arr.astype(np.float32, copy=False).reshape(-1)
    max_abs = float(np.max(np.abs(f32))) if f32.size else 0.0
    if max_abs > 1.5:
        f32 = f32 / 32768.0
    return np.clip(f32, -1.0, 1.0)


def _find_sherpa_model_files(model_dir: Path) -> Optional[dict[str, Path]]:
    """Locate `tokens.txt` and encoder/decoder/joiner `.onnx` files inside `model_dir`."""
    if not model_dir.is_dir():
        return None
    tokens = model_dir / "tokens.txt"
    if not tokens.is_file():
        return None

    def _pick(role: str) -> Optional[Path]:
        matches = sorted(model_dir.glob(f"*{role}*.onnx"))
        if not matches:
            return None
        # Prefer INT8 quantized models when both INT8 and FP32 are present
        for m in matches:
            if "int8" in m.name.lower():
                return m
        return matches[0]

    encoder = _pick("encoder")
    decoder = _pick("decoder")
    joiner = _pick("joiner")
    if not (encoder and decoder and joiner):
        return None
    return {
        "tokens": tokens,
        "encoder": encoder,
        "decoder": decoder,
        "joiner": joiner,
    }


class SherpaKWSDetector:
    """Streaming zero-training custom KWS detector backed by `sherpa_onnx.KeywordSpotter`."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        *,
        keywords_file: Optional[str | Path] = None,
        base_dir: Optional[Path] = None,
        threshold: float = 0.25,
        score_boost: float = 1.5,
        cooldown_seconds: float = 1.5,
        sample_rate: int = 16000,
        num_threads: int = 1,
        spotter_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.model_dir = str(model_dir).strip() if model_dir else None
        self.keywords_file = str(keywords_file).strip() if keywords_file else str(DEFAULT_KEYWORDS_PATH)
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.threshold = float(threshold)
        self.score_boost = float(score_boost)
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.sample_rate = int(sample_rate)
        self.num_threads = max(1, int(num_threads))
        self._spotter_factory = spotter_factory

        self._spotter: Any = None
        self._stream: Any = None
        self._ready: bool = False
        self._resolved_model_dir: Optional[Path] = None
        self._resolved_keywords_path: Optional[Path] = None
        self._rules: list[KeywordRule] = []
        self._action_lookup: dict[str, str] = {}
        self._status_detail: str = "Disabled (sherpa-onnx KWS not loaded)"
        self._last_trigger_ts: float = -1e9
        self._last_keyword: str = ""
        self._last_action: str = ""

    @property
    def is_ready(self) -> bool:
        return self._ready and self._spotter is not None and self._stream is not None

    @property
    def status_detail(self) -> str:
        return self._status_detail

    @property
    def keywords(self) -> list[KeywordRule]:
        return list(self._rules)

    @property
    def keywords_path(self) -> Optional[Path]:
        return self._resolved_keywords_path

    @property
    def resolved_model_dir(self) -> Optional[Path]:
        return self._resolved_model_dir

    @property
    def last_keyword(self) -> str:
        return self._last_keyword

    @property
    def last_action(self) -> str:
        return self._last_action

    def _resolve_model_dir(self) -> Optional[Path]:
        candidates: list[Path] = []
        if self.model_dir:
            p = Path(self.model_dir).expanduser()
            candidates.append(p)
            if not p.is_absolute() and self.base_dir is not None:
                candidates.append(self.base_dir / p)
        else:
            if self.base_dir is not None:
                candidates.append(self.base_dir / "models" / "sherpa-kws")
            candidates.append(Path.home() / ".perla" / "models" / "sherpa-kws")

        for cand in candidates:
            if _find_sherpa_model_files(cand) is not None:
                return cand
        return None

    def _build_action_lookup(self, rules: list[KeywordRule]) -> dict[str, str]:
        lookup: dict[str, str] = {}
        for r in rules:
            norm = " ".join(r.keyword.lower().split())
            if norm:
                lookup[norm] = r.action
        return lookup

    def _action_for_keyword(self, keyword: str) -> str:
        norm = " ".join((keyword or "").lower().split())
        if norm in self._action_lookup:
            return self._action_lookup[norm]
        return classify_keyword_action(keyword)

    def load(self) -> bool:
        """Load `sherpa_onnx.KeywordSpotter` and parse `keywords.txt`; never fakes missing files."""
        self._ready = False
        self._spotter = None
        self._stream = None
        self._resolved_model_dir = None

        # Always ensure starter keywords.txt exists and write a sanitized runtime copy for sherpa-onnx
        try:
            kw_path = ensure_keywords_file(self.keywords_file)
            self._resolved_keywords_path = kw_path
            self._rules = parse_keywords_file(kw_path)
            self._action_lookup = self._build_action_lookup(self._rules)
            runtime_kw_path = write_sanitized_keywords_file(kw_path)
        except OSError as exc:
            self._status_detail = f"sherpa-onnx KWS keywords file error ({exc})"
            logger.warning("%s", self._status_detail)
            return False

        resolved_dir = self._resolve_model_dir()
        if resolved_dir is None:
            self._status_detail = (
                f"sherpa-onnx KWS model directory not found ({self.model_dir or '~/.perla/models/sherpa-kws'}); "
                "falling back"
            )
            logger.info("%s", self._status_detail)
            return False

        model_files = _find_sherpa_model_files(resolved_dir)
        if model_files is None:
            self._status_detail = (
                f"sherpa-onnx KWS model directory incomplete ({resolved_dir}); falling back"
            )
            logger.info("%s", self._status_detail)
            return False

        try:
            if self._spotter_factory is not None:
                spotter = self._spotter_factory(
                    tokens=str(model_files["tokens"]),
                    encoder=str(model_files["encoder"]),
                    decoder=str(model_files["decoder"]),
                    joiner=str(model_files["joiner"]),
                    keywords_file=str(runtime_kw_path),
                    keywords_score=self.score_boost,
                    keywords_threshold=self.threshold,
                    num_threads=self.num_threads,
                    provider="cpu",
                )
            else:
                import sherpa_onnx  # type: ignore[import-not-found]

                spotter = sherpa_onnx.KeywordSpotter(
                    tokens=str(model_files["tokens"]),
                    encoder=str(model_files["encoder"]),
                    decoder=str(model_files["decoder"]),
                    joiner=str(model_files["joiner"]),
                    keywords_file=str(runtime_kw_path),
                    keywords_score=self.score_boost,
                    keywords_threshold=self.threshold,
                    num_threads=self.num_threads,
                    provider="cpu",
                )
        except ImportError:
            self._status_detail = "sherpa-onnx package not installed; falling back"
            logger.info("%s", self._status_detail)
            return False
        except Exception as exc:
            self._status_detail = f"sherpa-onnx KWS load failed ({exc}); falling back"
            logger.warning("%s", self._status_detail)
            return False

        if spotter is None or not hasattr(spotter, "create_stream"):
            self._status_detail = "Invalid sherpa-onnx KeywordSpotter object; falling back"
            return False

        try:
            stream = spotter.create_stream()
        except Exception as exc:
            self._status_detail = f"sherpa-onnx stream creation failed ({exc}); falling back"
            return False

        self._spotter = spotter
        self._stream = stream
        self._resolved_model_dir = resolved_dir
        self._ready = True
        self._status_detail = (
            f"sherpa-onnx KWS ready ({resolved_dir.name}, {len(self._rules)} keyword(s), "
            f"threshold={self.threshold:.2f})"
        )
        logger.info("%s", self._status_detail)
        return True

    def reset(self) -> None:
        """Reset streaming decoder state."""
        self._last_keyword = ""
        self._last_action = ""
        if self._spotter is None:
            return
        if self._stream is not None and hasattr(self._spotter, "reset_stream"):
            try:
                self._spotter.reset_stream(self._stream)
                return
            except Exception:
                logger.debug("sherpa-onnx reset_stream failed; recreating stream", exc_info=True)
        try:
            self._stream = self._spotter.create_stream()
        except Exception:
            logger.debug("sherpa-onnx create_stream failed during reset", exc_info=True)

    def process_frame(
        self,
        chunk: np.ndarray,
        now: Optional[float] = None,
    ) -> SherpaKWSResult:
        """Feed an audio chunk into `sherpa_onnx.KeywordSpotter` and emit structured trigger actions."""
        if not self.is_ready:
            return SherpaKWSResult(triggered=False)

        samples = _to_float32_mono(chunk)
        if samples.size == 0:
            return SherpaKWSResult(triggered=False)

        try:
            self._stream.accept_waveform(self.sample_rate, samples)
            while self._spotter.is_ready(self._stream):
                self._spotter.decode_stream(self._stream)
            raw_res = self._spotter.get_result(self._stream)
        except Exception as exc:
            logger.debug("sherpa-onnx KWS frame decode failed: %s", exc)
            return SherpaKWSResult(triggered=False)

        if isinstance(raw_res, str):
            keyword = raw_res.strip()
        else:
            keyword = str(getattr(raw_res, "keyword", "") or "").strip()

        if not keyword:
            return SherpaKWSResult(triggered=False)

        ts = time.monotonic() if now is None else float(now)
        action = self._action_for_keyword(keyword)

        # Always reset stream after a spotted keyword so it doesn't repeat on subsequent frames
        if hasattr(self._spotter, "reset_stream"):
            try:
                self._spotter.reset_stream(self._stream)
            except Exception:
                self._stream = self._spotter.create_stream()
        else:
            self._stream = self._spotter.create_stream()

        if (ts - self._last_trigger_ts) < self.cooldown_seconds:
            return SherpaKWSResult(triggered=False, keyword=keyword, action=action, score=1.0)

        self._last_trigger_ts = ts
        self._last_keyword = keyword
        self._last_action = action
        return SherpaKWSResult(triggered=True, keyword=keyword, action=action, score=1.0)
