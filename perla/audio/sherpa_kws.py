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
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from perla.utils.model_provisioner import discover_kws_model_dir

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


def _normalize_keyword_key(keyword: str) -> str:
    """Normalize raw, underscore-labeled (`@Hey_Perla`), or BPE (`▁HEY ▁PER LA`) keyword text."""
    text = (keyword or "").strip()
    if not text:
        return ""
    if "▁" in text:
        # Detokenize SentencePiece pieces cleanly: "▁HEY ▁PER LA" -> "hey perla"
        text = "".join(text.split()).replace("▁", " ")
    text = text.replace("_", " ")
    return " ".join(text.lower().split())


def _load_tokens_vocab(tokens_path: Path) -> tuple[set[str], bool, bool]:
    """Load token strings from sherpa-onnx `tokens.txt` and detect SentencePiece style & casing."""
    vocab: set[str] = set()
    uses_spm = False
    upper_alpha = 0
    lower_alpha = 0
    try:
        raw_text = tokens_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return vocab, False, True

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        token = stripped.split()[0]
        if not token or (token.startswith("<") and token.endswith(">")):
            continue
        vocab.add(token)
        if "▁" in token:
            uses_spm = True
        letters = [ch for ch in token if ch.isalpha()]
        if letters:
            if all(ch.isupper() for ch in letters):
                upper_alpha += 1
            elif all(ch.islower() for ch in letters):
                lower_alpha += 1

    prefer_upper = upper_alpha >= lower_alpha
    return vocab, uses_spm, prefer_upper


def _greedy_longest_match(text: str, vocab: set[str]) -> Optional[list[str]]:
    """Greedy left-to-right longest-match subword tokenization against `vocab`."""
    if not text or not vocab:
        return None
    max_len = min(len(text), max(len(t) for t in vocab))
    pieces: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        matched: Optional[str] = None
        end_limit = min(n, pos + max_len)
        for end in range(end_limit, pos, -1):
            cand = text[pos:end]
            if cand in vocab:
                matched = cand
                pos = end
                break
        if matched is None:
            return None
        pieces.append(matched)
    return pieces


def _tokenize_phrase_with_tokens_vocab(
    phrase: str,
    vocab: set[str],
    *,
    uses_spm_space: bool,
    prefer_upper: bool,
) -> Optional[list[str]]:
    """Pure-Python greedy longest-match BPE/subword tokenizer against `tokens.txt`."""
    cleaned = re.sub(r"[^A-Za-z0-9'\s]", " ", phrase or "")
    words = cleaned.split()
    if not words or not vocab:
        return None

    all_pieces: list[str] = []
    for word in words:
        cased = word.upper() if prefer_upper else word.lower()
        alt_cased = word.lower() if prefer_upper else word.upper()
        pieces: Optional[list[str]] = None
        if uses_spm_space:
            pieces = _greedy_longest_match("▁" + cased, vocab)
            if pieces is None:
                pieces = _greedy_longest_match("▁" + alt_cased, vocab)
        if pieces is None:
            pieces = _greedy_longest_match(cased, vocab)
        if pieces is None:
            pieces = _greedy_longest_match(alt_cased, vocab)
        if not pieces:
            return None
        all_pieces.extend(pieces)
    return all_pieces if all_pieces else None


def _tokenize_phrase_for_model(phrase: str, model_dir: Path) -> Optional[list[str]]:
    """Tokenize a plain-text keyword phrase for `sherpa-onnx` KWS using 3-tier BPE resolution.

    Priority:
      1. `sherpa_onnx.text2token` (when installed and `bpe.model` exists)
      2. `sentencepiece.SentencePieceProcessor` (when installed and `bpe.model` exists)
      3. Pure-Python greedy longest-match against `tokens.txt`
    """
    tokens_path = model_dir / "tokens.txt"
    if not tokens_path.is_file():
        return None
    vocab, uses_spm_space, prefer_upper = _load_tokens_vocab(tokens_path)
    if not vocab:
        return None

    bpe_model = model_dir / "bpe.model"
    clean_words = " ".join(re.sub(r"[^A-Za-z0-9'\s]", " ", phrase or "").split())
    if not clean_words:
        return None
    cased = clean_words.upper() if prefer_upper else clean_words.lower()

    # Tier 1: sherpa_onnx.text2token
    if bpe_model.is_file():
        try:
            import sherpa_onnx  # type: ignore[import-not-found]

            text2token_fn = getattr(sherpa_onnx, "text2token", None)
            if callable(text2token_fn):
                encoded = text2token_fn(
                    texts=[cased],
                    tokens=str(tokens_path),
                    tokens_type="bpe",
                    bpe_model=str(bpe_model),
                )
                if encoded and isinstance(encoded, (list, tuple)):
                    first = encoded[0]
                    pieces = first.split() if isinstance(first, str) else [str(t) for t in first]
                    if pieces and all(p in vocab for p in pieces):
                        return pieces
        except Exception:
            logger.debug("sherpa_onnx.text2token unavailable or failed; trying sentencepiece", exc_info=True)

        # Tier 2: sentencepiece.SentencePieceProcessor
        try:
            import sentencepiece as spm  # type: ignore[import-not-found]

            sp = spm.SentencePieceProcessor(model_file=str(bpe_model))
            pieces = list(sp.encode_as_pieces(cased))
            if pieces and all(p in vocab for p in pieces):
                return pieces
        except Exception:
            logger.debug("sentencepiece unavailable or failed; using tokens.txt greedy tokenizer", exc_info=True)

    # Tier 3: Pure-Python greedy longest-match against tokens.txt
    return _tokenize_phrase_with_tokens_vocab(
        clean_words,
        vocab,
        uses_spm_space=uses_spm_space,
        prefer_upper=prefer_upper,
    )


def _compile_keyword_line(line: str, model_dir: Optional[Path]) -> str:
    """Compile a single sanitized keyword line into BPE tokens when `model_dir` has a BPE vocab."""
    stripped = line.strip()
    if not stripped or "▁" in stripped or model_dir is None:
        return stripped

    # Separate inline sherpa-onnx directives (:boost, #threshold, @label) from plain phrase
    boost_tok: Optional[str] = None
    thresh_tok: Optional[str] = None
    label_tok: Optional[str] = None
    phrase_parts: list[str] = []
    for tok in stripped.split():
        if re.fullmatch(r":[0-9]+(?:\.[0-9]+)?", tok):
            boost_tok = tok
        elif re.fullmatch(r"#[0-9]+(?:\.[0-9]+)?", tok):
            thresh_tok = tok
        elif tok.startswith("@") and len(tok) > 1:
            label_tok = tok
        else:
            phrase_parts.append(tok)

    clean_phrase = " ".join(phrase_parts).strip()
    if not clean_phrase:
        return stripped

    pieces = _tokenize_phrase_for_model(clean_phrase, model_dir)
    if not pieces:
        return stripped

    out_parts = list(pieces)
    if boost_tok:
        out_parts.append(boost_tok)
    if thresh_tok:
        out_parts.append(thresh_tok)
    if label_tok:
        out_parts.append(label_tok)
    else:
        safe_label = "_".join(clean_phrase.split())
        if safe_label:
            out_parts.append(f"@{safe_label}")
    return " ".join(out_parts)


def _compile_runtime_keywords_file(
    source_path: str | Path,
    *,
    model_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Compile `keywords.txt` into a sanitized (and BPE-tokenized when applicable) runtime file."""
    src = Path(source_path).expanduser()
    compiled_lines: list[str] = []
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
                compiled_lines.append(_compile_keyword_line(line, model_dir))

    target_dir = Path(cache_dir).expanduser() if cache_dir is not None else DEFAULT_KWS_CACHE_DIR
    cache_key = f"{src.resolve(strict=False)}|{model_dir.resolve(strict=False) if model_dir else ''}"
    digest = hashlib.sha1(cache_key.encode("utf-8")).hexdigest()[:12]
    out_path = target_dir / f"sherpa_keywords_{digest}.txt"
    content = ("\n".join(compiled_lines) + "\n") if compiled_lines else ""
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, out_path)
        return out_path
    except OSError:
        fallback = src.parent / ".sherpa_keywords_runtime.txt"
        fallback.write_text(content, encoding="utf-8")
        return fallback


def write_sanitized_keywords_file(
    source_path: str | Path,
    *,
    cache_dir: Optional[Path] = None,
    model_dir: Optional[Path] = None,
) -> Path:
    """
    Write a sanitized (and optionally BPE-compiled) runtime copy of `keywords.txt` stripping
    `#` comment lines and `| action` suffixes for `sherpa_onnx.KeywordSpotter`.
    """
    return _compile_runtime_keywords_file(
        source_path,
        model_dir=model_dir,
        cache_dir=cache_dir,
    )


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
        self._runtime_keywords_path: Optional[Path] = None
        self._rules: list[KeywordRule] = []
        self._action_lookup: dict[str, str] = {}
        self._display_lookup: dict[str, str] = {}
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
    def runtime_keywords_path(self) -> Optional[Path]:
        return self._runtime_keywords_path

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
            discovered = discover_kws_model_dir()
            if discovered is not None:
                return discovered
            if self.base_dir is not None:
                candidates.append(self.base_dir / "models" / "sherpa-kws")
                candidates.append(
                    self.base_dir / "models" / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
                )

        for cand in candidates:
            if _find_sherpa_model_files(cand) is not None:
                return cand
        return None

    def _build_action_lookup(self, rules: list[KeywordRule]) -> tuple[dict[str, str], dict[str, str]]:
        action_lookup: dict[str, str] = {}
        display_lookup: dict[str, str] = {}
        for r in rules:
            norm = _normalize_keyword_key(r.keyword)
            if norm:
                action_lookup[norm] = r.action
                display_lookup[norm] = r.keyword
                compact = re.sub(r"[^a-z0-9\s]", " ", norm)
                compact = " ".join(compact.split())
                if compact and compact not in action_lookup:
                    action_lookup[compact] = r.action
                    display_lookup[compact] = r.keyword
        return action_lookup, display_lookup

    def _action_for_keyword(self, keyword: str) -> str:
        norm = _normalize_keyword_key(keyword)
        if norm in self._action_lookup:
            return self._action_lookup[norm]
        compact = " ".join(re.sub(r"[^a-z0-9\s]", " ", norm).split())
        if compact in self._action_lookup:
            return self._action_lookup[compact]
        return classify_keyword_action(norm or keyword)

    def _resolve_display_keyword(self, raw_keyword: str) -> str:
        norm = _normalize_keyword_key(raw_keyword)
        if norm in self._display_lookup:
            return self._display_lookup[norm]
        compact = " ".join(re.sub(r"[^a-z0-9\s]", " ", norm).split())
        if compact in self._display_lookup:
            return self._display_lookup[compact]
        if "▁" in raw_keyword:
            return " ".join("".join(raw_keyword.split()).replace("▁", " ").split())
        return raw_keyword.replace("_", " ").strip()

    def load(self) -> bool:
        """Load `sherpa_onnx.KeywordSpotter` and compile `keywords.txt`; never fakes missing files."""
        self._ready = False
        self._spotter = None
        self._stream = None
        self._resolved_model_dir = None
        self._runtime_keywords_path = None

        # Always ensure starter keywords.txt exists and parse configured rules
        try:
            kw_path = ensure_keywords_file(self.keywords_file)
            self._resolved_keywords_path = kw_path
            self._rules = parse_keywords_file(kw_path)
            self._action_lookup, self._display_lookup = self._build_action_lookup(self._rules)
        except OSError as exc:
            self._status_detail = f"sherpa-onnx KWS keywords file error ({exc})"
            logger.warning("%s", self._status_detail)
            return False

        resolved_dir = self._resolve_model_dir()
        if resolved_dir is None:
            self._status_detail = (
                f"sherpa-onnx KWS model directory not found ({self.model_dir or '~/.perla/models'}); "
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
            runtime_kw_path = _compile_runtime_keywords_file(kw_path, model_dir=resolved_dir)
            self._runtime_keywords_path = runtime_kw_path
        except OSError as exc:
            self._status_detail = f"sherpa-onnx KWS keywords compile error ({exc})"
            logger.warning("%s", self._status_detail)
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
            raw_keyword = raw_res.strip()
        else:
            raw_keyword = str(getattr(raw_res, "keyword", "") or "").strip()

        if not raw_keyword:
            return SherpaKWSResult(triggered=False)

        ts = time.monotonic() if now is None else float(now)
        action = self._action_for_keyword(raw_keyword)
        keyword = self._resolve_display_keyword(raw_keyword)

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
