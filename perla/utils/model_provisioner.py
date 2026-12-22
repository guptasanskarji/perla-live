"""Zero-friction, SHA-256-verified neural voice model provisioner & auto-discovery.

Downloads and verifies Perla's optional local neural voice pack (~55.9 MB total)
into `~/.perla/models/`:
  - `kws`:        sherpa-onnx Zipformer GigaSpeech 3.3M streaming KWS (~17.6 MB, .tar.bz2)
  - `voiceprint`: 3D-Speaker CAM++ VoxCeleb speaker embedding ONNX (~29.6 MB)
  - `smart_turn`: pipecat-ai Smart Turn v3.2 INT8 CPU ONNX (~8.68 MB)

Security invariants:
  - HTTPS-only URLs (validated on initial request AND every HTTP redirect; optional
    explicit localhost HTTP override strictly for local unit tests).
  - Streaming download with hard max-size cap + incremental SHA-256 verification
    BEFORE atomic `os.replace()` or directory promotion.
  - Hardened tar extraction: rejects symlinks, hardlinks, device nodes, FIFOs,
    absolute paths, `..` traversal (tar-slip), and decompression bombs.
  - Cleans up `.tmp` / staging artifacts on any error, hash mismatch, or cancellation.
"""

from __future__ import annotations

import hashlib
import logging
import os
import posixpath
import shutil
import tarfile
import threading
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

logger = logging.getLogger(__name__)

DEFAULT_MODELS_DIR = Path.home() / ".perla" / "models"

_LOCALHOST_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_CHUNK_SIZE = 64 * 1024  # 64 KiB streaming chunks


@dataclass(frozen=True)
class NeuralModelSpec:
    """Verified upstream artifact specification for a Perla neural voice model."""

    key: str
    cli_key: str
    name: str
    url: str
    filename: str
    target_name: str
    size_bytes: int
    sha256: str
    archive: bool
    license: str
    description: str


@dataclass(frozen=True)
class ProvisionResult:
    """Structured outcome for provisioning a single neural model."""

    key: str
    name: str
    ok: bool
    status: str  # "installed" | "skipped" | "cancelled" | "failed"
    path: str
    message: str
    bytes_downloaded: int = 0
    sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "ok": self.ok,
            "status": self.status,
            "path": self.path,
            "message": self.message,
            "bytes_downloaded": self.bytes_downloaded,
            "sha256": self.sha256,
        }


NEURAL_MODELS: dict[str, NeuralModelSpec] = {
    "kws": NeuralModelSpec(
        key="kws",
        cli_key="kws",
        name="Streaming Custom KWS (sherpa-onnx Zipformer GigaSpeech 3.3M)",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2",
        filename="sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2",
        target_name="sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01",
        size_bytes=17_626_723,
        sha256="f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a",
        archive=True,
        license="Apache-2.0",
        description="Streaming <120 ms custom wake/sleep/stop KWS (~17.6 MB, frees ~480 MB RAM)",
    ),
    "voiceprint": NeuralModelSpec(
        key="voiceprint",
        cli_key="voiceprint",
        name="Owner Voiceprint Lock (3D-Speaker CAM++ VoxCeleb)",
        url="https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
        filename="3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
        target_name="3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
        size_bytes=29_596_979,
        sha256="98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5",
        archive=False,
        license="Apache-2.0",
        description="Neural speaker embedding lock against TV/roommates (~29.6 MB)",
    ),
    "smart_turn": NeuralModelSpec(
        key="smart_turn",
        cli_key="smart-turn",
        name="Semantic End-of-Turn (pipecat-ai Smart Turn v3.2 INT8)",
        url="https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx",
        filename="smart-turn-v3.2-cpu.onnx",
        target_name="smart-turn-v3.2-cpu.onnx",
        size_bytes=8_679_182,
        sha256="2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f",
        archive=False,
        license="BSD-2-Clause",
        description="Acoustic & semantic ~12 ms CPU end-of-turn detector (~8.7 MB, runs on onnxruntime)",
    ),
}

MODEL_KEY_ORDER: tuple[str, ...] = ("kws", "voiceprint", "smart_turn")

OPTIONAL_NEURAL_MODELS: dict[str, NeuralModelSpec] = {
    "offline_tts": NeuralModelSpec(
        key="offline_tts",
        cli_key="offline-tts",
        name="Offline Neural Voice (Piper Hindi Priyamvada Medium)",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-hi_IN-priyamvada-medium.tar.bz2",
        filename="vits-piper-hi_IN-priyamvada-medium.tar.bz2",
        target_name="vits-piper-hi_IN-priyamvada-medium",
        size_bytes=67_240_610,
        sha256="399d91cc97eb288725633261f26b715f9a971e3bf7ec4fa1d7910cd0080d37eb",
        archive=True,
        license="MIT",
        description="100% offline Hindi/Hinglish neural voice via sherpa-onnx (~64.1 MB, bundles espeak-ng-data)",
    ),
}

ALL_NEURAL_MODELS: dict[str, NeuralModelSpec] = {
    **NEURAL_MODELS,
    **OPTIONAL_NEURAL_MODELS,
}

_KEY_ALIASES: dict[str, str] = {
    "kws": "kws",
    "sherpa-kws": "kws",
    "sherpa_kws": "kws",
    "voiceprint": "voiceprint",
    "campplus": "voiceprint",
    "speaker": "voiceprint",
    "smart_turn": "smart_turn",
    "smart-turn": "smart_turn",
    "smartturn": "smart_turn",
    "offline_tts": "offline_tts",
    "offline-tts": "offline_tts",
    "piper": "offline_tts",
    "piper-hi": "offline_tts",
    "piper_hi": "offline_tts",
    "sherpa-tts": "offline_tts",
    "sherpa_tts": "offline_tts",
}


def get_models_dir(override: Optional[str | Path] = None) -> Path:
    """Return the Perla neural models directory (`~/.perla/models` by default)."""
    if override is not None:
        return Path(override).expanduser()
    return DEFAULT_MODELS_DIR


def is_valid_kws_model_dir(model_dir: Path) -> bool:
    """Return True if `model_dir` contains `tokens.txt` plus encoder/decoder/joiner `.onnx` files."""
    if not model_dir.is_dir():
        return False
    if not (model_dir / "tokens.txt").is_file():
        return False
    for role in ("encoder", "decoder", "joiner"):
        if not any(p.is_file() and p.stat().st_size > 0 for p in model_dir.glob(f"*{role}*.onnx")):
            return False
    return True


def discover_kws_model_dir(models_dir: Optional[str | Path] = None) -> Optional[Path]:
    """Auto-discover an installed `sherpa-onnx` KWS transducer directory in `~/.perla/models/`."""
    root = get_models_dir(models_dir)
    if not root.is_dir():
        return None
    primary = root / NEURAL_MODELS["kws"].target_name
    if is_valid_kws_model_dir(primary):
        return primary
    legacy = root / "sherpa-kws"
    if is_valid_kws_model_dir(legacy):
        return legacy
    for child in sorted(root.iterdir()):
        if child.is_dir() and "kws" in child.name.lower() and is_valid_kws_model_dir(child):
            return child
    return None


def discover_voiceprint_model_path(models_dir: Optional[str | Path] = None) -> Optional[Path]:
    """Auto-discover the 3D-Speaker CAM++ ONNX voiceprint model in `~/.perla/models/`."""
    root = get_models_dir(models_dir)
    if not root.is_dir():
        return None
    primary = root / NEURAL_MODELS["voiceprint"].target_name
    if primary.is_file() and primary.stat().st_size > 0:
        return primary
    for child in sorted(root.glob("*.onnx")):
        lname = child.name.lower()
        if ("campplus" in lname or "3dspeaker" in lname) and child.is_file() and child.stat().st_size > 0:
            return child
    return None


def discover_smart_turn_model_path(models_dir: Optional[str | Path] = None) -> Optional[Path]:
    """Auto-discover the pipecat-ai Smart Turn ONNX model in `~/.perla/models/`."""
    root = get_models_dir(models_dir)
    if not root.is_dir():
        return None
    primary = root / NEURAL_MODELS["smart_turn"].target_name
    if primary.is_file() and primary.stat().st_size > 0:
        return primary
    for child in sorted(root.glob("smart-turn*.onnx")):
        if child.is_file() and child.stat().st_size > 0:
            return child
    return None


def is_valid_offline_tts_model_dir(model_dir: Path) -> bool:
    """Return True if `model_dir` is a valid sherpa-onnx Piper VITS or Kokoro TTS directory."""
    if not model_dir.is_dir():
        return False
    tokens = model_dir / "tokens.txt"
    espeak = model_dir / "espeak-ng-data"
    if not tokens.is_file() or not espeak.is_dir():
        return False
    # Kokoro layout: model.onnx + voices.bin + tokens.txt + espeak-ng-data
    kokoro_model = model_dir / "model.onnx"
    kokoro_voices = model_dir / "voices.bin"
    if (
        kokoro_model.is_file()
        and kokoro_model.stat().st_size > 0
        and kokoro_voices.is_file()
        and kokoro_voices.stat().st_size > 0
    ):
        return True
    # Piper VITS layout: any non-empty *.onnx + tokens.txt + espeak-ng-data
    return any(p.is_file() and p.stat().st_size > 0 for p in model_dir.glob("*.onnx"))


def discover_offline_tts_model_dir(models_dir: Optional[str | Path] = None) -> Optional[Path]:
    """Auto-discover an installed sherpa-onnx Piper VITS or Kokoro TTS directory in `~/.perla/models/`."""
    root = get_models_dir(models_dir)
    if not root.is_dir():
        return None
    primary = root / OPTIONAL_NEURAL_MODELS["offline_tts"].target_name
    if is_valid_offline_tts_model_dir(primary):
        return primary
    # Prefer vits-piper-* or kokoro-* directories deterministically
    for prefix in ("vits-piper-", "kokoro-"):
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name.lower().startswith(prefix) and is_valid_offline_tts_model_dir(child):
                return child
    for child in sorted(root.iterdir()):
        lname = child.name.lower()
        if (
            child.is_dir()
            and ("piper" in lname or "kokoro" in lname or "tts" in lname)
            and is_valid_offline_tts_model_dir(child)
        ):
            return child
    return None


def _discover_model(key: str, models_dir: Path) -> Optional[Path]:
    if key == "kws":
        return discover_kws_model_dir(models_dir)
    if key == "voiceprint":
        return discover_voiceprint_model_path(models_dir)
    if key == "smart_turn":
        return discover_smart_turn_model_path(models_dir)
    if key == "offline_tts":
        return discover_offline_tts_model_dir(models_dir)
    spec = ALL_NEURAL_MODELS.get(key)
    if spec is None:
        return None
    cand = models_dir / spec.target_name
    if spec.archive:
        return cand if cand.is_dir() else None
    return cand if cand.is_file() and cand.stat().st_size > 0 else None


def normalize_model_keys(
    keys: Optional[Iterable[str]],
    *,
    specs: Optional[Mapping[str, NeuralModelSpec]] = None,
) -> list[str]:
    """Normalize CLI/API model key selectors (`kws`, `voiceprint`, `smart-turn`, `offline-tts`, or `all`)."""
    default_registry = specs if specs is not None else NEURAL_MODELS
    lookup_registry = specs if specs is not None else ALL_NEURAL_MODELS
    default_order = [k for k in MODEL_KEY_ORDER if k in default_registry] + [
        k for k in default_registry if k not in MODEL_KEY_ORDER
    ]
    if keys is None:
        return list(default_order)

    raw_items: list[str] = []
    if isinstance(keys, str):
        raw_items.extend(keys.split(","))
    else:
        for item in keys:
            raw_items.extend(str(item).split(","))

    cleaned = [p.strip().lower() for p in raw_items if p.strip()]
    if not cleaned or "all" in cleaned:
        return list(default_order)

    resolved: list[str] = []
    for item in cleaned:
        canonical = _KEY_ALIASES.get(item, item)
        if canonical not in lookup_registry:
            all_order = list(default_order) + [k for k in lookup_registry if k not in default_order]
            valid = ", ".join(lookup_registry[k].cli_key for k in all_order)
            raise ValueError(f"Unknown model key '{item}'. Valid options: {valid}, all")
        if canonical not in resolved:
            resolved.append(canonical)
    return resolved


def get_models_status(
    models_dir: Optional[str | Path] = None,
    *,
    specs: Optional[Mapping[str, NeuralModelSpec]] = None,
    include_optional: bool = False,
) -> list[dict[str, Any]]:
    """Return install status metadata for neural voice models (core pack by default, or with optional models)."""
    root = get_models_dir(models_dir)
    if specs is not None:
        registry = specs
    else:
        registry = ALL_NEURAL_MODELS if include_optional else NEURAL_MODELS
    order = [k for k in MODEL_KEY_ORDER if k in registry] + [
        k for k in registry if k not in MODEL_KEY_ORDER
    ]
    items: list[dict[str, Any]] = []
    for key in order:
        spec = registry[key]
        discovered = _discover_model(key, root)
        expected = root / spec.target_name
        items.append(
            {
                "key": spec.key,
                "cli_key": spec.cli_key,
                "name": spec.name,
                "installed": discovered is not None,
                "path": str(discovered if discovered is not None else expected),
                "size_mb": round(spec.size_bytes / (1024 * 1024), 2),
                "size_bytes": spec.size_bytes,
                "license": spec.license,
                "description": spec.description,
                "optional": spec.key in OPTIONAL_NEURAL_MODELS,
            }
        )
    return items


def validate_download_url(url: str, *, allow_http_localhost: bool = False) -> str:
    """Enforce HTTPS-only URLs (with explicit localhost-only HTTP exemption for tests)."""
    clean = (url or "").strip()
    parsed = urllib.parse.urlparse(clean)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError(f"Refused download URL without host: {url!r}")
    if scheme == "https":
        return clean
    if allow_http_localhost and scheme == "http" and host in _LOCALHOST_HOSTS:
        return clean
    raise ValueError(f"Refused non-HTTPS download URL: {url!r}")


class _SafeHTTPSRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect target against HTTPS-only policy."""

    def __init__(self, *, allow_http_localhost: bool = False) -> None:
        super().__init__()
        self._allow_http_localhost = allow_http_localhost

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        target = urllib.parse.urljoin(req.full_url, newurl)
        validate_download_url(target, allow_http_localhost=self._allow_http_localhost)
        return super().redirect_request(req, fp, code, msg, headers, target)


def _download_and_verify(
    url: str,
    tmp_path: Path,
    *,
    expected_sha256: str,
    max_bytes: int,
    allow_http_localhost: bool = False,
    timeout_s: float = 120.0,
    on_chunk: Optional[Callable[[int, int], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[int, str]:
    """Stream-download `url` to `tmp_path`, enforcing size cap & verifying SHA-256."""
    safe_url = validate_download_url(url, allow_http_localhost=allow_http_localhost)
    opener = urllib.request.build_opener(
        _SafeHTTPSRedirectHandler(allow_http_localhost=allow_http_localhost)
    )
    req = urllib.request.Request(
        safe_url,
        headers={"User-Agent": "perla-model-provisioner/1.0"},
    )
    hasher = hashlib.sha256()
    downloaded = 0

    with opener.open(req, timeout=timeout_s) as resp:
        final_url = resp.geturl()
        if final_url:
            validate_download_url(final_url, allow_http_localhost=allow_http_localhost)
        raw_len = resp.headers.get("Content-Length")
        total_bytes = 0
        if raw_len and raw_len.strip().isdigit():
            total_bytes = int(raw_len.strip())
            if total_bytes > max_bytes:
                raise ValueError(
                    f"Download exceeds maximum allowed size ({total_bytes} > {max_bytes} bytes)."
                )

        with tmp_path.open("wb") as out_f:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Download cancelled.")
                chunk = resp.read(_CHUNK_SIZE)
                if not chunk:
                    break
                downloaded += len(chunk)
                if downloaded > max_bytes:
                    raise ValueError(
                        f"Download stream exceeded maximum allowed size ({max_bytes} bytes)."
                    )
                hasher.update(chunk)
                out_f.write(chunk)
                if on_chunk is not None:
                    on_chunk(downloaded, total_bytes)

    digest = hasher.hexdigest().lower()
    expected_clean = (expected_sha256 or "").strip().lower()
    if not expected_clean or digest != expected_clean:
        raise ValueError(
            f"SHA-256 mismatch: expected {expected_clean or '<empty>'}, got {digest}"
        )
    return downloaded, digest


def _validate_tar_member_path(member_name: str, dest_root: Path) -> Path:
    """Validate a tar archive member path against absolute paths and `..` traversal."""
    if not member_name or "\x00" in member_name:
        raise ValueError(f"Tar archive contains invalid member name: {member_name!r}")
    if member_name.startswith(("/", "\\")):
        raise ValueError(f"Tar archive contains absolute path: {member_name!r}")
    # Reject Windows drive letters like C:\... or C:/...
    if len(member_name) >= 2 and member_name[1] == ":" and member_name[0].isalpha():
        raise ValueError(f"Tar archive contains drive-qualified path: {member_name!r}")
    normalized = member_name.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ValueError(f"Tar-slip path traversal rejected: {member_name!r}")
    rel = posixpath.normpath(normalized)
    if rel in ("", "."):
        return dest_root
    if rel.startswith("..") or rel.startswith("/"):
        raise ValueError(f"Tar-slip path traversal rejected: {member_name!r}")

    resolved_root = dest_root.resolve()
    target = (resolved_root / Path(*parts)).resolve()
    if target != resolved_root and resolved_root not in target.parents:
        raise ValueError(f"Tar member escapes extraction directory: {member_name!r}")
    return target


def safe_extract_tar(
    archive_path: Path,
    dest_dir: Path,
    *,
    max_total_bytes: int = 256 * 1024 * 1024,
    cancel_event: Optional[threading.Event] = None,
) -> Path:
    """Safely extract a tar archive blocking symlinks, hardlinks, devices, FIFOs & tar-slip."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = dest_dir.resolve()
    total_extracted = 0

    with tarfile.open(archive_path, mode="r:*") as tf:
        members = tf.getmembers()
        # First pass: validate EVERY member before writing anything
        validated: list[tuple[tarfile.TarInfo, Path]] = []
        for member in members:
            if member.issym() or member.islnk():
                raise ValueError(
                    f"Tar archive contains forbidden link member: {member.name!r}"
                )
            if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                raise ValueError(
                    f"Tar archive contains forbidden special device/FIFO member: {member.name!r}"
                )
            if not (member.isdir() or member.isreg()):
                raise ValueError(
                    f"Tar archive contains unsupported member type: {member.name!r}"
                )
            if member.size < 0:
                raise ValueError(f"Tar archive member has negative size: {member.name!r}")
            target = _validate_tar_member_path(member.name, resolved_root)
            validated.append((member, target))

        # Second pass: stream regular files & create directories safely
        for member, target in validated:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Extraction cancelled.")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, target.open("wb") as out_f:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Extraction cancelled.")
                    buf = src.read(_CHUNK_SIZE)
                    if not buf:
                        break
                    total_extracted += len(buf)
                    if total_extracted > max_total_bytes:
                        raise ValueError(
                            f"Extracted archive exceeds maximum allowed size ({max_total_bytes} bytes)."
                        )
                    out_f.write(buf)
            if os.name == "posix":
                try:
                    os.chmod(target, 0o644)
                except OSError:
                    pass

    return dest_dir


def _promote_directory(src_dir: Path, target_dir: Path) -> None:
    """Replace `target_dir` with `src_dir` as atomically as possible with rollback on error."""
    backup_dir: Optional[Path] = None
    if target_dir.exists():
        backup_dir = target_dir.with_name(
            f".{target_dir.name}.bak.{os.getpid()}.{threading.get_ident()}"
        )
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        os.replace(target_dir, backup_dir)
    try:
        os.replace(src_dir, target_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            try:
                os.replace(backup_dir, target_dir)
            except OSError:
                pass
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def provision_models(
    keys: Optional[Iterable[str]] = None,
    *,
    models_dir: Optional[str | Path] = None,
    force: bool = False,
    on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    specs: Optional[Mapping[str, NeuralModelSpec]] = None,
    allow_http_localhost: bool = False,
    timeout_s: float = 120.0,
    max_download_bytes: Optional[int] = None,
) -> list[ProvisionResult]:
    """Download, SHA-256 verify, and install requested neural voice models idempotently."""
    selected_keys = normalize_model_keys(keys, specs=specs)
    registry = specs if specs is not None else ALL_NEURAL_MODELS
    root = get_models_dir(models_dir)
    root.mkdir(parents=True, exist_ok=True)

    def _emit(
        key: str,
        stage: str,
        *,
        downloaded: int = 0,
        total: int = 0,
        message: str = "",
    ) -> None:
        if on_progress is None:
            return
        pct = int(round((downloaded / total) * 100)) if total > 0 else (100 if stage in ("done", "skipped") else 0)
        try:
            on_progress(
                {
                    "key": key,
                    "stage": stage,
                    "downloaded_bytes": downloaded,
                    "total_bytes": total,
                    "percent": max(0, min(100, pct)),
                    "message": message,
                }
            )
        except Exception:
            logger.debug("on_progress callback failed", exc_info=True)

    results: list[ProvisionResult] = []
    for key in selected_keys:
        spec = registry[key]
        target_path = root / spec.target_name

        if cancel_event is not None and cancel_event.is_set():
            results.append(
                ProvisionResult(
                    key=spec.key,
                    name=spec.name,
                    ok=False,
                    status="cancelled",
                    path=str(target_path),
                    message="Cancelled before download started.",
                )
            )
            continue

        _emit(spec.key, "checking", total=spec.size_bytes, message=f"Checking {spec.name}...")
        existing = _discover_model(spec.key, root)
        if not force and existing is not None:
            msg = f"Already installed at {existing}"
            _emit(spec.key, "skipped", downloaded=spec.size_bytes, total=spec.size_bytes, message=msg)
            results.append(
                ProvisionResult(
                    key=spec.key,
                    name=spec.name,
                    ok=True,
                    status="skipped",
                    path=str(existing),
                    message=msg,
                    bytes_downloaded=0,
                    sha256=spec.sha256,
                )
            )
            continue

        tmp_path = root / f".{spec.filename}.{os.getpid()}.{threading.get_ident()}.tmp"
        stage_dir = root / f".{spec.target_name}.{os.getpid()}.{threading.get_ident()}.stage"
        eff_max_bytes = (
            int(max_download_bytes)
            if max_download_bytes is not None
            else max(spec.size_bytes + 5 * 1024 * 1024, 64 * 1024 * 1024)
        )

        try:
            _emit(
                spec.key,
                "downloading",
                downloaded=0,
                total=spec.size_bytes,
                message=f"Downloading {spec.filename}...",
            )

            def _on_chunk(dl: int, tot: int, _key: str = spec.key, _spec_sz: int = spec.size_bytes) -> None:
                _emit(
                    _key,
                    "downloading",
                    downloaded=dl,
                    total=tot or _spec_sz,
                    message=f"Downloading ({dl / (1024 * 1024):.1f} MB)...",
                )

            dl_bytes, digest = _download_and_verify(
                spec.url,
                tmp_path,
                expected_sha256=spec.sha256,
                max_bytes=eff_max_bytes,
                allow_http_localhost=allow_http_localhost,
                timeout_s=timeout_s,
                on_chunk=_on_chunk,
                cancel_event=cancel_event,
            )

            _emit(
                spec.key,
                "verifying",
                downloaded=dl_bytes,
                total=dl_bytes,
                message="SHA-256 verified",
            )

            if spec.archive:
                _emit(
                    spec.key,
                    "extracting",
                    downloaded=dl_bytes,
                    total=dl_bytes,
                    message=f"Extracting {spec.filename}...",
                )
                if stage_dir.exists():
                    shutil.rmtree(stage_dir, ignore_errors=True)
                max_extract = max(spec.size_bytes * 6, 150 * 1024 * 1024)
                safe_extract_tar(
                    tmp_path,
                    stage_dir,
                    max_total_bytes=max_extract,
                    cancel_event=cancel_event,
                )
                nested_target = stage_dir / spec.target_name
                if nested_target.is_dir():
                    promote_src = nested_target
                else:
                    subdirs = [p for p in stage_dir.iterdir() if p.is_dir()]
                    if len(subdirs) == 1 and (
                        is_valid_kws_model_dir(subdirs[0])
                        or is_valid_offline_tts_model_dir(subdirs[0])
                    ):
                        promote_src = subdirs[0]
                    else:
                        promote_src = stage_dir

                if spec.key == "kws" and not is_valid_kws_model_dir(promote_src):
                    raise ValueError(
                        "Extracted KWS archive is missing required tokens.txt or encoder/decoder/joiner ONNX files."
                    )
                if spec.key == "offline_tts" and not is_valid_offline_tts_model_dir(promote_src):
                    raise ValueError(
                        "Extracted offline TTS archive is missing required tokens.txt, ONNX model, or espeak-ng-data."
                    )

                _promote_directory(promote_src, target_path)
            else:
                if os.name == "posix":
                    try:
                        os.chmod(tmp_path, 0o644)
                    except OSError:
                        pass
                os.replace(tmp_path, target_path)

            msg = f"Installed ({dl_bytes / (1024 * 1024):.2f} MB, SHA-256 verified) -> {target_path}"
            _emit(spec.key, "done", downloaded=dl_bytes, total=dl_bytes, message=msg)
            results.append(
                ProvisionResult(
                    key=spec.key,
                    name=spec.name,
                    ok=True,
                    status="installed",
                    path=str(target_path),
                    message=msg,
                    bytes_downloaded=dl_bytes,
                    sha256=digest,
                )
            )
        except InterruptedError as exc:
            msg = str(exc) or "Download cancelled."
            _emit(spec.key, "error", message=msg)
            results.append(
                ProvisionResult(
                    key=spec.key,
                    name=spec.name,
                    ok=False,
                    status="cancelled",
                    path=str(target_path),
                    message=msg,
                )
            )
        except Exception as exc:
            msg = str(exc) or exc.__class__.__name__
            logger.warning("Model provision failed for %s: %s", spec.key, msg)
            _emit(spec.key, "error", message=msg)
            results.append(
                ProvisionResult(
                    key=spec.key,
                    name=spec.name,
                    ok=False,
                    status="failed",
                    path=str(target_path),
                    message=msg,
                )
            )
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    return results
