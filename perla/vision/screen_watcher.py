"""5-Layer Zero-Token Continuous Screen Watcher for Perla Study & Assistant Sync.

Architecture:
- Layer 0 (0 tokens, <2ms): Privacy & App/Window Metadata Gate using `check_active_screen_privacy()`
  plus continuous-watcher sensitive app exclusions (WhatsApp, messaging, password managers, banking,
  incognito). Blocked frames never capture pixels, never run OCR, and never write to disk.
- Layer 1 (0 tokens, <5ms): Tiny 160x90 thumbnail perceptual diff (`dHash` + normalized tile-MSE).
  Skips idle/cursor/clock frames (`<3%` delta) when window metadata is unchanged.
- Layer 2 (0 tokens): On-device Apple Silicon OCR (`Vision.framework` `VNRecognizeTextRequest` via
  PyObjC or native Swift helper) + optional `AXUIElement` text + line-level text-delta extraction
  into a bounded in-memory ring buffer (`deque(maxlen=60)`) and optional bounded `0o600` JSONL log.
- Layer 3 (0 cloud tokens): Local heuristic trigger engine detecting compiler/runtime errors and
  Study Mode dwell/stuck time with cooldown deduplication.
- Layer 4 (Ultra-Low-Token Cloud Context): Text-first delta summary (`<=1200` chars, ~150-300 tokens,
  no image attached) for code/terminal/numbers/docs; padded <=640px JPEG q80 ROI crop (~300-350
  tokens) ONLY when the user asks about visual elements (charts, graphs, diagrams, UI) or OCR is
  sparse.
"""

from __future__ import annotations

import binascii
import difflib
import io
import json
import logging
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from perla.vision.capture import _get_macos_active_window_id
from perla.vision.privacy import (
    VisionPrivacyDecision,
    check_active_screen_privacy,
    check_vision_privacy,
)

logger = logging.getLogger(__name__)

# Constants
THUMB_WIDTH = 160
THUMB_HEIGHT = 90
DEFAULT_PIXEL_CHANGE_THRESHOLD = 0.03
DEFAULT_POLL_INTERVAL_S = 1.5
DEFAULT_STUCK_THRESHOLD_S = 45.0
DEFAULT_TRIGGER_COOLDOWN_S = 60.0
DEFAULT_RING_BUFFER_SIZE = 60
DEFAULT_TIMELINE_FILE_MAX_LINES = 200
DEFAULT_MAX_TEXT_CONTEXT_CHARS = 1200
DEFAULT_ROI_PAD_PX = 160
DEFAULT_ROI_MAX_EDGE = 640
DEFAULT_ROI_JPEG_QUALITY = 80
BASELINE_FULL_SCREEN_TOKENS = 1600
SPARSE_OCR_CHAR_THRESHOLD = 20

# Continuous watcher extra-strict private app tokens (in addition to `privacy.py`)
DEFAULT_WATCHER_BLOCKED_APPS: frozenset[str] = frozenset(
    {
        "whatsapp",
        "whatsapp desktop",
        "signal",
        "messages",
        "telegram",
        "facetime",
        "1password",
        "bitwarden",
        "keychain access",
        "passwords",
        "keepassxc",
        "lastpass",
        "dashlane",
        "authy",
        "authenticator",
    }
)

_ERROR_TRIGGER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("python_traceback", re.compile(r"\bTraceback\b(?:\s*\(most recent call last\))?", re.IGNORECASE)),
    (
        "python_exception",
        re.compile(
            r"\b(?:SyntaxError|TypeError|KeyError|ValueError|AttributeError|"
            r"ImportError|ModuleNotFoundError|NameError|IndexError|RuntimeError|"
            r"ZeroDivisionError|AssertionError|FileNotFoundError)\b"
        ),
    ),
    (
        "network_error",
        re.compile(r"\b(?:ERR_CONNECTION_REFUSED|ECONNREFUSED|ECONNRESET|ETIMEDOUT)\b", re.IGNORECASE),
    ),
    (
        "http_error",
        re.compile(
            r"(?:\bHTTP/?\d(?:\.\d)?\s+[45]\d{2}\b|"
            r"\b(?:status|error)\s*(?:code)?\s*[:=]\s*[45]\d{2}\b|"
            r"\b(?:400|401|403|404|429|500|502|503|504)\s+"
            r"(?:Bad Request|Unauthorized|Forbidden|Not Found|Too Many Requests|"
            r"Internal Server Error|Bad Gateway|Service Unavailable)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "swift_compiler_error",
        re.compile(
            r"(?:\.swift:\d+:\d+:\s*error:|"
            r"\berror:\s+(?:cannot\s+find|cannot\s+convert|use\s+of\s+unresolved|"
            r"value\s+of\s+type|missing\s+argument|type\s+'[^']+'\s+does\s+not\s+conform))",
            re.IGNORECASE,
        ),
    ),
)

_VISUAL_QUERY_RE = re.compile(
    r"\b(?:chart|charts|graph|graphs|candlestick|candlesticks|diagram|diagrams|"
    r"plot|plots|ui|layout|screenshot|box|boxes|heatmap|histogram|sparkline|"
    r"trendline|curve|figure|visual|icon|color|colour|image|bar\s+chart|line\s+chart|"
    r"pie\s+chart|scatter\s+plot)\b",
    re.IGNORECASE,
)

_SWIFT_VISION_OCR_SCRIPT = r"""
import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count >= 2 else {
    print("[]")
    exit(0)
}
let path = CommandLine.arguments[1]
guard let nsImg = NSImage(contentsOfFile: path),
      let cgImg = nsImg.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    print("[]")
    exit(0)
}
let imgW = Double(cgImg.width)
let imgH = Double(cgImg.height)
var results: [[String: Any]] = []
let request = VNRecognizeTextRequest { req, _ in
    guard let obsList = req.results as? [VNRecognizedTextObservation] else { return }
    for obs in obsList {
        guard let cand = obs.topCandidates(1).first else { continue }
        let b = obs.boundingBox
        let x = b.origin.x * imgW
        let y = (1.0 - b.origin.y - b.size.height) * imgH
        let w = b.size.width * imgW
        let h = b.size.height * imgH
        results.append([
            "text": cand.string,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "confidence": Double(cand.confidence)
        ])
    }
}
request.recognitionLevel = .fast
request.usesLanguageCorrection = false
let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
try? handler.perform([request])
if let data = try? JSONSerialization.data(withJSONObject: results, options: []),
   let str = String(data: data, encoding: .utf8) {
    print(str)
} else {
    print("[]")
}
"""


@dataclass(frozen=True)
class WindowMetadata:
    """Snapshot of frontmost app, title, URL, and window bounds."""

    app_name: str = ""
    window_title: str = ""
    tab_url: str = ""
    window_bounds: Optional[tuple[float, float, float, float]] = None
    window_id: Optional[int] = None

    def signature(self) -> tuple[Any, ...]:
        rounded_bounds: Optional[tuple[int, int, int, int]] = None
        if self.window_bounds is not None and len(self.window_bounds) == 4:
            rounded_bounds = tuple(int(round(float(v))) for v in self.window_bounds)  # type: ignore[assignment]
        return (
            self.app_name.strip().lower(),
            self.window_title.strip(),
            self.tab_url.strip(),
            rounded_bounds,
        )


@dataclass(frozen=True)
class OCRTextBox:
    """Single OCR text detection in top-left image/screen pixel coordinates."""

    text: str
    x: float
    y: float
    w: float
    h: float
    confidence: float = 1.0

    @property
    def center(self) -> tuple[float, float]:
        return (round(self.x + self.w / 2.0, 2), round(self.y + self.h / 2.0, 2))

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "w": round(self.w, 2),
            "h": round(self.h, 2),
            "confidence": round(self.confidence, 4),
        }


@dataclass(frozen=True)
class ScreenTrigger:
    """Zero-token local trigger produced by Layer 3 error or dwell heuristics."""

    kind: str  # "error" | "dwell"
    summary: str
    matched_lines: list[str] = field(default_factory=list)
    pattern: str = ""
    dwell_seconds: float = 0.0
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class TimelineEntry:
    """Compact delta entry stored in the rolling local screen timeline."""

    timestamp: float
    app_name: str
    window_title: str
    tab_url: str
    delta_lines: list[str]
    pixel_delta: float
    trigger_kind: str = ""

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "ts": round(self.timestamp, 3),
            "app": self.app_name,
            "title": self.window_title,
            "url": self.tab_url,
            "delta_lines": list(self.delta_lines),
            "pixel_delta": round(self.pixel_delta, 4),
            "trigger": self.trigger_kind,
        }


@dataclass(frozen=True)
class LowTokenContext:
    """Ultra-low-token context payload returned by Layer 4."""

    mode: str  # "text_delta" | "roi_crop" | "metadata_only"
    text_context: str
    roi_image_bytes: Optional[bytes] = None
    roi_mime_type: str = ""
    estimated_tokens: int = 0
    tokens_saved_pct: float = 0.0
    baseline_tokens: int = BASELINE_FULL_SCREEN_TOKENS
    roi_dimensions: Optional[tuple[int, int]] = None

    @property
    def needs_roi_image(self) -> bool:
        return self.mode == "roi_crop" and bool(self.roi_image_bytes)


@dataclass
class PollResult:
    """Result of a single synchronous `LowTokenScreenWatcher.poll_once()` tick."""

    status: str  # "privacy_blocked" | "unchanged" | "updated" | "capture_unavailable"
    privacy_reason: str = ""
    metadata: Optional[WindowMetadata] = None
    pixel_delta: float = 0.0
    dhash_distance: int = 0
    delta_lines: list[str] = field(default_factory=list)
    ocr_boxes: list[OCRTextBox] = field(default_factory=list)
    trigger: Optional[ScreenTrigger] = None
    dwell_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Pure-Python / NumPy / Optional-Pillow Image Helpers (zero mandatory deps)
# ---------------------------------------------------------------------------

def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = binascii.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _encode_rgb_array_to_png(rgb: np.ndarray) -> bytes:
    """Encode an `(H, W, 3)` uint8 RGB numpy array into standard PNG bytes without Pillow."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Unsupported array shape for PNG encode: {arr.shape}")
    h, w, _ = arr.shape
    raw_rows = np.concatenate(
        [np.zeros((h, 1), dtype=np.uint8), arr.reshape(h, w * 3)],
        axis=1,
    )
    compressed = zlib.compress(raw_rows.tobytes(), level=1)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _decode_png_bytes_pure(data: bytes) -> Optional[np.ndarray]:
    """Decode standard 8-bit non-interlaced PNG bytes into an `(H, W, C)` uint8 numpy array."""
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_parts: list[bytes] = []
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        pos += 8
        if pos + length + 4 > len(data):
            return None
        chunk = data[pos : pos + length]
        pos += length + 4
        if ctype == b"IHDR" and len(chunk) == 13:
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(
                ">IIBBBBB", chunk
            )
        elif ctype == b"IDAT":
            idat_parts.append(chunk)
        elif ctype == b"IEND":
            break

    if width <= 0 or height <= 0 or bit_depth != 8 or interlace != 0:
        return None
    channels_map = {0: 1, 2: 3, 4: 2, 6: 4}
    bpp = channels_map.get(color_type)
    if bpp is None or not idat_parts:
        return None

    try:
        raw = zlib.decompress(b"".join(idat_parts))
    except zlib.error:
        return None

    stride = width * bpp
    expected = height * (stride + 1)
    if len(raw) < expected:
        return None

    out = bytearray(height * stride)
    in_pos = 0
    out_pos = 0
    for row in range(height):
        filt = raw[in_pos]
        in_pos += 1
        scan = raw[in_pos : in_pos + stride]
        in_pos += stride
        prev_row_start = out_pos - stride
        if filt == 0:
            out[out_pos : out_pos + stride] = scan
        elif filt == 1:
            for i in range(stride):
                left = out[out_pos + i - bpp] if i >= bpp else 0
                out[out_pos + i] = (scan[i] + left) & 0xFF
        elif filt == 2:
            for i in range(stride):
                up = out[prev_row_start + i] if row > 0 else 0
                out[out_pos + i] = (scan[i] + up) & 0xFF
        elif filt == 3:
            for i in range(stride):
                left = out[out_pos + i - bpp] if i >= bpp else 0
                up = out[prev_row_start + i] if row > 0 else 0
                out[out_pos + i] = (scan[i] + ((left + up) >> 1)) & 0xFF
        elif filt == 4:
            for i in range(stride):
                left = out[out_pos + i - bpp] if i >= bpp else 0
                up = out[prev_row_start + i] if row > 0 else 0
                up_left = out[prev_row_start + i - bpp] if (row > 0 and i >= bpp) else 0
                out[out_pos + i] = (scan[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            return None
        out_pos += stride

    arr = np.frombuffer(bytes(out), dtype=np.uint8)
    if bpp == 1:
        return arr.reshape((height, width))
    if bpp == 2:
        return arr.reshape((height, width, 2))[:, :, 0]
    if bpp == 4:
        return arr.reshape((height, width, 4))[:, :, :3]
    return arr.reshape((height, width, 3))


def _decode_bmp_bytes_pure(data: bytes) -> Optional[np.ndarray]:
    """Decode uncompressed 24/32-bit BMP bytes into an RGB uint8 numpy array."""
    if len(data) < 54 or data[:2] != b"BM":
        return None
    pixel_offset = struct.unpack("<I", data[10:14])[0]
    dib_size = struct.unpack("<I", data[14:18])[0]
    if dib_size < 40:
        return None
    width, height = struct.unpack("<ii", data[18:26])
    bpp = struct.unpack("<H", data[28:30])[0]
    compression = struct.unpack("<I", data[30:34])[0]
    if width <= 0 or height == 0 or compression != 0 or bpp not in (24, 32):
        return None
    top_down = height < 0
    h = abs(height)
    bytes_per_px = bpp // 8
    row_stride = ((width * bytes_per_px + 3) // 4) * 4
    if pixel_offset + row_stride * h > len(data):
        return None
    buf = np.frombuffer(data, dtype=np.uint8, count=row_stride * h, offset=pixel_offset)
    rows = buf.reshape((h, row_stride))[:, : width * bytes_per_px].reshape((h, width, bytes_per_px))
    rgb = rows[:, :, [2, 1, 0]].copy()
    if not top_down:
        rgb = rgb[::-1].copy()
    return rgb


def _decode_image_to_array(image_input: Any) -> Optional[np.ndarray]:
    """Decode numpy array, PIL Image, bytes, or file path to a uint8 `(H, W)` or `(H, W, 3)` array."""
    if image_input is None:
        return None

    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and float(np.max(arr) if arr.size else 0.0) <= 1.0:
                arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    # PIL.Image duck-typing without importing PIL unconditionally
    if hasattr(image_input, "convert") and hasattr(image_input, "size"):
        try:
            rgb_img = image_input.convert("RGB")
            return np.asarray(rgb_img, dtype=np.uint8)
        except Exception:
            return None

    raw_bytes: Optional[bytes] = None
    src_path: Optional[Path] = None
    if isinstance(image_input, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(image_input)
    elif isinstance(image_input, (str, Path)):
        p = Path(image_input)
        if not p.is_file():
            return None
        src_path = p
        raw_bytes = p.read_bytes()
    else:
        return None

    if not raw_bytes:
        return None

    # 1. Try Pillow if installed
    try:
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(io.BytesIO(raw_bytes)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except ImportError:
        pass
    except Exception:
        pass

    # 2. Pure-Python PNG / BMP decoders
    if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        decoded = _decode_png_bytes_pure(raw_bytes)
        if decoded is not None:
            return decoded
    if raw_bytes[:2] == b"BM":
        decoded = _decode_bmp_bytes_pure(raw_bytes)
        if decoded is not None:
            return decoded

    # 3. macOS `sips` zero-dependency fallback (handles JPEG/HEIC/TIFF)
    if sys.platform == "darwin" and shutil.which("sips"):
        with tempfile.TemporaryDirectory(prefix="perla_sips_dec_") as tmp_dir:
            in_file = src_path
            if in_file is None:
                in_file = Path(tmp_dir) / "input.img"
                in_file.write_bytes(raw_bytes)
            out_bmp = Path(tmp_dir) / "out.bmp"
            try:
                proc = subprocess.run(
                    ["sips", "-s", "format", "bmp", str(in_file), "--out", str(out_bmp)],
                    capture_output=True,
                    text=True,
                    timeout=2.5,
                    check=False,
                )
                if proc.returncode == 0 and out_bmp.is_file():
                    return _decode_bmp_bytes_pure(out_bmp.read_bytes())
            except Exception:
                pass
    return None


def _resize_array(arr: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Fast dependency-free resize for 2D or 3D numpy image arrays."""
    h, w = arr.shape[:2]
    new_w = max(1, int(new_w))
    new_h = max(1, int(new_h))
    if w == new_w and h == new_h:
        return arr
    ys = np.clip(np.linspace(0, h - 1, new_h).round().astype(np.intp), 0, h - 1)
    xs = np.clip(np.linspace(0, w - 1, new_w).round().astype(np.intp), 0, w - 1)
    if arr.ndim == 2:
        return arr[np.ix_(ys, xs)]
    return arr[ys[:, None], xs[None, :], :]


def _to_grayscale_float(image_input: Any, *, width: int = THUMB_WIDTH, height: int = THUMB_HEIGHT) -> Optional[np.ndarray]:
    """Convert image input to a `(height, width)` float32 grayscale array in `[0.0, 1.0]`."""
    arr = _decode_image_to_array(image_input)
    if arr is None or arr.size == 0:
        return None
    if arr.ndim == 3 and arr.shape[2] >= 3:
        gray = (
            0.299 * arr[:, :, 0].astype(np.float32)
            + 0.587 * arr[:, :, 1].astype(np.float32)
            + 0.114 * arr[:, :, 2].astype(np.float32)
        )
    elif arr.ndim == 2:
        gray = arr.astype(np.float32)
    else:
        return None
    resized = _resize_array(gray, width, height)
    return np.clip(resized / 255.0, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Layer 1 — Tiny Thumbnail Perceptual Diff (dHash + Normalized Tile-MSE)
# ---------------------------------------------------------------------------

def compute_dhash(image_bytes_or_array: Any, *, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) over a `(hash_size+1) x hash_size` thumbnail."""
    size = max(2, min(16, int(hash_size)))
    gray = _to_grayscale_float(image_bytes_or_array, width=size + 1, height=size)
    if gray is None:
        return 0
    diff = gray[:, 1:] > gray[:, :-1]
    bits = diff.flatten()
    h = 0
    for bit in bits:
        h = (h << 1) | int(bool(bit))
    return h


def dhash_hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming bit distance between two integer dHash values."""
    return int((int(hash_a) ^ int(hash_b)).bit_count())


def compute_frame_delta(
    prev_thumb: Any,
    curr_thumb: Any,
    *,
    tile_grid: tuple[int, int] = (8, 6),
) -> float:
    """Compute perceptual frame delta in `[0.0, 1.0]` combining normalized tile-MSE and dHash.

    Designed for `160x90` thumbnails:
    - Identical frames -> `0.0`
    - Tiny cursor/clock flicker (<1-2% screen) -> `< 0.03`
    - Real UI/text/scroll/error change (>=3% screen) -> `>= 0.03`
    """
    g_prev = _to_grayscale_float(prev_thumb, width=THUMB_WIDTH, height=THUMB_HEIGHT)
    g_curr = _to_grayscale_float(curr_thumb, width=THUMB_WIDTH, height=THUMB_HEIGHT)
    if g_prev is None or g_curr is None:
        return 1.0

    abs_diff = np.abs(g_curr - g_prev)
    sq_diff = abs_diff * abs_diff

    # Normalized tile-MSE over (cols, rows) grid
    cols, rows = max(1, int(tile_grid[0])), max(1, int(tile_grid[1]))
    h, w = sq_diff.shape
    tile_h = max(1, h // rows)
    tile_w = max(1, w // cols)
    cropped_sq = sq_diff[: tile_h * rows, : tile_w * cols]
    tile_mses = cropped_sq.reshape(rows, tile_h, cols, tile_w).mean(axis=(1, 3))
    mean_tile_mse = float(np.mean(tile_mses))

    # Fraction of pixels with noticeable (>6% luminance) change
    changed_ratio = float(np.mean(abs_diff > 0.06))

    if mean_tile_mse == 0.0 and changed_ratio == 0.0:
        return 0.0

    h_prev = compute_dhash(g_prev)
    h_curr = compute_dhash(g_curr)
    dhash_ratio = dhash_hamming_distance(h_prev, h_curr) / 64.0

    combined = max(mean_tile_mse, 0.75 * changed_ratio + 0.25 * dhash_ratio)
    return float(max(0.0, min(1.0, round(combined, 6))))


# ---------------------------------------------------------------------------
# Layer 2 — On-Device Apple Silicon Vision OCR + Text Delta
# ---------------------------------------------------------------------------

def _crop_image_for_roi(
    image_path_or_bytes: Union[str, Path, bytes, bytearray],
    roi: Optional[tuple[float, float, float, float]],
) -> tuple[Optional[bytes], tuple[float, float]]:
    """Optionally crop input image to `roi=(x, y, w, h)`, returning `(png_bytes, (offset_x, offset_y))`."""
    if roi is None:
        if isinstance(image_path_or_bytes, (bytes, bytearray)):
            return bytes(image_path_or_bytes), (0.0, 0.0)
        p = Path(image_path_or_bytes)
        if p.is_file():
            return p.read_bytes(), (0.0, 0.0)
        return None, (0.0, 0.0)

    arr = _decode_image_to_array(image_path_or_bytes)
    if arr is None or arr.size == 0:
        return None, (0.0, 0.0)
    h, w = arr.shape[:2]
    rx, ry, rw, rh = (float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]))
    x0 = max(0, min(w - 1, int(math.floor(rx))))
    y0 = max(0, min(h - 1, int(math.floor(ry))))
    x1 = max(x0 + 1, min(w, int(math.ceil(rx + max(1.0, rw)))))
    y1 = max(y0 + 1, min(h, int(math.ceil(ry + max(1.0, rh)))))
    cropped = arr[y0:y1, x0:x1]
    return _encode_rgb_array_to_png(cropped), (float(x0), float(y0))


def _resolve_perla_ocr_binary() -> Optional[Path]:
    """Locate the compiled native `ui/perla-ocr` binary (repo checkout or wheel-bundled)."""
    repo_root = Path(__file__).resolve().parents[2]
    candidates: list[Path] = []
    try:
        from perla.ui.hud import resolve_ui_asset

        resolved = resolve_ui_asset("perla-ocr", base_dir=repo_root)
        if resolved is not None:
            candidates.append(resolved)
    except Exception:
        pass
    candidates.append(repo_root / "ui" / "perla-ocr")
    candidates.append(Path(__file__).resolve().parents[1] / "_bundled" / "ui" / "perla-ocr")

    for cand in candidates:
        try:
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
        except OSError:
            continue
    return None


def _normalize_ocr_scale(scale: float) -> float:
    try:
        val = float(scale)
        if math.isfinite(val) and val > 0.0:
            return val
    except (TypeError, ValueError):
        pass
    return 1.0


def _parse_ocr_json_boxes(
    stdout: str,
    offset_x: float,
    offset_y: float,
    *,
    scale: float = 1.0,
    already_scaled: bool = False,
) -> Optional[list[OCRTextBox]]:
    """Parse JSON array emitted by `perla-ocr` or `swift -e` into `OCRTextBox` list."""
    raw = (stdout or "").strip()
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except Exception:
        return None
    if not isinstance(payload, list):
        return None

    eff_scale = _normalize_ocr_scale(scale)
    ox = offset_x / eff_scale
    oy = offset_y / eff_scale
    div = 1.0 if already_scaled else eff_scale

    boxes: list[OCRTextBox] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        boxes.append(
            OCRTextBox(
                text=text,
                x=float(item.get("x", 0.0)) / div + ox,
                y=float(item.get("y", 0.0)) / div + oy,
                w=max(0.0, float(item.get("w", 0.0)) / div),
                h=max(0.0, float(item.get("h", 0.0)) / div),
                confidence=float(item.get("confidence", 1.0)),
            )
        )
    return boxes


def _run_native_perla_ocr(
    image_path_or_bytes: Union[str, Path, bytes, bytearray],
    roi: Optional[tuple[float, float, float, float]],
    *,
    timeout: float = 1.5,
    scale: float = 1.0,
) -> Optional[list[OCRTextBox]]:
    """Ultra-fast (~50-100ms) compiled native Apple Vision OCR binary (`ui/perla-ocr`).

    Returns `None` if the binary is unavailable, errors, or times out so callers can fall back.
    Returns `[]` when the binary succeeds cleanly with zero detected text boxes.
    """
    binary = _resolve_perla_ocr_binary()
    if binary is None:
        return None

    eff_scale = _normalize_ocr_scale(scale)
    hard_timeout = max(0.2, min(1.5, float(timeout)))

    def _invoke(img_path: Path, ox: float, oy: float) -> Optional[list[OCRTextBox]]:
        cmd = [str(binary), str(img_path), "--fast"]
        if abs(eff_scale - 1.0) > 1e-6:
            cmd.extend(["--scale", f"{eff_scale:.6g}"])
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=hard_timeout,
                check=False,
            )
            if proc.returncode != 0:
                logger.debug("perla-ocr exited with %s: %s", proc.returncode, (proc.stderr or "").strip())
                return None
            return _parse_ocr_json_boxes(
                proc.stdout,
                ox,
                oy,
                scale=eff_scale,
                already_scaled=True,
            )
        except Exception as exc:
            logger.debug("Native perla-ocr failed: %s", exc)
            return None

    if roi is None and isinstance(image_path_or_bytes, (str, Path)):
        src_path = Path(image_path_or_bytes)
        if not src_path.is_file():
            return []
        return _invoke(src_path, 0.0, 0.0)

    img_bytes, (ox, oy) = _crop_image_for_roi(image_path_or_bytes, roi)
    if not img_bytes:
        return []
    with tempfile.TemporaryDirectory(prefix="perla_ocr_bin_") as tmp_dir:
        tmp_img = Path(tmp_dir) / "frame.png"
        tmp_img.write_bytes(img_bytes)
        return _invoke(tmp_img, ox, oy)


def _run_pyobjc_vision_ocr(
    image_bytes: bytes,
    offset_x: float,
    offset_y: float,
    *,
    scale: float = 1.0,
) -> Optional[list[OCRTextBox]]:
    """Fast PyObjC `Vision.VNRecognizeTextRequest` path when PyObjC Vision is installed."""
    try:
        import Foundation  # type: ignore[import-not-found]
        import Quartz  # type: ignore[import-not-found]
        import Vision  # type: ignore[import-not-found]
    except ImportError:
        return None

    eff_scale = _normalize_ocr_scale(scale)
    try:
        ns_data = Foundation.NSData.dataWithBytes_length_(image_bytes, len(image_bytes))
        src = Quartz.CGImageSourceCreateWithData(ns_data, None)
        if src is None:
            return []
        cg_img = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
        if cg_img is None:
            return []
        img_w = float(Quartz.CGImageGetWidth(cg_img))
        img_h = float(Quartz.CGImageGetHeight(cg_img))
        if img_w <= 0.0 or img_h <= 0.0:
            return []

        boxes: list[OCRTextBox] = []
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelFast)
        request.setUsesLanguageCorrection_(False)
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_img, None)
        ok, _err = handler.performRequests_error_([request], None)
        if not ok:
            return []
        for obs in request.results() or []:
            cands = obs.topCandidates_(1)
            if not cands:
                continue
            cand = cands[0]
            text = str(cand.string() or "").strip()
            if not text:
                continue
            bb = obs.boundingBox()
            bx = (float(bb.origin.x) * img_w + offset_x) / eff_scale
            by = ((1.0 - float(bb.origin.y) - float(bb.size.height)) * img_h + offset_y) / eff_scale
            bw = (float(bb.size.width) * img_w) / eff_scale
            bh = (float(bb.size.height) * img_h) / eff_scale
            conf = float(cand.confidence())
            boxes.append(OCRTextBox(text=text, x=bx, y=by, w=bw, h=bh, confidence=conf))
        return boxes
    except Exception as exc:
        logger.debug("PyObjC Vision OCR failed: %s", exc)
        return None


def _run_swift_vision_ocr(
    image_bytes: bytes,
    offset_x: float,
    offset_y: float,
    *,
    timeout: float = 4.0,
    scale: float = 1.0,
) -> list[OCRTextBox]:
    """Zero-pip-dependency Apple Neural Engine OCR via `swift -e` fallback + Vision.framework."""
    swift = shutil.which("swift")
    if not swift:
        return []
    eff_scale = _normalize_ocr_scale(scale)
    hard_timeout = max(0.5, min(4.0, float(timeout)))
    with tempfile.TemporaryDirectory(prefix="perla_ocr_") as tmp_dir:
        img_path = Path(tmp_dir) / "frame.png"
        img_path.write_bytes(image_bytes)
        try:
            proc = subprocess.run(
                [swift, "-e", _SWIFT_VISION_OCR_SCRIPT, str(img_path)],
                capture_output=True,
                text=True,
                timeout=hard_timeout,
                check=False,
            )
            if proc.returncode != 0 or not (proc.stdout or "").strip():
                return []
            boxes = _parse_ocr_json_boxes(
                proc.stdout,
                offset_x,
                offset_y,
                scale=eff_scale,
                already_scaled=False,
            )
            return boxes if boxes is not None else []
        except Exception as exc:
            logger.debug("Swift Vision OCR failed: %s", exc)
            return []


def run_local_vision_ocr(
    image_path_or_bytes: Union[str, Path, bytes, bytearray],
    roi: Optional[tuple[float, float, float, float]] = None,
    *,
    timeout: float = 1.5,
    scale: float = 1.0,
) -> list[OCRTextBox]:
    """Run on-device Apple Silicon Vision OCR, returning coordinate-scaled `OCRTextBox` list.

    Order on macOS:
    1. Compiled native binary `ui/perla-ocr` (~50-100ms on Apple Neural Engine, timeout <=1.5s).
    2. Fast PyObjC `Vision.VNRecognizeTextRequest` (if installed).
    3. Lightweight `swift -e` fallback using Apple `Vision` + `AppKit` (timeout 4.0s).
    Returns `[]` cleanly on non-macOS platforms or any failure.
    """
    if sys.platform != "darwin":
        return []

    eff_scale = _normalize_ocr_scale(scale)

    native_boxes = _run_native_perla_ocr(
        image_path_or_bytes,
        roi,
        timeout=timeout,
        scale=eff_scale,
    )
    if native_boxes is not None:
        return native_boxes

    img_bytes, (ox, oy) = _crop_image_for_roi(image_path_or_bytes, roi)
    if not img_bytes:
        return []

    pyobjc_boxes = _run_pyobjc_vision_ocr(img_bytes, ox, oy, scale=eff_scale)
    if pyobjc_boxes is not None:
        return pyobjc_boxes

    return _run_swift_vision_ocr(
        img_bytes,
        ox,
        oy,
        timeout=max(float(timeout), 4.0),
        scale=eff_scale,
    )


def _normalize_ocr_line(line: str) -> str:
    return re.sub(r"\s+", " ", (line or "")).strip()


def compute_text_delta(prev_lines: Sequence[str], curr_lines: Sequence[str]) -> list[str]:
    """Return ONLY newly appeared or modified lines between `prev_lines` and `curr_lines`."""
    prev_clean = [s for s in (_normalize_ocr_line(line) for line in prev_lines) if s]
    curr_clean = [s for s in (_normalize_ocr_line(line) for line in curr_lines) if s]
    if not curr_clean:
        return []
    if not prev_clean:
        return list(dict.fromkeys(curr_clean))

    prev_set = set(prev_clean)
    matcher = difflib.SequenceMatcher(None, prev_clean, curr_clean)
    changed: list[str] = []
    seen: set[str] = set()
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in ("insert", "replace"):
            for line in curr_clean[j1:j2]:
                if line not in prev_set and line not in seen:
                    seen.add(line)
                    changed.append(line)
    return changed


# ---------------------------------------------------------------------------
# Layer 4 — ROI Crop & Ultra-Low-Token Cloud Context Builder
# ---------------------------------------------------------------------------

def _parse_active_roi(
    active_roi: Any,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float]:
    """Normalize `(x, y, box)`, `(x, y, w, h)`, or dict ROI into `(left, top, right, bottom)`."""
    if active_roi is None:
        return (0.0, 0.0, float(img_w), float(img_h))

    if isinstance(active_roi, dict):
        x = float(active_roi.get("x", img_w / 2.0))
        y = float(active_roi.get("y", img_h / 2.0))
        box = active_roi.get("box")
        if isinstance(box, (tuple, list)) and len(box) == 2:
            bw, bh = float(box[0]), float(box[1])
            return (x - bw / 2.0, y - bh / 2.0, x + bw / 2.0, y + bh / 2.0)
        if "w" in active_roi and "h" in active_roi:
            bw, bh = float(active_roi["w"]), float(active_roi["h"])
            return (x, y, x + bw, y + bh)
        return (x - 120.0, y - 80.0, x + 120.0, y + 80.0)

    if isinstance(active_roi, (tuple, list)):
        if len(active_roi) == 3:
            x, y, box = active_roi
            fx, fy = float(x), float(y)
            if isinstance(box, (tuple, list)) and len(box) == 2:
                bw, bh = max(1.0, float(box[0])), max(1.0, float(box[1]))
            else:
                bw, bh = 240.0, 160.0
            return (fx - bw / 2.0, fy - bh / 2.0, fx + bw / 2.0, fy + bh / 2.0)
        if len(active_roi) == 4:
            x, y, w, h = (float(v) for v in active_roi)
            return (x, y, x + max(1.0, w), y + max(1.0, h))
        if len(active_roi) == 2:
            fx, fy = float(active_roi[0]), float(active_roi[1])
            return (fx - 120.0, fy - 80.0, fx + 120.0, fy + 80.0)

    return (0.0, 0.0, float(img_w), float(img_h))


def crop_roi_image(
    image_bytes_or_array: Any,
    active_roi: Any = None,
    *,
    pad_px: int = DEFAULT_ROI_PAD_PX,
    max_edge: int = DEFAULT_ROI_MAX_EDGE,
    jpeg_quality: int = DEFAULT_ROI_JPEG_QUALITY,
) -> tuple[bytes, str, dict[str, Any]]:
    """Crop ONLY the active ROI (padded by `pad_px`), downscale to `<=max_edge` px, encode JPEG q80."""
    arr = _decode_image_to_array(image_bytes_or_array)
    if arr is None or arr.size == 0:
        raise ValueError("Unable to decode image for ROI crop.")

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]

    img_h, img_w = arr.shape[:2]
    left, top, right, bottom = _parse_active_roi(active_roi, img_w, img_h)
    pad = max(0.0, float(pad_px))
    x0 = max(0, min(img_w - 1, int(math.floor(left - pad))))
    y0 = max(0, min(img_h - 1, int(math.floor(top - pad))))
    x1 = max(x0 + 1, min(img_w, int(math.ceil(right + pad))))
    y1 = max(y0 + 1, min(img_h, int(math.ceil(bottom + pad))))

    cropped = arr[y0:y1, x0:x1]
    ch, cw = cropped.shape[:2]
    cap = max(32, int(max_edge))
    if max(cw, ch) > cap:
        scale = cap / float(max(cw, ch))
        new_w = max(1, int(round(cw * scale)))
        new_h = max(1, int(round(ch * scale)))
        cropped = _resize_array(cropped, new_w, new_h)
        ch, cw = cropped.shape[:2]

    meta: dict[str, Any] = {
        "width": int(cw),
        "height": int(ch),
        "crop_box": (x0, y0, x1 - x0, y1 - y0),
        "max_edge": cap,
        "jpeg_quality": int(jpeg_quality),
    }

    # 1. Pillow JPEG q80 path
    try:
        from PIL import Image  # type: ignore[import-not-found]

        pil_img = Image.fromarray(cropped, mode="RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
        out = buf.getvalue()
        meta["encoder"] = "pillow"
        meta["bytes"] = len(out)
        return out, "image/jpeg", meta
    except ImportError:
        pass
    except Exception as exc:
        logger.debug("Pillow ROI JPEG encode failed (%s); using fallback", exc)

    # 2. macOS built-in `sips` zero-dependency JPEG q80
    png_bytes = _encode_rgb_array_to_png(cropped)
    if sys.platform == "darwin" and shutil.which("sips"):
        with tempfile.TemporaryDirectory(prefix="perla_roi_") as tmp_dir:
            src_png = Path(tmp_dir) / "roi.png"
            out_jpg = Path(tmp_dir) / "roi.jpg"
            src_png.write_bytes(png_bytes)
            try:
                proc = subprocess.run(
                    [
                        "sips",
                        "-s",
                        "format",
                        "jpeg",
                        "-s",
                        "formatOptions",
                        str(int(jpeg_quality)),
                        str(src_png),
                        "--out",
                        str(out_jpg),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                    check=False,
                )
                if proc.returncode == 0 and out_jpg.is_file() and out_jpg.stat().st_size > 0:
                    jpg_bytes = out_jpg.read_bytes()
                    meta["encoder"] = "sips"
                    meta["bytes"] = len(jpg_bytes)
                    return jpg_bytes, "image/jpeg", meta
            except Exception as exc:
                logger.debug("sips ROI JPEG encode failed: %s", exc)

    # 3. Cross-platform pure-Python PNG fallback
    meta["encoder"] = "pure_png"
    meta["bytes"] = len(png_bytes)
    return png_bytes, "image/png", meta


def is_visual_element_query(question: str) -> bool:
    """Return True if the user asks about visual elements (charts, diagrams, plots, UI layout)."""
    return bool(_VISUAL_QUERY_RE.search(question or ""))


def _estimate_text_tokens(text: str) -> int:
    clean = (text or "").strip()
    if not clean:
        return 0
    return max(1, math.ceil(len(clean) / 4.0))


def _estimate_roi_image_tokens(width: int, height: int) -> int:
    """Estimate vision tokens for a cropped ROI image (~180-420 tokens vs 1600+ full screen)."""
    area = max(1, int(width) * int(height))
    return int(max(180, min(420, round(area / 900.0) + 120)))


def build_low_token_screen_context(
    question: str,
    *,
    metadata: Optional[WindowMetadata] = None,
    timeline_entries: Sequence[TimelineEntry] = (),
    latest_ocr_lines: Sequence[str] = (),
    active_roi: Any = None,
    full_image_bytes: Any = None,
    max_text_chars: int = DEFAULT_MAX_TEXT_CONTEXT_CHARS,
    roi_pad_px: int = DEFAULT_ROI_PAD_PX,
    roi_max_edge: int = DEFAULT_ROI_MAX_EDGE,
    jpeg_quality: int = DEFAULT_ROI_JPEG_QUALITY,
    baseline_tokens: int = BASELINE_FULL_SCREEN_TOKENS,
) -> LowTokenContext:
    """Build an ultra-low-token context for cloud LLM consumption.

    Rules:
    - **Text-first rule**: For code, terminal, tables, numbers, docs -> compact `<=1200 char`
      delta-text summary with NO image attached (`mode="text_delta"`).
    - **ROI-crop rule**: When the user asks about visual elements (`chart`, `graph`, `candlestick`,
      `diagram`, `plot`, `ui`, `layout`, `screenshot`, `box`) OR OCR text is sparse, attach ONLY
      a padded `<=640px` JPEG q80 ROI crop (`mode="roi_crop"`).
    - **Metadata-only fallback**: When neither OCR text nor image is available (`mode="metadata_only"`).
    """
    header_parts: list[str] = []
    if metadata is not None:
        if metadata.app_name:
            header_parts.append(f"App: {metadata.app_name}")
        if metadata.window_title:
            header_parts.append(f"Title: {metadata.window_title}")
        if metadata.tab_url:
            header_parts.append(f"URL: {metadata.tab_url}")
    header = " | ".join(header_parts)

    # Collect compact unique recent lines (preferring newest delta timeline lines)
    collected_lines: list[str] = []
    seen_lines: set[str] = set()
    for entry in reversed(list(timeline_entries)):
        for line in entry.delta_lines:
            norm = _normalize_ocr_line(line)
            if norm and norm not in seen_lines:
                seen_lines.add(norm)
                collected_lines.append(norm)
    for line in latest_ocr_lines:
        norm = _normalize_ocr_line(line)
        if norm and norm not in seen_lines:
            seen_lines.add(norm)
            collected_lines.append(norm)

    body_text = "\n".join(collected_lines)
    ocr_is_sparse = len(body_text.strip()) < SPARSE_OCR_CHAR_THRESHOLD
    wants_visual = is_visual_element_query(question)

    # Construct capped text context (`<= max_text_chars`)
    cap = max(120, int(max_text_chars))
    if header and body_text:
        full_text = f"[{header}]\n{body_text}"
    elif body_text:
        full_text = body_text
    else:
        full_text = f"[{header}]" if header else ""

    if len(full_text) > cap:
        full_text = full_text[: cap - 14].rstrip() + " ... [clipped]"

    # ROI-crop mode: visual query OR sparse OCR, when an image is available
    if (wants_visual or ocr_is_sparse) and full_image_bytes is not None:
        try:
            roi_bytes, roi_mime, roi_meta = crop_roi_image(
                full_image_bytes,
                active_roi=active_roi,
                pad_px=roi_pad_px,
                max_edge=roi_max_edge,
                jpeg_quality=jpeg_quality,
            )
            rw = int(roi_meta.get("width", roi_max_edge))
            rh = int(roi_meta.get("height", roi_max_edge))
            est_tokens = _estimate_text_tokens(full_text) + _estimate_roi_image_tokens(rw, rh)
            saved_pct = round(max(0.0, (1.0 - est_tokens / float(max(1, baseline_tokens))) * 100.0), 1)
            return LowTokenContext(
                mode="roi_crop",
                text_context=full_text,
                roi_image_bytes=roi_bytes,
                roi_mime_type=roi_mime,
                estimated_tokens=est_tokens,
                tokens_saved_pct=saved_pct,
                baseline_tokens=baseline_tokens,
                roi_dimensions=(rw, rh),
            )
        except Exception as exc:
            logger.debug("ROI crop failed (%s); falling back to text/metadata", exc)

    # Text-first mode (NO image attached!)
    if not ocr_is_sparse:
        est_tokens = _estimate_text_tokens(full_text)
        saved_pct = round(max(0.0, (1.0 - est_tokens / float(max(1, baseline_tokens))) * 100.0), 1)
        return LowTokenContext(
            mode="text_delta",
            text_context=full_text,
            roi_image_bytes=None,
            roi_mime_type="",
            estimated_tokens=est_tokens,
            tokens_saved_pct=saved_pct,
            baseline_tokens=baseline_tokens,
        )

    # Metadata-only mode
    meta_text = f"[{header}]" if header else "No screen context available."
    est_tokens = _estimate_text_tokens(meta_text)
    saved_pct = round(max(0.0, (1.0 - est_tokens / float(max(1, baseline_tokens))) * 100.0), 1)
    return LowTokenContext(
        mode="metadata_only",
        text_context=meta_text,
        roi_image_bytes=None,
        roi_mime_type="",
        estimated_tokens=est_tokens,
        tokens_saved_pct=saved_pct,
        baseline_tokens=baseline_tokens,
    )


# ---------------------------------------------------------------------------
# Default macOS Thumbnail / Metadata Helpers (safe cross-platform)
# ---------------------------------------------------------------------------

def _default_capture_thumbnail(window_id: Optional[int] = None) -> Optional[bytes]:
    """Capture a tiny 160x90 thumbnail on macOS; returns `None` on unsupported platforms."""
    if sys.platform != "darwin":
        return None
    with tempfile.TemporaryDirectory(prefix="perla_thumb_") as tmp_dir:
        raw_png = Path(tmp_dir) / "raw.png"
        small_png = Path(tmp_dir) / "thumb.png"
        cmd = (
            ["screencapture", "-l", str(int(window_id)), "-x", str(raw_png)]
            if window_id and int(window_id) > 0
            else ["screencapture", "-x", str(raw_png)]
        )
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1.5, check=False)
            if proc.returncode != 0 or not raw_png.is_file() or raw_png.stat().st_size == 0:
                return None
            if shutil.which("sips"):
                s_proc = subprocess.run(
                    [
                        "sips",
                        "-z",
                        str(THUMB_HEIGHT),
                        str(THUMB_WIDTH),
                        str(raw_png),
                        "--out",
                        str(small_png),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                if s_proc.returncode == 0 and small_png.is_file():
                    return small_png.read_bytes()
            return raw_png.read_bytes()
        except Exception:
            return None


def _default_window_bounds(wid: Optional[int]) -> Optional[tuple[float, float, float, float]]:
    if wid is None or wid <= 0:
        return None
    try:
        from perla.ui.guided_tour import resolve_window_bounds

        return resolve_window_bounds(int(wid))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# LowTokenScreenWatcher — Unified 5-Layer Pipeline
# ---------------------------------------------------------------------------

class LowTokenScreenWatcher:
    """5-Layer zero-token continuous screen watcher with thread-safe polling and single-tick mode."""

    def __init__(
        self,
        *,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        pixel_change_threshold: float = DEFAULT_PIXEL_CHANGE_THRESHOLD,
        stuck_threshold_s: float = DEFAULT_STUCK_THRESHOLD_S,
        trigger_cooldown_s: float = DEFAULT_TRIGGER_COOLDOWN_S,
        ring_buffer_size: int = DEFAULT_RING_BUFFER_SIZE,
        timeline_path: Optional[Union[str, Path]] = None,
        max_timeline_file_lines: int = DEFAULT_TIMELINE_FILE_MAX_LINES,
        blocked_apps: Optional[Sequence[str]] = None,
        # Injectable hooks for deterministic cross-platform unit testing
        privacy_fn: Optional[Callable[[], Any]] = None,
        window_meta_fn: Optional[Callable[[], Any]] = None,
        capture_thumb_fn: Optional[Callable[[Optional[WindowMetadata]], Any]] = None,
        capture_full_fn: Optional[Callable[[Optional[WindowMetadata]], Any]] = None,
        ocr_fn: Optional[Callable[[Any, Optional[tuple[float, float, float, float]]], list[OCRTextBox]]] = None,
        ax_text_fn: Optional[Callable[[Optional[WindowMetadata]], list[str]]] = None,
        on_trigger: Optional[Callable[[ScreenTrigger], None]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.poll_interval_s = max(0.1, float(poll_interval_s))
        self.pixel_change_threshold = max(0.0, min(1.0, float(pixel_change_threshold)))
        self.stuck_threshold_s = max(1.0, float(stuck_threshold_s))
        self.trigger_cooldown_s = max(0.0, float(trigger_cooldown_s))
        self.max_timeline_file_lines = max(1, int(max_timeline_file_lines))
        self.timeline_path: Optional[Path] = (
            Path(timeline_path).expanduser() if timeline_path is not None else None
        )
        self._blocked_apps: frozenset[str] = (
            frozenset(a.strip().lower() for a in blocked_apps if a and a.strip())
            if blocked_apps is not None
            else DEFAULT_WATCHER_BLOCKED_APPS
        )

        self._privacy_fn = privacy_fn
        self._window_meta_fn = window_meta_fn
        self._capture_thumb_fn = capture_thumb_fn
        self._capture_full_fn = capture_full_fn
        self._ocr_fn = ocr_fn
        self._ax_text_fn = ax_text_fn
        self._on_trigger = on_trigger
        self._clock = clock_fn or time.monotonic

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._timeline: deque[TimelineEntry] = deque(maxlen=max(1, int(ring_buffer_size)))
        self._last_meta: Optional[WindowMetadata] = None
        self._last_thumb: Optional[np.ndarray] = None
        self._last_dhash: int = 0
        self._last_ocr_lines: list[str] = []
        self._last_ocr_boxes: list[OCRTextBox] = []
        self._last_full_frame: Any = None
        self._dwell_start_mono: Optional[float] = None
        self._last_trigger_times: dict[str, float] = {}

    @property
    def is_running(self) -> bool:
        t = self._thread
        return bool(t is not None and t.is_alive())

    @property
    def timeline(self) -> list[TimelineEntry]:
        with self._lock:
            return list(self._timeline)

    @property
    def latest_metadata(self) -> Optional[WindowMetadata]:
        with self._lock:
            return self._last_meta

    @property
    def latest_ocr_boxes(self) -> list[OCRTextBox]:
        with self._lock:
            return list(self._last_ocr_boxes)

    # ------------------------------------------------------------------
    # Layer 0: Privacy & Metadata Gate
    # ------------------------------------------------------------------

    def _is_blocked_watcher_app(self, app_name: str, window_title: str) -> bool:
        app_low = (app_name or "").strip().lower()
        title_low = (window_title or "").strip().lower()
        for tok in self._blocked_apps:
            if tok and (tok == app_low or tok in app_low or tok in title_low):
                return True
        return False

    def _evaluate_layer0(self) -> tuple[VisionPrivacyDecision, WindowMetadata]:
        meta_dict: dict[str, Any] = {}
        decision: Optional[VisionPrivacyDecision] = None

        if self._privacy_fn is not None:
            raw = self._privacy_fn()
            if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], VisionPrivacyDecision):
                decision = raw[0]
                if isinstance(raw[1], dict):
                    meta_dict.update(raw[1])
            elif isinstance(raw, VisionPrivacyDecision):
                decision = raw
            elif isinstance(raw, bool):
                decision = VisionPrivacyDecision(
                    allowed=raw,
                    reason="" if raw else "Blocked by privacy gate.",
                    blocked_category="" if raw else "privacy_gate",
                )

        if self._window_meta_fn is not None:
            wraw = self._window_meta_fn()
            if isinstance(wraw, WindowMetadata):
                meta_dict.setdefault("app_name", wraw.app_name)
                meta_dict.setdefault("window_title", wraw.window_title)
                meta_dict.setdefault("tab_url", wraw.tab_url)
                meta_dict.setdefault("window_bounds", wraw.window_bounds)
                meta_dict.setdefault("window_id", wraw.window_id)
            elif isinstance(wraw, dict):
                for k, v in wraw.items():
                    if v is not None and (k not in meta_dict or not meta_dict[k]):
                        meta_dict[k] = v

        if self._privacy_fn is None and self._window_meta_fn is None:
            decision, active_meta = check_active_screen_privacy()
            meta_dict.update(active_meta)
            wid = _get_macos_active_window_id() if sys.platform == "darwin" else None
            if wid is not None:
                meta_dict["window_id"] = wid
                meta_dict["window_bounds"] = _default_window_bounds(wid)

        app_name = str(meta_dict.get("app_name") or "").strip()
        window_title = str(meta_dict.get("window_title") or "").strip()
        tab_url = str(meta_dict.get("tab_url") or "").strip()
        raw_bounds = meta_dict.get("window_bounds")
        bounds: Optional[tuple[float, float, float, float]] = None
        if isinstance(raw_bounds, (tuple, list)) and len(raw_bounds) == 4:
            bounds = tuple(float(v) for v in raw_bounds)  # type: ignore[assignment]
        wid_raw = meta_dict.get("window_id")
        wid_val = int(wid_raw) if isinstance(wid_raw, int) and not isinstance(wid_raw, bool) else None

        meta = WindowMetadata(
            app_name=app_name,
            window_title=window_title,
            tab_url=tab_url,
            window_bounds=bounds,
            window_id=wid_val,
        )

        # Evaluate privacy rules if not already explicitly blocked
        if decision is None:
            decision = check_vision_privacy(
                app_name=app_name,
                window_title=window_title,
                tab_url=tab_url,
            )
        if decision.allowed and self._is_blocked_watcher_app(app_name, window_title):
            decision = VisionPrivacyDecision(
                allowed=False,
                blocked_category="private_app",
                reason=f"Privacy gate blocked sensitive app: {app_name or window_title}.",
            )
        return decision, meta

    # ------------------------------------------------------------------
    # Layer 3: Local Zero-Token Trigger / Stuck & Error Heuristics
    # ------------------------------------------------------------------

    def detect_local_triggers(
        self,
        delta_text: Union[str, Sequence[str]],
        dwell_seconds: float,
        *,
        now: Optional[float] = None,
    ) -> Optional[ScreenTrigger]:
        """Detect compiler/runtime errors or Study Mode dwell with cooldown deduplication."""
        now_mono = self._clock() if now is None else float(now)
        if isinstance(delta_text, str):
            lines = [ln for ln in delta_text.splitlines() if ln.strip()]
        else:
            lines = [str(ln).strip() for ln in delta_text if str(ln).strip()]

        # 1. Error / traceback heuristic (highest priority)
        primary_pattern = ""
        matched_all: list[str] = []
        seen_matched: set[str] = set()
        for pattern_name, regex in _ERROR_TRIGGER_PATTERNS:
            hits = [ln for ln in lines if regex.search(ln)]
            if hits:
                if not primary_pattern:
                    primary_pattern = pattern_name
                for ln in hits:
                    if ln not in seen_matched:
                        seen_matched.add(ln)
                        matched_all.append(ln)

        if primary_pattern and matched_all:
            sig_body = "|".join(ln[:80].lower() for ln in matched_all[:3])
            sig = f"error:{primary_pattern}:{sig_body}"
            last_fired = self._last_trigger_times.get(sig)
            if last_fired is None or (now_mono - last_fired) >= self.trigger_cooldown_s:
                self._last_trigger_times[sig] = now_mono
                return ScreenTrigger(
                    kind="error",
                    summary=f"Detected {primary_pattern}: {matched_all[0][:140]}",
                    matched_lines=matched_all[:5],
                    pattern=primary_pattern,
                    dwell_seconds=max(0.0, float(dwell_seconds)),
                    timestamp=time.time(),
                )
            return None

        # 2. Study Mode dwell / stuck heuristic
        dwell = max(0.0, float(dwell_seconds))
        if dwell >= self.stuck_threshold_s:
            sig = "dwell"
            last_fired = self._last_trigger_times.get(sig)
            if last_fired is None or (now_mono - last_fired) >= self.trigger_cooldown_s:
                self._last_trigger_times[sig] = now_mono
                return ScreenTrigger(
                    kind="dwell",
                    summary=f"User dwelled on same screen for {dwell:.0f}s.",
                    matched_lines=[],
                    pattern="dwell_threshold",
                    dwell_seconds=dwell,
                    timestamp=time.time(),
                )

        return None

    # ------------------------------------------------------------------
    # Bounded 0o600 Timeline Persistence
    # ------------------------------------------------------------------

    def _append_timeline_file(self, entry: TimelineEntry) -> None:
        if self.timeline_path is None:
            return
        try:
            path = self.timeline_path
            path.parent.mkdir(parents=True, exist_ok=True)
            existing: list[str] = []
            if path.is_file():
                try:
                    existing = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                except OSError:
                    existing = []
            existing.append(json.dumps(entry.to_json_dict(), ensure_ascii=False))
            bounded = existing[-self.max_timeline_file_lines :]
            payload = "\n".join(bounded) + "\n"

            fd, tmp_name = tempfile.mkstemp(prefix=".perla_tl_", dir=str(path.parent))
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                os.replace(tmp_name, path)
                try:
                    os.chmod(path, 0o600)
                except OSError:
                    pass
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except Exception as exc:
            logger.debug("Failed writing screen timeline file: %s", exc)

    # ------------------------------------------------------------------
    # Single-Tick Execution (Layers 0 -> 1 -> 2 -> 3)
    # ------------------------------------------------------------------

    def poll_once(self) -> PollResult:
        """Execute one deterministic 5-layer watcher tick (Layers 0-3)."""
        with self._lock:
            now_mono = self._clock()

            # Layer 0 — Privacy & App/Window Metadata Gate
            decision, meta = self._evaluate_layer0()
            if not decision.allowed:
                # Reset dwell timer on privacy pause; NEVER capture, NEVER OCR, NEVER log.
                self._dwell_start_mono = None
                return PollResult(
                    status="privacy_blocked",
                    privacy_reason=decision.reason,
                    metadata=meta,
                )

            meta_changed = self._last_meta is None or meta.signature() != self._last_meta.signature()
            if meta_changed or self._dwell_start_mono is None:
                self._dwell_start_mono = now_mono
            dwell_seconds = max(0.0, now_mono - self._dwell_start_mono)

            # Layer 1 — Tiny 160x90 Thumbnail Capture & Perceptual Diff
            if self._capture_thumb_fn is not None:
                raw_thumb = self._capture_thumb_fn(meta)
            else:
                raw_thumb = _default_capture_thumbnail(meta.window_id)

            if raw_thumb is None:
                self._last_meta = meta
                trigger = self.detect_local_triggers([], dwell_seconds, now=now_mono)
                if trigger is not None and self._on_trigger is not None:
                    try:
                        self._on_trigger(trigger)
                    except Exception:
                        pass
                return PollResult(
                    status="capture_unavailable",
                    metadata=meta,
                    dwell_seconds=dwell_seconds,
                    trigger=trigger,
                )

            curr_thumb = _to_grayscale_float(raw_thumb, width=THUMB_WIDTH, height=THUMB_HEIGHT)
            if curr_thumb is None:
                self._last_meta = meta
                return PollResult(
                    status="capture_unavailable",
                    metadata=meta,
                    dwell_seconds=dwell_seconds,
                )

            curr_dhash = compute_dhash(curr_thumb)
            if self._last_thumb is None:
                pixel_delta = 1.0
                dhash_dist = 64
            else:
                pixel_delta = compute_frame_delta(self._last_thumb, curr_thumb)
                dhash_dist = dhash_hamming_distance(self._last_dhash, curr_dhash)

            # Skip Layer 2 completely if pixel delta < threshold AND metadata unchanged
            if (
                self._last_thumb is not None
                and pixel_delta < self.pixel_change_threshold
                and not meta_changed
            ):
                trigger = self.detect_local_triggers([], dwell_seconds, now=now_mono)
                if trigger is not None and self._on_trigger is not None:
                    try:
                        self._on_trigger(trigger)
                    except Exception:
                        pass
                return PollResult(
                    status="unchanged",
                    metadata=meta,
                    pixel_delta=pixel_delta,
                    dhash_distance=dhash_dist,
                    dwell_seconds=dwell_seconds,
                    trigger=trigger,
                )

            # Significant change occurred -> update Layer 1 state & reset dwell on real screen change
            if pixel_delta >= self.pixel_change_threshold or meta_changed:
                self._dwell_start_mono = now_mono
                dwell_seconds = 0.0
            self._last_thumb = curr_thumb
            self._last_dhash = curr_dhash
            self._last_meta = meta

            # Layer 2 — On-Device OCR + optional AXUIElement + Rolling Text-Delta Timeline
            full_frame = raw_thumb
            if self._capture_full_fn is not None:
                try:
                    captured_full = self._capture_full_fn(meta)
                    if captured_full is not None:
                        full_frame = captured_full
                except Exception as exc:
                    logger.debug("Full frame capture hook failed: %s", exc)
            self._last_full_frame = full_frame

            ocr_boxes: list[OCRTextBox] = []
            if self._ocr_fn is not None:
                ocr_boxes = list(self._ocr_fn(full_frame, None) or [])
            elif isinstance(full_frame, (bytes, bytearray, str, Path)):
                ocr_boxes = run_local_vision_ocr(full_frame, roi=None)

            ax_lines: list[str] = []
            if self._ax_text_fn is not None:
                try:
                    ax_lines = list(self._ax_text_fn(meta) or [])
                except Exception as exc:
                    logger.debug("AX text hook failed: %s", exc)

            curr_lines = [b.text for b in ocr_boxes if b.text and b.text.strip()] + ax_lines
            delta_lines = compute_text_delta(self._last_ocr_lines, curr_lines)
            self._last_ocr_boxes = ocr_boxes
            if curr_lines:
                self._last_ocr_lines = [
                    s for s in (_normalize_ocr_line(ln) for ln in curr_lines) if s
                ]

            # Layer 3 — Local Trigger Heuristics
            trigger = self.detect_local_triggers(delta_lines, dwell_seconds, now=now_mono)

            if delta_lines:
                entry = TimelineEntry(
                    timestamp=time.time(),
                    app_name=meta.app_name,
                    window_title=meta.window_title,
                    tab_url=meta.tab_url,
                    delta_lines=delta_lines,
                    pixel_delta=pixel_delta,
                    trigger_kind=trigger.kind if trigger else "",
                )
                self._timeline.append(entry)
                self._append_timeline_file(entry)

            if trigger is not None and self._on_trigger is not None:
                try:
                    self._on_trigger(trigger)
                except Exception:
                    pass

            return PollResult(
                status="updated",
                metadata=meta,
                pixel_delta=pixel_delta,
                dhash_distance=dhash_dist,
                delta_lines=delta_lines,
                ocr_boxes=ocr_boxes,
                trigger=trigger,
                dwell_seconds=dwell_seconds,
            )

    # ------------------------------------------------------------------
    # Layer 4 Convenience Wrapper
    # ------------------------------------------------------------------

    def build_low_token_screen_context(
        self,
        question: str,
        *,
        active_roi: Any = None,
        full_image_bytes: Any = None,
        max_text_chars: int = DEFAULT_MAX_TEXT_CONTEXT_CHARS,
        roi_pad_px: int = DEFAULT_ROI_PAD_PX,
        roi_max_edge: int = DEFAULT_ROI_MAX_EDGE,
        jpeg_quality: int = DEFAULT_ROI_JPEG_QUALITY,
    ) -> LowTokenContext:
        """Build an ultra-low-token cloud context from the watcher's live rolling state."""
        with self._lock:
            meta = self._last_meta
            entries = list(self._timeline)
            latest_lines = list(self._last_ocr_lines)
            img = full_image_bytes if full_image_bytes is not None else self._last_full_frame
        return build_low_token_screen_context(
            question,
            metadata=meta,
            timeline_entries=entries,
            latest_ocr_lines=latest_lines,
            active_roi=active_roi,
            full_image_bytes=img,
            max_text_chars=max_text_chars,
            roi_pad_px=roi_pad_px,
            roi_max_edge=roi_max_edge,
            jpeg_quality=jpeg_quality,
        )

    # ------------------------------------------------------------------
    # Background Polling Thread
    # ------------------------------------------------------------------

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception as exc:
                logger.debug("LowTokenScreenWatcher tick error: %s", exc)
            if self._stop_event.wait(self.poll_interval_s):
                break

    def start(self) -> None:
        """Start the background polling thread (idempotent)."""
        with self._lock:
            if self.is_running:
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="perla-screen-watcher",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the background polling thread cleanly."""
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=max(0.1, float(timeout)))
        self._thread = None


__all__ = [
    "BASELINE_FULL_SCREEN_TOKENS",
    "DEFAULT_PIXEL_CHANGE_THRESHOLD",
    "DEFAULT_POLL_INTERVAL_S",
    "DEFAULT_STUCK_THRESHOLD_S",
    "DEFAULT_TRIGGER_COOLDOWN_S",
    "DEFAULT_WATCHER_BLOCKED_APPS",
    "LowTokenContext",
    "LowTokenScreenWatcher",
    "OCRTextBox",
    "PollResult",
    "ScreenTrigger",
    "THUMB_HEIGHT",
    "THUMB_WIDTH",
    "TimelineEntry",
    "WindowMetadata",
    "build_low_token_screen_context",
    "compute_dhash",
    "compute_frame_delta",
    "compute_text_delta",
    "crop_roi_image",
    "dhash_hamming_distance",
    "is_visual_element_query",
    "run_local_vision_ocr",
]
