"""Unmocked regression tests for Wave A:
  - Feature #1: $0 100% Offline Neural Voice (`sherpa-onnx` Piper Hindi / Kokoro-82M)
  - Feature #2: 24h Privacy-Filtered Rolling Clipboard & Context Memory
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import stat
import tarfile
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from perla.audio.playback import AudioPlayback
from perla.bridge.telegram import TelegramBridge
from perla.config import PerlaConfig, load_config
from perla.doctor import _check_sherpa_offline_tts, run_doctor
from perla.live_pty import PerlaLivePTY
from perla.memory import clipboard_memory as clipboard_memory_mod
from perla.memory.clipboard_memory import (
    ClipboardMemoryManager,
    is_safe_open_url,
    should_skip_clipboard_entry,
)
from perla.tts import sherpa_tts as sherpa_tts_mod
from perla.tts.macos_fallback import MacOSFallbackTTS
from perla.tts.sherpa_tts import (
    ROMAN_HINDI_TO_DEVANAGARI,
    SherpaOfflineTTSEngine,
    discover_offline_tts_layout,
    transliterate_hinglish_for_hindi_tts,
)
from perla.utils import model_provisioner
from perla.utils.model_provisioner import (
    ALL_NEURAL_MODELS,
    NEURAL_MODELS,
    OPTIONAL_NEURAL_MODELS,
    NeuralModelSpec,
    discover_offline_tts_model_dir,
    get_models_status,
    is_valid_offline_tts_model_dir,
    normalize_model_keys,
    provision_models,
    validate_download_url,
)


def _create_piper_hindi_dir(root: Path, name: str = "vits-piper-hi_IN-priyamvada-medium") -> Path:
    d = root / name
    (d / "espeak-ng-data").mkdir(parents=True, exist_ok=True)
    (d / "espeak-ng-data" / "phontab").write_bytes(b"phontab-data")
    (d / "hi_IN-priyamvada-medium.onnx").write_bytes(b"piper-onnx-weights")
    (d / "tokens.txt").write_text("_ 0\na 1\n", encoding="utf-8")
    return d


def _create_kokoro_dir(root: Path, name: str = "kokoro-en-v0_19") -> Path:
    d = root / name
    (d / "espeak-ng-data").mkdir(parents=True, exist_ok=True)
    (d / "espeak-ng-data" / "phontab").write_bytes(b"phontab-data")
    (d / "model.onnx").write_bytes(b"kokoro-onnx-weights")
    (d / "voices.bin").write_bytes(b"kokoro-voices-bin")
    (d / "tokens.txt").write_text("_ 0\na 1\n", encoding="utf-8")
    return d


def _build_valid_piper_tar_bz2(root_name: str = "vits-piper-hi_IN-priyamvada-medium") -> bytes:
    buf = io.BytesIO()
    files = {
        f"{root_name}/tokens.txt": b"_ 0\na 1\n",
        f"{root_name}/hi_IN-priyamvada-medium.onnx": b"piper-hindi-onnx-bytes" * 16,
        f"{root_name}/espeak-ng-data/phontab": b"espeak-data-bytes",
    }
    with tarfile.open(fileobj=buf, mode="w:bz2") as tf:
        for dname in (root_name, f"{root_name}/espeak-ng-data"):
            di = tarfile.TarInfo(name=dname)
            di.type = tarfile.DIRTYPE
            di.mode = 0o755
            tf.addfile(di)
        for fname, data in files.items():
            ti = tarfile.TarInfo(name=fname)
            ti.size = len(data)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


class _LocalTarServer:
    def __init__(self, routes: dict[str, bytes]) -> None:
        self.routes = dict(routes)
        self.hits: dict[str, int] = {}
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_LocalTarServer":
        srv = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):  # noqa: N802
                payload = srv.routes.get(self.path)
                srv.hits[self.path] = srv.hits.get(self.path, 0) + 1
                if payload is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class _InProcessOfflineTts:
    """Deterministic in-process TTS double matching `sherpa_onnx.OfflineTts` API."""

    def __init__(self, sample_rate: int = 22050) -> None:
        self.sample_rate = sample_rate
        self.calls: list[dict] = []

    def generate(self, text: str, sid: int = 0, speed: float = 1.0, callback=None):
        self.calls.append({"text": text, "sid": sid, "speed": speed})
        pcm = np.linspace(-0.25, 0.25, 8192, dtype=np.float32)
        if callback is not None:
            keep_going = callback(pcm[:2048], 0.5)
            if keep_going == 0:
                return types.SimpleNamespace(samples=np.zeros(0, dtype=np.float32), sample_rate=self.sample_rate)
        return types.SimpleNamespace(samples=pcm, sample_rate=self.sample_rate)


# =============================================================================
# Feature #1: Offline Neural TTS (`sherpa-onnx` Piper Hindi / Kokoro-82M)
# =============================================================================


class TestOfflineTTSProvisionerAndDiscovery:
    def test_optional_offline_tts_manifest_and_backwards_compat(self):
        # Core NEURAL_MODELS contract stays 100% untouched
        assert set(NEURAL_MODELS.keys()) == {"kws", "voiceprint", "smart_turn"}
        assert normalize_model_keys(None) == ["kws", "voiceprint", "smart_turn"]
        assert normalize_model_keys(["all"]) == ["kws", "voiceprint", "smart_turn"]

        # Optional offline_tts entry is verified HTTPS + 64-hex SHA-256
        assert "offline_tts" in OPTIONAL_NEURAL_MODELS
        assert "offline_tts" in ALL_NEURAL_MODELS
        spec = OPTIONAL_NEURAL_MODELS["offline_tts"]
        assert spec.key == "offline_tts"
        assert spec.cli_key == "offline-tts"
        assert spec.archive is True
        assert spec.url == (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
            "vits-piper-hi_IN-priyamvada-medium.tar.bz2"
        )
        assert validate_download_url(spec.url) == spec.url
        assert re.fullmatch(r"[0-9a-f]{64}", spec.sha256)
        assert spec.sha256 == "399d91cc97eb288725633261f26b715f9a971e3bf7ec4fa1d7910cd0080d37eb"
        assert spec.size_bytes == 67_240_610

        # Explicit opt-in selectors resolve cleanly
        assert normalize_model_keys(["offline-tts"]) == ["offline_tts"]
        assert normalize_model_keys(["offline_tts"]) == ["offline_tts"]
        assert normalize_model_keys(["piper"]) == ["offline_tts"]

        # get_models_status keeps 3 core models by default, 4 when include_optional=True
        core_status = get_models_status()
        assert [item["key"] for item in core_status] == ["kws", "voiceprint", "smart_turn"]
        full_status = get_models_status(include_optional=True)
        assert [item["key"] for item in full_status] == ["kws", "voiceprint", "smart_turn", "offline_tts"]

    def test_provision_offline_tts_archive_e2e_and_idempotent_skip(self, tmp_path: Path):
        archive_bytes = _build_valid_piper_tar_bz2()
        models_dir = tmp_path / "models"
        with _LocalTarServer({"/piper.tar.bz2": archive_bytes}) as srv:
            specs = {
                "offline_tts": NeuralModelSpec(
                    key="offline_tts",
                    cli_key="offline-tts",
                    name="Piper Hindi Test",
                    url=f"{srv.base_url}/piper.tar.bz2",
                    filename="vits-piper-hi_IN-priyamvada-medium.tar.bz2",
                    target_name="vits-piper-hi_IN-priyamvada-medium",
                    size_bytes=len(archive_bytes),
                    sha256=hashlib.sha256(archive_bytes).hexdigest(),
                    archive=True,
                    license="MIT",
                    description="Test Piper archive",
                )
            }
            res = provision_models(
                ["offline-tts"],
                models_dir=models_dir,
                specs=specs,
                allow_http_localhost=True,
            )
            assert len(res) == 1
            assert res[0].ok is True and res[0].status == "installed"
            discovered = discover_offline_tts_model_dir(models_dir)
            assert discovered == models_dir / "vits-piper-hi_IN-priyamvada-medium"
            assert is_valid_offline_tts_model_dir(discovered) is True

            # Second run skips with zero network hits
            res2 = provision_models(
                ["offline-tts"],
                models_dir=models_dir,
                specs=specs,
                allow_http_localhost=True,
            )
            assert res2[0].ok is True and res2[0].status == "skipped"
            assert srv.hits["/piper.tar.bz2"] == 1

    def test_safe_noop_when_model_or_sherpa_missing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        # 1. Model directory missing -> safe no-op, never crashes
        empty_models = tmp_path / "empty_models"
        empty_models.mkdir()
        eng = SherpaOfflineTTSEngine(models_dir=empty_models)
        assert eng.discover_model() is None
        assert eng.load() is False
        assert eng.is_loaded is False
        eng.close()  # idempotent

        # 2. Model present, but sherpa_onnx unavailable -> safe no-op
        _create_piper_hindi_dir(empty_models)
        monkeypatch.setattr(sherpa_tts_mod, "_import_sherpa_onnx", lambda: None)
        eng2 = SherpaOfflineTTSEngine(models_dir=empty_models)
        assert eng2.discover_model() is not None
        assert eng2.load() is False
        assert eng2.is_loaded is False

    def test_auto_discovery_piper_and_kokoro_layouts_and_synthesis(self, tmp_path: Path):
        # 1. Piper Hindi VITS auto-discovery from isolated ~/.perla/models/
        iso_models = model_provisioner.get_models_dir()
        piper_dir = _create_piper_hindi_dir(iso_models)
        layout = discover_offline_tts_layout()
        assert layout is not None
        assert layout.kind == "vits"
        assert layout.model_dir == piper_dir
        assert layout.is_hindi is True
        assert layout.data_dir == piper_dir / "espeak-ng-data"

        fake_vits = _InProcessOfflineTts(sample_rate=22050)
        eng_hi = SherpaOfflineTTSEngine(tts_factory=lambda _layout, _cfg: fake_vits)
        assert eng_hi.load() is True
        assert eng_hi.is_loaded is True

        samples, sr = eng_hi.synthesize("Namaste, Python API check kar do", rate="+10%")
        assert sr == 22050
        assert samples.dtype == np.float32
        assert samples.size == 8192
        assert len(fake_vits.calls) == 1
        assert "नमस्ते" in fake_vits.calls[0]["text"]
        assert "कर दो" in fake_vits.calls[0]["text"]
        assert "Python" in fake_vits.calls[0]["text"]
        assert "API" in fake_vits.calls[0]["text"]
        assert abs(fake_vits.calls[0]["speed"] - 1.1) < 1e-4

        # Streaming yields multiple chunks and honors cancel_event
        chunks = list(eng_hi.synthesize_stream("Theek hai. Abhi kaam shuru karo.", rate="-10%"))
        assert len(chunks) >= 2
        assert all(arr.dtype == np.float32 and chunk_sr == 22050 for arr, chunk_sr in chunks)

        cancel = threading.Event()
        cancel.set()
        cancelled_chunks = list(eng_hi.synthesize_stream("Yeh cancel hoga", cancel_event=cancel))
        assert cancelled_chunks == []

        eng_hi.close()
        assert eng_hi.is_loaded is False
        eng_hi.close()  # idempotent

        # 2. Kokoro-82M layout discovery via custom model_dir (does NOT transliterate English)
        kokoro_root = tmp_path / "kokoro_models"
        kokoro_dir = _create_kokoro_dir(kokoro_root)
        k_layout = discover_offline_tts_layout(model_dir=kokoro_dir)
        assert k_layout is not None
        assert k_layout.kind == "kokoro"
        assert k_layout.voices_path == kokoro_dir / "voices.bin"
        assert k_layout.is_hindi is False

        fake_kokoro = _InProcessOfflineTts(sample_rate=24000)
        eng_ko = SherpaOfflineTTSEngine(model_dir=kokoro_dir, tts_factory=lambda _l, _c: fake_kokoro)
        assert eng_ko.load() is True
        k_samples, k_sr = eng_ko.synthesize("Hello, your Python API server is ready.")
        assert k_sr == 24000 and k_samples.size == 8192
        assert fake_kokoro.calls[0]["text"] == "Hello, your Python API server is ready."
        eng_ko.close()

    def test_roman_hindi_transliteration_preserves_tech_terms(self):
        assert len(ROMAN_HINDI_TO_DEVANAGARI) >= 180

        out = transliterate_hinglish_for_hindi_tts(
            "Namaste bhai, kal subah 9 baje Python FastAPI JSON server restart kar do aur "
            "https://github.com/org/repo/issues/12 ya my_config_file check kar lena, "
            "Docker aur SQLite status batao."
        )
        # Roman-Hindi words converted to Devanagari
        assert "नमस्ते" in out
        assert "भाई" in out
        assert "कल" in out
        assert "सुबह" in out
        assert "बजे" in out
        assert "कर दो" in out
        assert "और" in out
        assert "बताओ" in out
        # English & technical tokens preserved untouched
        assert "Python" in out
        assert "FastAPI" in out
        assert "JSON" in out
        assert "Docker" in out
        assert "SQLite" in out
        assert "https://github.com/org/repo/issues/12" in out
        assert "my_config_file" in out

        # Pure English sentences stay untouched (no false transliteration of "do", "so", "main", "in", "to")
        eng = "Do not modify main branch in Docker or API server."
        assert transliterate_hinglish_for_hindi_tts(eng) == eng


class TestOfflineTTSLivePTYIntegration:
    def test_config_and_live_pty_offline_fallback_before_macos_say(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        piper_dir = _create_piper_hindi_dir(tmp_path / "models")
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            f"ui:\n  enabled: false\ntts:\n  engine: sherpa-offline\n  offline_model_dir: {str(piper_dir)!r}\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        assert cfg.tts.engine == "sherpa-offline"
        assert cfg.tts.offline_model_dir == str(piper_dir)

        # PerlaLivePTY._init_tts creates SherpaOfflineTTSEngine for engine="sherpa-offline"
        pty = PerlaLivePTY(cfg, tmp_path, backend="standalone", config_path=cfg_path, headless=True)
        assert isinstance(pty.tts, SherpaOfflineTTSEngine)
        assert pty.tts.model_dir == str(piper_dir)

        # Now verify automatic fallback: failing Edge-TTS -> SherpaOfflineTTSEngine BEFORE MacOSFallbackTTS!
        class _FailingCloudTTS:
            is_loaded = True

            def synthesize_stream(self, _text, **_kw):
                raise ConnectionError("offline: no internet")

            def synthesize(self, _text, **_kw):
                raise ConnectionError("offline: no internet")

        played_chunks: list[tuple[np.ndarray, int]] = []
        macos_say_calls: list[str] = []

        class _CapturePlayback:
            def play_pcm_stream(self, chunk_iter, sample_rate=24000, on_level=None, cancel_event=None, on_audio_start=None):
                if on_audio_start:
                    on_audio_start()
                for arr, sr in chunk_iter:
                    played_chunks.append((np.asarray(arr), int(sr)))
                return len(played_chunks) > 0

            def stop(self):
                pass

        fake_offline_tts = _InProcessOfflineTts(sample_rate=22050)
        offline_engine = SherpaOfflineTTSEngine(
            model_dir=piper_dir,
            tts_factory=lambda _l, _c: fake_offline_tts,
        )
        pty.tts = _FailingCloudTTS()
        pty._offline_tts = offline_engine
        pty.playback = _CapturePlayback()
        pty.capture = types.SimpleNamespace(drain=lambda: None, stop=lambda: None, using_hardware_aec=True)
        monkeypatch.setattr(
            MacOSFallbackTTS,
            "speak",
            classmethod(lambda cls, text, **kw: macos_say_calls.append(text) or True),
        )

        pty._speak_text("Namaste, server ready hai.", record_latency=False, allow_follow_up=False)

        assert len(played_chunks) > 0
        assert played_chunks[0][1] == 22050
        assert len(fake_offline_tts.calls) == 1
        assert macos_say_calls == [], "Robotic macOS say must NOT run when Sherpa offline neural fallback succeeds"
        pty._cleanup_runtime()

    def test_offline_fallback_error_and_empty_stream_fall_through_to_macos_say(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """P1-1: Real AudioPlayback.play_pcm_stream + failing/empty Sherpa fallback MUST reach MacOSFallbackTTS."""
        piper_dir = _create_piper_hindi_dir(tmp_path / "models")
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            f"ui:\n  enabled: false\ntts:\n  engine: edge\n  offline_model_dir: {str(piper_dir)!r}\n  fallback_to_macos_say: true\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        pty = PerlaLivePTY(cfg, tmp_path, backend="standalone", config_path=cfg_path, headless=True)
        try:
            # 1) When primary self.tts IS already SherpaOfflineTTSEngine, _get_offline_fallback_tts MUST return None
            primary_sherpa = SherpaOfflineTTSEngine(model_dir=piper_dir)
            pty.tts = primary_sherpa
            assert pty._get_offline_fallback_tts() is None

            # 2) Real AudioPlayback.play_pcm_stream MUST return False when chunk_iter raises before stream open
            real_playback = AudioPlayback()

            def _raising_chunks():
                raise RuntimeError("offline synth stream crashed")
                yield  # pragma: no cover

            assert real_playback.play_pcm_stream(_raising_chunks(), sample_rate=22050) is False

            # 3) End-to-end: cloud TTS fails -> offline neural fallback raises -> MUST fall through to MacOSFallbackTTS
            class _FailingCloudTTS:
                is_loaded = True

                def synthesize_stream(self, _text, **_kw):
                    raise ConnectionError("offline")

                def synthesize(self, _text, **_kw):
                    raise ConnectionError("offline")

            class _RaisingOfflineTTS:
                is_loaded = True
                sample_rate = 22050

                def load(self):
                    return True

                def synthesize_stream(self, _text, **_kw):
                    raise RuntimeError("sherpa crash")
                    yield  # pragma: no cover

            class _EmptyOfflineTTS:
                is_loaded = True
                sample_rate = 22050

                def load(self):
                    return True

                def synthesize_stream(self, _text, **_kw):
                    if False:
                        yield  # pragma: no cover

            macos_say_calls: list[str] = []
            monkeypatch.setattr(
                MacOSFallbackTTS,
                "speak",
                classmethod(lambda cls, text, **kw: macos_say_calls.append(text) or True),
            )
            monkeypatch.setattr("perla.live_pty.sys.platform", "darwin")

            pty.tts = _FailingCloudTTS()
            pty.playback = real_playback
            pty.capture = types.SimpleNamespace(drain=lambda: None, stop=lambda: None, using_hardware_aec=True)

            # Case A: offline fallback raises inside stream
            pty._offline_tts = _RaisingOfflineTTS()
            pty._speak_text("Fallback test raising stream.", record_latency=False, allow_follow_up=False)
            assert len(macos_say_calls) == 1
            assert "Fallback test raising stream" in macos_say_calls[0]

            # Case B: offline fallback produces 0 audio samples (empty stream)
            pty._offline_tts = _EmptyOfflineTTS()
            pty._speak_text("Fallback test empty stream.", record_latency=False, allow_follow_up=False)
            assert len(macos_say_calls) == 2
            assert "Fallback test empty stream" in macos_say_calls[1]
        finally:
            pty._cleanup_runtime()

    def test_doctor_recognizes_sherpa_offline_tts_engine(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """P2-7: perla-doctor recognizes tts.engine: sherpa-offline on both macOS and Windows branches."""
        import importlib.util

        piper_dir = _create_piper_hindi_dir(tmp_path / "models")
        cfg_ready = PerlaConfig()
        cfg_ready.tts.engine = "sherpa-offline"
        cfg_ready.tts.offline_model_dir = str(piper_dir)

        orig_find_spec = importlib.util.find_spec
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *a, **kw: object() if name == "sherpa_onnx" else orig_find_spec(name, *a, **kw),
        )

        # Ready model + sherpa_onnx -> OK with Sherpa Offline detail
        chk_ok = _check_sherpa_offline_tts(cfg_ready)
        assert chk_ok["name"] == "TTS Engine"
        assert chk_ok["ok"] is True
        assert "Sherpa Offline Neural" in chk_ok["detail"]
        assert piper_dir.name in chk_ok["detail"]

        # Missing model -> ok=False with provisioning fix hint
        cfg_missing = PerlaConfig()
        cfg_missing.tts.engine = "sherpa-offline"
        cfg_missing.tts.offline_model_dir = str(tmp_path / "does_not_exist")
        chk_miss = _check_sherpa_offline_tts(cfg_missing)
        assert chk_miss["ok"] is False
        assert "offline-tts" in chk_miss["fix"]

        # Verify run_doctor() actually routes sherpa-offline through TTS Engine check (NOT macOS say / Edge)
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(
            f"tts:\n  engine: sherpa-offline\n  offline_model_dir: {str(piper_dir)!r}\n",
            encoding="utf-8",
        )
        report = run_doctor(cfg_file, check_screen=False)
        tts_checks = [c for c in report["checks"] if c["name"] == "TTS Engine"]
        assert len(tts_checks) == 1
        assert tts_checks[0]["ok"] is True
        assert "Sherpa Offline Neural" in tts_checks[0]["detail"]


# =============================================================================
# Feature #2: 24h Privacy-Filtered Rolling Clipboard & Context Memory
# =============================================================================


class TestClipboardMemoryPrivacyAndPersistence:
    def test_conftest_isolates_default_clipboard_path(self):
        real_home_path = Path.home() / ".perla" / "clipboard_history.json"
        assert clipboard_memory_mod.DEFAULT_CLIPBOARD_HISTORY_PATH != real_home_path

    def test_atomic_0600_persistence_live_reload_ttl_and_max_60_cap(self, tmp_path: Path):
        now = [1_700_000_000.0]
        hist_path = tmp_path / "clipboard_history.json"
        mgr = ClipboardMemoryManager(path=hist_path, clock_fn=lambda: now[0])

        # Record 70 distinct entries -> capped at 60 newest
        for idx in range(70):
            now[0] += 1.0
            entry = mgr.record(f"Clipboard snippet number {idx}", app_name="VSCode")
            assert entry is not None

        assert hist_path.is_file()
        if os.name == "posix":
            mode = stat.S_IMODE(hist_path.stat().st_mode)
            assert mode == 0o600, f"Expected 0600 permissions, got {oct(mode)}"

        # Zero leftover .tmp files
        leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
        assert leftovers == []

        entries = mgr.list_entries()
        assert len(entries) == 60
        assert entries[0].text == "Clipboard snippet number 69"
        assert entries[-1].text == "Clipboard snippet number 10"

        # Second manager sharing same file sees updates via mtime_ns live reload
        mgr2 = ClipboardMemoryManager(path=hist_path, clock_fn=lambda: now[0])
        assert len(mgr2.list_entries()) == 60
        now[0] += 5.0
        mgr.record("Fresh live-reloaded snippet", app_name="Terminal")
        reloaded = mgr2.list_entries(limit=1)
        assert reloaded[0].text == "Fresh live-reloaded snippet"

        # Max chars truncation (2000 chars)
        now[0] += 5.0
        long_entry = mgr.record("A" * 3500, app_name="Notes")
        assert long_entry is not None
        assert len(long_entry.text) == 2000

        # 24h TTL auto-pruning: advance clock by 25 hours -> old entries pruned automatically
        now[0] += 25.0 * 3600.0
        assert mgr.list_entries() == []
        # New entry after TTL persists cleanly
        fresh = mgr.record("Post-TTL entry", app_name="Safari")
        assert fresh is not None
        assert len(mgr.list_entries()) == 1

    def test_sha256_dedup_zero_disk_io_on_unchanged_polls(self, tmp_path: Path):
        clip_val = ["https://docs.python.org/3/library/urllib.parse.html"]
        hist_path = tmp_path / "clip.json"
        mgr = ClipboardMemoryManager(
            path=hist_path,
            reader_fn=lambda: clip_val[0],
            context_fn=lambda: ("Safari", "urllib.parse docs", clip_val[0]),
        )

        first = mgr.poll_once()
        assert first is not None and first.kind == "url"
        writes_after_first = mgr._disk_writes
        assert writes_after_first == 1

        # 10 repeated polls with unchanged clipboard -> ZERO additional disk writes
        for _ in range(10):
            assert mgr.poll_once() is None
        assert mgr._disk_writes == writes_after_first

        # Change clipboard -> writes once more
        clip_val[0] = "Traceback (most recent call last):\n  File 'app.py', line 12\nTypeError: bad arg"
        second = mgr.poll_once()
        assert second is not None and second.kind == "error"
        assert mgr._disk_writes == writes_after_first + 1

    def test_strict_privacy_filter_blocks_apps_titles_secrets_otps_and_passwords(self, tmp_path: Path):
        mgr = ClipboardMemoryManager(path=tmp_path / "privacy_clip.json")

        blocked_cases = [
            # Blocked password manager apps
            ("regular note text", "1Password", "Vault"),
            ("regular note text", "Keychain Access", "login"),
            ("regular note text", "Bitwarden", "Items"),
            ("regular note text", "Passwords", "Apple Passwords"),
            # Blocked private / incognito / banking titles
            ("some copied text", "Google Chrome", "Example - Incognito"),
            ("some copied text", "Safari", "Private Browsing — Bank"),
            ("some copied text", "Google Chrome", "HDFC NetBanking Portal"),
            # API keys / tokens
            ("sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz123456", "Terminal", "zsh"),
            ("ghp_1234567890abcdefghijklmnopqrstuvwxyz", "Terminal", "zsh"),
            ("AIzaSyD-ExampleKey1234567890abcdef", "VSCode", "config"),
            ("xoxb-1234567890-1234567890-abcdefghijkl", "Slack", "general"),
            # Private keys & JWTs
            ("-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA...\n-----END RSA PRIVATE KEY-----", "Terminal", "ssh"),
            ("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U", "Chrome", "DevTools"),
            # Pure 4-8 digit OTP codes
            ("482910", "Messages", "SMS"),
            ("7391", "Messages", "SMS"),
            ("12345678", "Messages", "SMS"),
            ("123-456", "Messages", "SMS"),
            # Single-line high-entropy passwords (both 16-char and shorter 10-12 char)
            ("P@ssw0rd!9xK#2mQ", "Notes", "scratch"),
            ("P@ssw0rd!9", "Notes", "scratch"),
        ]

        for text, app, title in blocked_cases:
            skip, reason = should_skip_clipboard_entry(text, app_name=app, window_title=title)
            assert skip is True, f"Expected skip for ({text!r}, {app!r}, {title!r})"
            assert reason
            assert mgr.record(text, app_name=app, window_title=title) is None

        assert mgr.list_entries() == []

        # P3-3: Secrets inside window_title are redacted before persisting
        redacted_entry = mgr.record(
            "Normal build output line",
            app_name="Terminal",
            window_title="env GROQ_API_KEY=gsk_supersecretkeyvalue123456789012345",
        )
        assert redacted_entry is not None
        assert "gsk_supersecretkeyvalue" not in redacted_entry.window_title
        persisted = mgr.list_entries(limit=1)
        assert "gsk_supersecretkeyvalue" not in persisted[0].window_title
        mgr.clear()

        # Safe normal items MUST pass through
        safe_cases = [
            ("https://github.com/k2-fsa/sherpa-onnx/releases", "Chrome", "GitHub Releases"),
            ("Traceback (most recent call last):\nValueError: invalid port", "Terminal", "pytest"),
            ("/Users/apple/Desktop/innovate/perla-live/perla/config.py", "VSCode", "config.py"),
            ("Meeting notes: deploy Wave A after verify.sh passes", "Notes", "Standup"),
        ]
        for text, app, title in safe_cases:
            skip, _ = should_skip_clipboard_entry(text, app_name=app, window_title=title)
            assert skip is False, f"False positive privacy block on {text!r}"
            assert mgr.record(text, app_name=app, window_title=title) is not None

        assert len(mgr.list_entries()) == len(safe_cases)


class TestClipboardCommandsPollerAndIntegrations:
    def test_voice_commands_recall_time_window_filter_search_safe_open_and_clear(self, tmp_path: Path):
        now = [1_700_050_000.0]
        opened: list[str] = []
        mgr = ClipboardMemoryManager(
            path=tmp_path / "cmds.json",
            opener_fn=opened.append,
            clock_fn=lambda: now[0],
        )

        # 3 hours ago
        mgr.record("Old meeting summary from morning", app_name="Notes", copied_at=now[0] - 3 * 3600)
        # 8 minutes ago
        mgr.record("https://docs.python.org/3/whatsnew/3.12.html", app_name="Chrome", copied_at=now[0] - 8 * 60)
        # 2 minutes ago
        mgr.record(
            "Traceback (most recent call last):\n  File 'server.py', line 42\nRuntimeError: pytest port busy",
            app_name="Terminal",
            copied_at=now[0] - 2 * 60,
        )

        # General recall (English & Hinglish)
        for cmd in ("clipboard history", "pichle copies batao", "what did i copy", "recent copies"):
            res = mgr.handle(cmd, source="voice")
            assert res.matched is True and res.action == "list"
            assert "pytest port busy" in res.message

        # Time-window recall (10 minutes ago -> includes 8m & 2m entries, excludes 3h-old entry)
        res_time = mgr.handle("10 minute pehle kya copy kiya tha", source="voice")
        assert res_time.matched is True
        assert "docs.python.org" in res_time.message
        assert "Old meeting summary" not in res_time.message

        # Filter by kind: link & error
        res_link = mgr.handle("last copied link", source="voice")
        assert res_link.matched is True and "https://docs.python.org/3/whatsnew/3.12.html" in res_link.message
        res_url = mgr.handle("last copied url", source="voice")
        assert res_url.matched is True and "https://docs.python.org/3/whatsnew/3.12.html" in res_url.message
        res_err = mgr.handle("last copied error", source="voice")
        assert res_err.matched is True and "RuntimeError: pytest port busy" in res_err.message

        # Keyword search (Hinglish & English)
        res_search_hi = mgr.handle("clipboard mein pytest dhundo", source="voice")
        assert res_search_hi.matched is True and "pytest port busy" in res_search_hi.message
        res_search_en = mgr.handle("search clipboard for morning", source="voice")
        assert res_search_en.matched is True and "Old meeting summary" in res_search_en.message

        # Safe open: allowed for local voice, strictly blocked for Telegram
        res_open_tg = mgr.handle("last copied link open karo", source="telegram")
        assert res_open_tg.matched is True and res_open_tg.action == "blocked"
        assert opened == []

        res_open_voice = mgr.handle("last copied link open karo", source="voice")
        assert res_open_voice.matched is True and res_open_voice.action == "open"
        assert res_open_voice.opened_url == "https://docs.python.org/3/whatsnew/3.12.html"
        assert opened == ["https://docs.python.org/3/whatsnew/3.12.html"]

        # Must NOT hijack existing live clipboard reading phrases from context.py
        assert mgr.handle("clipboard padho", source="voice").matched is False
        assert mgr.handle("read my clipboard", source="voice").matched is False

        # Clear command
        res_clear = mgr.handle("clipboard history delete karo", source="voice")
        assert res_clear.matched is True and res_clear.action == "clear"
        assert mgr.list_entries() == []

    def test_strict_url_scheme_validation_rejects_file_and_javascript(self, tmp_path: Path):
        assert is_safe_open_url("https://example.com/path?a=1") is True
        assert is_safe_open_url("http://127.0.0.1:8080/health") is True
        assert is_safe_open_url("file:///etc/passwd") is False
        assert is_safe_open_url("javascript:alert(1)") is False
        assert is_safe_open_url("data:text/html,<script>alert(1)</script>") is False
        assert is_safe_open_url("https://example.com/a\nrm -rf /") is False

        opened: list[str] = []
        mgr = ClipboardMemoryManager(path=tmp_path / "unsafe_links.json", opener_fn=opened.append)
        mgr.record("file:///etc/passwd", app_name="Terminal")
        mgr.record("javascript:alert(1)", app_name="Chrome")

        res = mgr.handle("open last copied link", source="voice")
        assert res.matched is True
        assert res.action == "blocked"
        assert opened == []

    def test_background_poller_start_and_clean_stop_join(self, tmp_path: Path):
        seq = iter(["First polled snippet", "First polled snippet", "Second polled snippet"])
        last_val = ["First polled snippet"]

        def _reader() -> str:
            try:
                last_val[0] = next(seq)
            except StopIteration:
                pass
            return last_val[0]

        mgr = ClipboardMemoryManager(
            path=tmp_path / "poller.json",
            poll_interval=0.05,
            reader_fn=_reader,
            context_fn=lambda: ("VSCode", "main.py", ""),
        )
        t = mgr.start()
        assert t is not None and mgr.is_running is True

        deadline = time.monotonic() + 2.0
        while len(mgr.list_entries()) < 2 and time.monotonic() < deadline:
            time.sleep(0.04)

        mgr.stop(timeout=2.0)
        assert mgr.is_running is False
        assert not t.is_alive()

        texts = [e.text for e in mgr.list_entries()]
        assert "Second polled snippet" in texts
        assert "First polled snippet" in texts

    def test_live_pty_quick_command_and_telegram_bridge_integration(self, tmp_path: Path):
        opened_urls: list[str] = []
        clip_mgr = ClipboardMemoryManager(
            path=tmp_path / "shared_clip.json",
            opener_fn=opened_urls.append,
        )
        clip_mgr.record("https://fastapi.tiangolo.com/tutorial/", app_name="Chrome")
        clip_mgr.record("Traceback (most recent call last):\nKeyError: 'session_id'", app_name="Terminal")

        # 1. PerlaLivePTY._handle_quick_command()
        cfg = PerlaConfig()
        cfg.ui.enabled = False
        pty = PerlaLivePTY(cfg, tmp_path, backend="standalone", headless=True)
        pty.clipboard_memory = clip_mgr
        spoken: list[str] = []
        pty._enqueue_speech = lambda text, **kw: spoken.append(text)

        assert pty._handle_quick_command("last copied error") is True
        assert any("KeyError: 'session_id'" in s for s in spoken)

        assert pty._handle_quick_command("open last copied link") is True
        assert opened_urls == ["https://fastapi.tiangolo.com/tutorial/"]

        assert pty._handle_quick_command("clipboard mein fastapi dhundo") is True
        assert any("fastapi.tiangolo.com" in s for s in spoken)
        pty._cleanup_runtime()

        # 2. TelegramBridge._process_text_routed()
        opened_urls.clear()
        tg = TelegramBridge(
            bot_token="123456789:TEST_TOKEN_ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            allowed_chat_id="999",
            clipboard_memory=clip_mgr,
            route_to_agy=False,
        )
        reply_hist, kind_hist = tg._process_text_routed("clipboard history")
        assert kind_hist == "local"
        assert "KeyError: 'session_id'" in reply_hist

        reply_search, kind_search = tg._process_text_routed("clipboard mein fastapi dhundo")
        assert kind_search == "local"
        assert "fastapi.tiangolo.com" in reply_search

        # Remote open MUST be blocked on Telegram
        reply_open, kind_open = tg._process_text_routed("last copied link open karo")
        assert kind_open == "local"
        assert "Remote SafetyGate" in reply_open
        assert opened_urls == []

        # Clear works safely on Telegram
        reply_clear, kind_clear = tg._process_text_routed("clear clipboard history")
        assert kind_clear == "local"
        assert clip_mgr.list_entries() == []
        tg.stop()
