"""Cross-platform and real-MLX memory hygiene regression tests for Perla."""

from __future__ import annotations

import builtins
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from perla.bridge.telegram import TelegramBridge, _build_lazy_stt_transcriber
from perla.config import PerlaConfig, STTConfig, load_config
from perla.gateway.claude_watcher import ClaudeTranscriptWatcher
from perla.live_pty import PerlaLivePTY
from perla.meetings.copilot import _SystemAudioCapture
from perla.stt.apple_speech import AppleSpeechSTTEngine
from perla.stt.whisper_mlx import (
    DEFAULT_MLX_CACHE_LIMIT_MB,
    WhisperMLXEngine,
    _DualModelCache,
    clear_mlx_cache,
    configure_mlx_cache_limit,
)
from perla.tts.qwen3_tts import Qwen3TTSEngine

REPO_ROOT = Path(__file__).resolve().parent.parent


def _install_fake_mlx(monkeypatch, *, legacy_metal_only: bool = False):
    """Install a deterministic fake `mlx.core` module recording cache-limit & clear calls."""
    events: dict[str, list[Any]] = {"set_cache_limit": [], "clear_cache": []}

    def _set_limit(val: int) -> int:
        events["set_cache_limit"].append(int(val))
        return 0

    def _clear() -> None:
        events["clear_cache"].append(True)

    metal_mod = types.SimpleNamespace(
        set_cache_limit=_set_limit,
        clear_cache=_clear,
    )
    if legacy_metal_only:
        core_mod = types.SimpleNamespace(metal=metal_mod)
    else:
        core_mod = types.SimpleNamespace(
            set_cache_limit=_set_limit,
            clear_cache=_clear,
            metal=metal_mod,
        )
    pkg_mod = types.SimpleNamespace(core=core_mod)
    monkeypatch.setitem(sys.modules, "mlx", pkg_mod)
    monkeypatch.setitem(sys.modules, "mlx.core", core_mod)
    return events


def _install_fake_mlx_whisper(monkeypatch):
    """Install a deterministic fake `mlx_whisper` + `mlx_whisper.transcribe.ModelHolder`."""
    loaded_models: list[str] = []
    transcribe_calls: list[dict[str, Any]] = []

    def load_model(model_path: str, dtype: Any = "float16"):
        loaded_models.append(model_path)
        return {"weights": model_path, "dtype": dtype}

    class ModelHolder:
        model: Any = None
        model_path: Any = None

        @classmethod
        def get_model(cls, model_path: str, dtype: Any = "float16"):
            if cls.model is None or model_path != cls.model_path:
                cls.model = load_model(model_path, dtype=dtype)
                cls.model_path = model_path
            return cls.model

    def transcribe(audio, **kwargs):
        repo = kwargs.get("path_or_hf_repo", "default")
        ModelHolder.get_model(repo, "float16")
        transcribe_calls.append({"repo": repo, "kwargs": dict(kwargs)})
        return {"text": f"decoded:{repo}", "segments": []}

    transcribe_mod = types.SimpleNamespace(
        ModelHolder=ModelHolder,
        load_model=load_model,
        transcribe=transcribe,
    )
    pkg_mod = types.SimpleNamespace(transcribe=transcribe)
    monkeypatch.setitem(sys.modules, "mlx_whisper", pkg_mod)
    monkeypatch.setitem(sys.modules, "mlx_whisper.transcribe", transcribe_mod)
    # Reset cache patch state cleanly for isolated test runs
    _DualModelCache._models.clear()
    _DualModelCache._installed = False
    _DualModelCache._patched_holder = None
    return ModelHolder, loaded_models, transcribe_calls


# ---------------------------------------------------------------------------
# 1. MLX Cache Limit & Clear-Cache Helpers (Modern, Legacy, Absent, Real)
# ---------------------------------------------------------------------------


class TestMLXCacheHelpers:
    def test_modern_mlx_api_sets_limit_and_clears_cache(self, monkeypatch):
        events = _install_fake_mlx(monkeypatch, legacy_metal_only=False)
        res = configure_mlx_cache_limit(64 * 1024 * 1024)
        assert res == 0
        assert events["set_cache_limit"] == [64 * 1024 * 1024]
        assert clear_mlx_cache() is True
        assert len(events["clear_cache"]) == 1

    def test_legacy_mlx_metal_api_fallback(self, monkeypatch):
        events = _install_fake_mlx(monkeypatch, legacy_metal_only=True)
        res = configure_mlx_cache_limit(32 * 1024 * 1024)
        assert res == 0
        assert events["set_cache_limit"] == [32 * 1024 * 1024]
        assert clear_mlx_cache() is True
        assert len(events["clear_cache"]) == 1

    def test_safe_noop_when_mlx_is_absent(self, monkeypatch):
        real_import = builtins.__import__

        def _block_mlx(name, *args, **kwargs):
            if name == "mlx" or name.startswith("mlx."):
                raise ImportError("mlx not installed on this platform")
            return real_import(name, *args, **kwargs)

        monkeypatch.delitem(sys.modules, "mlx", raising=False)
        monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
        monkeypatch.setattr(builtins, "__import__", _block_mlx)

        assert configure_mlx_cache_limit(64 * 1024 * 1024) is None
        assert clear_mlx_cache() is False

    @pytest.mark.skipif(sys.platform != "darwin", reason="Real Apple Silicon MLX check on macOS")
    def test_real_mlx_cache_limit_and_clear_cache_on_macos(self):
        import mlx.core as mx

        prev = configure_mlx_cache_limit(DEFAULT_MLX_CACHE_LIMIT_MB * 1024 * 1024)
        assert prev is not None
        # Allocate and discard a ~32 MB Metal array so MLX puts buffers in its cache
        arr = mx.ones((4096, 2048), dtype=mx.float32)
        mx.eval(arr)
        del arr
        assert clear_mlx_cache() is True
        assert mx.get_cache_memory() == 0


# ---------------------------------------------------------------------------
# 2. WhisperMLXEngine Lifecycle, Two-Tier Idle Eviction, Lazy Primary, Reload
# ---------------------------------------------------------------------------


class TestWhisperMLXMemoryLifecycle:
    def test_load_transcribe_unload_releases_model_holder_and_clears_cache(self, monkeypatch):
        events = _install_fake_mlx(monkeypatch)
        holder, loaded_models, _calls = _install_fake_mlx_whisper(monkeypatch)

        eng = WhisperMLXEngine(
            model="primary-large",
            wake_model="wake-small",
            idle_unload_seconds=60.0,
            mlx_cache_limit_mb=64,
        )
        eng.load()

        assert events["set_cache_limit"] == [64 * 1024 * 1024]
        assert len(events["clear_cache"]) >= 1
        assert loaded_models == ["primary-large", "wake-small"]
        assert len(_DualModelCache._models) == 2
        assert holder.model is not None

        # Transcribe clears Metal cache after every call
        clears_before = len(events["clear_cache"])
        out = eng.transcribe(np.ones(1600, dtype=np.int16), fast_wake=False)
        assert out == "decoded:primary-large"
        assert len(events["clear_cache"]) == clears_before + 1

        # Unload genuinely drops _DualModelCache + ModelHolder + clears Metal cache
        assert eng.unload() is True
        assert len(_DualModelCache._models) == 0
        assert holder.model is None
        assert holder.model_path is None
        assert len(events["clear_cache"]) == clears_before + 2
        assert eng.unload_models() is False

        # Next fast_wake=True reloads ONLY wake-small, NOT primary-large!
        loaded_models.clear()
        wake_out = eng.transcribe(np.ones(1600, dtype=np.int16), fast_wake=True)
        assert wake_out == "decoded:wake-small"
        assert loaded_models == ["wake-small"]
        assert eng._wake_loaded is True
        assert eng._primary_loaded is False

        # Subsequent primary transcribe seamlessly loads primary-large on demand
        primary_out = eng.transcribe(np.ones(1600, dtype=np.int16), fast_wake=False)
        assert primary_out == "decoded:primary-large"
        assert loaded_models == ["wake-small", "primary-large"]
        assert eng._primary_loaded is True

    def test_two_tier_idle_eviction_unloads_heavy_primary_during_ambient_wake_activity(self, monkeypatch):
        events = _install_fake_mlx(monkeypatch)
        holder, _loaded_models, _calls = _install_fake_mlx_whisper(monkeypatch)

        eng = WhisperMLXEngine(
            model="primary-large",
            wake_model="wake-small",
            idle_unload_seconds=60.0,
        )
        eng.load()
        assert len(_DualModelCache._models) == 2

        # Primary was last used at t=100, while ambient standby wake kept running at t=150
        eng._primary_last_used_at = 100.0
        eng._wake_last_used_at = 150.0
        eng._last_used_at = 150.0
        holder.model_path = "primary-large"
        holder.model = _DualModelCache._models[("primary-large", "float16")]

        # At t=165: wake is recent (15s ago), primary is stale (65s ago >= 60s) -> evict primary ONLY!
        assert eng.maybe_unload_if_idle(now=165.0) is True
        assert eng._primary_loaded is False
        assert eng._wake_loaded is True
        assert ("primary-large", "float16") not in _DualModelCache._models
        assert ("wake-small", "float16") in _DualModelCache._models
        assert holder.model is None
        assert len(events["clear_cache"]) >= 2

        # At t=220: wake is now also stale (70s ago >= 60s) -> evict remaining wake model!
        assert eng.maybe_unload_if_idle(now=220.0) is True
        assert eng._loaded is False
        assert eng._wake_loaded is False
        assert len(_DualModelCache._models) == 0

    def test_apple_hybrid_mode_defers_heavy_primary_model_at_startup(self, monkeypatch):
        _install_fake_mlx(monkeypatch)
        _holder, loaded_models, _calls = _install_fake_mlx_whisper(monkeypatch)

        fallback = WhisperMLXEngine(
            model="primary-large",
            wake_model="wake-small",
            idle_unload_seconds=300.0,
        )
        stt = AppleSpeechSTTEngine(
            engine_mode="hybrid",
            smart_hybrid=True,
            fallback=fallback,
        )
        monkeypatch.setattr(stt, "check_available", lambda timeout=3.0: (True, "ready", ["en_IN"]))
        stt._available = True

        stt.load()
        # Only wake-small was warmed at startup; 1.54 GB primary-large is deferred!
        assert fallback.lazy_primary is True
        assert loaded_models == ["wake-small"]
        assert fallback._primary_loaded is False
        assert fallback._wake_loaded is True

        # Escalating a Hinglish utterance loads primary-large transparently
        res = stt.transcribe(
            np.ones(1600, dtype=np.int16),
            fast_wake=False,
            stream_final="ye code check kar do",
        )
        assert res == "decoded:primary-large"
        assert loaded_models == ["wake-small", "primary-large"]


# ---------------------------------------------------------------------------
# 3. PerlaLivePTY Idle Unload (Mute, Standby, Cleanup) & Bounded Speak Queue
# ---------------------------------------------------------------------------


class TestLivePTYMemoryHygiene:
    def _make_stub_live(self, tmp_path: Path) -> PerlaLivePTY:
        cfg = PerlaConfig()
        cfg.ui.enabled = False
        cfg.cues.enabled = False
        cfg.proactive.enabled = False
        cfg.rag.enabled = False
        cfg.logging.enabled = False
        cfg.conversation.vad_enabled = False
        live = PerlaLivePTY(cfg, base_dir=tmp_path, backend="auto", headless=True)
        live._stt_idle_check_interval = 0.05
        return live

    def test_voice_worker_triggers_stt_unload_on_mute_and_standby_wait(self, tmp_path: Path):
        live = self._make_stub_live(tmp_path)

        events: list[str] = []
        idle_checks = threading.Event()
        primary_unloaded = threading.Event()

        class TrackingSTT:
            def unload_primary_model(self) -> bool:
                events.append("unload_primary")
                primary_unloaded.set()
                return True

            def maybe_unload_if_idle(self, now=None) -> bool:
                events.append("maybe_idle")
                if events.count("maybe_idle") >= 2:
                    idle_checks.set()
                return False

            def unload_models(self) -> bool:
                events.append("unload_all")
                return True

        class QuietCapture:
            is_running = True

            def read_chunk(self):
                return None

            def stop(self):
                pass

            def start(self):
                pass

            def drain(self):
                pass

            def is_stalled(self, max_silence_seconds=5.0):
                return False

        live.stt = TrackingSTT()
        live.capture = QuietCapture()  # type: ignore[assignment]
        live.kws._ready = False

        # Start voice worker in standby (chunk is None) -> verify idle check fires
        worker = threading.Thread(target=live._voice_worker, daemon=True)
        worker.start()
        try:
            assert idle_checks.wait(timeout=2.0), f"Expected idle checks in standby, got {events}"

            # Now mute -> verify immediate heavy primary unload + continued idle checks while muted
            before_mute_idle = events.count("maybe_idle")
            live._muted_event.set()
            assert primary_unloaded.wait(timeout=2.0), f"Expected primary unload on mute, got {events}"
            deadline = time.monotonic() + 2.0
            while events.count("maybe_idle") <= before_mute_idle + 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert events.count("maybe_idle") > before_mute_idle + 1
        finally:
            live._stop_event.set()
            worker.join(timeout=2.0)

        live._cleanup_runtime()
        assert "unload_all" in events

    def test_speak_queue_is_strictly_bounded(self, tmp_path: Path):
        live = self._make_stub_live(tmp_path)
        assert live._speak_queue.maxsize == 256
        for i in range(500):
            live._enqueue_speech(f"message {i}")
        assert live._speak_queue.qsize() == 256
        # Oldest dropped, newest preserved
        drained = []
        while not live._speak_queue.empty():
            drained.append(str(live._speak_queue.get_nowait()))
        assert drained[-1] == "message 499"
        assert drained[0] == "message 244"


# ---------------------------------------------------------------------------
# 4. Bounded Buffers & Hygiene Across Meetings, Claude Watcher, Qwen3, Bridge, Config
# ---------------------------------------------------------------------------


class TestCrossModuleMemoryHygiene:
    def test_meeting_audio_capture_buffer_is_strictly_bounded(self):
        cap = _SystemAudioCapture(sample_rate=16000, max_buffer_seconds=2.0)
        assert cap.max_buffer_samples == 32000
        # Push 10 seconds of audio in 0.5s chunks without draining
        for i in range(20):
            chunk = np.full(8000, float(i), dtype=np.float32)
            cap._append_samples(chunk)
        assert cap._buf_samples <= 32000
        drained = cap.drain_audio()
        assert drained.size == 32000
        # Kept most recent 4 chunks (indices 16, 17, 18, 19)
        assert float(drained[0]) == 16.0
        assert float(drained[-1]) == 19.0
        assert cap._buf_samples == 0

    def test_claude_watcher_prunes_deleted_jsonl_offsets(self, tmp_path: Path):
        proj = tmp_path / "proj"
        proj.mkdir()
        f1 = proj / "a.jsonl"
        f2 = proj / "b.jsonl"
        f1.write_text("", encoding="utf-8")
        f2.write_text("", encoding="utf-8")

        watcher = ClaudeTranscriptWatcher(projects_dir=tmp_path)
        assert f1 in watcher._offsets and f2 in watcher._offsets

        f1.unlink()
        watcher.poll()
        assert f1 not in watcher._offsets
        assert f2 in watcher._offsets

    def test_qwen3_tts_applies_mlx_cache_hygiene_and_unloads(self, monkeypatch):
        events = _install_fake_mlx(monkeypatch)

        class FakeModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                yield types.SimpleNamespace(
                    audio=np.zeros(480, dtype=np.float32),
                    sample_rate=24000,
                )

        fake_utils = types.SimpleNamespace(load_model=lambda name: FakeModel())
        monkeypatch.setitem(sys.modules, "mlx_audio", types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "mlx_audio.tts", types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "mlx_audio.tts.utils", fake_utils)

        tts = Qwen3TTSEngine()
        tts.load()
        assert tts.is_loaded is True
        assert events["set_cache_limit"] == [DEFAULT_MLX_CACHE_LIMIT_MB * 1024 * 1024]
        assert len(events["clear_cache"]) == 1

        samples, sr = tts.synthesize("Hello Perla")
        assert sr == 24000 and samples.size == 480
        assert len(events["clear_cache"]) == 2

        assert tts.unload() is True
        assert tts.is_loaded is False
        assert len(events["clear_cache"]) == 3
        assert tts.unload() is False

    def test_telegram_lazy_transcriber_supports_idle_unload_and_stop_cleanup(self, monkeypatch):
        _install_fake_mlx(monkeypatch)
        _install_fake_mlx_whisper(monkeypatch)

        cfg = PerlaConfig()
        cfg.stt.model = "primary-large"
        cfg.stt.idle_unload_seconds = 120.0
        transcriber = _build_lazy_stt_transcriber(cfg)

        assert hasattr(transcriber, "maybe_unload_if_idle")
        assert hasattr(transcriber, "unload_models")
        # Before first voice note: clean no-op
        assert transcriber.maybe_unload_if_idle() is False
        assert transcriber.unload_models() is False

        # On first voice note, loads and transcribes
        out = transcriber(np.ones(1600, dtype=np.float32))
        assert out == "decoded:primary-large"
        assert transcriber.maybe_unload_if_idle(now=time.monotonic() + 300.0) is True
        assert transcriber.unload_models() is False

        # Bridge.stop() invokes transcriber.unload_models() cleanly
        stopped = []
        transcriber.unload_models = lambda: stopped.append(True) or True  # type: ignore[attr-defined]
        bridge = TelegramBridge(bot_token="", allowed_chat_id="", transcriber=transcriber)
        bridge.stop()
        assert stopped == [True]

    def test_config_defaults_enable_idle_unload_and_mlx_cache_cap(self):
        dc_cfg = STTConfig()
        assert dc_cfg.idle_unload_seconds == 300.0
        assert dc_cfg.mlx_cache_limit_mb == 64

        yaml_cfg = load_config(REPO_ROOT / "config.yaml")
        assert yaml_cfg.stt.idle_unload_seconds == 1800.0
        assert yaml_cfg.stt.mlx_cache_limit_mb == 64


# ---------------------------------------------------------------------------
# 5. Live Real-MLX Metal Memory Boundedness Regression (`pytest -m live`)
# ---------------------------------------------------------------------------


@pytest.mark.live
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Apple Silicon MLX live test")
class TestLiveMLXMemoryBounded:
    def test_live_mlx_metal_cache_stays_bounded_and_unloads_cleanly(self):
        import mlx.core as mx

        cfg = load_config(REPO_ROOT / "config.yaml")
        eng = WhisperMLXEngine(
            model=cfg.stt.model,
            wake_model=cfg.stt.wake_model,
            language=cfg.stt.language,
            task=cfg.stt.task,
            romanize_devanagari=cfg.stt.romanize_devanagari,
            initial_prompt=cfg.stt.initial_prompt,
            idle_unload_seconds=cfg.stt.idle_unload_seconds,
            lazy_primary=True,
            mlx_cache_limit_mb=cfg.stt.mlx_cache_limit_mb,
        )
        try:
            eng.load()
            active_mb = mx.get_active_memory() / (1024**2)
            cache_mb = mx.get_cache_memory() / (1024**2)
            # Wake-only startup stays < 650 MB active and ~0 MB dead Metal cache
            assert active_mb < 650.0, f"Unexpectedly high wake-only active MLX RAM: {active_mb:.1f} MB"
            assert cache_mb <= float(cfg.stt.mlx_cache_limit_mb), f"Cache exceeded cap: {cache_mb:.1f} MB"

            rng = np.random.default_rng(7)
            for sec in (1.2, 2.5, 3.8, 1.5):
                audio = rng.normal(0.0, 0.015, int(16000 * sec)).astype(np.float32)
                eng.transcribe(audio, fast_wake=True)
                assert mx.get_cache_memory() == 0
                assert (mx.get_active_memory() / (1024**2)) < 650.0

            assert eng.unload_models() is True
            assert (mx.get_active_memory() / (1024**2)) < 5.0
            assert mx.get_cache_memory() == 0

            # Transparent wake-only reload after unload does NOT pull in 1.54 GB primary model
            eng.transcribe(np.zeros(8000, dtype=np.float32), fast_wake=True)
            assert (mx.get_active_memory() / (1024**2)) < 650.0
            assert mx.get_cache_memory() == 0
        finally:
            eng.unload_models()
