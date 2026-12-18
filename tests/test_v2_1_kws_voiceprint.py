"""Unit tests for V2-1: Zero-Training sherpa-onnx KWS and Owner Voiceprint Lock."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from perla.audio.sherpa_kws import (
    SherpaKWSDetector,
    classify_keyword_action,
    ensure_keywords_file,
    parse_keywords_file,
)
from perla.audio.voiceprint import OwnerVoiceprintVerifier
from perla.audio.wake_word import StreamingWakeWordDetector
from perla.config import load_config
from perla.live_pty import PerlaLivePTY


def _synth_voice(
    f0: float,
    formants: list[tuple[float, float]],
    *,
    dur: float = 1.1,
    sr: int = 16000,
    seed: int = 0,
    amp: float = 0.25,
) -> np.ndarray:
    """Synthesize a realistic harmonic speech-like signal with specific pitch (F0) and vocal tract formants."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    f0_t = f0 * (1.0 + 0.03 * np.sin(2.0 * np.pi * 2.2 * t) - 0.04 * (t / dur))
    phase = 2.0 * np.pi * np.cumsum(f0_t) / sr
    sig = np.zeros_like(t)
    for k in range(1, 26):
        fk = f0 * k
        if fk >= sr / 2.0 - 200.0:
            break
        gain = 1.0 / (k**0.7)
        for fm, bw in formants:
            gain += 3.5 / (1.0 + ((fk - fm) / bw) ** 2)
        sig += gain * np.sin(k * phase + rng.uniform(0.0, 2.0 * np.pi))
    env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 4.0 * t)
    sig = sig * env
    sig = sig / (float(np.max(np.abs(sig))) + 1e-8) * amp
    sig += rng.normal(0.0, 0.004, size=sig.shape).astype(np.float32)
    return sig.astype(np.float32)


def _create_fake_sherpa_dir(model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "tokens.txt").write_text("<blk> 0\n▁HEY 1\n", encoding="utf-8")
    (model_dir / "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx").write_bytes(b"enc")
    (model_dir / "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx").write_bytes(b"dec")
    (model_dir / "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx").write_bytes(b"joi")
    return model_dir


class _FakeSherpaStream:
    def __init__(self) -> None:
        self.samples_fed = 0

    def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
        self.samples_fed += len(samples)


class _FakeSherpaSpotter:
    def __init__(self, queued_keywords: list[str]) -> None:
        self._queue = list(queued_keywords)
        self.reset_count = 0
        self.decode_calls = 0
        self._pending = False

    def create_stream(self) -> _FakeSherpaStream:
        return _FakeSherpaStream()

    def is_ready(self, stream: _FakeSherpaStream) -> bool:
        if not self._pending:
            self._pending = True
            return True
        self._pending = False
        return False

    def decode_stream(self, stream: _FakeSherpaStream) -> None:
        self.decode_calls += 1

    def get_result(self, stream: _FakeSherpaStream) -> str:
        return self._queue.pop(0) if self._queue else ""

    def reset_stream(self, stream: _FakeSherpaStream) -> None:
        self.reset_count += 1


class TestSherpaKWS:
    def test_starter_keywords_template_and_action_mapping(self, tmp_path: Path):
        kw_path = tmp_path / "keywords.txt"
        assert not kw_path.exists()

        created = ensure_keywords_file(kw_path)
        assert created == kw_path
        assert kw_path.is_file()

        rules = parse_keywords_file(kw_path)
        by_kw = {r.keyword: r.action for r in rules}
        assert by_kw["Hey Perla"] == "wake"
        assert by_kw["Perla sleep"] == "sleep"
        assert by_kw["Stop Perla"] == "stop"

        # Custom annotated lines (explicit | action and sherpa token directives)
        kw_path.write_text(
            "# comment\n"
            "Hey Perla :1.5 #0.25\n"
            "▁PER LA ▁SLEEP @Perla_sleep\n"
            "Abhi ruko | stop\n"
            "Custom Wake Phrase | wake\n",
            encoding="utf-8",
        )
        custom = parse_keywords_file(kw_path)
        assert [(r.keyword, r.action) for r in custom] == [
            ("Hey Perla", "wake"),
            ("Perla sleep", "sleep"),
            ("Abhi ruko", "stop"),
            ("Custom Wake Phrase", "wake"),
        ]
        assert custom[0].boost == pytest.approx(1.5)
        assert custom[0].threshold == pytest.approx(0.25)

        assert classify_keyword_action("Hey Perla") == "wake"
        assert classify_keyword_action("Perla sleep") == "sleep"
        assert classify_keyword_action("Stop Perla") == "stop"

    def test_sherpa_kws_missing_dir_or_package_falls_back(self, tmp_path: Path, monkeypatch):
        kw_path = tmp_path / "keywords.txt"
        det_missing = SherpaKWSDetector(model_dir=tmp_path / "no-such-dir", keywords_file=kw_path)
        assert det_missing.load() is False
        assert det_missing.is_ready is False
        assert kw_path.is_file()  # starter template created automatically
        assert "not found" in det_missing.status_detail.lower()

        # Present model dir, but sherpa_onnx package missing -> graceful fallback
        model_dir = _create_fake_sherpa_dir(tmp_path / "sherpa-kws")
        monkeypatch.setitem(sys.modules, "sherpa_onnx", None)
        det_no_pkg = SherpaKWSDetector(model_dir=model_dir, keywords_file=kw_path)
        assert det_no_pkg.load() is False
        assert det_no_pkg.is_ready is False
        assert "not installed" in det_no_pkg.status_detail.lower()

    def test_sherpa_kws_mocked_spotter_actions_and_cooldown(self, tmp_path: Path):
        model_dir = _create_fake_sherpa_dir(tmp_path / "sherpa-kws")
        kw_path = tmp_path / "keywords.txt"
        fake_spotter = _FakeSherpaSpotter(["", "Hey Perla", "Hey Perla", "Perla sleep", "Stop Perla"])
        captured_kwargs: dict = {}

        def factory(**kwargs):
            captured_kwargs.update(kwargs)
            return fake_spotter

        det = SherpaKWSDetector(
            model_dir=model_dir,
            keywords_file=kw_path,
            cooldown_seconds=1.5,
            spotter_factory=factory,
        )
        assert det.load() is True
        assert det.is_ready is True
        assert captured_kwargs["encoder"].endswith(".int8.onnx")

        frame = np.zeros(1280, dtype=np.int16)
        # Empty result -> no trigger
        r0 = det.process_frame(frame, now=1.0)
        assert r0.triggered is False

        # Wake trigger
        r1 = det.process_frame(frame, now=2.0)
        assert r1.triggered is True
        assert r1.keyword == "Hey Perla"
        assert r1.action == "wake"

        # Inside cooldown -> suppressed
        r2 = det.process_frame(frame, now=2.4)
        assert r2.triggered is False

        # After cooldown -> sleep trigger
        r3 = det.process_frame(frame, now=4.0)
        assert r3.triggered is True
        assert r3.action == "sleep"

        # After cooldown -> stop trigger
        r4 = det.process_frame(frame, now=6.0)
        assert r4.triggered is True
        assert r4.action == "stop"
        assert fake_spotter.reset_count >= 3

    def test_streaming_wake_word_engine_routing(self, tmp_path: Path):
        # Engine = whisper disables KWS cleanly
        det_w = StreamingWakeWordDetector(kws_engine="whisper")
        assert det_w.load() is False
        assert det_w.active_engine == "whisper"

        # Engine = auto with injected SherpaKWSDetector routes through sherpa
        model_dir = _create_fake_sherpa_dir(tmp_path / "sherpa-kws")
        kw_path = tmp_path / "keywords.txt"
        fake_spotter = _FakeSherpaSpotter(["Stop Perla"])
        sherpa = SherpaKWSDetector(
            model_dir=model_dir,
            keywords_file=kw_path,
            spotter_factory=lambda **kw: fake_spotter,
        )
        det_s = StreamingWakeWordDetector(kws_engine="auto", sherpa_detector=sherpa)
        assert det_s.load() is True
        assert det_s.active_engine == "sherpa"

        res = det_s.process_frame_detailed(np.zeros(1280, dtype=np.int16), now=10.0)
        assert res.triggered is True
        assert res.action == "stop"
        assert det_s.last_action == "stop"


class TestOwnerVoiceprintVerifier:
    def test_dsp_same_speaker_accept_vs_different_speaker_reject(self, tmp_path: Path):
        vp_path = tmp_path / "voiceprint.npy"
        vp = OwnerVoiceprintVerifier(voiceprint_path=vp_path, enabled=True, threshold=0.72)
        assert vp.is_enrolled() is False

        # Owner: ~120 Hz male voice with formants (500, 1400, 2500)
        owner_samples = [
            _synth_voice(118.0, [(500, 120), (1400, 180), (2500, 240)], dur=1.2, seed=1, amp=0.22),
            _synth_voice(122.0, [(515, 120), (1385, 180), (2490, 240)], dur=1.1, seed=2, amp=0.34),
            _synth_voice(117.0, [(495, 120), (1420, 180), (2515, 240)], dur=1.3, seed=3, amp=0.16),
        ]
        meta = vp.enroll_from_samples(owner_samples, sr=16000)
        assert meta["engine"] == "dsp_mfcc"
        assert meta["sample_count"] == 3
        assert vp.is_enrolled() is True
        assert vp_path.is_file()
        assert vp_path.with_suffix(".json").is_file()

        # Reload from disk in a fresh instance
        vp_reloaded = OwnerVoiceprintVerifier(voiceprint_path=vp_path, enabled=True, threshold=0.72)
        assert vp_reloaded.is_enrolled() is True

        # Same speaker (different seed, volume, duration) -> accepted
        owner_probe = _synth_voice(120.0, [(505, 120), (1405, 180), (2505, 240)], dur=1.0, seed=42, amp=0.28)
        res_owner = vp_reloaded.verify(owner_probe, sr=16000)
        assert res_owner.matched is True
        assert res_owner.reason == "owner_verified"
        assert res_owner.score >= 0.85

        # Different speaker (~235 Hz female voice with higher formants) -> rejected
        stranger_probe = _synth_voice(235.0, [(750, 140), (2200, 220), (3400, 280)], dur=1.1, seed=99, amp=0.25)
        res_stranger = vp_reloaded.verify(stranger_probe, sr=16000)
        assert res_stranger.matched is False
        assert res_stranger.reason == "speaker_mismatch"
        assert res_stranger.score < 0.72

        # Ambient TV/white noise -> rejected
        rng = np.random.default_rng(11)
        tv_noise = rng.normal(0.0, 0.1, size=16000).astype(np.float32)
        res_tv = vp_reloaded.verify(tv_noise, sr=16000)
        assert res_tv.matched is False
        assert res_tv.reason == "speaker_mismatch"

        # Clear voiceprint removes files
        assert vp_reloaded.clear_voiceprint() is True
        assert vp_reloaded.is_enrolled() is False
        assert not vp_path.exists()
        assert not vp_path.with_suffix(".json").exists()

    def test_sherpa_speaker_extractor_mocked_path(self, tmp_path: Path):
        model_file = tmp_path / "3dspeaker_campplus.onnx"
        model_file.write_bytes(b"fake-onnx")
        vp_path = tmp_path / "vp_sherpa.npy"

        class FakeExtractor:
            def create_stream(self):
                class S:
                    def __init__(self):
                        self.data = np.empty(0, dtype=np.float32)

                    def accept_waveform(self, sr, samples):
                        self.data = np.asarray(samples, dtype=np.float32)

                    def input_finished(self):
                        pass

                return S()

            def is_ready(self, stream) -> bool:
                return stream.data.size > 0

            def compute(self, stream) -> np.ndarray:
                # Positive mean -> speaker A, negative mean -> speaker B
                if float(np.mean(stream.data)) >= 0:
                    return np.array([1.0, 0.1, 0.0, 0.0], dtype=np.float32)
                return np.array([0.0, 0.0, 1.0, 0.1], dtype=np.float32)

        vp = OwnerVoiceprintVerifier(
            voiceprint_path=vp_path,
            enabled=True,
            threshold=0.72,
            sherpa_model_path=model_file,
            extractor_factory=lambda p: FakeExtractor(),
        )
        assert vp.active_engine == "sherpa_campplus"
        meta = vp.enroll_from_samples([np.full(8000, 0.2, dtype=np.float32)], sr=16000)
        assert meta["engine"] == "sherpa_campplus"

        assert vp.verify(np.full(8000, 0.15, dtype=np.float32)).matched is True
        other = vp.verify(np.full(8000, -0.2, dtype=np.float32))
        assert other.matched is False
        assert other.reason == "speaker_mismatch"

    def test_enrollment_rejects_empty_or_silent_samples(self, tmp_path: Path):
        vp = OwnerVoiceprintVerifier(voiceprint_path=tmp_path / "vp.npy", enabled=True)
        with pytest.raises(ValueError):
            vp.enroll_from_samples([], sr=16000)
        with pytest.raises(ValueError):
            vp.enroll_from_samples([np.zeros(16000, dtype=np.float32)], sr=16000)


class TestLivePTYVoiceprintGating:
    def test_config_fields_and_live_pty_gating_and_voice_command(self, tmp_path: Path):
        vp_path = tmp_path / "owner_vp.npy"
        kw_path = tmp_path / "keywords.txt"
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            f"ui:\n  enabled: false\n"
            f"conversation:\n  vad_enabled: false\n"
            f"wake:\n"
            f"  kws_engine: auto\n"
            f"  keywords_file: {kw_path}\n"
            f"  voiceprint_enabled: false\n"
            f"  voiceprint_path: {vp_path}\n"
            f"  voiceprint_threshold: 0.72\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        assert cfg.wake.kws_engine == "auto"
        assert cfg.wake.keywords_file == str(kw_path)
        assert cfg.wake.voiceprint_enabled is False
        assert cfg.wake.voiceprint_threshold == pytest.approx(0.72)

        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()

        owner_audio = _synth_voice(120.0, [(500, 120), (1400, 180), (2500, 240)], dur=1.1, seed=1)
        stranger_audio = _synth_voice(240.0, [(760, 140), (2220, 220), (3450, 280)], dur=1.1, seed=2)

        # Disabled / un-enrolled -> never locks out anyone
        assert app._check_owner_voiceprint(stranger_audio, 16000, context="follow_up") is True

        # Voice command before enrollment
        assert app._handle_quick_command("voiceprint status") is True
        spoken_before = app._speak_queue.get_nowait()
        assert "enrolled nahi" in spoken_before.lower()

        # Enroll & enable -> owner passes, stranger blocked in follow-up & standby
        app.voiceprint.enroll_from_samples([owner_audio], sr=16000)
        app.voiceprint.enabled = True
        assert app._check_owner_voiceprint(owner_audio, 16000, context="follow_up") is True
        assert app._check_owner_voiceprint(owner_audio, 16000, context="standby") is True
        assert app._check_owner_voiceprint(stranger_audio, 16000, context="follow_up") is False
        assert app._check_owner_voiceprint(stranger_audio, 16000, context="standby") is False

        # Voice command after enrollment + enabled
        assert app._handle_quick_command("voiceprint status") is True
        spoken_after = app._speak_queue.get_nowait()
        assert "active" in spoken_after.lower()
