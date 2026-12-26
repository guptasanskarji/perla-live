"""Config schema contracts, YAML defaults, validation, and TTS hot-reload fingerprint tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from perla.config import PerlaConfig, TTSConfig, load_config
from perla.live_pty import PerlaLivePTY, _tts_signature
from perla.tts.qwen3_tts import Qwen3TTSEngine


class TestQwen3ConfigContracts:
    def test_repo_config_yaml_defaults_preserve_public_edge_and_qwen3_contract(self) -> None:
        repo_cfg = Path(__file__).resolve().parents[1] / "config.yaml"
        cfg = load_config(repo_cfg)

        # Public defaults must remain zero-key Edge + opt-in Dual-Script disabled
        assert cfg.tts.engine == "edge"
        assert cfg.tts.qwen3_streaming_interval == pytest.approx(0.5)
        assert cfg.tts.qwen3_dual_script_hinglish is False
        assert cfg.tts.qwen3_temperature == pytest.approx(0.6)
        assert cfg.tts.qwen3_top_p == pytest.approx(0.85)
        assert cfg.tts.qwen3_repetition_penalty == pytest.approx(1.08)

    def test_yaml_overrides_and_null_decoding_values(self, tmp_path: Path) -> None:
        custom_yaml = tmp_path / "config.yaml"
        custom_yaml.write_text(
            "tts:\n"
            "  engine: qwen3\n"
            "  qwen3_streaming_interval: 0.35\n"
            "  qwen3_dual_script_hinglish: true\n"
            "  qwen3_temperature: 0.7\n"
            "  qwen3_top_p: 0.9\n"
            "  qwen3_repetition_penalty: 1.12\n",
            encoding="utf-8",
        )
        cfg = load_config(custom_yaml)
        assert cfg.tts.engine == "qwen3"
        assert cfg.tts.qwen3_streaming_interval == pytest.approx(0.35)
        assert cfg.tts.qwen3_dual_script_hinglish is True
        assert cfg.tts.qwen3_temperature == pytest.approx(0.7)
        assert cfg.tts.qwen3_top_p == pytest.approx(0.9)
        assert cfg.tts.qwen3_repetition_penalty == pytest.approx(1.12)

        # Explicit null decoding params stay None (delegate to mlx-audio defaults)
        null_yaml = tmp_path / "null_qwen3.yaml"
        null_yaml.write_text(
            "tts:\n"
            "  qwen3_temperature: null\n"
            "  qwen3_top_p: null\n"
            "  qwen3_repetition_penalty: null\n",
            encoding="utf-8",
        )
        null_cfg = load_config(null_yaml)
        assert null_cfg.tts.qwen3_temperature is None
        assert null_cfg.tts.qwen3_top_p is None
        assert null_cfg.tts.qwen3_repetition_penalty is None

    def test_tts_config_sanitizes_out_of_range_and_malformed_qwen3_values(self) -> None:
        tts_clamped = TTSConfig(
            qwen3_streaming_interval=-2.0,
            qwen3_temperature=5.0,
            qwen3_top_p=2.5,
            qwen3_repetition_penalty=0.5,
        )
        assert tts_clamped.qwen3_streaming_interval == pytest.approx(0.1)
        assert tts_clamped.qwen3_temperature == pytest.approx(2.0)
        assert tts_clamped.qwen3_top_p == pytest.approx(1.0)
        assert tts_clamped.qwen3_repetition_penalty == pytest.approx(1.0)

        tts_bad = TTSConfig(
            qwen3_streaming_interval=float("nan"),
            qwen3_dual_script_hinglish=None,  # type: ignore[arg-type]
            qwen3_temperature=float("inf"),
            qwen3_top_p=True,  # type: ignore[arg-type]
            qwen3_repetition_penalty="bad",  # type: ignore[arg-type]
        )
        assert tts_bad.qwen3_streaming_interval == pytest.approx(0.5)
        assert tts_bad.qwen3_dual_script_hinglish is False
        assert tts_bad.qwen3_temperature == pytest.approx(0.6)
        assert tts_bad.qwen3_top_p == pytest.approx(0.85)
        assert tts_bad.qwen3_repetition_penalty == pytest.approx(1.08)

    def test_tts_hot_reload_fingerprint_tracks_all_qwen3_fields(self) -> None:
        base_cfg = PerlaConfig()
        base_sig = _tts_signature(base_cfg)

        for field_name, alt_val in (
            ("qwen3_streaming_interval", 0.25),
            ("qwen3_dual_script_hinglish", True),
            ("qwen3_temperature", 0.75),
            ("qwen3_temperature", None),
            ("qwen3_top_p", 0.92),
            ("qwen3_top_p", None),
            ("qwen3_repetition_penalty", 1.15),
            ("qwen3_repetition_penalty", None),
        ):
            mutated = PerlaConfig()
            setattr(mutated.tts, field_name, alt_val)
            assert _tts_signature(mutated) != base_sig, (
                f"_tts_signature failed to detect change in {field_name}={alt_val!r}"
            )

    def test_live_pty_init_tts_wires_all_qwen3_options(self) -> None:
        cfg = PerlaConfig()
        cfg.tts.engine = "qwen3"
        cfg.tts.qwen3_model = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit"
        cfg.tts.qwen3_voice = "vivian"
        cfg.tts.qwen3_instruct = "Warm crisp voice"
        cfg.tts.qwen3_lang = "auto"
        cfg.tts.qwen3_idle_unload_seconds = 180.0
        cfg.tts.qwen3_streaming_interval = 0.4
        cfg.tts.qwen3_dual_script_hinglish = True
        cfg.tts.qwen3_temperature = 0.55
        cfg.tts.qwen3_top_p = 0.88
        cfg.tts.qwen3_repetition_penalty = 1.1

        stub_app = object.__new__(PerlaLivePTY)
        stub_app.config = cfg
        stub_app.base_dir = Path(".")
        eng = PerlaLivePTY._init_tts(stub_app, cfg)

        assert isinstance(eng, Qwen3TTSEngine)
        assert eng.model_name == "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit"
        assert eng.voice == "vivian"
        assert eng.instruct == "Warm crisp voice"
        assert eng.lang_code == "auto"
        assert eng.idle_unload_seconds == pytest.approx(180.0)
        assert eng.streaming_interval == pytest.approx(0.4)
        assert eng.dual_script_hinglish is True
        assert eng.temperature == pytest.approx(0.55)
        assert eng.top_p == pytest.approx(0.88)
        assert eng.repetition_penalty == pytest.approx(1.1)
