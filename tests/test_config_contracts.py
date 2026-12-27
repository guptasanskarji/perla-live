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

    def test_qwen3_env_overrides_and_secrets_env_seeding(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from perla.live_pty import _load_tts_overrides_from_secrets_env

        for key in (
            "PERLA_TTS_ENGINE",
            "PERLA_QWEN3_MODEL",
            "PERLA_QWEN3_VOICE",
            "PERLA_QWEN3_DUAL_SCRIPT_HINGLISH",
            "PERLA_QWEN3_STREAMING_INTERVAL",
        ):
            monkeypatch.delenv(key, raising=False)

        # Direct env overrides apply cleanly with clamping and boolean parsing
        monkeypatch.setenv("PERLA_TTS_ENGINE", "qwen3")
        monkeypatch.setenv("PERLA_QWEN3_MODEL", "~/.perla/models/perla-qwen3-tts-0.6b-hinglish-4bit")
        monkeypatch.setenv("PERLA_QWEN3_VOICE", "custom_speaker")
        monkeypatch.setenv("PERLA_QWEN3_DUAL_SCRIPT_HINGLISH", "true")
        monkeypatch.setenv("PERLA_QWEN3_STREAMING_INTERVAL", "0.35")

        cfg = load_config()
        assert cfg.tts.engine == "qwen3"
        assert cfg.tts.qwen3_model == "~/.perla/models/perla-qwen3-tts-0.6b-hinglish-4bit"
        assert cfg.tts.qwen3_voice == "custom_speaker"
        assert cfg.tts.qwen3_dual_script_hinglish is True
        assert cfg.tts.qwen3_streaming_interval == pytest.approx(0.35)

        # Falsey boolean + clamped streaming interval + invalid float ignored cleanly
        monkeypatch.setenv("PERLA_QWEN3_DUAL_SCRIPT_HINGLISH", "off")
        monkeypatch.setenv("PERLA_QWEN3_STREAMING_INTERVAL", "0.01")
        cfg_clamped = load_config()
        assert cfg_clamped.tts.qwen3_dual_script_hinglish is False
        assert cfg_clamped.tts.qwen3_streaming_interval == pytest.approx(0.1)

        monkeypatch.setenv("PERLA_QWEN3_STREAMING_INTERVAL", "not-a-float")
        cfg_invalid = load_config()
        assert cfg_invalid.tts.qwen3_streaming_interval == pytest.approx(0.5)

        # secrets.env seeds unset keys via setdefault while explicit shell env vars win
        for key in (
            "PERLA_TTS_ENGINE",
            "PERLA_QWEN3_MODEL",
            "PERLA_QWEN3_VOICE",
            "PERLA_QWEN3_DUAL_SCRIPT_HINGLISH",
            "PERLA_QWEN3_STREAMING_INTERVAL",
        ):
            monkeypatch.delenv(key, raising=False)

        secrets_file = tmp_path / "secrets.env"
        secrets_file.write_text(
            "PERLA_TTS_ENGINE=qwen3\n"
            "PERLA_QWEN3_MODEL=~/.perla/models/custom-4bit\n"
            "PERLA_QWEN3_VOICE=serena\n"
            "PERLA_QWEN3_DUAL_SCRIPT_HINGLISH=1\n"
            "PERLA_QWEN3_STREAMING_INTERVAL=0.4\n",
            encoding="utf-8",
        )
        # Explicit shell override for voice must take precedence over secrets.env
        monkeypatch.setenv("PERLA_QWEN3_VOICE", "shell_voice")
        try:
            _load_tts_overrides_from_secrets_env(secrets_file)
            seeded_cfg = load_config()
            assert seeded_cfg.tts.engine == "qwen3"
            assert seeded_cfg.tts.qwen3_model == "~/.perla/models/custom-4bit"
            assert seeded_cfg.tts.qwen3_voice == "shell_voice"
            assert seeded_cfg.tts.qwen3_dual_script_hinglish is True
            assert seeded_cfg.tts.qwen3_streaming_interval == pytest.approx(0.4)
        finally:
            for key in (
                "PERLA_TTS_ENGINE",
                "PERLA_QWEN3_MODEL",
                "PERLA_QWEN3_VOICE",
                "PERLA_QWEN3_DUAL_SCRIPT_HINGLISH",
                "PERLA_QWEN3_STREAMING_INTERVAL",
            ):
                monkeypatch.delenv(key, raising=False)


class TestSTTLocalModelAndSecretsContracts:
    def test_whisper_mlx_resolve_local_model_expands_tilde_without_hf_hub(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sys
        import types

        import numpy as np

        from perla.stt import whisper_mlx as whisper_mod
        from perla.stt.whisper_mlx import WhisperMLXEngine

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        model_dir = tmp_path / ".perla" / "models" / "perla-whisper-large-v3-turbo-hinglish-4bit"
        model_dir.mkdir(parents=True)
        wake_dir = tmp_path / ".perla" / "models" / "perla-whisper-wake-small"
        wake_dir.mkdir(parents=True)
        model_file = tmp_path / ".perla" / "models" / "single-file.safetensors"
        model_file.write_bytes(b"weights")

        hf_calls: list[tuple[tuple, dict]] = []

        def _record_hf_download(*args, **kwargs):
            hf_calls.append((args, kwargs))
            return "/unexpected/hf/path"

        monkeypatch.setitem(
            sys.modules,
            "huggingface_hub",
            types.SimpleNamespace(snapshot_download=_record_hf_download),
        )

        tilde_dir = "~/.perla/models/perla-whisper-large-v3-turbo-hinglish-4bit"
        resolved_dir = WhisperMLXEngine._resolve_local_model(tilde_dir)
        assert resolved_dir == str(model_dir)
        assert not resolved_dir.startswith("~")

        tilde_file = "~/.perla/models/single-file.safetensors"
        assert WhisperMLXEngine._resolve_local_model(tilde_file) == str(model_file)

        # Empty/whitespace inputs must not resolve to "."
        assert WhisperMLXEngine._resolve_local_model("") == ""
        assert WhisperMLXEngine._resolve_local_model("   ") == "   "

        # End-to-end WhisperMLXEngine.load() passes expanded filesystem paths to mlx_whisper
        seen_paths: list[str] = []

        def _fake_transcribe(_audio, **kwargs):
            seen_paths.append(str(kwargs.get("path_or_hf_repo", "")))
            return {"text": "hello perla", "segments": []}

        monkeypatch.setitem(
            sys.modules,
            "mlx_whisper",
            types.SimpleNamespace(transcribe=_fake_transcribe),
        )
        monkeypatch.setattr(whisper_mod, "configure_mlx_cache_limit", lambda _limit: None)
        monkeypatch.setattr(whisper_mod, "clear_mlx_cache", lambda: False)

        eng = WhisperMLXEngine(
            model=tilde_dir,
            wake_model="~/.perla/models/perla-whisper-wake-small",
        )
        eng.load()
        assert eng._model_path == str(model_dir)
        assert eng._wake_model_path == str(wake_dir)
        assert str(model_dir) in seen_paths
        assert str(wake_dir) in seen_paths
        assert all(not p.startswith("~") for p in seen_paths)

        seen_paths.clear()
        assert eng.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=False) == "hello perla"
        assert seen_paths[-1] == str(model_dir)
        assert hf_calls == []

    def test_whisper_mlx_resolve_local_model_resolves_hf_repo_via_snapshot_download(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sys
        import types

        from perla.stt.whisper_mlx import WhisperMLXEngine

        calls: list[tuple[str, bool]] = []

        def _fake_snapshot_download(repo_id: str, *, local_files_only: bool = False) -> str:
            calls.append((repo_id, local_files_only))
            return "/fake/hf/cache/whisper-large-v3-turbo"

        monkeypatch.setitem(
            sys.modules,
            "huggingface_hub",
            types.SimpleNamespace(snapshot_download=_fake_snapshot_download),
        )

        repo_id = "mlx-community/whisper-large-v3-turbo"
        expected_snap = "/fake/hf/cache/whisper-large-v3-turbo"
        assert WhisperMLXEngine._resolve_local_model(repo_id) == expected_snap
        assert calls == [(repo_id, True)]

        # Safe fallback to original repo ID when offline snapshot lookup raises
        def _failing_snapshot_download(*_args, **_kwargs) -> str:
            raise OSError("not cached locally")

        monkeypatch.setitem(
            sys.modules,
            "huggingface_hub",
            types.SimpleNamespace(snapshot_download=_failing_snapshot_download),
        )
        assert WhisperMLXEngine._resolve_local_model(repo_id) == repo_id

    def test_faster_whisper_map_expands_tilde_local_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from perla.stt.faster_whisper_engine import map_mlx_model_to_faster_whisper

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        model_dir = tmp_path / ".perla" / "models" / "custom-ct2-whisper"
        model_dir.mkdir(parents=True)

        resolved = map_mlx_model_to_faster_whisper("~/.perla/models/custom-ct2-whisper")
        assert resolved == str(model_dir)
        assert not resolved.startswith("~")

        # Unresolvable tilde username falls through cleanly without raising RuntimeError/OSError
        bad_tilde = "~nonexistentuser_xyz_999/model"
        assert map_mlx_model_to_faster_whisper(bad_tilde) == bad_tilde

    def test_stt_secrets_env_seeding_and_shell_precedence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os

        from perla.live_pty import (
            _STT_SECRETS_ENV_KEYS,
            _TTS_SECRETS_ENV_KEYS,
            _load_tts_overrides_from_secrets_env,
            _load_voice_overrides_from_secrets_env,
        )

        assert _STT_SECRETS_ENV_KEYS == ("PERLA_STT_ENGINE", "PERLA_STT_MODEL")
        assert "PERLA_TTS_ENGINE" in _TTS_SECRETS_ENV_KEYS
        assert _load_tts_overrides_from_secrets_env is _load_voice_overrides_from_secrets_env

        for key in ("PERLA_STT_ENGINE", "PERLA_STT_MODEL"):
            monkeypatch.delenv(key, raising=False)

        secrets_file = tmp_path / "secrets.env"
        secrets_file.write_text(
            "PERLA_STT_ENGINE=whisper\n"
            "PERLA_STT_MODEL=~/.perla/models/perla-whisper-large-v3-turbo-hinglish-4bit\n",
            encoding="utf-8",
        )

        # Case 1: Both STT keys seeded via setdefault from secrets.env
        try:
            _load_tts_overrides_from_secrets_env(secrets_file)
            cfg = load_config()
            assert cfg.stt.engine == "whisper"
            assert cfg.stt.model == "~/.perla/models/perla-whisper-large-v3-turbo-hinglish-4bit"
        finally:
            for key in ("PERLA_STT_ENGINE", "PERLA_STT_MODEL"):
                os.environ.pop(key, None)

        # Case 2: Explicit shell env vars always win over secrets.env
        with monkeypatch.context() as mp:
            mp.setenv("PERLA_STT_ENGINE", "hybrid")
            mp.setenv("PERLA_STT_MODEL", "mlx-community/whisper-large-v3-turbo")
            _load_tts_overrides_from_secrets_env(secrets_file)
            cfg_override = load_config()
            assert cfg_override.stt.engine == "hybrid"
            assert cfg_override.stt.model == "mlx-community/whisper-large-v3-turbo"

        # Case 3: Partial shell override (only model set in shell, engine comes from secrets.env)
        try:
            with monkeypatch.context() as mp:
                mp.setenv("PERLA_STT_MODEL", "~/custom/shell-model")
                _load_voice_overrides_from_secrets_env(secrets_file)
                cfg_partial = load_config()
                assert cfg_partial.stt.engine == "whisper"
                assert cfg_partial.stt.model == "~/custom/shell-model"
        finally:
            for key in ("PERLA_STT_ENGINE", "PERLA_STT_MODEL"):
                os.environ.pop(key, None)

        assert "PERLA_STT_ENGINE" not in os.environ
        assert "PERLA_STT_MODEL" not in os.environ


class TestVoiceprintEnvOverridesAndSecretsContracts:
    def test_voiceprint_env_overrides_boolean_threshold_clamping_and_invalid_values(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Base YAML with explicit voiceprint_enabled: false and threshold: 0.72
        base_yaml = tmp_path / "config.yaml"
        base_yaml.write_text(
            "wake:\n  voiceprint_enabled: false\n  voiceprint_threshold: 0.72\n",
            encoding="utf-8",
        )

        # Truthy values enable voiceprint
        for raw_true in ("true", "1", "on", "yes", " TRUE "):
            monkeypatch.setenv("PERLA_VOICEPRINT_ENABLED", raw_true)
            cfg = load_config(base_yaml)
            assert cfg.wake.voiceprint_enabled is True

        # Falsey values disable voiceprint even when YAML enables it
        enabled_yaml = tmp_path / "enabled.yaml"
        enabled_yaml.write_text(
            "wake:\n  voiceprint_enabled: true\n  voiceprint_threshold: 0.72\n",
            encoding="utf-8",
        )
        for raw_false in ("false", "0", "off", "no", " OFF "):
            monkeypatch.setenv("PERLA_VOICEPRINT_ENABLED", raw_false)
            cfg = load_config(enabled_yaml)
            assert cfg.wake.voiceprint_enabled is False

        # Unrecognized values are ignored cleanly (preserve YAML/default value)
        for raw_bad in ("maybe", "", "2", "nope"):
            monkeypatch.setenv("PERLA_VOICEPRINT_ENABLED", raw_bad)
            assert load_config(base_yaml).wake.voiceprint_enabled is False
            assert load_config(enabled_yaml).wake.voiceprint_enabled is True

        monkeypatch.delenv("PERLA_VOICEPRINT_ENABLED", raising=False)

        # Valid threshold parses cleanly
        monkeypatch.setenv("PERLA_VOICEPRINT_THRESHOLD", "0.65")
        assert load_config(base_yaml).wake.voiceprint_threshold == pytest.approx(0.65)

        # Out-of-range thresholds clamp cleanly to [0.0, 1.0]
        monkeypatch.setenv("PERLA_VOICEPRINT_THRESHOLD", "-0.25")
        assert load_config(base_yaml).wake.voiceprint_threshold == pytest.approx(0.0)

        monkeypatch.setenv("PERLA_VOICEPRINT_THRESHOLD", "1.75")
        assert load_config(base_yaml).wake.voiceprint_threshold == pytest.approx(1.0)

        # Invalid / non-finite thresholds are ignored cleanly
        for bad_thresh in ("not-a-float", "", "nan", "NaN", "inf", "-inf"):
            monkeypatch.setenv("PERLA_VOICEPRINT_THRESHOLD", bad_thresh)
            assert load_config(base_yaml).wake.voiceprint_threshold == pytest.approx(0.72)

    def test_voiceprint_secrets_env_seeding_and_shell_precedence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os

        from perla.live_pty import (
            _STT_SECRETS_ENV_KEYS,
            _TTS_SECRETS_ENV_KEYS,
            _VOICE_SECRETS_ENV_KEYS,
            _WAKE_SECRETS_ENV_KEYS,
            _load_tts_overrides_from_secrets_env,
            _load_voice_overrides_from_secrets_env,
        )

        assert _WAKE_SECRETS_ENV_KEYS == (
            "PERLA_VOICEPRINT_ENABLED",
            "PERLA_VOICEPRINT_THRESHOLD",
        )
        for key in _WAKE_SECRETS_ENV_KEYS:
            assert key in _VOICE_SECRETS_ENV_KEYS
        assert _STT_SECRETS_ENV_KEYS == ("PERLA_STT_ENGINE", "PERLA_STT_MODEL")
        assert "PERLA_TTS_ENGINE" in _TTS_SECRETS_ENV_KEYS
        assert _load_tts_overrides_from_secrets_env is _load_voice_overrides_from_secrets_env

        for key in _WAKE_SECRETS_ENV_KEYS:
            monkeypatch.delenv(key, raising=False)

        secrets_file = tmp_path / "secrets.env"
        secrets_file.write_text(
            "PERLA_VOICEPRINT_ENABLED=true\n"
            "PERLA_VOICEPRINT_THRESHOLD=0.68\n",
            encoding="utf-8",
        )

        # Case 1: Both voiceprint keys seeded via setdefault from secrets.env
        try:
            _load_voice_overrides_from_secrets_env(secrets_file)
            cfg = load_config()
            assert cfg.wake.voiceprint_enabled is True
            assert cfg.wake.voiceprint_threshold == pytest.approx(0.68)
        finally:
            for key in _WAKE_SECRETS_ENV_KEYS:
                os.environ.pop(key, None)

        # Case 2: Explicit shell env vars always win over secrets.env
        with monkeypatch.context() as mp:
            mp.setenv("PERLA_VOICEPRINT_ENABLED", "false")
            mp.setenv("PERLA_VOICEPRINT_THRESHOLD", "0.85")
            _load_voice_overrides_from_secrets_env(secrets_file)
            cfg_override = load_config()
            assert cfg_override.wake.voiceprint_enabled is False
            assert cfg_override.wake.voiceprint_threshold == pytest.approx(0.85)

        # Case 3: Partial shell override (threshold from shell, enabled from secrets.env)
        try:
            with monkeypatch.context() as mp:
                mp.setenv("PERLA_VOICEPRINT_THRESHOLD", "0.55")
                _load_voice_overrides_from_secrets_env(secrets_file)
                cfg_partial = load_config()
                assert cfg_partial.wake.voiceprint_enabled is True
                assert cfg_partial.wake.voiceprint_threshold == pytest.approx(0.55)
        finally:
            for key in _WAKE_SECRETS_ENV_KEYS:
                os.environ.pop(key, None)

        assert "PERLA_VOICEPRINT_ENABLED" not in os.environ
        assert "PERLA_VOICEPRINT_THRESHOLD" not in os.environ
