"""Option C Part 1 tests: Hinglish STT hardening, mode truncation fix, and pytest telemetry isolation."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from perla.brain.smart_router import SavingsTelemetry
from perla.config import LoggingConfig, load_config
from perla.stt.whisper_mlx import (
    _HALLUCINATION_SUBSTRINGS,
    _SILENCE_PHANTOMS,
    WhisperMLXEngine,
    filter_segments,
    is_hallucination,
)
from perla.tts.text_cleaner import condense_for_speech
from perla.utils import logging_manager
from perla.utils.modes import VOICE_MODES, VoiceModeManager

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestOptionCConfigHardening:
    def test_idle_unload_seconds_is_1800_and_initial_prompt_enriched(self) -> None:
        cfg = load_config(REPO_ROOT / "config.yaml")
        assert cfg.stt.idle_unload_seconds == pytest.approx(1800.0)
        prompt = (cfg.stt.initial_prompt or "").lower()
        for phrase in (
            "hey perla",
            "ye screen samjhao",
            "step by step sikhao",
            "explain karo",
            "next step",
            "brief mode on",
            "study mode on",
            "focus mode on",
            "git status",
            "pytest run karo",
        ):
            assert phrase in prompt, f"Expected Hinglish/SWE phrase {phrase!r} in stt.initial_prompt"


class TestOptionCWhisperHardening:
    @pytest.mark.parametrize(
        "phantom",
        [
            "I'm going to be doing a little bit of a video.",
            "I\u2019m going to be doing a little bit of a video",
            "Thanks for watching.",
            "Thank you for watching!",
            "Please subscribe",
            "Like and subscribe to my channel!",
            "Subtitles by Amara.org",
            "I'm going to be back.",
            "amara.org",
        ],
    )
    def test_hallucination_substrings_and_phantoms_are_filtered(self, phantom: str) -> None:
        assert is_hallucination(phantom) is True
        assert filter_segments(phantom) == ""

    def test_clean_hinglish_and_swe_utterances_pass_unharmed(self) -> None:
        for clean in (
            "Hey Perla, ye code check kar do aur batao kya error hai.",
            "Ye screen samjhao aur step by step sikhao.",
            "pytest run karo aur git status dikhao.",
        ):
            assert is_hallucination(clean) is False
            assert filter_segments(clean) == clean

        # Trailing hallucination tail segment is dropped while keeping clean speech segment
        kept = filter_segments(
            "Ye code check kar do Thanks for watching.",
            segments=[
                {"text": "Ye code check kar do", "no_speech_prob": 0.05, "avg_logprob": -0.2, "compression_ratio": 1.1},
                {"text": "Thanks for watching.", "no_speech_prob": 0.1, "avg_logprob": -0.3, "compression_ratio": 1.1},
            ],
            strict_segments=True,
        )
        assert kept == "Ye code check kar do"
        assert "i'm going to be doing a little bit of a video" in _HALLUCINATION_SUBSTRINGS
        assert "i'm going to be doing a little bit of a video." in _SILENCE_PHANTOMS

    def test_transcribe_passes_anti_hallucination_defaults_and_allows_caller_override(self) -> None:
        captured: dict[str, object] = {}

        class FakeMLX:
            @staticmethod
            def transcribe(audio, **kwargs):
                captured.clear()
                captured.update(kwargs)
                return {"text": "Ye code samjhao", "segments": []}

        eng = WhisperMLXEngine(
            model="mlx-community/whisper-large-v3-turbo",
            language=None,
            task="transcribe",
        )
        eng._mlx_whisper = FakeMLX()
        eng._loaded = True

        out = eng.transcribe(np.ones(1600, dtype=np.float32) * 0.1)
        assert out == "Ye code samjhao"
        assert captured["condition_on_previous_text"] is False
        assert captured["temperature"] == pytest.approx(0.0)
        assert captured["no_speech_threshold"] == pytest.approx(0.75)
        assert captured["compression_ratio_threshold"] == pytest.approx(2.2)
        assert "language" not in captured

        # Explicit caller overrides are respected
        eng.transcribe(
            np.ones(1600, dtype=np.float32) * 0.1,
            temperature=0.2,
            condition_on_previous_text=True,
            no_speech_threshold=0.5,
            compression_ratio_threshold=2.6,
        )
        assert captured["temperature"] == pytest.approx(0.2)
        assert captured["condition_on_previous_text"] is True
        assert captured["no_speech_threshold"] == pytest.approx(0.5)
        assert captured["compression_ratio_threshold"] == pytest.approx(2.6)

    def test_perla_stt_language_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, object] = {}

        class FakeMLX:
            @staticmethod
            def transcribe(audio, **kwargs):
                captured.clear()
                captured.update(kwargs)
                return {"text": "Haan bilkul", "segments": []}

        monkeypatch.setenv("PERLA_STT_LANGUAGE", "hi")
        eng = WhisperMLXEngine(model="mlx-community/whisper-large-v3-turbo", language=None)
        assert eng.language == "hi"
        eng._mlx_whisper = FakeMLX()
        eng._loaded = True

        eng.transcribe(np.ones(1600, dtype=np.float32) * 0.1)
        assert captured["language"] == "hi"

        # Setting PERLA_STT_LANGUAGE=auto switches back to auto-detect (omits language kwarg)
        monkeypatch.setenv("PERLA_STT_LANGUAGE", "auto")
        eng.transcribe(np.ones(1600, dtype=np.float32) * 0.1)
        assert "language" not in captured


class TestOptionCModeTruncationFix:
    def test_voice_mode_caps_normal_focus_brief_study_drill(self) -> None:
        assert VOICE_MODES["normal"].speech_max_sentences == 4
        assert VOICE_MODES["normal"].speech_max_chars == 520
        assert VOICE_MODES["focus"].speech_max_sentences == 2
        assert VOICE_MODES["focus"].speech_max_chars == 300
        assert VOICE_MODES["brief"].speech_max_sentences == 1
        assert VOICE_MODES["brief"].speech_max_chars == 160
        assert VOICE_MODES["study"].speech_max_sentences is None
        assert VOICE_MODES["study"].speech_max_chars is None
        assert VOICE_MODES["drill"].speech_max_sentences is None
        assert VOICE_MODES["drill"].speech_max_chars is None

        mgr = VoiceModeManager(initial_mode="normal")
        assert mgr.speech_max_sentences == 4
        assert mgr.speech_max_chars == 520

    def test_normal_mode_keeps_four_sentences_while_brief_stays_one_sentence(self) -> None:
        four_sentences = (
            "Pehle error ko trace karo aur stack trace dekho. "
            "Phir config file mein idle timeout check karo. "
            "Uske baad pytest run karke verify karo ki sab green hai. "
            "Last mein git status dekh kar clean commit bana do."
        )
        normal = condense_for_speech(four_sentences, mode="normal")
        assert "Pehle error ko trace karo" in normal
        assert "pytest run karke verify karo" in normal
        assert "clean commit bana do" in normal
        assert len(normal) <= 520

        brief = condense_for_speech(four_sentences, mode="brief")
        assert "Pehle error ko trace karo" in brief
        assert "pytest run karke" not in brief
        assert len(brief) <= 160


class TestOptionCPytestTelemetryIsolation:
    def test_events_jsonl_and_savings_stats_never_touch_real_home(self) -> None:
        real_events = Path.home() / ".perla" / "logs" / "events.jsonl"
        real_savings = Path.home() / ".perla" / "savings_stats.json"

        events_before = real_events.read_bytes() if real_events.is_file() else None
        savings_before = real_savings.read_bytes() if real_savings.is_file() else None

        # Env vars point into pytest tmp_path
        assert os.environ.get("PERLA_LOG_DIR")
        assert Path(os.environ["PERLA_LOG_DIR"]).resolve(strict=False) != real_events.parent.resolve(strict=False)
        assert os.environ.get("PERLA_SAVINGS_STATS_PATH")
        assert Path(os.environ["PERLA_SAVINGS_STATS_PATH"]).resolve(strict=False) != real_savings.resolve(strict=False)

        # Even explicit ~/.perla/logs and init_logging(LoggingConfig()) stay isolated
        out_dir = logging_manager.init_logging(LoggingConfig(enabled=True, dir="~/.perla/logs"))
        assert out_dir is not None
        assert out_dir.resolve(strict=False) != real_events.parent.resolve(strict=False)

        logging_manager.log_event("brain_turn_crash", level="ERROR", detail="pytest_probe_only")
        logging_manager.log_event("brain_turn_crash", level="ERROR", log_dir="~/.perla/logs", detail="explicit_home")
        logging_manager.flush_logging(timeout=1.0)
        logging_manager.shutdown_logging(timeout=1.0)

        iso_events = out_dir / "events.jsonl"
        assert iso_events.is_file()
        assert "pytest_probe_only" in iso_events.read_text(encoding="utf-8")

        # Even explicit SavingsTelemetry(path="~/.perla/savings_stats.json") stays isolated
        tel_default = SavingsTelemetry()
        tel_home = SavingsTelemetry(path="~/.perla/savings_stats.json")
        assert tel_default.path.resolve(strict=False) != real_savings.resolve(strict=False)
        assert tel_home.path.resolve(strict=False) != real_savings.resolve(strict=False)
        tel_home.record_turn(provider="ollama", is_local=True, latency_ms=0.1)
        assert tel_home.path.is_file()

        # Real ~/.perla files were completely untouched
        events_after = real_events.read_bytes() if real_events.is_file() else None
        savings_after = real_savings.read_bytes() if real_savings.is_file() else None
        assert events_after == events_before
        assert savings_after == savings_before
