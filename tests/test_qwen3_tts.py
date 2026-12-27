"""Unit tests for Qwen3-TTS progressive streaming, cancellation, signature safety, and Dual-Script Hinglish."""

from __future__ import annotations

import logging
import threading
import time
import types
from typing import Any

import numpy as np
import pytest

from perla.tts import qwen3_tts as qwen3_mod
from perla.tts.qwen3_tts import (
    ENGLISH_HOMOGRAPH_HINDI_MAP,
    ROMAN_HINDI_DUAL_SCRIPT_MAP,
    Qwen3TTSEngine,
    roman_hinglish_to_dual_script,
)
from perla.tts.text_cleaner import normalize_speech_entities


def _patch_clear_cache(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    cleared: list[bool] = []
    monkeypatch.setattr(qwen3_mod, "clear_mlx_cache", lambda: cleared.append(True) or True)
    return cleared


class TestQwen3ProgressiveStreaming:
    def test_true_progressive_chunk_streaming_and_default_decoding_kwargs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cleared = _patch_clear_cache(monkeypatch)
        timeline: list[str] = []
        captured_kwargs: list[dict[str, Any]] = []
        reset_calls: list[bool] = []
        now = [100.0]

        class _StreamingQwenModel:
            sample_rate = 24000
            speech_tokenizer = types.SimpleNamespace(
                decoder=types.SimpleNamespace(
                    reset_streaming_state=lambda: reset_calls.append(True)
                )
            )

            def generate(self, **kwargs):
                captured_kwargs.append(kwargs)
                for idx in (1, 2, 3):
                    timeline.append(f"gen_{idx}")
                    yield types.SimpleNamespace(
                        audio=np.full(512, 0.1 * idx, dtype=np.float32),
                        sample_rate=24000,
                    )

        eng = Qwen3TTSEngine(
            model="mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit",
            instruct="Warm Indian female voice",
            lang_code="auto",
            clock_fn=lambda: now[0],
        )
        eng._model = _StreamingQwenModel()

        received: list[tuple[np.ndarray, int]] = []
        for idx, (audio, sr) in enumerate(eng.synthesize_stream("Single sentence streaming test."), start=1):
            timeline.append(f"got_{idx}")
            received.append((audio, sr))

        # True progressive streaming: chunk 1 is yielded BEFORE chunk 2 is produced!
        assert timeline == ["gen_1", "got_1", "gen_2", "got_2", "gen_3", "got_3"]
        assert len(received) == 3
        assert all(arr.dtype == np.float32 and arr.size == 512 and sr == 24000 for arr, sr in received)

        assert len(captured_kwargs) == 1
        kw = captured_kwargs[0]
        assert kw["stream"] is True
        assert kw["streaming_interval"] == pytest.approx(0.5)
        assert kw["temperature"] == pytest.approx(0.6)
        assert kw["top_p"] == pytest.approx(0.85)
        assert kw["repetition_penalty"] == pytest.approx(1.08)
        assert kw["max_tokens"] == 96
        assert kw["verbose"] is False
        assert kw["lang_code"] == "auto"

        # Decoder streaming state reset on start and in finally
        assert len(reset_calls) == 2
        assert len(cleared) == 1
        assert eng._last_used_at == pytest.approx(100.0)
        assert eng._active_gen is None

    def test_custom_streaming_and_optional_none_decoding_kwargs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_clear_cache(monkeypatch)
        captured: list[dict[str, Any]] = []

        class _FakeModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                captured.append(kwargs)
                yield types.SimpleNamespace(audio=np.ones(256, dtype=np.float32), sample_rate=24000)

        eng = Qwen3TTSEngine(
            streaming_interval=0.3,
            temperature=None,
            top_p=None,
            repetition_penalty=None,
        )
        eng._model = _FakeModel()
        list(eng.synthesize_stream("Check optional decoding params."))

        assert len(captured) == 1
        assert captured[0]["stream"] is True
        assert captured[0]["streaming_interval"] == pytest.approx(0.3)
        assert "temperature" not in captured[0]
        assert "top_p" not in captured[0]
        assert "repetition_penalty" not in captured[0]

    def test_instant_mid_stream_cancel_event_and_cleanup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cleared = _patch_clear_cache(monkeypatch)
        generated_chunks: list[int] = []
        gen_closed = [False]
        now = [50.0]

        class _CancellableModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                try:
                    for idx in (1, 2, 3, 4):
                        generated_chunks.append(idx)
                        yield types.SimpleNamespace(
                            audio=np.full(256, 0.2, dtype=np.float32),
                            sample_rate=24000,
                        )
                finally:
                    gen_closed[0] = True

        eng = Qwen3TTSEngine(clock_fn=lambda: now[0])
        eng._model = _CancellableModel()

        cancel = threading.Event()
        got: list[np.ndarray] = []
        now[0] = 75.5
        for audio, _sr in eng.synthesize_stream("One long sentence for instant barge-in.", cancel_event=cancel):
            got.append(audio)
            cancel.set()

        # Stopped immediately after chunk 1: chunk 2 was never even generated!
        assert len(got) == 1
        assert generated_chunks == [1]
        assert gen_closed[0] is True
        assert len(cleared) == 1
        assert eng._last_used_at == pytest.approx(75.5)

        # Pre-set cancel_event skips model.generate entirely
        generated_chunks.clear()
        assert list(eng.synthesize_stream("Should not run.", cancel_event=cancel)) == []
        assert generated_chunks == []

    def test_early_caller_break_runs_finally_cleanup_and_releases_lock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cleared = _patch_clear_cache(monkeypatch)
        generated_chunks: list[int] = []
        gen_closed = [False]
        now = [123.0]

        class _MultiChunkModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                try:
                    for idx in (1, 2, 3):
                        generated_chunks.append(idx)
                        yield types.SimpleNamespace(
                            audio=np.full(128, 0.05, dtype=np.float32),
                            sample_rate=24000,
                        )
                finally:
                    gen_closed[0] = True

        eng = Qwen3TTSEngine(clock_fn=lambda: now[0])
        eng._model = _MultiChunkModel()

        stream = eng.synthesize_stream("Break early without cancel event.")
        first_audio, first_sr = next(stream)
        assert first_audio.size == 128 and first_sr == 24000
        assert generated_chunks == [1]

        # Closing the generator (equivalent to caller breaking out of for-loop) triggers finally
        stream.close()
        assert gen_closed[0] is True
        assert len(cleared) == 1
        assert eng._last_used_at == pytest.approx(123.0)
        assert eng.unload() is True

    def test_next_then_unload_does_not_deadlock_and_stops_stream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_clear_cache(monkeypatch)
        generated_chunks: list[int] = []
        gen_closed = [False]
        now = [200.0]

        class _MultiChunkModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                try:
                    for idx in (1, 2, 3):
                        generated_chunks.append(idx)
                        yield types.SimpleNamespace(
                            audio=np.full(128, 0.1, dtype=np.float32),
                            sample_rate=24000,
                        )
                finally:
                    gen_closed[0] = True

        eng = Qwen3TTSEngine(idle_unload_seconds=10.0, clock_fn=lambda: now[0])
        eng._model = _MultiChunkModel()
        eng._last_used_at = 100.0

        gen = eng.synthesize_stream("Mid-stream unload must never deadlock.")
        chunk1, sr1 = next(gen)
        assert chunk1.size == 128 and sr1 == 24000
        assert generated_chunks == [1]

        # While stream is active, maybe_unload_if_idle() returns False without blocking or unloading
        assert eng.maybe_unload_if_idle(now=500.0) is False
        assert eng.is_loaded is True

        # Explicit unload() while generator is suspended at yield must NOT deadlock!
        assert eng.unload() is True
        assert eng.is_loaded is False
        assert gen_closed[0] is True

        # Subsequent iteration stops cleanly with zero further chunks generated
        assert list(gen) == []
        assert generated_chunks == [1]

    def test_exception_in_stream_loop_then_unload_in_except_does_not_deadlock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_clear_cache(monkeypatch)
        generated_chunks: list[int] = []
        gen_closed = [False]

        class _MultiChunkModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                try:
                    for idx in (1, 2, 3):
                        generated_chunks.append(idx)
                        yield types.SimpleNamespace(
                            audio=np.full(128, 0.1, dtype=np.float32),
                            sample_rate=24000,
                        )
                finally:
                    gen_closed[0] = True

        eng = Qwen3TTSEngine()
        eng._model = _MultiChunkModel()

        unloaded_in_except = False
        try:
            for _chunk in eng.synthesize_stream("Consumer error mid-stream."):
                raise RuntimeError("consumer playback boom")
        except RuntimeError:
            # Must not deadlock even if generator is still alive in the traceback frame!
            unloaded_in_except = eng.unload()

        assert unloaded_in_except is True
        assert eng.is_loaded is False
        assert gen_closed[0] is True
        assert generated_chunks == [1]

    def test_concurrent_two_thread_streaming_serializes_without_truncation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_clear_cache(monkeypatch)
        assert Qwen3TTSEngine.supports_concurrent_prefetch is False

        thread_a_chunk1_yielded = threading.Event()
        thread_b_entered = threading.Event()
        chunks_a: list[float] = []
        chunks_b: list[float] = []
        errors: list[BaseException] = []

        class _FourChunkModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                tag = 1.0 if "Clause A" in kwargs["text"] else 2.0
                for idx in range(1, 5):
                    yield types.SimpleNamespace(
                        audio=np.full(128, tag * 10.0 + idx, dtype=np.float32),
                        sample_rate=24000,
                    )

        eng = Qwen3TTSEngine()
        eng._model = _FourChunkModel()

        def _run_a() -> None:
            try:
                for idx, (audio, _sr) in enumerate(eng.synthesize_stream("Clause A streams four chunks."), start=1):
                    chunks_a.append(float(audio[0]))
                    if idx == 1:
                        thread_a_chunk1_yielded.set()
                        # Wait briefly so Thread B is actively contending in _stream_sentence_chunks()
                        thread_b_entered.wait(timeout=2.0)
                        threading.Event().wait(timeout=0.06)
            except BaseException as exc:
                errors.append(exc)

        def _run_b() -> None:
            try:
                assert thread_a_chunk1_yielded.wait(timeout=2.0)
                thread_b_entered.set()
                for audio, _sr in eng.synthesize_stream("Clause B waits then streams four chunks."):
                    chunks_b.append(float(audio[0]))
            except BaseException as exc:
                errors.append(exc)

        ta = threading.Thread(target=_run_a)
        tb = threading.Thread(target=_run_b)
        ta.start()
        tb.start()
        ta.join(timeout=5.0)
        tb.join(timeout=5.0)

        assert not ta.is_alive() and not tb.is_alive()
        assert errors == []
        assert chunks_a == [11.0, 12.0, 13.0, 14.0]
        assert chunks_b == [21.0, 22.0, 23.0, 24.0]
        assert eng._active_gen is None
        assert eng._active_owner_tid is None

    def test_waiting_thread_b_unblocks_promptly_on_cancel_event(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_clear_cache(monkeypatch)
        thread_a_chunk1_yielded = threading.Event()
        allow_a_finish = threading.Event()
        cancel_b = threading.Event()
        chunks_a: list[int] = []
        chunks_b: list[int] = []

        class _FourChunkModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                for idx in range(1, 5):
                    yield types.SimpleNamespace(
                        audio=np.full(64, float(idx), dtype=np.float32),
                        sample_rate=24000,
                    )

        eng = Qwen3TTSEngine()
        eng._model = _FourChunkModel()

        def _run_a() -> None:
            for idx, (audio, _sr) in enumerate(eng.synthesize_stream("Clause A holds stream."), start=1):
                chunks_a.append(int(audio[0]))
                if idx == 1:
                    thread_a_chunk1_yielded.set()
                    allow_a_finish.wait(timeout=3.0)

        def _run_b() -> None:
            assert thread_a_chunk1_yielded.wait(timeout=2.0)
            for audio, _sr in eng.synthesize_stream("Clause B cancelled while waiting.", cancel_event=cancel_b):
                chunks_b.append(int(audio[0]))

        ta = threading.Thread(target=_run_a)
        tb = threading.Thread(target=_run_b)
        ta.start()
        tb.start()

        assert thread_a_chunk1_yielded.wait(timeout=2.0)
        threading.Event().wait(timeout=0.05)
        cancel_b.set()
        tb.join(timeout=1.0)
        assert not tb.is_alive(), "Waiting Thread B did not unblock promptly when cancel_event was set"
        assert chunks_b == []

        allow_a_finish.set()
        ta.join(timeout=2.0)
        assert not ta.is_alive()
        assert chunks_a == [1, 2, 3, 4]

    def test_load_expands_tilde_local_model_path_and_keeps_hf_repo_ids(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os
        import sys

        _patch_clear_cache(monkeypatch)
        monkeypatch.setattr(qwen3_mod, "configure_mlx_cache_limit", lambda _limit: True)
        seen_paths: list[str] = []

        class _StubModel:
            sample_rate = 24000

        fake_utils = types.SimpleNamespace(
            load_model=lambda src: seen_paths.append(src) or _StubModel()
        )
        monkeypatch.setitem(sys.modules, "mlx_audio", types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "mlx_audio.tts", types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "mlx_audio.tts.utils", fake_utils)

        # Tilde local path is expanded via os.path.expanduser before load_model()
        tilde_model = "~/.perla/models/perla-qwen3-tts-0.6b-hinglish-4bit"
        eng_local = Qwen3TTSEngine(model=tilde_model)
        assert eng_local.load() is True
        assert seen_paths[-1] == os.path.expanduser(tilde_model)
        assert not seen_paths[-1].startswith("~")

        # HuggingFace repo ID stays completely untouched
        hf_repo = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit"
        eng_hf = Qwen3TTSEngine(model=hf_repo)
        assert eng_hf.load() is True
        assert seen_paths[-1] == hf_repo

    def test_load_suppresses_raw_mlx_audio_stdout_and_stderr(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        import sys

        _patch_clear_cache(monkeypatch)
        monkeypatch.setattr(qwen3_mod, "configure_mlx_cache_limit", lambda _limit: True)

        class _StubModel:
            sample_rate = 24000

        def _noisy_loader(_src: str) -> _StubModel:
            print("  Initialized encoder codebooks")
            print("Loaded speech tokenizer from /Users/test/.perla/models/speech_tokenizer")
            print("Warning: benign stderr notice", file=sys.stderr)
            return _StubModel()

        fake_utils = types.SimpleNamespace(load_model=_noisy_loader)
        monkeypatch.setitem(sys.modules, "mlx_audio", types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "mlx_audio.tts", types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "mlx_audio.tts.utils", fake_utils)

        eng = Qwen3TTSEngine(model="mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit")
        assert eng.load() is True

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""


class TestQwen3SignatureCompatibility:
    def test_minimal_mock_generate_signature_omits_unsupported_kwargs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_clear_cache(monkeypatch)
        seen: list[tuple[str, str, bool]] = []

        class _MinimalLegacyModel:
            sample_rate = 24000

            def generate(self, text: str, lang_code: str = "auto", verbose: bool = False):
                seen.append((text, lang_code, verbose))
                yield types.SimpleNamespace(
                    audio=np.ones(320, dtype=np.float32),
                    sample_rate=24000,
                )

        eng = Qwen3TTSEngine(
            voice="vivian",
            instruct="Warm style",
            lang_code="english",
            streaming_interval=0.4,
            temperature=0.6,
            top_p=0.85,
            repetition_penalty=1.08,
        )
        eng._model = _MinimalLegacyModel()

        audio, sr = eng.synthesize("Minimal mock works seamlessly.")
        assert sr == 24000
        assert audio.size == 320
        assert seen == [("Minimal mock works seamlessly.", "english", False)]

    def test_partial_signature_passes_only_supported_params_and_skips_positional_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_clear_cache(monkeypatch)
        seen: list[dict[str, Any]] = []

        class _PartialModel:
            sample_rate = 24000

            def generate(
                self,
                text: str,
                lang_code: str = "auto",
                verbose: bool = False,
                stream: bool = False,
                streaming_interval: float = 2.0,
            ):
                seen.append(
                    {
                        "text": text,
                        "lang_code": lang_code,
                        "verbose": verbose,
                        "stream": stream,
                        "streaming_interval": streaming_interval,
                    }
                )
                yield types.SimpleNamespace(
                    audio=np.ones(160, dtype=np.float32),
                    sample_rate=24000,
                )

        eng = Qwen3TTSEngine(streaming_interval=0.5, temperature=0.6, top_p=0.85)
        eng._model = _PartialModel()
        list(eng.synthesize_stream("Partial signature test."))

        assert len(seen) == 1
        assert seen[0]["stream"] is True
        assert seen[0]["streaming_interval"] == pytest.approx(0.5)

        # Positional-only parameters must never be passed by keyword
        def _pos_only_fn(text: str, temperature: float = 0.6, /, *, lang_code: str = "auto"):
            return (text, temperature, lang_code)

        kw = qwen3_mod._build_generate_kwargs(
            _pos_only_fn,
            text="hi",
            lang_code="auto",
            voice=None,
            instruct="",
            ref_audio=None,
            ref_text=None,
            streaming_interval=0.5,
            temperature=0.6,
            top_p=0.85,
            repetition_penalty=1.08,
        )
        assert kw == {"lang_code": "auto"}

    def test_estimate_max_tokens_bounds(self) -> None:
        # Empty / whitespace / short 1-word clip -> clamped to floor 96 (8s at 12Hz)
        assert qwen3_mod._estimate_max_tokens("") == 96
        assert qwen3_mod._estimate_max_tokens("   ") == 96
        assert qwen3_mod._estimate_max_tokens("Free.") == 96
        assert qwen3_mod._estimate_max_tokens("   Free.   ") == 96
        assert qwen3_mod._estimate_max_tokens("a" * 34) == 96

        # Medium sentence -> proportional ceil(len * 2.8)
        assert qwen3_mod._estimate_max_tokens("a" * 35) == 98
        medium = "The server is free right now and ready to run your training job."
        assert len(medium) == 64
        assert qwen3_mod._estimate_max_tokens(medium) == 180
        assert qwen3_mod._estimate_max_tokens("a" * 100) == 280
        assert qwen3_mod._estimate_max_tokens("a" * 171) == 479

        # Very long text -> capped at ceiling 480 (40s at 12Hz)
        assert qwen3_mod._estimate_max_tokens("a" * 172) == 480
        assert qwen3_mod._estimate_max_tokens("a" * 500) == 480

    def test_build_generate_kwargs_max_tokens_and_max_new_tokens_handling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_clear_cache(monkeypatch)
        sample = "This is a medium length sentence for proportional token capping."
        expected = qwen3_mod._estimate_max_tokens(sample)
        assert expected == 180

        base_args = dict(
            text=sample,
            lang_code="auto",
            voice=None,
            instruct="",
            ref_audio=None,
            ref_text=None,
            streaming_interval=0.5,
            temperature=0.6,
            top_p=0.85,
            repetition_penalty=1.08,
        )

        # 1. Explicit max_tokens (no **kwargs) -> passes max_tokens only
        def _explicit_max_tokens(text: str, max_tokens: int | None = None):
            return (text, max_tokens)

        kw_mt = qwen3_mod._build_generate_kwargs(_explicit_max_tokens, **base_args)
        assert kw_mt == {"text": sample, "max_tokens": expected}

        # 2. Explicit max_new_tokens (no **kwargs) -> passes max_new_tokens only
        def _explicit_max_new_tokens(text: str, max_new_tokens: int | None = None):
            return (text, max_new_tokens)

        kw_mnt = qwen3_mod._build_generate_kwargs(_explicit_max_new_tokens, **base_args)
        assert kw_mnt == {"text": sample, "max_new_tokens": expected}

        # 3. Explicit max_new_tokens WITH **kwargs -> maps to max_new_tokens (not duplicate max_tokens)
        def _max_new_tokens_with_varkw(text: str, max_new_tokens: int | None = None, **kwargs):
            return (text, max_new_tokens, kwargs)

        kw_mnt_var = qwen3_mod._build_generate_kwargs(_max_new_tokens_with_varkw, **base_args)
        assert kw_mnt_var["max_new_tokens"] == expected
        assert "max_tokens" not in kw_mnt_var

        # 4. mlx_audio-style explicit max_tokens WITH **kwargs -> passes max_tokens only
        def _mlx_audio_style(text: str, max_tokens: int | None = None, **kwargs):
            return (text, max_tokens, kwargs)

        kw_mlx = qwen3_mod._build_generate_kwargs(_mlx_audio_style, **base_args)
        assert kw_mlx["max_tokens"] == expected
        assert "max_new_tokens" not in kw_mlx

        # 5. Pure **kwargs -> forwards max_tokens
        def _pure_varkw(**kwargs):
            return kwargs

        kw_var = qwen3_mod._build_generate_kwargs(_pure_varkw, **base_args)
        assert kw_var["max_tokens"] == expected
        assert "max_new_tokens" not in kw_var

        # 6. Neither max_tokens, max_new_tokens, nor **kwargs -> omits both
        def _no_cap(text: str, lang_code: str = "auto"):
            return (text, lang_code)

        kw_none = qwen3_mod._build_generate_kwargs(_no_cap, **base_args)
        assert kw_none == {"text": sample, "lang_code": "auto"}

        # 7. Positional-only max_tokens -> omitted
        def _pos_only_cap(text: str, max_tokens: int = 2048, /, *, lang_code: str = "auto"):
            return (text, max_tokens, lang_code)

        kw_pos = qwen3_mod._build_generate_kwargs(_pos_only_cap, **base_args)
        assert kw_pos == {"lang_code": "auto"}

        # 8. End-to-end through Qwen3TTSEngine with explicit max_tokens signature
        captured_caps: list[int | None] = []

        class _CappedModel:
            sample_rate = 24000

            def generate(self, text: str, max_tokens: int | None = None):
                captured_caps.append(max_tokens)
                yield types.SimpleNamespace(
                    audio=np.ones(128, dtype=np.float32),
                    sample_rate=24000,
                )

        eng = Qwen3TTSEngine()
        eng._model = _CappedModel()
        list(eng.synthesize_stream("Free."))
        list(eng.synthesize_stream(sample))
        assert captured_caps == [96, 180]


class TestRomanHinglishDualScript:
    def test_lexicon_size_and_homograph_disjointness(self) -> None:
        assert len(ROMAN_HINDI_DUAL_SCRIPT_MAP) >= 150
        # Anchor map and English homograph map must stay strictly disjoint
        assert set(ROMAN_HINDI_DUAL_SCRIPT_MAP).isdisjoint(set(ENGLISH_HOMOGRAPH_HINDI_MAP))

    def test_prompt_hinglish_interview_sentence(self) -> None:
        text = "Hey Aarav, chalo aaj Python aur machine learning ke interview ki taiyaari karte hain!"
        out = roman_hinglish_to_dual_script(text)
        assert out == "Hey Aarav, चलो आज Python और machine learning के interview की तैयारी करते हैं!"

    def test_laga_vs_lag_and_hindi_homograph_sentences(self) -> None:
        assert roman_hinglish_to_dual_script("Kal subah chhah baje alarm laga do.") == (
            "कल सुबह छह बजे alarm लगा दो."
        )
        assert roman_hinglish_to_dual_script("Mujhe lag raha hai model ready hai.") == (
            "मुझे लग रहा है model ready है."
        )
        assert roman_hinglish_to_dual_script("laga diya") == "लगा दिया"
        assert roman_hinglish_to_dual_script("lag raha") == "लग रहा"
        assert roman_hinglish_to_dual_script("aaj lag raha hai ki door jana padega") == (
            "आज लग रहा है की दूर जाना पड़ेगा"
        )
        assert roman_hinglish_to_dual_script("mere paas teen banana hain") == (
            "मेरे पास तीन बनाना हैं"
        )

    @pytest.mark.parametrize(
        "sentence",
        [
            "There is zero lag in the audio stream.",
            "Open the door please.",
            "We need the bare minimum setup for bare metal.",
            "This is a mere 5 seconds overhead.",
            "Go the extra mile for this feature.",
            "It targets a niche market.",
            "I ate a banana for breakfast.",
            "The honey bees are buzzing.",
            "There is a low hum from the speaker.",
            "The teen years are tough.",
            "It turned out to be a sham.",
            "She lives in Maine.",
            "The ship mast broke.",
            "What a din!",
            "Do an ab workout today.",
            "Main lag is fixed.",
            "Main banana split.",
            "The door's lock",
            "per se",
            "chow mein",
            "ne'er do well",
            "don't stop the music",
            "100 requests per second",
            "That is on par with baseline",
        ],
    )
    def test_pure_english_homographs_and_contractions_zero_corruption(
        self, sentence: str
    ) -> None:
        assert roman_hinglish_to_dual_script(sentence) == sentence

    def test_english_collocations_stay_english_inside_hinglish_clauses(self) -> None:
        assert roman_hinglish_to_dual_script("Yeh bare metal server bahut fast hai.") == (
            "यह bare metal server बहुत fast है."
        )
        assert roman_hinglish_to_dual_script("Aaj chow mein khana hai.") == (
            "आज chow mein खाना है."
        )
        assert roman_hinglish_to_dual_script("Yeh per se galat nahi hai.") == (
            "यह per se ग़लत नहीं है."
        )
        assert roman_hinglish_to_dual_script("Open door karo yaar, bahut garmi hai.") == (
            "Open door करो यार, बहुत garmi है."
        )

    def test_ambiguous_main_and_hi_context_handling(self) -> None:
        # English tech contexts: "main" MUST stay English
        for eng_phrase in (
            "Switch to main branch",
            "Check the main function in main.py",
            "Main server down hai",
            "main thread blocked hai",
            "main loop slow hai",
            "main file check karo",
            "main class refactor karna hai",
            "main method update karo",
            "main page reload ho gaya",
            "main window band kar do",
            "git checkout main",
        ):
            out = roman_hinglish_to_dual_script(eng_phrase)
            assert "मैं" not in out, f"Unexpectedly converted 'main' in: {eng_phrase!r} -> {out!r}"
            assert "main" in out.lower()

        # Hindi pronoun contexts: "main" -> "मैं"
        assert roman_hinglish_to_dual_script("main perla bol rahi hoon") == "मैं perla बोल रही हूँ"
        assert roman_hinglish_to_dual_script("Main abhi Docker error fix kar raha hoon") == (
            "मैं अभी Docker error fix कर रहा हूँ"
        )
        assert roman_hinglish_to_dual_script("Server par deploy kar do") == "Server पर deploy कर दो"

        # English "Hi" greeting stays untouched; Hindi particle "hi" converts
        assert roman_hinglish_to_dual_script("Hi Aarav, kaise ho?") == "Hi Aarav, कैसे हो?"
        assert roman_hinglish_to_dual_script("Aaj hi karna hai") == "आज ही करना है"

    def test_slash_and_ellipsis_not_mistaken_for_paths(self) -> None:
        assert roman_hinglish_to_dual_script("haan/nahi batao.") == "हाँ/नहीं बताओ."
        assert roman_hinglish_to_dual_script("Hello...aaj kaam karte hain.") == (
            "Hello...आज काम करते हैं."
        )
        # Real filesystem paths still stay protected!
        assert roman_hinglish_to_dual_script("Check /usr/aaj/kal and ~/aaj/notes please") == (
            "Check /usr/aaj/kal and ~/aaj/notes please"
        )

    def test_tech_terms_numbers_urls_and_existing_devanagari_untouched(self) -> None:
        tech = (
            "Python Docker API GPU Aarav Perla alarm interview machine learning "
            "ready model loss code error 42 3.14 https://example.com/aaj/kal "
            "user_ka_name fast-api main.py"
        )
        assert roman_hinglish_to_dual_script(tech) == tech

        # Text already containing Devanagari is preserved verbatim (mixed Dual-Script safe)
        mixed = "Hey Aarav, आज Python का model ready है and main branch clean है!"
        assert roman_hinglish_to_dual_script(mixed) == mixed

    def test_engine_opt_in_dual_script_and_never_logs_devanagari_at_info(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        _patch_clear_cache(monkeypatch)
        seen_texts: list[str] = []

        class _CapturingModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                seen_texts.append(kwargs["text"])
                yield types.SimpleNamespace(audio=np.ones(128, dtype=np.float32), sample_rate=24000)

        sample = "Namaste Aarav, aaj Python code check karte hain."

        # Default (dual_script_hinglish=False): sends Roman Hinglish untouched
        eng_off = Qwen3TTSEngine()
        eng_off._model = _CapturingModel()
        list(eng_off.synthesize_stream(sample))
        assert seen_texts[-1] == sample

        # Opt-in (dual_script_hinglish=True): sends Dual-Script to model, never logs Devanagari at INFO
        eng_on = Qwen3TTSEngine(dual_script_hinglish=True)
        eng_on._model = _CapturingModel()
        with caplog.at_level(logging.INFO, logger=qwen3_mod.__name__):
            list(eng_on.synthesize_stream(sample))

        assert seen_texts[-1] == "नमस्ते Aarav, आज Python code check करते हैं."
        for record in caplog.records:
            assert not any("\u0900" <= ch <= "\u097f" for ch in record.getMessage())

    def test_tier1_homographs_hindi_vs_english_contexts(self) -> None:
        # 1. "use" -> "उसे" (Hindi pronoun) vs English "use"
        assert roman_hinglish_to_dual_script("Main abhi use band karwa rahi hoon") == (
            "मैं अभी उसे band karwa रही हूँ"
        )
        assert roman_hinglish_to_dual_script("use bhej do") == "उसे भेज दो"
        assert roman_hinglish_to_dual_script("use check kar lo") == "उसे check कर लो"
        assert roman_hinglish_to_dual_script("Main Python use kar raha hoon") == (
            "मैं Python use कर रहा हूँ"
        )
        assert roman_hinglish_to_dual_script("Python use kar lo yaar") == "Python use कर लो यार"
        assert roman_hinglish_to_dual_script("Iska use case kya hai?") == "इसका use case क्या है?"
        assert roman_hinglish_to_dual_script("Please use Docker for this.") == (
            "Please use Docker for this."
        )
        assert roman_hinglish_to_dual_script("How to use LoRA in MLX?") == (
            "How to use LoRA in MLX?"
        )

        # 2. "the" -> "थे" (Hindi past plural) vs English "the"
        assert roman_hinglish_to_dual_script("hum log kar rahe the") == "हम लोग कर रहे थे"
        assert roman_hinglish_to_dual_script("wo aaye the") == "वो आए थे"
        assert roman_hinglish_to_dual_script("check the server") == "check the server"
        assert roman_hinglish_to_dual_script("Yaar check the server abhi") == (
            "यार check the server अभी"
        )

        # 3. "do" -> "दो" (Hindi verb/number) vs English "do"
        assert roman_hinglish_to_dual_script("kar do") == "कर दो"
        assert roman_hinglish_to_dual_script("Isko fix do yaar") == "इसको fix दो यार"
        assert roman_hinglish_to_dual_script("Bas do minute ruko") == "बस दो minute रुको"
        assert roman_hinglish_to_dual_script("do research") == "do research"
        assert roman_hinglish_to_dual_script("Yaar please do research") == (
            "यार please do research"
        )
        assert roman_hinglish_to_dual_script("Yaar how do you fix this?") == (
            "यार how do you fix this?"
        )

        # 4. "to" -> "तो" (Hindi particle) vs English "to"
        assert roman_hinglish_to_dual_script("agar error aaye to batao") == (
            "अगर error आए तो बताओ"
        )
        assert roman_hinglish_to_dual_script("wo to theek hai") == "वो तो ठीक है"
        assert roman_hinglish_to_dual_script("to chalo start karein") == "तो चलो start karein"
        assert roman_hinglish_to_dual_script("go to sleep") == "go to sleep"
        assert roman_hinglish_to_dual_script("Yaar switch to Claude kar lo") == (
            "यार switch to Claude कर लो"
        )
        assert roman_hinglish_to_dual_script("Isko upload to Hugging Face kar do") == (
            "इसको upload to Hugging Face कर दो"
        )
        assert roman_hinglish_to_dual_script("Yaar how to use Python batao") == (
            "यार how to use Python बताओ"
        )

        # 5. "me" -> "में" (Hindi postposition) vs English "me"
        assert roman_hinglish_to_dual_script("code me bug hai") == "code में bug है"
        assert roman_hinglish_to_dual_script("terminal me check karo") == "terminal में check करो"
        assert roman_hinglish_to_dual_script("tell me") == "tell me"
        assert roman_hinglish_to_dual_script("Yaar tell me kya hua") == "यार tell me क्या hua"
        assert roman_hinglish_to_dual_script("Help me please yaar") == "Help me please यार"
        assert roman_hinglish_to_dual_script("Let me know jab ready hai") == (
            "Let me know जब ready है"
        )
        assert roman_hinglish_to_dual_script("For me yeh theek hai") == "For me यह ठीक है"

        # 6. "is" -> "इस" (Hindi demonstrative) vs English "is"
        assert roman_hinglish_to_dual_script("is file me error hai") == "इस file में error है"
        assert roman_hinglish_to_dual_script("is baar perfect hoga") == "इस बार perfect होगा"
        assert roman_hinglish_to_dual_script("this is ready") == "this is ready"
        assert roman_hinglish_to_dual_script("Perla is running") == "Perla is running"
        assert roman_hinglish_to_dual_script("what is LoRA") == "what is LoRA"
        assert roman_hinglish_to_dual_script("Yaar what is LoRA batao") == (
            "यार what is LoRA बताओ"
        )

        # 7. "in" -> "इन" (Hindi plural demonstrative) vs English "in"
        assert roman_hinglish_to_dual_script("in sabko fix kar do") == "इन सबको fix कर दो"
        assert roman_hinglish_to_dual_script("in dono me kya farq hai") == (
            "इन dono में क्या farq है"
        )
        assert roman_hinglish_to_dual_script("in Python code likho") == "in Python code लिखो"
        assert roman_hinglish_to_dual_script("in background chal raha hai") == (
            "in background चल रहा है"
        )
        assert roman_hinglish_to_dual_script("in the terminal check karo") == (
            "in the terminal check करो"
        )

        # 8. "or" -> "और" (Hindi conjunction) vs English "or"
        assert roman_hinglish_to_dual_script("or kuch batao") == "और कुछ बताओ"
        assert roman_hinglish_to_dual_script("or phir kya hoga") == "और फिर क्या होगा"
        assert roman_hinglish_to_dual_script("or bhi options hain") == "और भी options हैं"
        assert roman_hinglish_to_dual_script("or achha lagega") == "और अच्छा lagega"
        assert roman_hinglish_to_dual_script("yes or no") == "yes or no"
        assert roman_hinglish_to_dual_script("Yaar yes or no batao") == "यार yes or no बताओ"
        assert roman_hinglish_to_dual_script("4-bit or 8-bit chahiye") == "4-bit or 8-bit चाहिए"

        # 9. "are" -> "अरे" (Hindi interjection) vs English "are"
        assert roman_hinglish_to_dual_script("are yaar") == "अरे यार"
        assert roman_hinglish_to_dual_script("are waah") == "अरे वाह"
        assert roman_hinglish_to_dual_script("tests are passing") == "tests are passing"
        assert roman_hinglish_to_dual_script("we are ready") == "we are ready"
        assert roman_hinglish_to_dual_script("Bhai tests are passing abhi") == (
            "भाई tests are passing अभी"
        )

        # 10. "he" -> "ही" (Hindi emphatic) vs English "he"
        assert roman_hinglish_to_dual_script("ek he baar me") == "एक ही बार में"
        assert roman_hinglish_to_dual_script("he said") == "he said"
        assert roman_hinglish_to_dual_script("he is ready") == "he is ready"
        assert roman_hinglish_to_dual_script("Yaar he said ki ready hai") == (
            "यार he said की ready है"
        )

        # 11. "us" -> "उस" (Hindi demonstrative) vs English "us"
        assert roman_hinglish_to_dual_script("us file me error hai") == "उस file में error है"
        assert roman_hinglish_to_dual_script("us ke liye") == "उस के लिए"
        assert roman_hinglish_to_dual_script("tell us yaar") == "tell us यार"
        assert roman_hinglish_to_dual_script("for us time kam hai") == "for us time कम है"
        assert roman_hinglish_to_dual_script("US server ready hai") == "US server ready है"

        # 12. "un" -> "उन" (Hindi plural demonstrative) vs English/acronym "UN"
        assert roman_hinglish_to_dual_script("un sabko bhej do") == "उन सबको भेज दो"
        assert roman_hinglish_to_dual_script("un logon ke liye") == "उन logon के लिए"
        assert roman_hinglish_to_dual_script("UN report aa gayi") == "UN report aa गई"

    def test_tier2_homographs_hindi_vs_english_collocations(self) -> None:
        # Hindi contexts -> Devanagari
        assert roman_hinglish_to_dual_script("sab log aa gaye") == "सब लोग aa गए"
        assert roman_hinglish_to_dual_script("ek bar try karo") == "एक बार try करो"
        assert roman_hinglish_to_dual_script("bhool mat jana") == "भूल मत जाना"
        assert roman_hinglish_to_dual_script("kaam ban gaya") == "काम बन गया"
        assert roman_hinglish_to_dual_script("meri baat sun bhai") == "मेरी बात सुन भाई"
        assert roman_hinglish_to_dual_script("thodi der bad milte hain") == (
            "थोड़ी देर बाद मिलते हैं"
        )
        assert roman_hinglish_to_dual_script("bus karo yaar") == "बस करो यार"
        assert roman_hinglish_to_dual_script("mera man nahi hai") == "मेरा मन नहीं है"
        assert roman_hinglish_to_dual_script("mere pass time nahi hai") == (
            "मेरे पास time नहीं है"
        )
        assert roman_hinglish_to_dual_script("char baje milte hain") == "चार बजे मिलते हैं"
        assert roman_hinglish_to_dual_script("ab age kya karna hai") == "अब आगे क्या करना है"
        assert roman_hinglish_to_dual_script("main so raha hoon") == "मैं सो रहा हूँ"
        assert roman_hinglish_to_dual_script("sahi bat hai") == "सही बात है"
        assert roman_hinglish_to_dual_script("kal rat bahut der ho gayi") == (
            "कल रात बहुत देर हो गई"
        )
        assert roman_hinglish_to_dual_script("sat baje milte hain") == "सात बजे मिलते हैं"
        assert roman_hinglish_to_dual_script("mera sir dard kar raha hai") == (
            "मेरा सिर dard कर रहा है"
        )

        # English & tech collocations inside Hinglish clauses -> stay Latin English!
        english_collocations = [
            ("error log check karo", "log", "लोग"),
            ("log file open karo", "log", "लोग"),
            ("git log dekho", "log", "लोग"),
            ("console log hata do", "log", "लोग"),
            ("log in kar lo", "log", "लोग"),
            ("progress bar atak gaya", "bar", "बार"),
            ("status bar check karo", "bar", "बार"),
            ("menu bar hide ho gaya", "bar", "बार"),
            ("search bar open karo", "bar", "बार"),
            ("yoga mat rakh do", "mat", "मत"),
            ("door mat saaf karo", "mat", "मत"),
            ("account ban ho gaya", "ban", "बन"),
            ("Aaj sun shine bahut tez hai", "sun", "सुन"),
            ("The sun bahut bright hai", "sun", "सुन"),
            ("bad request error aa raha hai", "bad", "बाद"),
            ("Yeh not bad hai yaar", "bad", "बाद"),
            ("Itna so bad lag raha hai", "bad", "बाद"),
            ("bus stop par milte hain", "bus", "बस"),
            ("good man hai wo", "man", "मन"),
            ("old man bol rahe the", "man", "मन"),
            ("tests pass ho gaye", "pass", "पास"),
            ("Yeh arg pass karo", "pass", "पास"),
            ("single pass me ho jayega", "pass", "पास"),
            ("all pass ho gaye", "pass", "पास"),
            ("char array use karo", "char", "चार"),
            ("char pointer pass karna hai", "char", "चार"),
            ("your age kya hai", "age", "आगे"),
            ("old age me", "age", "आगे"),
            ("my age 25 hai", "age", "आगे"),
            ("Yeh model so fast hai", "so", "सो"),
            ("So good lag raha hai", "so", "सो"),
            ("So we can test kar sakte hain", "so", "सो"),
            ("cricket bat le aao", "bat", "बात"),
            ("rat race se bahar niklo", "rat", "रात"),
            ("Main quietly sat down ho gaya", "sat", "सात"),
            ("yes sir kar deta hoon", "sir", "सिर"),
            ("thank you sir bahut madad mili", "sir", "सिर"),
            ("hello sir kaise ho", "sir", "सिर"),
        ]
        for phrase, eng_word, dev_word in english_collocations:
            out = roman_hinglish_to_dual_script(phrase)
            assert dev_word not in out, (
                f"Unexpectedly converted {eng_word!r} in {phrase!r} -> {out!r}"
            )
            assert eng_word in out.lower(), (
                f"Missing {eng_word!r} in {phrase!r} -> {out!r}"
            )

    def test_p1_and_p2_regression_edge_cases(self) -> None:
        # P1 #1: Numeric ranges at clause boundaries keep English "to" (never "तो")
        assert roman_hinglish_to_dual_script("100 -> 50 ho gaya") == "100 to 50 हो गया"
        assert roman_hinglish_to_dual_script("5 -> 10 baje tak") == "5 to 10 बजे तक"
        assert roman_hinglish_to_dual_script("Aaj 10 -> 20") == "आज 10 to 20"

        # P1 #6: Digit-flanked ':' and '.' do not split clauses or lose leading Hindi context
        assert roman_hinglish_to_dual_script("Main 14:30 par free hoon") == (
            "मैं 2:30 PM पर free हूँ"
        )
        assert roman_hinglish_to_dual_script("Kal 14:30 par milte hain") == (
            "कल 2:30 PM पर मिलते हैं"
        )
        assert roman_hinglish_to_dual_script("Hum 1.5 GB model download kar rahe hain") == (
            "हम 1.5 gigabytes model download कर रहे हैं"
        )
        assert roman_hinglish_to_dual_script("Wo 99.5% ready hai") == "वो 99.5 percent ready है"

        # P2 #7: Already-Devanagari input still runs speech entity normalization
        assert roman_hinglish_to_dual_script("आज 14:30 पर meeting है") == (
            "आज 2:30 PM पर meeting है"
        )
        assert roman_hinglish_to_dual_script("यह 243ms लेता है") == (
            "यह 243 milliseconds लेता है"
        )

        # P2 #8: Additional high-frequency mixed-Hinglish collocation guards
        assert roman_hinglish_to_dual_script("Python use mat karo") == "Python use मत करो"
        assert roman_hinglish_to_dual_script("GPU memory use kam hai") == (
            "GPU memory use कम है"
        )
        assert roman_hinglish_to_dual_script("Yaar it is me, daro mat") == (
            "यार it is me, daro मत"
        )
        assert roman_hinglish_to_dual_script("Bhai me too aa raha hoon") == (
            "भाई me too aa रहा हूँ"
        )
        assert roman_hinglish_to_dual_script("Mujhe DM me kar dena yaar") == (
            "मुझे DM me कर देना यार"
        )
        assert roman_hinglish_to_dual_script("Yaar tag me kar do") == "यार tag me कर दो"
        assert roman_hinglish_to_dual_script("Please contact us abhi") == (
            "Please contact us अभी"
        )
        assert roman_hinglish_to_dual_script("Yeh pass or fail test hai") == (
            "यह pass or fail test है"
        )
        assert roman_hinglish_to_dual_script("Good morning sir kaise ho") == (
            "Good morning sir कैसे हो"
        )
        assert roman_hinglish_to_dual_script("Cache age zyada ho gaya") == (
            "Cache age ज़्यादा हो गया"
        )
        assert roman_hinglish_to_dual_script("Iska bad UX lag raha hai") == (
            "इसका bad UX लग रहा है"
        )
        assert roman_hinglish_to_dual_script("Come on man chalo chalte hain") == (
            "Come on man चलो चलते हैं"
        )
        assert roman_hinglish_to_dual_script("Sat Sun off hai yaar") == (
            "Sat Sun off है यार"
        )


class TestSpeechEntityNormalization:
    def test_currency_units_times_big_o_versions_and_tech_jargon(self) -> None:
        assert normalize_speech_entities("₹8,750") == "8750 rupees"
        assert normalize_speech_entities("$20") == "20 dollars"
        assert normalize_speech_entities("243ms") == "243 milliseconds"
        assert normalize_speech_entities("243 ms") == "243 milliseconds"
        assert normalize_speech_entities("442 MB") == "442 megabytes"
        assert normalize_speech_entities("1.5 GB") == "1.5 gigabytes"
        assert normalize_speech_entities("64 KB") == "64 kilobytes"
        assert normalize_speech_entities("99.5%") == "99.5 percent"
        assert normalize_speech_entities("16kHz") == "16 kilohertz"
        assert normalize_speech_entities("24 kHz") == "24 kilohertz"

        # 24-hour times & non-time safety guards (including sentence-final period)
        assert normalize_speech_entities("14:30") == "2:30 PM"
        assert normalize_speech_entities("At 14:30.") == "At 2:30 PM."
        assert normalize_speech_entities("09:15") == "9:15 AM"
        assert normalize_speech_entities("00:30") == "12:30 AM"
        assert normalize_speech_entities("12:30") == "12:30 PM"
        assert normalize_speech_entities("14:30.5") == "14:30.5"
        assert normalize_speech_entities("127.0.0.1:7788") == "127.0.0.1:7788"
        assert normalize_speech_entities("14:30:05") == "14:30:05"
        assert normalize_speech_entities("ratio 1:2") == "ratio 1:2"

        # Big-O notation (including generalized expressions)
        assert normalize_speech_entities("O(log n)") == "O of log n"
        assert normalize_speech_entities("O(n log n)") == "O of n log n"
        assert normalize_speech_entities("O(k log k)") == "O of k log k"
        assert normalize_speech_entities("O(m + n)") == "O of m plus n"
        assert normalize_speech_entities("O(n^2)") == "O of n squared"
        assert normalize_speech_entities("O(1)") == "O of 1"
        assert normalize_speech_entities("O(n)") == "O of n"
        assert normalize_speech_entities("O(hello)") == "O(hello)"
        bad_big_o = "O(11111111111111111111111!)"
        t_big_o = time.perf_counter()
        assert normalize_speech_entities(bad_big_o) == bad_big_o
        assert (time.perf_counter() - t_big_o) < 0.05

        # Version numbers (and hex hash guard)
        assert normalize_speech_entities("v3.12") == "version 3 point 12"
        assert normalize_speech_entities("Perla v4.") == "Perla version 4."
        assert normalize_speech_entities("commit a9v4f1c2") == "commit a9v4f1c2"

        # Developer pronunciation lexicon
        assert normalize_speech_entities("Nginx") == "engine-x"
        assert normalize_speech_entities("kubectl") == "kube-control"
        assert normalize_speech_entities("PyPI") == "pie P I"
        assert normalize_speech_entities("deque") == "deck"
        assert normalize_speech_entities("tmux") == "tee-mux"
        assert normalize_speech_entities("BF16") == "B F 16"
        assert normalize_speech_entities("fp16") == "F P 16"
        assert normalize_speech_entities("fp32") == "F P 32"
        assert normalize_speech_entities("daemon") == "daemon"

        # Spaced arrow
        assert normalize_speech_entities("86.40% -> 42.15%") == (
            "86.40 percent to 42.15 percent"
        )

        # URLs, emails, and filesystem paths (including ~/...) stay untouched
        for protected in (
            "https://pypi.org/project/tmux/",
            "https://example.com/api?t=14:30",
            "/etc/nginx/nginx.conf",
            "/usr/local/bin/kubectl",
            "~/.perla/models/v3",
            "~/projects/perla",
        ):
            assert normalize_speech_entities(protected) == protected

        # ReDoS & malformed comma-list safety
        assert normalize_speech_entities("1,2,3,4,5ms") == "1,2,3,4,5ms"
        adversarial = "1," * 2000 + "x"
        t0 = time.perf_counter()
        assert normalize_speech_entities(adversarial) == adversarial
        assert (time.perf_counter() - t0) < 0.05

        # Idempotent
        sample = (
            "Nginx v3.12 at 14:30 takes 243ms (O(log n)) "
            "for ₹8,750: 86.40% -> 42.15% in BF16."
        )
        once = normalize_speech_entities(sample)
        assert normalize_speech_entities(once) == once

    def test_dual_script_wires_speech_entities_before_devanagari(self) -> None:
        assert roman_hinglish_to_dual_script("This is a mere 5ms overhead.") == (
            "This is a mere 5 milliseconds overhead."
        )
        assert roman_hinglish_to_dual_script("Iska complexity O(log n) hai.") == (
            "इसका complexity O of log n है."
        )
        assert roman_hinglish_to_dual_script("Iska complexity O(k log k) hai.") == (
            "इसका complexity O of k log k है."
        )
        assert roman_hinglish_to_dual_script("Loss 86.40% -> 42.15% ho gaya.") == (
            "Loss 86.40 percent to 42.15 percent हो गया."
        )
        assert roman_hinglish_to_dual_script("Nginx v3.12 server 14:30 par ready hai.") == (
            "engine-x version 3 point 12 server 2:30 PM पर ready है."
        )
        assert roman_hinglish_to_dual_script("127.0.0.1:7788 par model chal raha hai.") == (
            "127.0.0.1:7788 पर model चल रहा है."
        )
