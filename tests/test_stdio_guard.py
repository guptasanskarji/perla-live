"""Unit tests for thread-safe library stdout/stderr suppression (`perla.utils.stdio_guard`)."""

from __future__ import annotations

import io
import logging
import sys
import threading
import types
from typing import Any

import numpy as np
import pytest

from perla.stt import whisper_mlx as whisper_mod
from perla.tts import chatterbox_tts as chatterbox_mod
from perla.tts import qwen3_tts as qwen3_mod
from perla.utils import stdio_guard, suppress_library_stdio


class TestSuppressLibraryStdio:
    def test_single_thread_suppresses_stdout_stderr_and_logs_debug(
        self,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        test_logger = logging.getLogger("perla.test.stdio_guard.single")
        orig_out = sys.stdout
        orig_err = sys.stderr

        with caplog.at_level(logging.DEBUG, logger=test_logger.name):
            with suppress_library_stdio(logger=test_logger):
                print("  Initialized encoder codebooks")
                print("Warning: noisy stderr line", file=sys.stderr)
                sys.stdout.writelines(["line-one\n", "\n", "  line-two  \n"])
                sys.stdout.buffer.write(b"binary-noise\n")
                sys.stdout.flush()
                sys.stderr.flush()

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""
        assert sys.stdout is orig_out
        assert sys.stderr is orig_err
        assert stdio_guard._active_count == 0

        messages = [rec.getMessage() for rec in caplog.records if rec.name == test_logger.name]
        assert any("Initialized encoder codebooks" in m for m in messages)
        assert any("Warning: noisy stderr line" in m for m in messages)
        assert any("line-one" in m for m in messages)
        assert any("line-two" in m for m in messages)
        assert any("binary-noise" in m for m in messages)
        assert all(rec.levelno == logging.DEBUG for rec in caplog.records if rec.name == test_logger.name)

    def test_nested_suppression_preserves_isolation_and_restores_streams(
        self,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        outer_logger = logging.getLogger("perla.test.stdio_guard.outer")
        inner_logger = logging.getLogger("perla.test.stdio_guard.inner")
        orig_out = sys.stdout
        orig_err = sys.stderr

        with caplog.at_level(logging.DEBUG):
            with suppress_library_stdio(logger=outer_logger):
                assert sys.stdout is not orig_out
                print("outer-before")
                with suppress_library_stdio(logger=inner_logger):
                    print("inner-only")
                    print("inner-err", file=sys.stderr)
                # Outer suppression must still be active after inner exits
                assert sys.stdout is not orig_out
                assert stdio_guard._active_count == 1
                print("outer-after")

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""
        assert sys.stdout is orig_out
        assert sys.stderr is orig_err
        assert stdio_guard._active_count == 0

        outer_msgs = [r.getMessage() for r in caplog.records if r.name == outer_logger.name]
        inner_msgs = [r.getMessage() for r in caplog.records if r.name == inner_logger.name]
        assert any("outer-before" in m for m in outer_msgs)
        assert any("outer-after" in m for m in outer_msgs)
        assert not any("inner-only" in m for m in outer_msgs)
        assert any("inner-only" in m for m in inner_msgs)
        assert any("inner-err" in m for m in inner_msgs)

    def test_exception_safety_restores_streams_and_logs_partial_output(
        self,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        test_logger = logging.getLogger("perla.test.stdio_guard.exc")
        orig_out = sys.stdout
        orig_err = sys.stderr

        with caplog.at_level(logging.DEBUG, logger=test_logger.name):
            with pytest.raises(RuntimeError, match="boom"):
                with suppress_library_stdio(logger=test_logger):
                    print("before-boom-out")
                    print("before-boom-err", file=sys.stderr)
                    raise RuntimeError("boom")

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""
        assert sys.stdout is orig_out
        assert sys.stderr is orig_err
        assert stdio_guard._active_count == 0

        msgs = [r.getMessage() for r in caplog.records if r.name == test_logger.name]
        assert any("before-boom-out" in m for m in msgs)
        assert any("before-boom-err" in m for m in msgs)

    def test_multithread_isolation_clean_thread_passes_through_noisy_threads_suppressed(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        orig_out = sys.stdout
        orig_err = sys.stderr
        suppressed_ready = threading.Event()
        clean_done = threading.Event()
        errors: list[BaseException] = []

        def _noisy_thread(tag: str, signal_ready: bool) -> None:
            try:
                with suppress_library_stdio():
                    print(f"noisy-{tag}-1")
                    print(f"noisy-{tag}-err", file=sys.stderr)
                    if signal_ready:
                        suppressed_ready.set()
                    assert clean_done.wait(timeout=3.0)
                    print(f"noisy-{tag}-2")
            except BaseException as exc:
                errors.append(exc)

        def _clean_thread() -> None:
            try:
                assert suppressed_ready.wait(timeout=3.0)
                # While Thread A holds suppress_library_stdio(), Thread B writes must pass through!
                sys.stdout.write("clean-stdout-line\n")
                sys.stdout.writelines(["clean-writelines\n"])
                sys.stdout.flush()
                sys.stderr.write("clean-stderr-line\n")
                sys.stderr.flush()
            except BaseException as exc:
                errors.append(exc)
            finally:
                clean_done.set()

        t_noisy_a = threading.Thread(target=_noisy_thread, args=("A", True))
        t_noisy_c = threading.Thread(target=_noisy_thread, args=("C", False))
        t_clean_b = threading.Thread(target=_clean_thread)

        t_noisy_a.start()
        t_noisy_c.start()
        t_clean_b.start()

        t_noisy_a.join(timeout=5.0)
        t_noisy_c.join(timeout=5.0)
        t_clean_b.join(timeout=5.0)

        assert not t_noisy_a.is_alive()
        assert not t_noisy_c.is_alive()
        assert not t_clean_b.is_alive()
        assert errors == []
        assert sys.stdout is orig_out
        assert sys.stderr is orig_err
        assert stdio_guard._active_count == 0

        captured = capsys.readouterr()
        assert "clean-stdout-line\n" in captured.out
        assert "clean-writelines\n" in captured.out
        assert "clean-stderr-line\n" in captured.err
        assert "noisy-A" not in captured.out
        assert "noisy-A" not in captured.err
        assert "noisy-C" not in captured.out
        assert "noisy-C" not in captured.err

    def test_proxy_attributes_isatty_fileno_and_fallback_forwarding(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        class _CustomStream(io.StringIO):
            custom_marker = "sentinel-stream"

            @property
            def encoding(self) -> str:
                return "utf-8"

            @property
            def errors(self) -> str:
                return "strict"

            def isatty(self) -> bool:
                return True

        fake_out = _CustomStream()
        fake_err = _CustomStream()
        monkeypatch.setattr(sys, "stdout", fake_out)
        monkeypatch.setattr(sys, "stderr", fake_err)

        other_thread_checks: dict[str, Any] = {}
        entered = threading.Event()
        release = threading.Event()

        def _probe_other_thread() -> None:
            assert entered.wait(timeout=2.0)
            other_thread_checks["isatty"] = sys.stdout.isatty()
            other_thread_checks["marker"] = sys.stdout.custom_marker
            other_thread_checks["encoding"] = sys.stdout.encoding
            other_thread_checks["errors"] = sys.stdout.errors
            sys.stdout.write("from-other")
            release.set()

        t = threading.Thread(target=_probe_other_thread)
        t.start()
        try:
            with suppress_library_stdio():
                assert sys.stdout.isatty() is False
                assert sys.stderr.isatty() is False
                assert sys.stdout.encoding == "utf-8"
                assert sys.stdout.errors == "strict"
                with pytest.raises(io.UnsupportedOperation):
                    sys.stdout.fileno()
                print("suppressed-main")
                entered.set()
                assert release.wait(timeout=2.0)
        finally:
            t.join(timeout=3.0)

        assert sys.stdout is fake_out
        assert sys.stderr is fake_err
        assert fake_out.getvalue() == "from-other"
        assert fake_err.getvalue() == ""
        assert other_thread_checks == {
            "isatty": True,
            "marker": "sentinel-stream",
            "encoding": "utf-8",
            "errors": "strict",
        }

    def test_capture_bytes_buffer_handles_invalid_and_split_utf8_on_strict_stream(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        class _StrictStream(io.StringIO):
            @property
            def encoding(self) -> str:
                return "utf-8"

            @property
            def errors(self) -> str:
                return "strict"

        fake_out = _StrictStream()
        fake_err = _StrictStream()
        monkeypatch.setattr(sys, "stdout", fake_out)
        monkeypatch.setattr(sys, "stderr", fake_err)
        test_logger = logging.getLogger("perla.test.stdio_guard.bytes")

        with caplog.at_level(logging.DEBUG, logger=test_logger.name):
            with suppress_library_stdio(logger=test_logger):
                assert sys.stdout.buffer.write(b"\xff\xfe\n") == 3
                # Split 3-byte UTF-8 ellipsis (U+2026 = \xe2\x80\xa6) across two writes
                assert sys.stdout.buffer.write(b"\xe2\x80") == 2
                assert sys.stdout.buffer.write(b"\xa6\n") == 2
                assert sys.stdout.buffer.write(bytearray(b"from-bytearray\n")) == 15
                assert sys.stdout.buffer.write(memoryview(b"from-memoryview\n")) == 16
                sys.stdout.buffer.writelines([b"wl-1\n", memoryview(b"wl-2\n")])
                sys.stdout.buffer.flush()
                with pytest.raises(TypeError):
                    sys.stdout.buffer.write(5)  # type: ignore[arg-type]

        assert fake_out.getvalue() == ""
        assert fake_err.getvalue() == ""
        assert sys.stdout is fake_out
        assert sys.stderr is fake_err
        assert stdio_guard._active_count == 0

        msgs = [r.getMessage() for r in caplog.records if r.name == test_logger.name]
        assert any("\ufffd" in m for m in msgs)
        assert any("from-bytearray" in m for m in msgs)
        assert any("from-memoryview" in m for m in msgs)
        assert any("wl-1" in m for m in msgs)
        assert any("wl-2" in m for m in msgs)

    def test_none_stdout_and_stderr_never_crash_suppressed_or_unsuppressed_threads(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(sys, "stdout", None)
        monkeypatch.setattr(sys, "stderr", None)

        entered = threading.Event()
        release = threading.Event()
        other_saw: list[tuple[Any, Any]] = []
        errors: list[BaseException] = []

        def _other() -> None:
            try:
                assert entered.wait(timeout=2.0)
                other_saw.append((sys.stdout, sys.stderr))
            except BaseException as exc:
                errors.append(exc)
            finally:
                release.set()

        t = threading.Thread(target=_other)
        t.start()
        try:
            with suppress_library_stdio():
                assert sys.stdout is None
                assert sys.stderr is None
                entered.set()
                assert release.wait(timeout=2.0)
        finally:
            t.join(timeout=3.0)

        assert errors == []
        assert other_saw == [(None, None)]
        assert sys.stdout is None
        assert sys.stderr is None
        assert stdio_guard._active_count == 0

    def test_faulty_custom_logger_does_not_mask_context_exception(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        orig_out = sys.stdout
        orig_err = sys.stderr

        class _BrokenLogger:
            def isEnabledFor(self, _level: int) -> bool:
                return True

            def debug(self, *_args: Any, **_kwargs: Any) -> None:
                raise OSError("broken logger sink")

        with pytest.raises(ValueError, match="original-error"):
            with suppress_library_stdio(logger=_BrokenLogger()):  # type: ignore[arg-type]
                print("captured-out")
                print("captured-err", file=sys.stderr)
                raise ValueError("original-error")

        assert capsys.readouterr() == ("", "")
        assert sys.stdout is orig_out
        assert sys.stderr is orig_err
        assert stdio_guard._active_count == 0


class TestEngineStdioSuppressionIntegration:
    def test_qwen3_load_and_stream_suppress_mlx_audio_prints(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(qwen3_mod, "clear_mlx_cache", lambda: True)
        monkeypatch.setattr(qwen3_mod, "configure_mlx_cache_limit", lambda _limit: True)

        class _NoisyQwenModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                print("noisy-generate-setup")
                for idx in (1, 2):
                    print(f"noisy-chunk-{idx}")
                    print(f"noisy-chunk-err-{idx}", file=sys.stderr)
                    yield types.SimpleNamespace(
                        audio=np.full(128, 0.1 * idx, dtype=np.float32),
                        sample_rate=24000,
                    )

        def _noisy_load_model(_source: str) -> _NoisyQwenModel:
            print("  Initialized encoder codebooks")
            print("Loaded speech tokenizer from /tmp/model/speech_tokenizer")
            print("Warning: benign mlx_audio stderr note", file=sys.stderr)
            return _NoisyQwenModel()

        fake_utils = types.SimpleNamespace(load_model=_noisy_load_model)
        monkeypatch.setitem(sys.modules, "mlx_audio", types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "mlx_audio.tts", types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "mlx_audio.tts.utils", fake_utils)

        eng = qwen3_mod.Qwen3TTSEngine(model="mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit")
        assert eng.load() is True
        assert capsys.readouterr() == ("", "")

        stream = eng.synthesize_stream("Test progressive streaming without leaks.")
        chunk1, sr1 = next(stream)
        assert chunk1.size == 128 and sr1 == 24000
        # Proxy must NOT stay active while caller holds a suspended generator at yield
        assert stdio_guard._active_count == 0
        rest = list(stream)
        assert len(rest) == 1
        assert capsys.readouterr() == ("", "")
        assert stdio_guard._active_count == 0

    def test_qwen3_early_barge_in_close_suppresses_generator_finally_prints(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(qwen3_mod, "clear_mlx_cache", lambda: True)

        class _NoisyCloseQwenModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                try:
                    for idx in (1, 2, 3):
                        yield types.SimpleNamespace(
                            audio=np.full(128, 0.1 * idx, dtype=np.float32),
                            sample_rate=24000,
                        )
                finally:
                    print("noisy-generator-close-stdout")
                    print("noisy-generator-close-stderr", file=sys.stderr)

        eng = qwen3_mod.Qwen3TTSEngine()
        eng._model = _NoisyCloseQwenModel()

        stream = eng.synthesize_stream("Early barge-in test.")
        first_chunk, _sr = next(stream)
        assert first_chunk.size == 128
        stream.close()

        assert capsys.readouterr() == ("", "")
        assert stdio_guard._active_count == 0

    def test_chatterbox_load_and_synthesize_suppress_prints(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(chatterbox_mod, "clear_mlx_cache", lambda: True)
        monkeypatch.setattr(chatterbox_mod, "configure_mlx_cache_limit", lambda _limit: True)

        class _NoisyChatterboxModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                print("S3 Token -> Mel Inference...")
                print("Generating speech tokens: 100%|####|", file=sys.stderr)
                yield types.SimpleNamespace(
                    audio=np.ones(256, dtype=np.float32),
                    sample_rate=24000,
                )

        def _noisy_loader(_model_id: str) -> _NoisyChatterboxModel:
            print("Loading S3Tokenizer from mlx-community/S3TokenizerV2...")
            print("Loaded S3Tokenizer weights")
            print("Loaded pre-computed conditionals from conds.safetensors")
            return _NoisyChatterboxModel()

        eng = chatterbox_mod.ChatterboxTTSEngine(model_loader=_noisy_loader)
        assert eng.load() is True
        assert capsys.readouterr() == ("", "")

        out = eng.synthesize("Chatterbox test line.")
        assert out is not None
        audio, sr = out
        assert audio.size == 256 and sr == 24000
        assert capsys.readouterr() == ("", "")
        assert stdio_guard._active_count == 0

    def test_whisper_mlx_load_and_transcribe_suppress_prints(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(whisper_mod, "clear_mlx_cache", lambda: True)
        monkeypatch.setattr(whisper_mod, "configure_mlx_cache_limit", lambda _limit: True)

        def _noisy_transcribe(audio, **kwargs):
            print("Detected language: English")
            print("100%|##########| 3000/3000 frames", file=sys.stderr)
            return {"text": "hello perla", "segments": []}

        fake_mlx_whisper = types.SimpleNamespace(transcribe=_noisy_transcribe)
        monkeypatch.setitem(sys.modules, "mlx_whisper", fake_mlx_whisper)
        monkeypatch.setattr(
            whisper_mod.WhisperMLXEngine,
            "_resolve_local_model",
            staticmethod(lambda s: s),
        )

        eng = whisper_mod.WhisperMLXEngine(model="mlx-community/whisper-small", wake_model=None)
        eng.load()
        assert capsys.readouterr() == ("", "")

        text = eng.transcribe(np.ones(1600, dtype=np.float32) * 0.1)
        assert text == "hello perla"
        assert capsys.readouterr() == ("", "")
        assert stdio_guard._active_count == 0
