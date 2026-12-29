"""Cross-platform unit tests for Perla Synced Interactive Guided Teaching Engine."""

from __future__ import annotations

import json
import math
import signal
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import pytest

from perla.ui import (
    GuidedStep as ExportedGuidedStep,
)
from perla.ui import (
    GuidedTeachingRunner as ExportedGuidedTeachingRunner,
)
from perla.ui import (
    GuidedTourResult as ExportedGuidedTourResult,
)
from perla.ui import (
    PerlaHUD,
    PerlaPointerOverlay,
    resolve_ui_asset,
)
from perla.ui.guided_tour import (
    ASK_LISTENING_LABEL,
    DEFAULT_BADGE,
    DEFAULT_CONTEXT_FILE,
    MAX_GUIDED_STEPS,
    MAX_QUIZ_OPTION_CHARS,
    MAX_QUIZ_OPTIONS,
    MAX_QUIZ_TEXT_CHARS,
    STEP_POINTER_DURATION_S,
    GuidedStep,
    GuidedTeachingRunner,
    GuidedTourResult,
    _make_signal_handler,
    build_arg_parser,
    create_tts_and_playback,
    get_resume_index,
    load_tour_state,
    normalize_guided_steps,
    perform_safe_click,
    resolve_step_coordinates,
    resolve_window_bounds,
)
from perla.ui.guided_tour import main as guided_tour_cli_main


class _MockPointer:
    """Records all pointer.point() and pointer.hide() calls into a shared event log."""

    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self.log = log
        self.point_calls: list[dict[str, Any]] = []
        self.hide_count = 0
        self.stop_count = 0

    def point(
        self,
        x: float,
        y: float,
        *,
        label: str = "",
        badge: str = "",
        duration: float = 4.5,
        style: str = "teach",
        glide: float = 0.65,
    ) -> bool:
        payload = {
            "x": x,
            "y": y,
            "label": label,
            "badge": badge,
            "duration": duration,
            "style": style,
            "glide": glide,
        }
        self.point_calls.append(payload)
        self.log.append(("point", payload))
        return True

    def hide(self) -> bool:
        self.hide_count += 1
        self.log.append(("hide", None))
        return True

    def stop(self) -> None:
        self.stop_count += 1
        self.log.append(("stop", None))


class _MockStreamingTTS:
    """Streaming TTS mock implementing `synthesize_stream(text, cancel_event=...)`."""

    def __init__(
        self,
        log: list[tuple[str, Any]],
        *,
        cancel_on_call: Optional[int] = None,
        cancel_event_to_set: Optional[threading.Event] = None,
    ) -> None:
        self.log = log
        self.calls: list[str] = []
        self.cancel_on_call = cancel_on_call
        self.cancel_event_to_set = cancel_event_to_set
        self.closed = False

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[tuple[np.ndarray, int]]:
        call_idx = len(self.calls)
        self.calls.append(text)
        self.log.append(("tts_stream", text))
        if self.cancel_on_call is not None and call_idx == self.cancel_on_call:
            if self.cancel_event_to_set is not None:
                self.cancel_event_to_set.set()
            elif cancel_event is not None:
                cancel_event.set()
            return
        yield np.zeros(128, dtype=np.float32), 24000

    def close(self) -> None:
        self.closed = True


class _MockBatchTTS:
    """Batch TTS mock implementing `synthesize(text, cancel_event=...)`."""

    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self.log = log
        self.calls: list[str] = []

    def synthesize(
        self,
        text: str,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[np.ndarray, int]:
        _ = cancel_event
        self.calls.append(text)
        self.log.append(("tts_batch", text))
        return np.ones(64, dtype=np.float32) * 0.2, 24000


class _MockStreamingPlayback:
    """Playback mock supporting `play_pcm_stream` and `stop`."""

    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self.log = log
        self.stop_count = 0
        self.received_cancel_events: list[Optional[threading.Event]] = []

    def play_pcm_stream(
        self,
        chunk_iter: Any,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        self.received_cancel_events.append(cancel_event)
        chunks = list(chunk_iter)
        self.log.append(("play_pcm_stream", len(chunks)))
        if cancel_event is not None and cancel_event.is_set():
            return False
        return True

    def stop(self) -> None:
        self.stop_count += 1
        self.log.append(("playback_stop", None))


class _MockAudioPlayback:
    """Playback mock supporting `play_audio(samples, sr, cancel_event=...)`."""

    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self.log = log
        self.stop_count = 0
        self.received_cancel_events: list[Optional[threading.Event]] = []

    def play_audio(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        self.received_cancel_events.append(cancel_event)
        self.log.append(("play_audio", (int(np.asarray(samples).size), int(sample_rate))))
        if cancel_event is not None and cancel_event.is_set():
            return False
        return True

    def stop(self) -> None:
        self.stop_count += 1
        self.log.append(("playback_stop", None))


class TestStepNormalizationAndDefaults:
    def test_step_defaults_and_style_resolution(self) -> None:
        teach_step = GuidedStep(x=100, y=200, label="Inspect ROE")
        assert teach_step.badge == DEFAULT_BADGE
        assert teach_step.style == "teach"
        assert teach_step.click is False

        click_step = GuidedStep(x=300, y=400, label="Profit & Loss", click=True)
        assert click_step.style == "pilot"
        assert click_step.click is True

        explicit = GuidedStep(x=10, y=20, click=True, style="spotlight")
        assert explicit.style == "spotlight"

    def test_rejects_invalid_coordinates_and_caps_at_20(self) -> None:
        bad_steps: list[Any] = [
            {"x": float("nan"), "y": 100, "label": "nan"},
            {"x": 100, "y": float("inf"), "label": "inf"},
            {"x": float("-inf"), "y": 100, "label": "ninf"},
            {"x": True, "y": 100, "label": "bool"},
            {"x": "not-a-number", "y": 50, "label": "str"},
            GuidedStep(x=float("nan"), y=50, label="nan-dc"),
            "not-a-dict",
        ]
        assert normalize_guided_steps(bad_steps) == []

        many_steps = [{"x": i * 10, "y": i * 5, "label": f"Step {i}"} for i in range(28)]
        normalized = normalize_guided_steps(many_steps)
        assert len(normalized) == MAX_GUIDED_STEPS == 20
        assert normalized[0].label == "Step 0"
        assert normalized[-1].label == "Step 19"

    def test_empty_steps_returns_clean_result(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockPointer(log)
        runner = GuidedTeachingRunner(pointer=pointer)
        result = runner.run_steps([])
        assert result == GuidedTourResult(
            completed=False,
            completed_steps=0,
            total_steps=0,
            interrupted_at=None,
            reason="no_valid_steps",
        )
        assert pointer.point_calls == []


class TestLockstepExecutionAndOrdering:
    def test_exact_lockstep_order_point_click_speak_pause_hide_streaming(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockPointer(log)
        tts = _MockStreamingTTS(log)
        playback = _MockStreamingPlayback(log)
        cancel_ev = threading.Event()

        def fake_click(x: float, y: float) -> bool:
            log.append(("click", (x, y)))
            return True

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=fake_click,
            cancel_event=cancel_ev,
            allow_clicks=True,
        )

        # Record pause waits to verify exact ordering between steps
        waits: list[float] = []
        orig_wait = runner._interruptible_wait

        def tracked_wait(seconds: float) -> bool:
            waits.append(round(seconds, 3))
            log.append(("wait", round(seconds, 3)))
            return orig_wait(0.0)

        runner._interruptible_wait = tracked_wait  # type: ignore[method-assign]

        steps = [
            GuidedStep(
                x=420,
                y=180,
                label="Profit & Loss Tab",
                speech="Chalo Profit and Loss tab kholte hain!",
                click=True,
                wait_after_click=0.4,
                pause_after=0.5,
                glide=0.3,
            ),
            GuidedStep(
                x=610,
                y=320,
                label="Net Profit Row",
                speech="Yahan dekho, Net Profit har saal grow hua hai.",
                click=False,
                pause_after=0.6,
                glide=1.2,  # glide wait should be capped at 0.8s
            ),
        ]

        res = runner.run_steps(steps)
        assert res == GuidedTourResult(
            completed=True,
            completed_steps=2,
            total_steps=2,
            interrupted_at=None,
            reason="completed",
        )

        # Verify pointer uses 120.0s safety duration so long narrations never lose spotlight mid-sentence
        assert STEP_POINTER_DURATION_S == 120.0
        assert pointer.point_calls[0]["duration"] == 120.0
        assert pointer.point_calls[0]["style"] == "pilot"
        assert pointer.point_calls[1]["duration"] == 120.0
        assert pointer.point_calls[1]["style"] == "teach"
        assert pointer.hide_count == 1

        # Verify cancel_event was forwarded to playback
        assert playback.received_cancel_events == [cancel_ev, cancel_ev]

        # Verify exact lockstep event sequence across both steps
        kinds = [entry[0] for entry in log]
        assert kinds == [
            # Step 0 (click=True)
            "point",
            "wait",  # glide wait (0.3s)
            "click",
            "wait",  # wait_after_click (0.4s)
            "tts_stream",
            "play_pcm_stream",
            "wait",  # pause_after (0.5s)
            # Step 1 (click=False -> NO click!)
            "point",
            "wait",  # glide wait capped at min(1.2, 0.8) = 0.8s
            "tts_stream",
            "play_pcm_stream",
            "wait",  # pause_after (0.6s)
            # Final cleanup
            "hide",
        ]
        assert waits == [0.3, 0.4, 0.5, 0.8, 0.6]

    def test_batch_tts_with_play_audio(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockPointer(log)
        tts = _MockBatchTTS(log)
        playback = _MockAudioPlayback(log)
        cancel_ev = threading.Event()

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda _x, _y: True,
            cancel_event=cancel_ev,
        )
        runner._interruptible_wait = lambda _s: cancel_ev.is_set()  # type: ignore[method-assign]

        res = runner.run_steps(
            [{"x": 150, "y": 250, "label": "Cell 1", "speech": "Run this cell first."}]
        )
        assert res.completed is True
        assert playback.received_cancel_events == [cancel_ev]
        assert [k for k, _ in log] == ["point", "tts_batch", "play_audio", "hide"]

    def test_allow_clicks_false_blocks_all_clicks(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockPointer(log)
        tts = _MockStreamingTTS(log)
        playback = _MockStreamingPlayback(log)
        clicks: list[tuple[float, float]] = []

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda x, y: clicks.append((x, y)) or True,
            allow_clicks=False,
        )
        runner._interruptible_wait = lambda _s: False  # type: ignore[method-assign]

        res = runner.run_steps(
            [
                GuidedStep(x=200, y=300, label="Tab A", speech="Step 1", click=True),
                GuidedStep(x=400, y=500, label="Tab B", speech="Step 2", click=True),
            ]
        )
        assert res.completed is True
        assert res.completed_steps == 2
        assert clicks == []
        assert pointer.hide_count == 1

    def test_no_tts_waits_interruptibly(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockPointer(log)
        waited: list[float] = []

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=None,
            playback=None,
            click_fn=lambda _x, _y: True,
            no_tts_wait_s=2.0,
        )

        def fake_wait(sec: float) -> bool:
            waited.append(round(sec, 3))
            return False

        runner._interruptible_wait = fake_wait  # type: ignore[method-assign]

        res = runner.run_steps([GuidedStep(x=100, y=100, glide=0.2, pause_after=0.3)])
        assert res.completed is True
        assert waited == [0.2, 2.0, 0.3]
        assert pointer.hide_count == 1


class TestInterruptionResumeAndHumanOverride:
    def test_mid_tour_cancel_stops_immediately_hides_pointer_and_resumes_cleanly(
        self, tmp_path: Path
    ) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockPointer(log)
        cancel_ev = threading.Event()
        # Trigger cancel_event right when step 1 begins speaking
        tts = _MockStreamingTTS(log, cancel_on_call=1, cancel_event_to_set=cancel_ev)
        playback = _MockStreamingPlayback(log)
        state_path = tmp_path / "tour_state.json"

        steps = [
            GuidedStep(x=100, y=100, label="Step 0", speech="First step", glide=0.05, pause_after=0.0),
            GuidedStep(x=200, y=200, label="Step 1", speech="Second step", glide=0.05, pause_after=0.0),
            GuidedStep(x=300, y=300, label="Step 2", speech="Third step", glide=0.05, pause_after=0.0),
        ]

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda _x, _y: True,
            cancel_event=cancel_ev,
            state_file=state_path,
        )
        runner._interruptible_wait = lambda _s: cancel_ev.is_set()  # type: ignore[method-assign]

        res1 = runner.run_steps(steps)
        assert res1 == GuidedTourResult(
            completed=False,
            completed_steps=1,
            total_steps=3,
            interrupted_at=1,
            reason="cancelled",
        )
        assert pointer.hide_count == 1
        assert playback.stop_count >= 1
        assert tts.calls == ["First step", "Second step"]

        # Verify state checkpoint saved exact progress
        saved = load_tour_state(state_path)
        assert saved is not None
        assert saved["last_completed_step"] == 0
        assert saved["next_step"] == 1
        assert saved["interrupted_at"] == 1
        assert saved["completed"] is False
        assert get_resume_index(state_path) == 1

        # Resume cleanly from interrupted_at (= 1)
        cancel_ev.clear()
        tts.cancel_on_call = None
        tts.calls.clear()
        res2 = runner.run_steps(steps, start_index=res1.interrupted_at or 0)
        assert res2 == GuidedTourResult(
            completed=True,
            completed_steps=3,
            total_steps=3,
            interrupted_at=None,
            reason="completed",
        )
        assert tts.calls == ["Second step", "Third step"]
        assert pointer.hide_count == 2

        final_state = load_tour_state(state_path)
        assert final_state is not None
        assert final_state["last_completed_step"] == 2
        assert final_state["completed"] is True

    def test_human_mouse_override_aborts_remaining_steps_and_clicks(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockPointer(log)
        tts = _MockStreamingTTS(log)
        playback = _MockStreamingPlayback(log)
        clicks: list[tuple[float, float]] = []

        # Simulated cursor: Perla clicks (100, 100) on step 0, then user yanks mouse to (300, 300) (> 40px!)
        mouse_state = {"pos": (100.0, 100.0)}

        def fake_click(x: float, y: float) -> bool:
            clicks.append((x, y))
            mouse_state["pos"] = (x, y)
            return True

        def on_step_complete(idx: int, _step: GuidedStep) -> None:
            if idx == 0:
                # User intentionally moves physical mouse > 40px away before step 1 starts
                mouse_state["pos"] = (300.0, 300.0)

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=fake_click,
            mouse_pos_fn=lambda: mouse_state["pos"],
            human_override_px=40.0,
            on_step_complete=on_step_complete,
        )
        runner._interruptible_wait = lambda _s: False  # type: ignore[method-assign]

        steps = [
            GuidedStep(x=100, y=100, label="Tab 1", speech="Clicking Tab 1", click=True),
            GuidedStep(x=250, y=150, label="Tab 2", speech="Clicking Tab 2", click=True),
        ]

        res = runner.run_steps(steps)
        assert res == GuidedTourResult(
            completed=False,
            completed_steps=1,
            total_steps=2,
            interrupted_at=1,
            reason="mouse_override",
        )
        assert clicks == [(100.0, 100.0)]
        assert tts.calls == ["Clicking Tab 1"]
        assert pointer.hide_count == 1

    def test_small_mouse_jitter_within_40px_does_not_abort(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockPointer(log)
        tts = _MockStreamingTTS(log)
        playback = _MockStreamingPlayback(log)
        mouse_state = {"pos": (100.0, 100.0)}

        def fake_click(x: float, y: float) -> bool:
            mouse_state["pos"] = (x, y)
            return True

        def on_step_complete(idx: int, _step: GuidedStep) -> None:
            if idx == 0:
                # 20px jitter (< 40px threshold) should NOT trigger override
                mouse_state["pos"] = (115.0, 112.0)

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=fake_click,
            mouse_pos_fn=lambda: mouse_state["pos"],
            human_override_px=40.0,
            on_step_complete=on_step_complete,
        )
        runner._interruptible_wait = lambda _s: False  # type: ignore[method-assign]

        res = runner.run_steps(
            [
                GuidedStep(x=100, y=100, speech="Step 1", click=True),
                GuidedStep(x=200, y=200, speech="Step 2", click=True),
            ]
        )
        assert res.completed is True
        assert res.completed_steps == 2


class TestSafeClickValidation:
    def test_perform_safe_click_rejects_non_darwin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("perla.ui.guided_tour.sys.platform", "linux")
        assert perform_safe_click(100.0, 200.0) is False

    def test_perform_safe_click_rejects_nan_inf_bool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("perla.ui.guided_tour.sys.platform", "darwin")
        assert perform_safe_click(float("nan"), 100.0) is False
        assert perform_safe_click(100.0, float("inf")) is False
        assert perform_safe_click(float("-inf"), 100.0) is False
        assert perform_safe_click(True, 100.0) is False  # type: ignore[arg-type]
        assert perform_safe_click(math.nan, math.inf) is False


class TestCLIAndStateFile:
    def test_arg_parser_flags(self) -> None:
        parser = build_arg_parser()
        args_json = parser.parse_args(
            [
                "--steps-json",
                '[{"x": 100, "y": 200}]',
                "--no-clicks",
                "--start-index",
                "2",
                "--tts",
                "none",
                "--state-file",
                "/tmp/state.json",
            ]
        )
        assert args_json.steps_json == '[{"x": 100, "y": 200}]'
        assert args_json.allow_clicks is False
        assert args_json.start_index == 2
        assert args_json.tts == "none"
        assert args_json.state_file == "/tmp/state.json"

        args_file = parser.parse_args(
            ["--steps-file", "/tmp/tour.json", "--allow-clicks", "--tts", "auto", "--resume"]
        )
        assert args_file.steps_file == "/tmp/tour.json"
        assert args_file.allow_clicks is True
        assert args_file.tts == "auto"
        assert args_file.resume is True

    def test_cli_steps_file_no_clicks_and_state_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        steps_file = tmp_path / "tour.json"
        state_file = tmp_path / "checkpoint.json"
        steps_file.write_text(
            json.dumps(
                [
                    {
                        "x": 320,
                        "y": 140,
                        "label": "Header",
                        "speech": "Step one",
                        "click": True,
                        "glide": 0.05,
                        "pause_after": 0.0,
                    },
                    {
                        "x": 500,
                        "y": 280,
                        "label": "Table",
                        "speech": "Step two",
                        "click": False,
                        "glide": 0.05,
                        "pause_after": 0.0,
                    },
                ]
            ),
            encoding="utf-8",
        )

        log: list[tuple[str, Any]] = []
        fake_pointer = _MockPointer(log)
        fake_tts = _MockStreamingTTS(log)
        fake_pb = _MockStreamingPlayback(log)

        monkeypatch.setattr("perla.ui.guided_tour.PerlaPointerOverlay", lambda **_kw: fake_pointer)
        monkeypatch.setattr(
            "perla.ui.guided_tour.create_tts_and_playback",
            lambda _mode, **_kw: (fake_tts, fake_pb),
        )

        # Ensure clicks would fail the test if --no-clicks weren't respected
        def forbidden_click(_x: float, _y: float, **_kw: Any) -> bool:
            raise AssertionError("Click should not have been called with --no-clicks")

        monkeypatch.setattr("perla.ui.guided_tour.perform_safe_click", forbidden_click)

        rc = guided_tour_cli_main(
            [
                "--steps-file",
                str(steps_file),
                "--no-clicks",
                "--tts",
                "auto",
                "--state-file",
                str(state_file),
            ]
        )
        assert rc == 0

        out = json.loads(capsys.readouterr().out.strip())
        assert out["completed"] is True
        assert out["completed_steps"] == 2
        assert out["total_steps"] == 2
        assert fake_pointer.hide_count == 1
        assert fake_pointer.stop_count == 1
        assert fake_tts.closed is True

        saved = load_tour_state(state_file)
        assert saved is not None
        assert saved["last_completed_step"] == 1
        assert saved["completed"] is True
        assert saved["total_steps"] == 2

    def test_cli_invalid_json_returns_2(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = guided_tour_cli_main(["--steps-json", "{broken", "--tts", "none"])
        assert rc == 2
        assert "invalid steps JSON" in capsys.readouterr().err

    def test_create_tts_and_playback_none_mode(self) -> None:
        tts, pb = create_tts_and_playback("none")
        assert tts is None
        assert pb is None

    def test_cli_steps_json_and_resume_from_state_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        state_file = tmp_path / "resume_state.json"
        state_file.write_text(
            json.dumps({"last_completed_step": 0, "total_steps": 2, "completed": False}),
            encoding="utf-8",
        )
        steps_json = json.dumps(
            [
                {"x": 100, "y": 100, "label": "S0", "speech": "Zero", "glide": 0.05, "pause_after": 0.0},
                {"x": 200, "y": 200, "label": "S1", "speech": "One", "glide": 0.05, "pause_after": 0.0},
            ]
        )

        log: list[tuple[str, Any]] = []
        fake_pointer = _MockPointer(log)
        fake_tts = _MockStreamingTTS(log)
        fake_pb = _MockStreamingPlayback(log)

        monkeypatch.setattr("perla.ui.guided_tour.PerlaPointerOverlay", lambda **_kw: fake_pointer)
        monkeypatch.setattr(
            "perla.ui.guided_tour.create_tts_and_playback",
            lambda _mode, **_kw: (fake_tts, fake_pb),
        )

        rc = guided_tour_cli_main(
            [
                "--steps-json",
                steps_json,
                "--resume",
                "--state-file",
                str(state_file),
                "--tts",
                "auto",
            ]
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out.strip())
        assert out["completed"] is True
        assert out["completed_steps"] == 2
        assert fake_tts.calls == ["One"]

    def test_human_mouse_override_checked_before_click_during_glide(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockPointer(log)
        tts = _MockStreamingTTS(log)
        playback = _MockStreamingPlayback(log)
        clicks: list[tuple[float, float]] = []
        mouse_state = {"pos": (100.0, 100.0)}

        def fake_click(x: float, y: float) -> bool:
            clicks.append((x, y))
            mouse_state["pos"] = (x, y)
            return True

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=fake_click,
            mouse_pos_fn=lambda: mouse_state["pos"],
            human_override_px=40.0,
        )

        wait_calls = 0

        def fake_wait(_s: float) -> bool:
            nonlocal wait_calls
            wait_calls += 1
            # On step 1's glide wait (4th wait: step0 glide, step0 wait_after_click, step0 pause, step1 glide),
            # simulate user moving mouse > 40px away right before step 1 clicks!
            if wait_calls == 4:
                mouse_state["pos"] = (450.0, 450.0)
            return False

        runner._interruptible_wait = fake_wait  # type: ignore[method-assign]

        res = runner.run_steps(
            [
                GuidedStep(x=100, y=100, speech="First", click=True, wait_after_click=0.1, pause_after=0.1),
                GuidedStep(x=200, y=200, speech="Second", click=True, wait_after_click=0.1, pause_after=0.1),
            ]
        )
        assert res.completed is False
        assert res.interrupted_at == 1
        assert res.reason == "mouse_override"
        assert clicks == [(100.0, 100.0)]
        assert pointer.hide_count == 1

    def test_create_tts_auto_fallback_chain(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("tts:\n  engine: qwen3\n", encoding="utf-8")

        monkeypatch.setattr("perla.ui.guided_tour._seed_voice_overrides_from_secrets", lambda: None)
        monkeypatch.delenv("PERLA_TTS_ENGINE", raising=False)

        class _FailQwen3:
            def __init__(self, **_kw: Any) -> None:
                pass

            def load(self) -> bool:
                return False

        class _OkEdge:
            def __init__(self, **kw: Any) -> None:
                self.kw = kw
                self.loaded = False

            def load(self) -> None:
                self.loaded = True

        monkeypatch.setattr("perla.tts.qwen3_tts.Qwen3TTSEngine", _FailQwen3)
        monkeypatch.setattr("perla.tts.edge_tts_engine.EdgeTTSEngine", _OkEdge)

        tts, pb = create_tts_and_playback("auto", config_path=cfg_file)
        assert isinstance(tts, _OkEdge)
        assert tts.loaded is True
        assert pb is not None


class TestQARegressions:
    def test_ui_package_exports_guided_tour_symbols(self) -> None:
        assert ExportedGuidedStep is GuidedStep
        assert ExportedGuidedTeachingRunner is GuidedTeachingRunner
        assert ExportedGuidedTourResult is GuidedTourResult
        assert PerlaHUD is not None
        assert PerlaPointerOverlay is not None
        assert callable(resolve_ui_asset)

    def test_mouse_override_mid_narration_halts_playback_immediately(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockPointer(log)
        tts = _MockStreamingTTS(log)
        mouse_state = {"pos": (100.0, 100.0)}
        playback_started = threading.Event()
        playback_halted_by_cancel = threading.Event()

        class _BlockingPlayback:
            def __init__(self) -> None:
                self.stop_count = 0

            def play_pcm_stream(
                self,
                chunk_iter: Any,
                *,
                cancel_event: Optional[threading.Event] = None,
            ) -> bool:
                list(chunk_iter)
                playback_started.set()
                if cancel_event is not None and cancel_event.wait(timeout=4.0):
                    playback_halted_by_cancel.set()
                    return False
                return True

            def stop(self) -> None:
                self.stop_count += 1
                log.append(("playback_stop", None))

        playback = _BlockingPlayback()
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda _x, _y: True,
            mouse_pos_fn=lambda: mouse_state["pos"],
            human_override_px=40.0,
            mouse_poll_interval_s=0.02,
        )

        def _yank_mouse_mid_speech() -> None:
            assert playback_started.wait(timeout=2.0)
            time.sleep(0.03)
            mouse_state["pos"] = (320.0, 320.0)

        mover = threading.Thread(target=_yank_mouse_mid_speech, daemon=True)
        mover.start()

        t0 = time.monotonic()
        res = runner.run_steps(
            [
                GuidedStep(
                    x=200,
                    y=200,
                    label="Long explanation",
                    speech="Yeh ek lambi narration hai jo beech mein rukni chahiye.",
                    click=False,
                    glide=0.05,
                    pause_after=0.1,
                ),
                GuidedStep(
                    x=400,
                    y=400,
                    label="Never reached",
                    speech="Should never be spoken",
                    click=False,
                    glide=0.05,
                    pause_after=0.0,
                ),
            ]
        )
        elapsed = time.monotonic() - t0
        mover.join(timeout=1.0)

        assert playback_halted_by_cancel.is_set(), "Mid-narration playback must halt via cancel_event"
        assert elapsed < 2.0, f"Playback should halt promptly on mouse override, took {elapsed:.2f}s"
        assert res == GuidedTourResult(
            completed=False,
            completed_steps=0,
            total_steps=2,
            interrupted_at=0,
            reason="mouse_override",
        )
        assert runner.aborted_reason == "mouse_override"
        assert playback.stop_count >= 1
        assert pointer.hide_count == 1
        assert len(tts.calls) == 1

    def test_step_zero_pre_click_mouse_override_aborts_before_clicking(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockPointer(log)
        tts = _MockStreamingTTS(log)
        playback = _MockStreamingPlayback(log)
        clicks: list[tuple[float, float]] = []
        mouse_state = {"pos": (50.0, 50.0)}
        step_started = threading.Event()

        def on_step_start(idx: int, _step: GuidedStep) -> None:
            if idx == 0:
                step_started.set()

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda x, y: clicks.append((x, y)) or True,
            mouse_pos_fn=lambda: mouse_state["pos"],
            human_override_px=40.0,
            mouse_poll_interval_s=0.02,
            on_step_start=on_step_start,
        )

        def _yank_mouse_before_click() -> None:
            assert step_started.wait(timeout=2.0)
            time.sleep(0.03)
            # Move >40px away from tour-start baseline (50, 50) while Step 0 is still gliding
            mouse_state["pos"] = (240.0, 240.0)

        mover = threading.Thread(target=_yank_mouse_before_click, daemon=True)
        mover.start()

        res = runner.run_steps(
            [
                GuidedStep(
                    x=500,
                    y=300,
                    label="Profit & Loss Tab",
                    speech="Clicking Profit & Loss",
                    click=True,
                    glide=0.25,
                    wait_after_click=0.1,
                    pause_after=0.1,
                )
            ]
        )
        mover.join(timeout=1.0)

        assert clicks == [], "Step 0 click must NOT fire when user moved mouse >40px before clicking"
        assert tts.calls == []
        assert res == GuidedTourResult(
            completed=False,
            completed_steps=0,
            total_steps=1,
            interrupted_at=0,
            reason="mouse_override",
        )
        assert runner.aborted_reason == "mouse_override"
        assert playback.stop_count >= 1
        assert pointer.hide_count == 1

    def test_signal_handler_only_sets_cancel_event_without_acquiring_locks(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # 1. Direct unit check of _make_signal_handler
        ev = threading.Event()
        handler = _make_signal_handler(ev)
        assert not ev.is_set()
        handler(signal.SIGINT, None)
        assert ev.is_set()

        # 2. Verify CLI-installed SIGINT handler does NOT call playback.stop() or pointer.hide() synchronously
        log: list[tuple[str, Any]] = []
        fake_pointer = _MockPointer(log)
        fake_tts = _MockStreamingTTS(log)
        fake_pb = _MockStreamingPlayback(log)
        installed_handlers: dict[int, Any] = {}
        real_signal = signal.signal

        def spy_signal(signum: int, handler_fn: Any) -> Any:
            if callable(handler_fn):
                installed_handlers[signum] = handler_fn
            return real_signal(signum, handler_fn)

        monkeypatch.setattr("perla.ui.guided_tour.signal.signal", spy_signal)
        monkeypatch.setattr("perla.ui.guided_tour.PerlaPointerOverlay", lambda **_kw: fake_pointer)
        monkeypatch.setattr(
            "perla.ui.guided_tour.create_tts_and_playback",
            lambda _mode, **_kw: (fake_tts, fake_pb),
        )

        # Trigger the installed SIGINT handler right inside pointer.point() (simulating
        # SIGINT arriving while main thread is inside a lock-holding pointer/playback call!)
        sigint_observations: dict[str, Any] = {}
        orig_point = fake_pointer.point

        def point_and_fire_sigint(*args: Any, **kwargs: Any) -> bool:
            ok = orig_point(*args, **kwargs)
            h = installed_handlers.get(signal.SIGINT)
            assert h is not None
            before_stop = fake_pb.stop_count
            before_hide = fake_pointer.hide_count
            h(signal.SIGINT, None)
            sigint_observations["stop_delta_in_handler"] = fake_pb.stop_count - before_stop
            sigint_observations["hide_delta_in_handler"] = fake_pointer.hide_count - before_hide
            return ok

        fake_pointer.point = point_and_fire_sigint  # type: ignore[method-assign]

        rc = guided_tour_cli_main(
            [
                "--steps-json",
                json.dumps(
                    [
                        {
                            "x": 100,
                            "y": 100,
                            "label": "Step 0",
                            "speech": "Hello",
                            "glide": 0.05,
                            "pause_after": 0.0,
                        }
                    ]
                ),
                "--no-clicks",
                "--tts",
                "auto",
            ]
        )

        # Handler itself MUST NOT invoke playback.stop() or pointer.hide() synchronously!
        assert sigint_observations == {
            "stop_delta_in_handler": 0,
            "hide_delta_in_handler": 0,
        }
        # Cleanup STILL happens safely outside signal context in run_steps finally:
        assert rc == 130
        out = json.loads(capsys.readouterr().out.strip())
        assert out["completed"] is False
        assert out["interrupted_at"] == 0
        assert out["reason"] == "cancelled"
        assert fake_pointer.hide_count == 1
        assert fake_pb.stop_count >= 1

    def test_finally_stops_audio_even_on_unexpected_exception(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockPointer(log)
        playback = _MockStreamingPlayback(log)

        def exploding_point(*_args: Any, **_kwargs: Any) -> bool:
            raise RuntimeError("boom")

        pointer.point = exploding_point  # type: ignore[method-assign]

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=_MockStreamingTTS(log),
            playback=playback,
            click_fn=lambda _x, _y: True,
        )

        with pytest.raises(RuntimeError, match="boom"):
            runner.run_steps([GuidedStep(x=100, y=100, speech="Hi")])

        assert playback.stop_count >= 1
        assert pointer.hide_count == 1


class _MockInteractivePointer:
    """V2 interactive pointer mock supporting `set_event_callback`, V2 `point`, and `update_pill`."""

    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self.log = log
        self.point_calls: list[dict[str, Any]] = []
        self.update_calls: list[dict[str, Any]] = []
        self.hide_count = 0
        self.stop_count = 0
        self.event_cb: Optional[Any] = None
        self.pill_hovered = False
        self.pill_bounds: Optional[tuple[float, float, float, float]] = None

    def set_event_callback(self, cb: Any) -> None:
        self.event_cb = cb

    def emit(self, payload: dict[str, Any]) -> None:
        if payload.get("event") == "pill_hover":
            self.pill_hovered = bool(payload.get("hovered"))
        if self.event_cb is not None:
            self.event_cb(payload)

    def is_pill_hovered(self) -> bool:
        return self.pill_hovered

    def get_pill_bounds(self) -> Optional[tuple[float, float, float, float]]:
        return self.pill_bounds

    def point(self, x: float, y: float, **kwargs: Any) -> bool:
        payload = {"x": x, "y": y, **kwargs}
        self.point_calls.append(payload)
        self.log.append(("point", payload))
        return True

    def update_pill(self, **kwargs: Any) -> bool:
        self.update_calls.append(dict(kwargs))
        self.log.append(("update_pill", dict(kwargs)))
        return True

    def hide(self) -> bool:
        self.hide_count += 1
        self.log.append(("hide", None))
        return True

    def stop(self) -> None:
        self.stop_count += 1
        self.log.append(("stop", None))


class _ControllablePlayback:
    """Playback mock where specific utterances can block until `cancel_event` or test gate."""

    def __init__(
        self,
        log: list[tuple[str, Any]],
        *,
        on_play_start: Optional[Any] = None,
        block_indices: Optional[set[int]] = None,
    ) -> None:
        self.log = log
        self.on_play_start = on_play_start
        self.block_indices = block_indices or set()
        self.play_count = 0
        self.stop_count = 0
        self.barged_indices: list[int] = []

    def play_pcm_stream(
        self,
        chunk_iter: Any,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        idx = self.play_count
        self.play_count += 1
        list(chunk_iter)
        self.log.append(("play_start", idx))
        if self.on_play_start is not None:
            self.on_play_start(idx)
        if idx in self.block_indices and cancel_event is not None:
            if cancel_event.wait(timeout=3.0):
                self.barged_indices.append(idx)
                return False
            return True
        if cancel_event is not None and cancel_event.is_set():
            self.barged_indices.append(idx)
            return False
        return True

    def stop(self) -> None:
        self.stop_count += 1
        self.log.append(("playback_stop", None))


class TestInteractiveTutorV2:
    def test_v2_step_schema_normalization_and_convenience_keys(self) -> None:
        steps = normalize_guided_steps(
            [
                {
                    "x": 300,
                    "y": 200,
                    "label": "ROE Card",
                    "speech": "Short intro",
                    "deep_explain": "Layer 1 deep explanation",
                    "extra_deep_explain": "Layer 2 extra deep explanation",
                    "explain_labels": ["Formula: Net Income / Equity", "Compare vs Cost of Equity"],
                    "box": [240, 90],
                    "dim_backdrop": 0.9,  # clamped to 0.55
                    "wait_for_user": True,
                    "check_question": {
                        "question": "Is 22% ROE strong?",
                        "options": ["Yes, above 15%", "No, too low"],
                        "correct_index": 0,
                        "feedback_correct": "Bilkul sahi!",
                        "feedback_wrong": "Above 15% ROE is strong.",
                    },
                    "anchor": {"wid": 42, "rel_x": 0.5, "rel_y": 0.25, "rel_w": 0.2, "rel_h": 0.1},
                }
            ]
        )
        assert len(steps) == 1
        s = steps[0]
        assert s.id == "step_1"
        assert s.explain_layers == ["Layer 1 deep explanation", "Layer 2 extra deep explanation"]
        assert s.explain_labels == ["Formula: Net Income / Equity", "Compare vs Cost of Equity"]
        assert s.box == (240.0, 90.0)
        assert s.dim_backdrop == 0.55
        assert s.wait_for_user is True
        assert s.check_question is not None
        assert s.check_question["correct_index"] == 0
        assert s.anchor == {"wid": 42, "rel_x": 0.5, "rel_y": 0.25, "rel_w": 0.2, "rel_h": 0.1}

        # Invalid box / quiz / anchor fall back cleanly to None
        s2 = GuidedStep(
            x=10,
            y=20,
            box=(-5, 100),  # type: ignore[arg-type]
            check_question={"question": "Only 1 opt", "options": ["A"], "correct_index": 0},
            anchor={"wid": 0, "rel_x": 0.5, "rel_y": 0.5},
        )
        assert s2.box is None
        assert s2.check_question is None
        assert s2.anchor is None

    def test_explain_mid_speech_barges_in_layers_and_dynamic_fallback(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockInteractivePointer(log)
        tts = _MockStreamingTTS(log)

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                # Mid initial speech -> click Explain (Layer 1)
                threading.Timer(0.02, lambda: pointer.emit({"action": "explain", "step_index": 0})).start()
            elif play_idx == 1:
                # Mid Layer 1 -> click Explain again (Layer 2: Aur Deep)
                threading.Timer(0.02, lambda: pointer.emit({"action": "explain", "step_index": 0})).start()
            elif play_idx == 2:
                # After Layer 2 -> click Explain a 3rd time (Dynamic LLM fallback!)
                threading.Timer(0.02, lambda: pointer.emit({"action": "explain", "step_index": 0})).start()
            elif play_idx == 3:
                # After Dynamic Explain -> click Next to finish step 0
                threading.Timer(0.02, lambda: pointer.emit({"action": "next", "step_index": 0})).start()

        playback = _ControllablePlayback(log, on_play_start=on_play_start, block_indices={0, 1})
        dyn_calls: list[tuple[int, int]] = []

        def dynamic_explain(idx: int, _step: GuidedStep, depth: int) -> str:
            dyn_calls.append((idx, depth))
            return f"Dynamic layer {depth} answer!"

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="manual",
            on_dynamic_explain=dynamic_explain,
        )

        res = runner.run_steps(
            [
                GuidedStep(
                    x=400,
                    y=250,
                    label="Initial Label",
                    speech="Intro narration",
                    explain_layers=["Layer 1 deep", "Layer 2 extra deep"],
                    explain_labels=["Layer 1 Card", "Layer 2 Card"],
                    glide=0.05,
                    pause_after=0.05,
                )
            ]
        )

        assert res == GuidedTourResult(
            completed=True,
            completed_steps=1,
            total_steps=1,
            interrupted_at=None,
            reason="completed",
        )
        assert playback.barged_indices == [0, 1]
        assert tts.calls == [
            "Intro narration",
            "Layer 1 deep",
            "Layer 2 extra deep",
            "Dynamic layer 3 answer!",
        ]
        assert dyn_calls == [(0, 3)]
        assert pointer.point_calls[0]["duration"] == 0.0
        assert pointer.point_calls[0]["interactive"] is True
        # Verify pill updated label and explain depth cleanly across layers
        depths_seen = [u["explain_depth"] for u in pointer.update_calls if "explain_depth" in u]
        assert 1 in depths_seen and 2 in depths_seen and 3 in depths_seen
        labels_seen = [u["label"] for u in pointer.update_calls if "label" in u]
        assert "Layer 1 Card" in labels_seen
        assert "Layer 2 Card" in labels_seen
        assert pointer.hide_count == 1

    def test_next_mid_speech_skips_to_next_step_without_aborting_tour(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockInteractivePointer(log)
        tts = _MockStreamingTTS(log)

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                threading.Timer(0.02, lambda: pointer.emit({"action": "next", "step_index": 0})).start()
            elif play_idx == 1:
                threading.Timer(0.02, lambda: pointer.emit({"action": "next", "step_index": 1})).start()

        playback = _ControllablePlayback(log, on_play_start=on_play_start, block_indices={0})
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="manual",
        )

        res = runner.run_steps(
            [
                GuidedStep(x=100, y=100, label="Step 0", speech="Speak zero", glide=0.05, pause_after=0.05),
                GuidedStep(x=200, y=200, label="Step 1", speech="Speak one", glide=0.05, pause_after=0.05),
            ]
        )
        assert res.completed is True
        assert res.completed_steps == 2
        assert playback.barged_indices == [0]
        assert tts.calls == ["Speak zero", "Speak one"]
        assert len(pointer.point_calls) == 2
        assert pointer.point_calls[0]["has_prev"] is False
        assert pointer.point_calls[0]["has_next"] is True
        assert pointer.point_calls[1]["has_prev"] is True
        assert pointer.point_calls[1]["has_next"] is False

    def test_prev_rewinds_step_and_clamps_at_zero(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockInteractivePointer(log)
        tts = _MockStreamingTTS(log)
        visited: list[int] = []

        def on_play_start(play_idx: int) -> None:
            # play 0 = step 0 -> prev (clamps to step 0)
            # play 1 = step 0 -> next (to step 1)
            # play 2 = step 1 -> prev (back to step 0)
            # play 3 = step 0 -> next (to step 1)
            # play 4 = step 1 -> next (done!)
            actions = {
                0: {"action": "prev", "step_index": 0},
                1: {"action": "next", "step_index": 0},
                2: {"action": "prev", "step_index": 1},
                3: {"action": "next", "step_index": 0},
                4: {"action": "next", "step_index": 1},
            }
            act = actions.get(play_idx)
            if act is not None:
                threading.Timer(0.015, lambda a=act: pointer.emit(a)).start()

        playback = _ControllablePlayback(log, on_play_start=on_play_start)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="manual",
            on_step_start=lambda idx, _s: visited.append(idx),
        )

        res = runner.run_steps(
            [
                GuidedStep(x=100, y=100, speech="S0", glide=0.05, pause_after=0.0),
                GuidedStep(x=200, y=200, speech="S1", glide=0.05, pause_after=0.0),
            ]
        )
        assert res.completed is True
        assert visited == [0, 0, 1, 0, 1]

    def test_pause_resume_and_ask_hook_with_active_context_file(self, tmp_path: Path) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockInteractivePointer(log)
        tts = _MockStreamingTTS(log)
        context_file = tmp_path / "active_tour_context.json"
        ask_events: list[tuple[int, str, dict[str, Any]]] = []

        def on_ask(idx: int, step: GuidedStep) -> None:
            ctx = json.loads(context_file.read_text(encoding="utf-8"))
            ask_events.append((idx, step.id, ctx))
            # Resume then advance after Ask hook fires
            threading.Timer(0.02, lambda: pointer.emit({"action": "resume", "step_index": 0})).start()
            threading.Timer(0.05, lambda: pointer.emit({"action": "next", "step_index": 0})).start()

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                # Pause, then click Ask
                threading.Timer(0.015, lambda: pointer.emit({"action": "pause", "step_index": 0})).start()
                threading.Timer(0.04, lambda: pointer.emit({"action": "ask", "step_index": 0})).start()

        playback = _ControllablePlayback(log, on_play_start=on_play_start)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="manual",
            on_ask_hook=on_ask,
            context_file=context_file,
        )

        res = runner.run_steps(
            [
                GuidedStep(
                    x=510,
                    y=310,
                    id="profit_row",
                    label="Net Profit",
                    speech="Look at Net Profit.",
                    box=(300, 60),
                    glide=0.05,
                    pause_after=0.05,
                )
            ]
        )
        assert res.completed is True
        assert pointer.point_calls[0]["show_ask"] is True
        assert len(ask_events) == 1
        idx, sid, ctx_during_ask = ask_events[0]
        assert (idx, sid) == (0, "profit_row")
        assert ctx_during_ask["active"] is True
        assert ctx_during_ask["paused"] is True
        assert ctx_during_ask["step_id"] == "profit_row"
        assert ctx_during_ask["box"] == [300.0, 60.0]

        # Pill should have shown ASK_LISTENING_LABEL while paused for Ask
        assert any(u.get("label") == ASK_LISTENING_LABEL and u.get("paused") is True for u in pointer.update_calls)

        # In finally:, context_file must be marked active=False
        final_ctx = json.loads(context_file.read_text(encoding="utf-8"))
        assert final_ctx["active"] is False

    def test_stop_click_returns_user_stopped_cleanly(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockInteractivePointer(log)
        tts = _MockStreamingTTS(log)

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                threading.Timer(0.02, lambda: pointer.emit({"action": "stop", "step_index": 0})).start()

        playback = _ControllablePlayback(log, on_play_start=on_play_start, block_indices={0})
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
        )

        res = runner.run_steps(
            [
                GuidedStep(x=100, y=100, speech="Stop me mid sentence", glide=0.05, pause_after=0.1),
                GuidedStep(x=200, y=200, speech="Never reached", glide=0.05, pause_after=0.1),
            ]
        )
        assert res == GuidedTourResult(
            completed=False,
            completed_steps=0,
            total_steps=2,
            interrupted_at=0,
            reason="user_stopped",
        )
        assert runner.aborted_reason == "user_stopped"
        assert pointer.hide_count == 1
        assert playback.stop_count >= 1
        assert tts.calls == ["Stop me mid sentence"]

    def test_quiz_answer_validates_choice_updates_pill_and_speaks_feedback(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockInteractivePointer(log)
        tts = _MockStreamingTTS(log)

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                # Answer step 0 quiz CORRECTLY (choice 1)
                threading.Timer(
                    0.02,
                    lambda: pointer.emit({"action": "quiz_answer", "step_index": 0, "choice_index": 1}),
                ).start()
            elif play_idx == 2:
                # Answer step 1 quiz WRONGLY (choice 0)
                threading.Timer(
                    0.02,
                    lambda: pointer.emit({"action": "quiz_answer", "step_index": 1, "choice_index": 0}),
                ).start()

        playback = _ControllablePlayback(log, on_play_start=on_play_start)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
        )

        res = runner.run_steps(
            [
                GuidedStep(
                    x=100,
                    y=100,
                    speech="Q1 intro",
                    glide=0.05,
                    pause_after=0.04,
                    check_question={
                        "question": "Which ratio measures return on equity?",
                        "options": ["P/E", "ROE"],
                        "correct_index": 1,
                        "feedback_correct": "Shabash! ROE is right.",
                        "feedback_wrong": "Actually it is ROE.",
                    },
                ),
                GuidedStep(
                    x=200,
                    y=200,
                    speech="Q2 intro",
                    glide=0.05,
                    pause_after=0.04,
                    check_question={
                        "question": "Lower debt-to-equity is generally safer?",
                        "options": ["No", "Yes"],
                        "correct_index": 1,
                        "feedback_correct": "Spot on!",
                        "feedback_wrong": "Lower debt-to-equity means less financial risk.",
                    },
                ),
            ]
        )

        assert res.completed is True
        assert res.completed_steps == 2
        assert tts.calls == [
            "Q1 intro",
            "Shabash! ROE is right.",
            "Q2 intro",
            "Lower debt-to-equity means less financial risk.",
        ]
        fb_updates = [
            u["quiz"]["feedback"]
            for u in pointer.update_calls
            if isinstance(u.get("quiz"), dict) and "feedback" in u["quiz"]
        ]
        assert any(fb == {"selected": 1, "correct": True, "text": "Shabash! ROE is right."} for fb in fb_updates)
        assert any(
            fb == {"selected": 0, "correct": False, "text": "Lower debt-to-equity means less financial risk."}
            for fb in fb_updates
        )

    def test_hover_pauses_auto_advance_until_mouse_leaves_pill(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockInteractivePointer(log)
        tts = _MockStreamingTTS(log)
        step1_started_at: list[float] = []

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                # Immediately hover the pill; hold hover for 0.18s (> pause_after=0.06s), then release!
                pointer.emit({"event": "pill_hover", "hovered": True})
                threading.Timer(
                    0.18,
                    lambda: pointer.emit({"event": "pill_hover", "hovered": False}),
                ).start()

        playback = _ControllablePlayback(log, on_play_start=on_play_start)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            on_step_start=lambda idx, _s: step1_started_at.append(time.monotonic()) if idx == 1 else None,
        )

        t0 = time.monotonic()
        res = runner.run_steps(
            [
                GuidedStep(x=100, y=100, speech="Step 0", glide=0.05, pause_after=0.06),
                GuidedStep(x=200, y=200, speech="Step 1", glide=0.05, pause_after=0.02),
            ]
        )
        assert res.completed is True
        assert len(step1_started_at) == 1
        # Step 1 must NOT start until after the 0.18s hover ended + 0.06s countdown!
        assert (step1_started_at[0] - t0) >= 0.20

    def test_interactive_mode_does_not_abort_when_mouse_moves_to_click_pill(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockInteractivePointer(log)
        tts = _MockStreamingTTS(log)
        mouse_state = {"pos": (100.0, 100.0)}

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                # User moves mouse 500px across screen to reach pill button during narration!
                mouse_state["pos"] = (600.0, 500.0)

        playback = _ControllablePlayback(log, on_play_start=on_play_start)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda _x, _y: True,
            mouse_pos_fn=lambda: mouse_state["pos"],
            human_override_px=40.0,
            interactive=True,
            pace="auto",
        )

        res = runner.run_steps(
            [
                GuidedStep(x=100, y=100, speech="Narrating step 0", glide=0.05, pause_after=0.03),
                GuidedStep(x=200, y=200, speech="Narrating step 1", glide=0.05, pause_after=0.03),
            ]
        )
        assert res.completed is True
        assert res.completed_steps == 2
        assert runner.aborted_reason is None

    def test_window_relative_anchor_drift_protection(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 1. Normalized fraction anchor (0..1) + normalized box
        step_norm = GuidedStep(
            x=10,
            y=10,
            anchor={"wid": 99, "rel_x": 0.5, "rel_y": 0.25, "rel_w": 0.2, "rel_h": 0.1},
        )
        lx, ly, lbox = resolve_step_coordinates(step_norm, lambda wid: (100.0, 200.0, 1000.0, 800.0) if wid == 99 else None)
        assert (lx, ly) == (600.0, 400.0)
        assert lbox == (200.0, 80.0)

        # 2. Pixel offset anchor (> 1.0)
        step_px = GuidedStep(
            x=10,
            y=10,
            box=(120, 40),
            anchor={"wid": 99, "rel_x": 150.0, "rel_y": 80.0},
        )
        lx2, ly2, lbox2 = resolve_step_coordinates(step_px, lambda wid: (300.0, 120.0, 1000.0, 800.0) if wid == 99 else None)
        assert (lx2, ly2) == (450.0, 200.0)
        assert lbox2 == (120.0, 40.0)

        # 3. Missing window falls back safely to static (x, y, box)
        lx3, ly3, lbox3 = resolve_step_coordinates(step_px, lambda _wid: None)
        assert (lx3, ly3) == (10.0, 10.0)
        assert lbox3 == (120.0, 40.0)

        # 4. Non-darwin resolve_window_bounds returns None cleanly
        monkeypatch.setattr("perla.ui.guided_tour.sys.platform", "linux")
        assert resolve_window_bounds(99) is None

        # 5. End-to-end runner points & clicks using live drifted window coordinates
        log: list[tuple[str, Any]] = []
        pointer = _MockInteractivePointer(log)
        tts = _MockStreamingTTS(log)
        playback = _ControllablePlayback(log)
        clicks: list[tuple[float, float]] = []

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda x, y: clicks.append((x, y)) or True,
            interactive=True,
            pace="auto",
            window_bounds_fn=lambda wid: (200.0, 100.0, 1000.0, 600.0) if wid == 77 else None,
        )
        res = runner.run_steps(
            [
                GuidedStep(
                    x=10,
                    y=10,
                    speech="Anchored click",
                    click=True,
                    wait_after_click=0.01,
                    glide=0.05,
                    pause_after=0.02,
                    anchor={"wid": 77, "rel_x": 0.3, "rel_y": 0.5, "rel_w": 0.25, "rel_h": 0.2},
                )
            ]
        )
        assert res.completed is True
        assert (pointer.point_calls[0]["x"], pointer.point_calls[0]["y"]) == (500.0, 400.0)
        assert pointer.point_calls[0]["box"] == [250.0, 120.0]
        assert clicks == [(500.0, 400.0)]

    def test_cli_v2_interactive_pace_and_context_file_flags(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        parser = build_arg_parser()
        args_default = parser.parse_args(["--steps-json", '[{"x": 10, "y": 20}]'])
        assert args_default.interactive is False
        assert args_default.pace == "auto"
        assert args_default.context_file is None

        ctx_path = tmp_path / "ctx.json"
        args_v2 = parser.parse_args(
            [
                "--steps-json",
                '[{"x": 10, "y": 20}]',
                "--interactive",
                "--pace",
                "manual",
                "--context-file",
                str(ctx_path),
            ]
        )
        assert args_v2.interactive is True
        assert args_v2.pace == "manual"
        assert args_v2.context_file == str(ctx_path)
        assert DEFAULT_CONTEXT_FILE.endswith("active_tour_context.json")

        # End-to-end CLI run with --interactive --pace auto --context-file
        log: list[tuple[str, Any]] = []
        fake_pointer = _MockInteractivePointer(log)
        fake_tts = _MockStreamingTTS(log)
        fake_pb = _ControllablePlayback(log)

        monkeypatch.setattr("perla.ui.guided_tour.PerlaPointerOverlay", lambda **_kw: fake_pointer)
        monkeypatch.setattr(
            "perla.ui.guided_tour.create_tts_and_playback",
            lambda _mode, **_kw: (fake_tts, fake_pb),
        )

        rc = guided_tour_cli_main(
            [
                "--steps-json",
                json.dumps([{"x": 100, "y": 200, "speech": "Hi", "glide": 0.05, "pause_after": 0.02}]),
                "--interactive",
                "--pace",
                "auto",
                "--context-file",
                str(ctx_path),
                "--tts",
                "auto",
            ]
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out.strip())
        assert out["completed"] is True
        assert fake_pointer.point_calls[0]["interactive"] is True
        assert json.loads(ctx_path.read_text(encoding="utf-8"))["active"] is False


class TestFinalQARegressions:
    def test_double_click_next_on_step_zero_does_not_skip_step_one_click_or_narration(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockInteractivePointer(log)
        tts = _MockStreamingTTS(log)
        clicks: list[tuple[float, float]] = []

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                # Double-click Next on Step 0 (two back-to-back step_index=0 events!)
                def _double_next() -> None:
                    pointer.emit({"action": "next", "step_index": 0})
                    pointer.emit({"action": "next", "step_index": 0})

                threading.Timer(0.015, _double_next).start()
            elif play_idx == 1:
                # Also fire a late stale step_index=0 event DURING Step 1's narration — must be dropped!
                pointer.emit({"action": "next", "step_index": 0})
                pointer.emit({"action": "explain", "step_index": 0})

        playback = _ControllablePlayback(log, on_play_start=on_play_start, block_indices={0})
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda x, y: clicks.append((x, y)) or True,
            interactive=True,
            pace="auto",
        )

        res = runner.run_steps(
            [
                GuidedStep(
                    x=100,
                    y=100,
                    label="Step 0",
                    speech="Intro zero",
                    click=False,
                    glide=0.05,
                    pause_after=0.04,
                ),
                GuidedStep(
                    x=250,
                    y=300,
                    label="Step 1",
                    speech="Full step one narration",
                    click=True,
                    wait_after_click=0.02,
                    glide=0.05,
                    pause_after=0.04,
                ),
            ]
        )

        assert res == GuidedTourResult(
            completed=True,
            completed_steps=2,
            total_steps=2,
            interrupted_at=None,
            reason="completed",
        )
        # Step 1's click AND narration MUST both have executed completely!
        assert clicks == [(250.0, 300.0)]
        assert tts.calls == ["Intro zero", "Full step one narration"]
        assert playback.barged_indices == [0]  # Step 1 (play_idx=1) was NOT barged by stale step 0 events!

    def test_quiz_limits_aligned_to_4_options_180_question_64_option(self) -> None:
        assert MAX_QUIZ_OPTIONS == 4
        assert MAX_QUIZ_TEXT_CHARS == 180
        assert MAX_QUIZ_OPTION_CHARS == 64

        # correct_index=4 with 5 options must be rejected cleanly (not pointing to dropped option)
        bad_quiz = GuidedStep(
            x=100,
            y=100,
            check_question={
                "question": "Pick 5th?",
                "options": ["A", "B", "C", "D", "E"],
                "correct_index": 4,
            },
        )
        assert bad_quiz.check_question is None

        # Valid quiz with 5 options and correct_index=3 caps options at 4 and clips strings
        good_quiz = GuidedStep(
            x=100,
            y=100,
            check_question={
                "question": "Q" * 250,
                "options": ["A" * 100, "B", "C", "D", "E"],
                "correct_index": 3,
            },
        )
        assert good_quiz.check_question is not None
        assert len(good_quiz.check_question["options"]) == 4
        assert len(good_quiz.check_question["question"]) == 180
        assert len(good_quiz.check_question["options"][0]) == 64

    def test_quiz_answer_bounds_check_and_unpauses_properly(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockInteractivePointer(log)
        tts = _MockStreamingTTS(log)

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                def _send_sequence() -> None:
                    # Pause, send invalid out-of-range quiz indices (-1 and 99), then valid choice 1
                    pointer.emit({"action": "pause", "step_index": 0})
                    pointer.emit({"action": "quiz_answer", "step_index": 0, "choice_index": -1})
                    pointer.emit({"action": "quiz_answer", "step_index": 0, "choice_index": 99})
                    pointer.emit({"action": "quiz_answer", "step_index": 0, "choice_index": 1})

                threading.Timer(0.02, _send_sequence).start()

        playback = _ControllablePlayback(log, on_play_start=on_play_start)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
        )

        res = runner.run_steps(
            [
                GuidedStep(
                    x=100,
                    y=100,
                    speech="Quiz step",
                    glide=0.05,
                    pause_after=0.03,
                    check_question={
                        "question": "2 + 2 = ?",
                        "options": ["3", "4"],
                        "correct_index": 1,
                        "feedback_correct": "Correct 4!",
                        "feedback_wrong": "Nope!",
                    },
                )
            ]
        )
        # After valid answer while paused, paused resets to False and auto-advance completes the tour!
        assert res.completed is True
        assert tts.calls == ["Quiz step", "Correct 4!"]

    def test_invoke_click_forwards_override_px_and_treats_cursor_fight_as_mouse_override(self) -> None:
        log: list[tuple[str, Any]] = []
        pointer = _MockPointer(log)
        tts = _MockStreamingTTS(log)
        playback = _MockStreamingPlayback(log)
        captured_kwargs: dict[str, Any] = {}

        def fighting_click(
            _x: float,
            _y: float,
            *,
            cancel_event: Optional[threading.Event] = None,
            override_px: float = 40.0,
            override_event: Optional[threading.Event] = None,
        ) -> bool:
            captured_kwargs["cancel_event"] = cancel_event
            captured_kwargs["override_px"] = override_px
            if override_event is not None:
                override_event.set()
            return False

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=playback,
            click_fn=fighting_click,
            human_override_px=55.0,
        )
        runner._interruptible_wait = lambda _s: False  # type: ignore[method-assign]

        res = runner.run_steps(
            [
                GuidedStep(
                    x=300,
                    y=300,
                    label="Tab",
                    speech="Should NOT narrate after cursor fight",
                    click=True,
                )
            ]
        )
        assert captured_kwargs["override_px"] == 55.0
        assert res == GuidedTourResult(
            completed=False,
            completed_steps=0,
            total_steps=1,
            interrupted_at=0,
            reason="mouse_override",
        )
        assert runner.aborted_reason == "mouse_override"
        assert tts.calls == []
        assert pointer.hide_count == 1

    def test_resolve_window_bounds_and_anchor_reject_uint32_overflow(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("perla.ui.guided_tour.sys.platform", "darwin")
        assert resolve_window_bounds(0xFFFFFFFF + 1) is None
        assert resolve_window_bounds(1 << 40) is None
        step = GuidedStep(
            x=10,
            y=20,
            anchor={"wid": 0xFFFFFFFF + 1, "rel_x": 0.5, "rel_y": 0.5},
        )
        assert step.anchor is None




