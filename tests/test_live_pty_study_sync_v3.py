"""Unit tests for Wave 2 V3 Study Sync integration in `perla.live_pty`, `perla.ui`, and `perla.vision`.

All tests are fast, deterministic, cross-platform, and perform zero real screen captures,
audio hardware opens, or network calls.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

import perla.ui as perla_ui
import perla.vision as perla_vision
from perla.config import load_config
from perla.live_pty import (
    PerlaLivePTY,
    _build_active_tour_context_prefix,
    _build_mentor_handoff_prefix,
    _is_deictic_visual_doubt,
    _is_tour_doubt_resume_phrase,
)
from perla.ui import (
    AnchorResolution,
    AudioPrefetchCache,
    GuidedBeat,
    GuidedStep,
    GuidedTeachingRunner,
    GuidedTourResult,
    PerlaHUD,
    PerlaPointerOverlay,
    SelfHealingAnchorTracker,
    StepAnchor,
    format_concise_visual_cue,
    resolve_ui_asset,
    resolve_window_bounds,
)
from perla.vision import (
    LowTokenContext,
    LowTokenScreenWatcher,
    OCRTextBox,
    ScreenTrigger,
    VisionClient,
    build_low_token_screen_context,
    crop_roi_image,
    run_local_vision_ocr,
)


def _make_live_app(tmp_path: Path, *, backend: str = "agy", headless: bool = False) -> PerlaLivePTY:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "ui": {"enabled": False},
                "mentor": {"enabled": False},
                "conversation": {
                    "vad_enabled": False,
                    "silence_threshold": 0.02,
                    "silence_duration": 0.4,
                    "initial_timeout": 1.5,
                    "max_listen_seconds": 10.0,
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(str(cfg_path))
    app = PerlaLivePTY(cfg, tmp_path, backend=backend, config_path=cfg_path, headless=headless)
    app.playback = MagicMock()
    app.playback.is_playing = False
    app.hud = MagicMock()
    app.stt = MagicMock(spec=["transcribe"])
    app._active_tour_context_path = tmp_path / "active_tour_context.json"
    app._mentor_handoff_path = tmp_path / "mentor_session_handoff.md"
    return app


class _MockPointer:
    """Minimal pointer double for deterministic in-process GuidedTeachingRunner tests."""

    def __init__(self) -> None:
        self.point_calls: list[dict] = []
        self.update_calls: list[dict] = []
        self.hide_count = 0

    def point(self, x: float, y: float, **kwargs) -> bool:
        self.point_calls.append({"x": x, "y": y, **kwargs})
        return True

    def update_pill(self, **kwargs) -> bool:
        self.update_calls.append(dict(kwargs))
        return True

    def hide(self) -> None:
        self.hide_count += 1


# ---------------------------------------------------------------------------
# 1. Public Exports Verification
# ---------------------------------------------------------------------------


def test_perla_ui_and_vision_v3_exports() -> None:
    expected_ui = {
        "GuidedBeat",
        "AudioPrefetchCache",
        "format_concise_visual_cue",
        "SelfHealingAnchorTracker",
        "StepAnchor",
        "AnchorResolution",
        # Existing exports preserved
        "GuidedStep",
        "GuidedTeachingRunner",
        "GuidedTourResult",
        "PerlaHUD",
        "PerlaPointerOverlay",
        "resolve_ui_asset",
        "resolve_window_bounds",
    }
    assert expected_ui.issubset(set(perla_ui.__all__))
    for name in expected_ui:
        assert hasattr(perla_ui, name)

    # Confirm concrete imports succeeded
    assert GuidedBeat is perla_ui.GuidedBeat
    assert AudioPrefetchCache is perla_ui.AudioPrefetchCache
    assert format_concise_visual_cue is perla_ui.format_concise_visual_cue
    assert SelfHealingAnchorTracker is perla_ui.SelfHealingAnchorTracker
    assert StepAnchor is perla_ui.StepAnchor
    assert AnchorResolution is perla_ui.AnchorResolution
    assert GuidedStep is perla_ui.GuidedStep
    assert GuidedTeachingRunner is perla_ui.GuidedTeachingRunner
    assert GuidedTourResult is perla_ui.GuidedTourResult
    assert PerlaHUD is perla_ui.PerlaHUD
    assert PerlaPointerOverlay is perla_ui.PerlaPointerOverlay
    assert resolve_ui_asset is perla_ui.resolve_ui_asset
    assert resolve_window_bounds is perla_ui.resolve_window_bounds

    expected_vision = {
        "LowTokenScreenWatcher",
        "LowTokenContext",
        "OCRTextBox",
        "ScreenTrigger",
        "build_low_token_screen_context",
        "crop_roi_image",
        "run_local_vision_ocr",
        # Existing exports preserved
        "VisionClient",
        "DocumentSummary",
        "VisionPrivacyDecision",
        "VisionResult",
        "capture_vision_image",
        "check_active_screen_privacy",
    }
    assert expected_vision.issubset(set(perla_vision.__all__))
    for name in expected_vision:
        assert hasattr(perla_vision, name)

    assert LowTokenScreenWatcher is perla_vision.LowTokenScreenWatcher
    assert LowTokenContext is perla_vision.LowTokenContext
    assert OCRTextBox is perla_vision.OCRTextBox
    assert ScreenTrigger is perla_vision.ScreenTrigger
    assert build_low_token_screen_context is perla_vision.build_low_token_screen_context
    assert crop_roi_image is perla_vision.crop_roi_image
    assert run_local_vision_ocr is perla_vision.run_local_vision_ocr
    assert VisionClient is perla_vision.VisionClient


# ---------------------------------------------------------------------------
# 2. In-Process Guided Tour Lifecycle & Shared Resources
# ---------------------------------------------------------------------------


def test_start_guided_tour_shares_resources_and_cleans_up_in_finally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        # Initially zero active tour/watcher resources
        assert app._active_tour_runner is None
        assert app._active_tour_thread is None
        assert app._active_tour_in_doubt is False
        assert app._screen_watcher is None

        fake_tts = object()
        fake_store = MagicMock()
        fake_vault = MagicMock()
        app.tts = fake_tts
        app.mentor = SimpleNamespace(store=fake_store, vault_sync=fake_vault)
        pointer = _MockPointer()
        anchor_tracker = SelfHealingAnchorTracker(
            active_app_fn=lambda: "Google Chrome",
            window_bounds_fn=lambda _wid: None,
        )

        observed: dict[str, object] = {}

        def fake_run_steps(runner_self: GuidedTeachingRunner, steps, *, start_index: int = 0) -> GuidedTourResult:
            observed["runner"] = runner_self
            observed["active_during_run"] = app._active_tour_runner
            observed["tts_engine"] = runner_self.tts_engine
            observed["playback"] = runner_self.playback
            observed["mentor_store"] = runner_self.mentor_store
            observed["mentor_vault_sync"] = runner_self.mentor_vault_sync
            observed["context_file"] = runner_self.context_file
            observed["handoff_file"] = runner_self.handoff_file
            observed["anchor_tracker"] = runner_self.anchor_tracker
            observed["on_feynman_capture"] = runner_self.on_feynman_capture
            return GuidedTourResult(
                completed=True,
                completed_steps=len(steps),
                total_steps=len(steps),
                interrupted_at=None,
                reason="completed",
            )

        monkeypatch.setattr(GuidedTeachingRunner, "run_steps", fake_run_steps)

        steps = [
            {
                "id": "roe_step",
                "x": 500,
                "y": 400,
                "badge": "STEP 1 · ROE",
                "label": "ROE 51.8%",
                "speech": "ROE measures capital efficiency.",
            }
        ]
        res = app.start_guided_tour(
            steps,
            lesson_id="fin-roe-1",
            lesson_topic="ROE Analysis",
            lesson_url="https://screener.in/company/TCS/",
            interactive=False,
            allow_clicks=False,
            pointer=pointer,
            anchor_tracker=anchor_tracker,
            background=False,
        )

        assert isinstance(res, GuidedTourResult)
        assert res.completed is True
        assert observed["active_during_run"] is observed["runner"]
        assert observed["tts_engine"] is fake_tts
        assert observed["playback"] is app.playback
        assert observed["mentor_store"] is fake_store
        assert observed["mentor_vault_sync"] is fake_vault
        assert observed["context_file"] == app._active_tour_context_path
        assert observed["handoff_file"] == app._mentor_handoff_path
        assert observed["anchor_tracker"] is anchor_tracker
        assert observed["on_feynman_capture"] == app._capture_feynman_explain_back

        # Cleanup guaranteed in finally:
        assert app._active_tour_runner is None
        assert app._active_tour_in_doubt is False
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_start_guided_tour_background_cleans_up_even_on_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        started = threading.Event()
        release = threading.Event()

        def fake_run_steps(runner_self: GuidedTeachingRunner, steps, *, start_index: int = 0) -> GuidedTourResult:
            started.set()
            release.wait(timeout=2.0)
            raise RuntimeError("boom during tour")

        monkeypatch.setattr(GuidedTeachingRunner, "run_steps", fake_run_steps)

        runner = app.start_guided_tour(
            [{"id": "s1", "x": 100, "y": 100, "label": "S1", "speech": "Hi"}],
            interactive=False,
            pointer=_MockPointer(),
            background=True,
        )
        assert started.wait(timeout=2.0)
        assert app._active_tour_runner is runner
        t = app._active_tour_thread
        assert t is not None

        release.set()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert app._active_tour_runner is None
        assert app._active_tour_in_doubt is False
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


# ---------------------------------------------------------------------------
# 3. Automatic Voice Interrupt -> Doubt Mode & One-Breath Voice Resume
# ---------------------------------------------------------------------------


def test_ptt_hold_start_pauses_active_tour_for_doubt(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        fake_runner = MagicMock()
        app._active_tour_runner = fake_runner
        app._active_tour_in_doubt = False

        app.trigger_ptt_hold_start()

        fake_runner.doubt_pause.assert_called_once()
        assert app._active_tour_in_doubt is True

        # Idempotent if called again while already in doubt
        assert app.pause_active_tour_for_doubt() is False
        fake_runner.doubt_pause.assert_called_once()
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


@pytest.mark.parametrize(
    "phrase",
    [
        "clear hai",
        "clear hai, aage badho",
        "haan clear",
        "haan aage badho",
        "aage badho",
        "aage badhein",
        "resume",
        "resume lesson",
        "continue lesson",
        "continue",
        "next step",
        "samajh aa gaya",
    ],
)
def test_doubt_resume_phrase_matches_crisp_intents(phrase: str) -> None:
    assert _is_tour_doubt_resume_phrase(phrase) is True


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        "samajh aa gaya par debt ka kya?",
        "samajh aa gaya par debt ratio ka kya?",
        "clear hai but ROE itna high kyun hai?",
        "resume lesson aur mujhe margin bhi samjhao",
        "aage badho lekin pehle yeh formula batao",
        "Why is operating margin expanding?",
        "wait, don't continue yet",
        "please don't resume yet",
        "abhi clear hai nahi",
        "ruko, resume mat karo",
        "hold on, not clear hai",
        "stop, don't continue",
        "before next step",
    ],
)
def test_doubt_resume_phrase_does_not_swallow_followup_questions(query: str) -> None:
    assert _is_tour_doubt_resume_phrase(query) is False


def test_dispatch_user_query_resumes_doubt_without_llm_and_dispatches_followup_normally(
    tmp_path: Path,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        fake_runner = MagicMock()
        app._active_tour_runner = fake_runner
        app._active_tour_in_doubt = True

        injected: list[str] = []
        app._inject_prompt = lambda p: injected.append(p)  # type: ignore[method-assign]

        # 1) Longer follow-up doubt must NOT falsely resume and MUST dispatch normally
        app._dispatch_user_query("samajh aa gaya par debt ratio ka kya?")
        fake_runner.doubt_resume.assert_not_called()
        assert app._active_tour_in_doubt is True
        assert len(injected) == 1
        assert "samajh aa gaya par debt ratio ka kya?" in injected[0]

        # Clear inflight state before next voice turn
        app._clear_inflight_query()
        app.hud.update.reset_mock()

        # 2) Crisp resume phrase in doubt mode resumes immediately with zero PTY/Brain call
        app._dispatch_user_query("clear hai, aage badho")
        fake_runner.doubt_resume.assert_called_once_with(repeat_last_beat=False)
        assert app._active_tour_in_doubt is False
        assert len(injected) == 1  # Zero new LLM/PTY dispatches!
        hud_kwargs = app.hud.update.call_args.kwargs
        assert hud_kwargs["title"] == "Perla · Resuming Lesson"
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


# ---------------------------------------------------------------------------
# 4. Mentor Session Handoff Prefix & Enhanced Active Tour Context Prefix
# ---------------------------------------------------------------------------


def test_mentor_handoff_prefix_sanitizes_clamps_and_rejects_missing_empty_or_stale(
    tmp_path: Path,
) -> None:
    now = time.time()
    missing = tmp_path / "missing_handoff.md"
    assert _build_mentor_handoff_prefix(missing, now=now) == ""

    handoff = tmp_path / "mentor_session_handoff.md"

    # Empty / whitespace only
    handoff.write_text("   \n\t\n", encoding="utf-8")
    assert _build_mentor_handoff_prefix(handoff, now=now) == ""

    # Fresh markdown with control chars + long body
    handoff.write_text(
        "# Perla Study Recap — Distributed Locks\n"
        "- **Progress:** 4/5 steps\x00\x07\x1b[31m\n"
        "- **Yaad Rakhne Ka Trick:** Fencing token = monotonic epoch\n"
        "- **Weak Points:** " + ("clock skew drift " * 30) + "\n",
        encoding="utf-8",
    )
    os.utime(handoff, (now - 10.0, now - 10.0))

    prefix = _build_mentor_handoff_prefix(handoff, now=now, max_chars=280)
    assert prefix.startswith("[Recent Study Recap: ")
    assert prefix.endswith("]")
    assert len(prefix) <= 280
    assert "Distributed Locks" in prefix
    assert "\n" not in prefix
    assert "\r" not in prefix
    assert "\t" not in prefix
    assert "\x00" not in prefix
    assert "\x07" not in prefix
    assert "\x1b" not in prefix

    # Stale (> 24h)
    stale_ts = now - 86500.0
    os.utime(handoff, (stale_ts, stale_ts))
    assert _build_mentor_handoff_prefix(handoff, now=now, max_age_seconds=86400.0) == ""


def test_mentor_handoff_injected_only_in_study_and_drill_modes(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        handoff = tmp_path / "mentor_session_handoff.md"
        handoff.write_text(
            "# Perla Study Recap — CAP Theorem\n- **Weak Points:** Partition tolerance trade-offs\n",
            encoding="utf-8",
        )
        app._mentor_handoff_path = handoff

        injected: list[str] = []
        app._inject_prompt = lambda p: injected.append(p)  # type: ignore[method-assign]

        # Normal mode: NOT injected
        app.set_voice_mode("normal", announce=False)
        app._dispatch_user_query("Explain quorum reads")
        assert len(injected) == 1
        assert "[Recent Study Recap:" not in injected[0]

        # Study mode: injected alongside [Study Mode: ...]
        app._clear_inflight_query()
        app.set_voice_mode("study", announce=False)
        app._dispatch_user_query("Explain quorum reads")
        assert len(injected) == 2
        assert "[Study Mode:" in injected[1]
        assert "[Recent Study Recap:" in injected[1]
        assert "CAP Theorem" in injected[1]

        # Drill mode: injected alongside [Drill Mode: ...]
        app._clear_inflight_query()
        app.voice_mode = "drill"
        app._dispatch_user_query("Quorum means R plus W greater than N")
        assert len(injected) == 3
        assert "[Drill Mode:" in injected[2]
        assert "[Recent Study Recap:" in injected[2]
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_active_tour_context_prefix_includes_optional_beat_and_concept_when_space_permits(
    tmp_path: Path,
) -> None:
    now = time.time()
    ctx_path = tmp_path / "active_tour_context.json"
    ctx_path.write_text(
        json.dumps(
            {
                "active": True,
                "updated_at": now - 2.0,
                "step_index": 0,
                "total_steps": 4,
                "badge": "STEP 1",
                "label": "ROE 51.8%",
                "beat_index": 2,
                "concept_id": "roe_efficiency",
            }
        ),
        encoding="utf-8",
    )
    prefix = _build_active_tour_context_prefix(ctx_path, now=now)
    assert prefix == "[Guided Lesson Context: Step 1/4 | STEP 1 | ROE 51.8% | Beat 3 | Concept: roe_efficiency]"


# ---------------------------------------------------------------------------
# 5. Low-Token Screen Watcher Lifecycle, Deictic Doubt & Feynman Hook
# ---------------------------------------------------------------------------


def test_low_token_screen_watcher_enable_doubt_context_and_stop(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        # Disabled by default -> safe no-op
        assert app._screen_watcher is None
        assert app._build_low_token_doubt_context("Why is this chart spiking?") is None
        assert app.stop_low_token_screen_watcher() is False

        assert _is_deictic_visual_doubt("Yeh number 51.8% kyun high hai?") is True
        assert _is_deictic_visual_doubt("Explain this chart spike") is True
        assert _is_deictic_visual_doubt("What is Dijkstra algorithm?") is False

        # Enable with injectable no-op hooks (zero real screen captures!)
        fake_frame = np.full((90, 160, 3), 64, dtype=np.uint8)
        watcher = app.enable_low_token_screen_watcher(
            start_polling=False,
            window_meta_fn=lambda: {
                "app_name": "Google Chrome",
                "window_title": "TCS Screener",
                "tab_url": "https://screener.in/company/TCS/",
            },
            capture_thumb_fn=lambda _m: fake_frame,
            ocr_fn=lambda _img, _roi: [
                OCRTextBox(text="ROE 51.8%", x=40, y=30, w=80, h=18),
            ],
        )
        assert app._screen_watcher is watcher
        assert watcher.is_running is False
        watcher.poll_once()

        ctx = app._build_low_token_doubt_context("What is this ROE value?")
        assert isinstance(ctx, LowTokenContext)
        assert "ROE 51.8%" in ctx.text_context

        assert app.stop_low_token_screen_watcher() is True
        assert app._screen_watcher is None
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_capture_feynman_explain_back_graceful_when_headless_and_returns_transcript_when_active(
    tmp_path: Path,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        step = GuidedStep(id="s1", x=100, y=100, label="ROE", speech="Return on equity.")
        feynman_cfg = {"prompt": "Explain ROE in simple Hinglish!", "duration_s": 20.0}

        # 1) Headless / capture not running -> updates HUD and returns None gracefully
        app.capture = MagicMock()
        app.capture.is_running = False
        res_none = app._capture_feynman_explain_back(0, step, feynman_cfg)
        assert res_none is None
        hud_kwargs = app.hud.update.call_args.kwargs
        assert hud_kwargs["title"] == "Perla · Explain Back"
        assert "Explain ROE" in hud_kwargs["subtitle"]

        # 2) Active capture + STT -> records and returns {"transcript": ..., "rating": 3}
        app.capture.is_running = True
        fake_audio = np.full(1600, 1200, dtype=np.int16)
        app._record_utterance = MagicMock(return_value=fake_audio)  # type: ignore[method-assign]
        app._transcribe_utterance = MagicMock(  # type: ignore[method-assign]
            return_value="ROE matlab har 100 rupee equity par company kitna profit banati hai."
        )
        res = app._capture_feynman_explain_back(0, step, feynman_cfg)
        assert res == {
            "transcript": "ROE matlab har 100 rupee equity par company kitna profit banati hai.",
            "rating": 3,
        }
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_stop_active_tour_and_cleanup_runtime_stop_tour_and_watcher(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        fake_runner = MagicMock()
        fake_watcher = MagicMock()
        app._active_tour_runner = fake_runner
        app._active_tour_in_doubt = True
        app._screen_watcher = fake_watcher

        app._cleanup_runtime()

        fake_runner.cancel.assert_called_once()
        fake_watcher.stop.assert_called_once()
        assert app._active_tour_runner is None
        assert app._active_tour_in_doubt is False
        assert app._screen_watcher is None
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


# ---------------------------------------------------------------------------
# 6. QA Regression Tests (P0 #1, P1 #4, P1 #6, P1 #7, P2 #8)
# ---------------------------------------------------------------------------


def test_dispatch_user_query_handles_real_low_token_context_roi_crop_and_text_delta(
    tmp_path: Path,
) -> None:
    """P0 #1 regression: real LowTokenContext uses `mode == 'roi_crop'` (never `needs_roi_image`)."""
    app = _make_live_app(tmp_path, backend="openai", headless=True)
    try:
        assert app.is_standalone is True
        app.vision = MagicMock()
        app._active_tour_in_doubt = True
        app._active_tour_runner = MagicMock()

        vision_calls: list[dict] = []
        standalone_calls: list[dict] = []

        def fake_vision_turn(user_text: str, image_bytes: bytes, mime_type: str = "image/jpeg") -> None:
            vision_calls.append(
                {"user_text": user_text, "image_bytes": image_bytes, "mime_type": mime_type}
            )

        def fake_standalone_turn(user_text: str, *, mode_prefix: str = "", app_name: str = "", turn_gen=None) -> None:
            standalone_calls.append(
                {"user_text": user_text, "mode_prefix": mode_prefix, "app_name": app_name}
            )

        app._start_standalone_vision_turn = fake_vision_turn  # type: ignore[method-assign]
        app._start_standalone_turn = fake_standalone_turn  # type: ignore[method-assign]

        # 1) mode="roi_crop" with real JPEG bytes -> dispatches to standalone vision turn
        roi_ctx = LowTokenContext(
            mode="roi_crop",
            text_context="App: Chrome | Chart spike at Q3",
            roi_image_bytes=b"\xff\xd8\xff\xe0fake-jpeg-roi",
            roi_mime_type="image/jpeg",
            estimated_tokens=320,
            tokens_saved_pct=80.0,
        )
        fake_watcher = MagicMock()
        fake_watcher.build_low_token_screen_context.return_value = roi_ctx
        app._screen_watcher = fake_watcher

        app._dispatch_user_query("Explain this chart spike")
        assert len(vision_calls) == 1
        assert vision_calls[0]["image_bytes"] == b"\xff\xd8\xff\xe0fake-jpeg-roi"
        assert vision_calls[0]["mime_type"] == "image/jpeg"
        assert "Chart spike at Q3" in vision_calls[0]["user_text"]
        assert "Explain this chart spike" in vision_calls[0]["user_text"]
        assert len(standalone_calls) == 0

        # 2) mode="text_delta" (no image bytes) -> dispatches to standalone text turn with OCR context
        app._clear_inflight_query()
        text_ctx = LowTokenContext(
            mode="text_delta",
            text_context="App: Chrome | ROE 51.8% | Debt/Equity 0.04",
            roi_image_bytes=None,
            roi_mime_type="",
            estimated_tokens=180,
            tokens_saved_pct=88.7,
        )
        fake_watcher.build_low_token_screen_context.return_value = text_ctx

        app._dispatch_user_query("Why is this number 51.8%?")
        assert len(vision_calls) == 1
        assert len(standalone_calls) == 1
        assert "ROE 51.8%" in standalone_calls[0]["mode_prefix"]
        assert standalone_calls[0]["user_text"] == "Why is this number 51.8%?"
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_start_guided_tour_closes_runner_in_finally_on_success_and_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 #4 regression: `_run_tour()` always calls `runner.close()` so pointer/prefetch never leak."""
    app = _make_live_app(tmp_path)
    try:
        close_calls: list[GuidedTeachingRunner] = []
        orig_close = GuidedTeachingRunner.close

        def spy_close(runner_self: GuidedTeachingRunner) -> None:
            close_calls.append(runner_self)
            orig_close(runner_self)

        monkeypatch.setattr(GuidedTeachingRunner, "close", spy_close)

        # 1) Normal synchronous completion
        monkeypatch.setattr(
            GuidedTeachingRunner,
            "run_steps",
            lambda _self, steps, *, start_index=0: GuidedTourResult(
                completed=True,
                completed_steps=len(steps),
                total_steps=len(steps),
                interrupted_at=None,
                reason="completed",
            ),
        )
        app.start_guided_tour(
            [{"id": "s1", "x": 100, "y": 100, "label": "S1", "speech": "Hi"}],
            interactive=False,
            pointer=_MockPointer(),
            background=False,
        )
        assert len(close_calls) == 1

        # 2) Background failure still closes runner in finally
        bg_started = threading.Event()
        bg_release = threading.Event()

        def crashing_run_steps(_self: GuidedTeachingRunner, steps, *, start_index: int = 0) -> GuidedTourResult:
            bg_started.set()
            bg_release.wait(timeout=2.0)
            raise RuntimeError("simulated tour crash")

        monkeypatch.setattr(GuidedTeachingRunner, "run_steps", crashing_run_steps)
        app.start_guided_tour(
            [{"id": "s2", "x": 100, "y": 100, "label": "S2", "speech": "Hi"}],
            interactive=False,
            pointer=_MockPointer(),
            background=True,
        )
        assert bg_started.wait(timeout=2.0)
        t = app._active_tour_thread
        assert t is not None
        bg_release.set()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert len(close_calls) == 2
        assert app._active_tour_runner is None
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_stale_doubt_flag_resyncs_after_swift_pill_resume_click(tmp_path: Path) -> None:
    """P1 #6 regression: clicking Resume on the Swift pill syncs live runner doubt state."""
    app = _make_live_app(tmp_path)
    try:
        class _PillAwareRunner:
            def __init__(self) -> None:
                self.is_in_doubt = False
                self.pause_count = 0
                self.resume_count = 0

            def doubt_pause(self) -> dict:
                self.pause_count += 1
                self.is_in_doubt = True
                return {"doubt_mode": True}

            def doubt_resume(self, repeat_last_beat: bool = False) -> None:
                self.resume_count += 1
                self.is_in_doubt = False

        runner = _PillAwareRunner()
        app._active_tour_runner = runner

        # 1) Voice interrupt pauses tour -> runner.is_in_doubt = True
        assert app.pause_active_tour_for_doubt() is True
        assert runner.pause_count == 1
        assert app._active_tour_in_doubt is True

        # 2) User clicks ▶ Resume directly on Swift pill (external to PerlaLivePTY!)
        runner.is_in_doubt = False

        # 3) Next voice query "continue" MUST NOT spuriously call doubt_resume(); it syncs flag & dispatches
        injected: list[str] = []
        app._inject_prompt = lambda p: injected.append(p)  # type: ignore[method-assign]
        app._dispatch_user_query("continue")
        assert runner.resume_count == 0
        assert app._active_tour_in_doubt is False
        assert len(injected) == 1

        # 4) Subsequent voice interrupt via ⌥Space pauses again cleanly!
        app.trigger_ptt_hold_start()
        assert runner.pause_count == 2
        assert runner.is_in_doubt is True
        assert app._active_tour_in_doubt is True
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_feynman_capture_sets_active_event_and_voice_worker_yields_mic(
    tmp_path: Path,
) -> None:
    """P1 #7 regression: `_feynman_capture_active` prevents `_voice_worker` mic contention."""
    app = _make_live_app(tmp_path)
    try:
        step = GuidedStep(id="s1", x=100, y=100, label="ROE", speech="Return on equity.")
        feynman_cfg = {"prompt": "Explain ROE!", "duration_s": 15.0}

        # 1) Verify _feynman_capture_active is True during _record_utterance and False after
        app.capture = MagicMock()
        app.capture.is_running = True
        seen_flag_during_record: list[bool] = []

        def fake_record(**_kwargs) -> np.ndarray:
            seen_flag_during_record.append(app._feynman_capture_active.is_set())
            return np.full(1600, 1000, dtype=np.int16)

        app._record_utterance = fake_record  # type: ignore[method-assign]
        app._transcribe_utterance = MagicMock(return_value="ROE is net income over equity.")  # type: ignore[method-assign]

        assert app._feynman_capture_active.is_set() is False
        res = app._capture_feynman_explain_back(0, step, feynman_cfg)
        assert res == {"transcript": "ROE is net income over equity.", "rating": 3}
        assert seen_flag_during_record == [True]
        assert app._feynman_capture_active.is_set() is False

        # 2) Even if _record_utterance raises, finally clears _feynman_capture_active
        def failing_record(**_kwargs):
            seen_flag_during_record.append(app._feynman_capture_active.is_set())
            raise RuntimeError("mic read error")

        app._record_utterance = failing_record  # type: ignore[method-assign]
        assert app._capture_feynman_explain_back(0, step, feynman_cfg) is None
        assert seen_flag_during_record == [True, True]
        assert app._feynman_capture_active.is_set() is False

        # 3) While _feynman_capture_active is set, _voice_worker yields and NEVER calls capture.read_chunk()
        app.capture.read_chunk = MagicMock(return_value=None)
        app._feynman_capture_active.set()
        worker = threading.Thread(target=app._voice_worker, daemon=True)
        worker.start()
        time.sleep(0.12)
        app._stop_event.set()
        worker.join(timeout=2.0)
        assert not worker.is_alive()
        app.capture.read_chunk.assert_not_called()
        app._feynman_capture_active.clear()
    finally:
        app._stop_event.set()
        app._cancel_hud_reset_timer()
        app.dictation.close()
