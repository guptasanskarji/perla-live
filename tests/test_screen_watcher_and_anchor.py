"""Cross-platform unit tests for 5-Layer LowTokenScreenWatcher and 3-Tier SelfHealingAnchorTracker.

Zero real screen captures, zero real AppleScript calls, and zero `time.sleep` delays.
"""

from __future__ import annotations

import json
import os
import stat
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from perla.ui.anchor_tracker import (
    DEFAULT_OCR_BOX_PAD,
    AnchorResolution,
    SelfHealingAnchorTracker,
    StepAnchor,
    _default_ocr_roi_capture,
    build_dom_rect_js,
    fuzzy_match_ocr_boxes,
    map_dom_rect_to_screen,
    scale_ocr_boxes_to_logical,
    urls_match,
)
from perla.vision.privacy import VisionPrivacyDecision
from perla.vision.screen_watcher import (
    LowTokenScreenWatcher,
    OCRTextBox,
    ScreenTrigger,
    WindowMetadata,
    _encode_rgb_array_to_png,
    build_low_token_screen_context,
    compute_dhash,
    compute_frame_delta,
    compute_text_delta,
    crop_roi_image,
    dhash_hamming_distance,
    run_local_vision_ocr,
)


def _make_frame(width: int = 160, height: int = 90, base_value: int = 30) -> np.ndarray:
    """Create a deterministic synthetic RGB frame with subtle gradient structure."""
    y = np.linspace(0, 40, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 40, width, dtype=np.float32)[None, :]
    gray = np.clip(base_value + y + x, 0, 255).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


# ===========================================================================
# Layer 0 — Privacy & Metadata Gate Tests
# ===========================================================================

class TestLayer0PrivacyGate:
    @pytest.mark.parametrize(
        "meta",
        [
            {"app_name": "WhatsApp", "window_title": "Family Chat", "tab_url": ""},
            {"app_name": "1Password", "window_title": "Vault", "tab_url": ""},
            {"app_name": "Keychain Access", "window_title": "login", "tab_url": ""},
            {
                "app_name": "Google Chrome",
                "window_title": "HDFC NetBanking - Incognito",
                "tab_url": "https://netbanking.hdfcbank.com/login",
            },
        ],
    )
    def test_privacy_gate_blocks_capture_ocr_and_timeline_writes(
        self, tmp_path: Path, meta: dict[str, str]
    ) -> None:
        capture_calls = 0
        ocr_calls = 0
        tl_path = tmp_path / "screen_timeline.jsonl"

        def _capture(_m: Optional[WindowMetadata]) -> np.ndarray:
            nonlocal capture_calls
            capture_calls += 1
            return _make_frame()

        def _ocr(_img: Any, _roi: Any) -> list[OCRTextBox]:
            nonlocal ocr_calls
            ocr_calls += 1
            return [OCRTextBox(text="TOP SECRET OTP 999999", x=10, y=10, w=100, h=20)]

        watcher = LowTokenScreenWatcher(
            timeline_path=tl_path,
            window_meta_fn=lambda: meta,
            capture_thumb_fn=_capture,
            ocr_fn=_ocr,
        )
        res = watcher.poll_once()

        assert res.status == "privacy_blocked"
        assert res.privacy_reason
        assert capture_calls == 0
        assert ocr_calls == 0
        assert watcher.timeline == []
        assert not tl_path.exists()

    def test_custom_privacy_fn_block_short_circuits_immediately(self, tmp_path: Path) -> None:
        capture_calls = 0
        tl_path = tmp_path / "blocked.jsonl"

        def _capture(_m: Optional[WindowMetadata]) -> np.ndarray:
            nonlocal capture_calls
            capture_calls += 1
            return _make_frame()

        watcher = LowTokenScreenWatcher(
            timeline_path=tl_path,
            privacy_fn=lambda: (
                VisionPrivacyDecision(allowed=False, reason="Blocked test app", blocked_category="test"),
                {"app_name": "SecretApp", "window_title": "Private", "tab_url": ""},
            ),
            capture_thumb_fn=_capture,
        )
        res = watcher.poll_once()
        assert res.status == "privacy_blocked"
        assert capture_calls == 0
        assert not tl_path.exists()


# ===========================================================================
# Layer 1 — Tiny 160x90 Thumbnail Perceptual Diff Tests
# ===========================================================================

class TestLayer1ThumbnailPerceptualDiff:
    def test_identical_and_tiny_change_vs_real_change(self) -> None:
        base = _make_frame(160, 90, base_value=40)
        assert compute_frame_delta(base, base.copy()) == 0.0
        assert dhash_hamming_distance(compute_dhash(base), compute_dhash(base.copy())) == 0

        # Tiny clock/cursor blink (~0.7% of frame: 10x10 pixels out of 14,400)
        tiny = base.copy()
        tiny[2:12, 148:158] = 250
        tiny_delta = compute_frame_delta(base, tiny)
        assert tiny_delta < 0.03

        # Real UI change (~18% of frame: new traceback / popup panel)
        big = base.copy()
        big[20:70, 20:100] = 240
        big_delta = compute_frame_delta(base, big)
        assert big_delta >= 0.03

    def test_png_bytes_supported_without_pillow(self) -> None:
        f1 = _encode_rgb_array_to_png(_make_frame(160, 90, base_value=20))
        f2_arr = _make_frame(160, 90, base_value=20)
        f2_arr[10:70, 10:120] = 235
        f2 = _encode_rgb_array_to_png(f2_arr)

        assert compute_frame_delta(f1, f1) == 0.0
        assert compute_frame_delta(f1, f2) >= 0.15

    def test_watcher_skips_layer2_ocr_on_unchanged_frames(self) -> None:
        base = _make_frame(160, 90, base_value=35)
        tiny = base.copy()
        tiny[0:8, 150:158] = 255  # < 1% clock change
        changed = base.copy()
        changed[15:75, 25:135] = 230  # > 30% change

        frames = [base, tiny, changed]
        idx = 0
        ocr_calls = 0

        def _capture(_m: Optional[WindowMetadata]) -> np.ndarray:
            nonlocal idx
            f = frames[min(idx, len(frames) - 1)]
            idx += 1
            return f

        def _ocr(_img: Any, _roi: Any) -> list[OCRTextBox]:
            nonlocal ocr_calls
            ocr_calls += 1
            return [OCRTextBox(text=f"Line {ocr_calls}", x=10, y=10, w=80, h=18)]

        watcher = LowTokenScreenWatcher(
            pixel_change_threshold=0.03,
            window_meta_fn=lambda: {
                "app_name": "Visual Studio Code",
                "window_title": "main.py",
                "tab_url": "",
                "window_bounds": (0, 0, 1440, 900),
            },
            capture_thumb_fn=_capture,
            ocr_fn=_ocr,
        )

        r1 = watcher.poll_once()
        assert r1.status == "updated"
        assert ocr_calls == 1

        r2 = watcher.poll_once()
        assert r2.status == "unchanged"
        assert r2.pixel_delta < 0.03
        assert ocr_calls == 1  # Layer 2 skipped!

        r3 = watcher.poll_once()
        assert r3.status == "updated"
        assert r3.pixel_delta >= 0.03
        assert ocr_calls == 2


# ===========================================================================
# Layer 2 — Text-Delta Extraction, Ring Buffer, and 0o600 Bounded JSONL
# ===========================================================================

class TestLayer2TextDeltaAndTimeline:
    def test_compute_text_delta_extracts_only_changed_lines(self) -> None:
        prev = ["def calc_roce(ebit, cap):", "    return ebit / cap", "ROCE = 63.0%"]
        curr = [
            "def calc_roce(ebit, cap):",
            "    return ebit / cap",
            "ROCE = 63.0%",
            "ROE = 51.8%",
            "Traceback (most recent call last):",
        ]
        delta = compute_text_delta(prev, curr)
        assert delta == ["ROE = 51.8%", "Traceback (most recent call last):"]

    def test_ring_buffer_and_bounded_jsonl_with_0600_perms(self, tmp_path: Path) -> None:
        tl_path = tmp_path / "screen_timeline.jsonl"
        tick = 0

        def _capture(_m: Optional[WindowMetadata]) -> np.ndarray:
            nonlocal tick
            tick += 1
            frame = _make_frame(160, 90, base_value=20)
            # Change a different large block each tick so Layer 1 triggers every time
            row = (tick * 11) % 60
            frame[row : row + 28, 10:150] = (tick * 37) % 255
            return frame

        def _ocr(_img: Any, _roi: Any) -> list[OCRTextBox]:
            # Constant header line + unique new line per tick
            return [
                OCRTextBox(text="Persistent Header", x=0, y=0, w=200, h=20),
                OCRTextBox(text=f"Unique event line #{tick}", x=0, y=30, w=250, h=20),
            ]

        watcher = LowTokenScreenWatcher(
            ring_buffer_size=3,
            timeline_path=tl_path,
            max_timeline_file_lines=4,
            window_meta_fn=lambda: {
                "app_name": "Terminal",
                "window_title": "zsh",
                "tab_url": "",
            },
            capture_thumb_fn=_capture,
            ocr_fn=_ocr,
        )

        results = [watcher.poll_once() for _ in range(6)]
        assert results[0].delta_lines == ["Persistent Header", "Unique event line #1"]
        # Subsequent ticks log ONLY the newly appeared line
        assert results[1].delta_lines == ["Unique event line #2"]
        assert results[5].delta_lines == ["Unique event line #6"]

        # Ring buffer bounded to 3
        assert len(watcher.timeline) == 3
        assert [e.delta_lines[0] for e in watcher.timeline] == [
            "Unique event line #4",
            "Unique event line #5",
            "Unique event line #6",
        ]

        # JSONL file bounded to 4 lines and 0o600 permissions on POSIX
        assert tl_path.is_file()
        lines = [ln for ln in tl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 4
        parsed = [json.loads(ln) for ln in lines]
        assert parsed[-1]["delta_lines"] == ["Unique event line #6"]
        if os.name == "posix":
            mode = stat.S_IMODE(tl_path.stat().st_mode)
            assert mode == 0o600

    def test_run_local_vision_ocr_non_darwin_returns_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "platform", "linux")
        assert run_local_vision_ocr(b"fake-bytes") == []

    def test_run_local_vision_ocr_swift_roi_offset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr("perla.vision.screen_watcher._resolve_perla_ocr_binary", lambda: None)
        monkeypatch.setattr("perla.vision.screen_watcher._run_pyobjc_vision_ocr", lambda *_a, **_kw: None)
        monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/swift" if cmd == "swift" else None)

        fake_out = json.dumps(
            [{"text": "ROCE 63.0%", "x": 12.0, "y": 8.0, "w": 90.0, "h": 22.0, "confidence": 0.98}]
        )
        seen_timeouts: list[float] = []

        def _fake_run(*_args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen_timeouts.append(float(kwargs.get("timeout", 0.0)))
            return subprocess.CompletedProcess(args=["swift"], returncode=0, stdout=fake_out, stderr="")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        png_bytes = _encode_rgb_array_to_png(_make_frame(300, 200))
        boxes = run_local_vision_ocr(png_bytes, roi=(50, 40, 120, 80))

        assert len(boxes) == 1
        assert boxes[0].text == "ROCE 63.0%"
        assert boxes[0].x == 62.0
        assert boxes[0].y == 48.0
        assert boxes[0].w == 90.0
        assert boxes[0].h == 22.0
        # Uncompiled `swift -e` fallback uses 4.0s timeout so JIT startup doesn't falsely timeout
        assert seen_timeouts == [4.0]

    def test_run_local_vision_ocr_prefers_compiled_perla_ocr_binary(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_bin = tmp_path / "perla-ocr"
        fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
        fake_bin.chmod(0o755)

        img_file = tmp_path / "tab.png"
        img_file.write_bytes(_encode_rgb_array_to_png(_make_frame(200, 120)))

        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr("perla.vision.screen_watcher._resolve_perla_ocr_binary", lambda: fake_bin)
        monkeypatch.setattr(
            "perla.vision.screen_watcher._run_pyobjc_vision_ocr",
            lambda *_a, **_kw: pytest.fail("PyObjC fallback should not run when native perla-ocr succeeds"),
        )
        monkeypatch.setattr(
            "perla.vision.screen_watcher._run_swift_vision_ocr",
            lambda *_a, **_kw: pytest.fail("swift -e fallback should not run when native perla-ocr succeeds"),
        )

        captured_calls: list[tuple[list[str], float]] = []
        fake_out = json.dumps(
            [{"text": "Net Profit +", "x": 140.0, "y": 220.0, "w": 110.0, "h": 24.0, "confidence": 0.97}]
        )

        def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            captured_calls.append((list(cmd), float(kwargs.get("timeout", 0.0))))
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=fake_out, stderr="")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        boxes = run_local_vision_ocr(img_file, scale=2.0, timeout=1.5)

        assert len(captured_calls) == 1
        cmd, used_timeout = captured_calls[0]
        assert cmd[0] == str(fake_bin)
        assert cmd[1] == str(img_file)
        assert "--fast" in cmd
        assert "--scale" in cmd
        assert cmd[cmd.index("--scale") + 1] == "2"
        assert used_timeout <= 1.5
        assert len(boxes) == 1
        assert boxes[0].text == "Net Profit +"
        assert (boxes[0].x, boxes[0].y, boxes[0].w, boxes[0].h) == (140.0, 220.0, 110.0, 24.0)


# ===========================================================================
# Layer 3 — Local Zero-Token Error & Dwell Trigger Heuristics
# ===========================================================================

class TestLayer3LocalTriggers:
    def test_error_trigger_fires_once_and_respects_cooldown(self) -> None:
        now = [100.0]
        watcher = LowTokenScreenWatcher(
            trigger_cooldown_s=60.0,
            stuck_threshold_s=45.0,
            clock_fn=lambda: now[0],
        )

        err_lines = ["Traceback (most recent call last):", "KeyError: 'roce_pct'"]
        t1 = watcher.detect_local_triggers(err_lines, dwell_seconds=2.0)
        assert isinstance(t1, ScreenTrigger)
        assert t1.kind == "error"
        assert "Traceback" in t1.matched_lines[0]

        # Same error 10s later -> suppressed by cooldown
        now[0] = 110.0
        t2 = watcher.detect_local_triggers(err_lines, dwell_seconds=12.0)
        assert t2 is None

        # After cooldown expires (65s later) -> allowed again
        now[0] = 165.0
        t3 = watcher.detect_local_triggers(err_lines, dwell_seconds=5.0)
        assert t3 is not None
        assert t3.kind == "error"

    @pytest.mark.parametrize(
        "line",
        [
            "ModuleNotFoundError: No module named 'mlx'",
            "ERR_CONNECTION_REFUSED at 127.0.0.1:8080",
            "HTTP/1.1 502 Bad Gateway",
            "PerlaPointer.swift:128:15: error: cannot find 'HUDState' in scope",
        ],
    )
    def test_error_patterns_detected(self, line: str) -> None:
        watcher = LowTokenScreenWatcher(clock_fn=lambda: 50.0)
        trig = watcher.detect_local_triggers([line], dwell_seconds=1.0)
        assert trig is not None
        assert trig.kind == "error"

    def test_dwell_trigger_fires_on_unchanged_screen_after_threshold(self) -> None:
        now = [10.0]
        fired: list[ScreenTrigger] = []
        frame = _make_frame(160, 90, base_value=50)

        watcher = LowTokenScreenWatcher(
            stuck_threshold_s=30.0,
            trigger_cooldown_s=60.0,
            clock_fn=lambda: now[0],
            window_meta_fn=lambda: {
                "app_name": "Google Chrome",
                "window_title": "TCS Financial Ratios",
                "tab_url": "https://www.screener.in/company/TCS/",
            },
            capture_thumb_fn=lambda _m: frame,
            ocr_fn=lambda _img, _roi: [OCRTextBox(text="ROCE 63.0%", x=100, y=100, w=80, h=20)],
            on_trigger=fired.append,
        )

        # Initial capture at t=10
        r1 = watcher.poll_once()
        assert r1.status == "updated"
        assert r1.trigger is None

        # Unchanged at t=25 (dwell=15s < 30s) -> no trigger
        now[0] = 25.0
        r2 = watcher.poll_once()
        assert r2.status == "unchanged"
        assert r2.trigger is None

        # Still unchanged at t=45 (dwell=35s >= 30s) -> dwell trigger fires!
        now[0] = 45.0
        r3 = watcher.poll_once()
        assert r3.status == "unchanged"
        assert r3.trigger is not None
        assert r3.trigger.kind == "dwell"
        assert len(fired) == 1

        # Unchanged at t=55 -> cooldown prevents spam
        now[0] = 55.0
        r4 = watcher.poll_once()
        assert r4.trigger is None
        assert len(fired) == 1


# ===========================================================================
# Layer 4 — Ultra-Low-Token Cloud Context Builder & Background Thread
# ===========================================================================

class TestLayer4LowTokenContext:
    def test_text_first_for_code_and_numbers_no_image_attached(self) -> None:
        big_img = _make_frame(1440, 900, base_value=45)
        watcher = LowTokenScreenWatcher(
            window_meta_fn=lambda: {
                "app_name": "Google Chrome",
                "window_title": "TCS Screener",
                "tab_url": "https://www.screener.in/company/TCS/",
            },
            capture_thumb_fn=lambda _m: _make_frame(160, 90),
            capture_full_fn=lambda _m: big_img,
            ocr_fn=lambda _img, _roi: [
                OCRTextBox(text="Market Cap ₹ 14,50,000 Cr", x=100, y=120, w=200, h=24),
                OCRTextBox(text="ROCE 63.0 % | ROE 51.8 % | Stock P/E 29.4", x=100, y=160, w=320, h=24),
            ],
        )
        watcher.poll_once()

        ctx = watcher.build_low_token_screen_context("Why is ROCE higher than ROE here?")
        assert ctx.mode == "text_delta"
        assert ctx.roi_image_bytes is None
        assert len(ctx.text_context) <= 1200
        assert "ROCE 63.0 %" in ctx.text_context
        assert 1 <= ctx.estimated_tokens <= 300
        assert ctx.tokens_saved_pct >= 80.0

    def test_roi_crop_for_chart_or_diagram_query(self) -> None:
        big_img = _make_frame(1600, 1000, base_value=60)
        watcher = LowTokenScreenWatcher(
            window_meta_fn=lambda: {
                "app_name": "Google Chrome",
                "window_title": "NIFTY 50 Candlestick",
                "tab_url": "https://www.tradingview.com/chart/",
            },
            capture_thumb_fn=lambda _m: _make_frame(160, 90),
            capture_full_fn=lambda _m: big_img,
            ocr_fn=lambda _img, _roi: [
                OCRTextBox(text="NIFTY 50 1D Chart 24,500", x=40, y=20, w=220, h=22),
            ],
        )
        watcher.poll_once()

        # Active ROI centered at (800, 500) with box (500, 300) + pad 160 -> 820x620 -> downscaled <= 640px
        ctx = watcher.build_low_token_screen_context(
            "Explain the breakout in this candlestick chart",
            active_roi=(800, 500, (500, 300)),
        )
        assert ctx.mode == "roi_crop"
        assert ctx.roi_image_bytes is not None and len(ctx.roi_image_bytes) > 100
        assert ctx.roi_mime_type in ("image/jpeg", "image/png")
        assert ctx.roi_dimensions is not None
        assert max(ctx.roi_dimensions) <= 640
        assert ctx.estimated_tokens < ctx.baseline_tokens
        assert ctx.tokens_saved_pct > 50.0

    def test_crop_roi_image_clamps_and_downscales_to_640px(self) -> None:
        arr = _make_frame(1920, 1080, base_value=80)
        raw, mime, meta = crop_roi_image(arr, active_roi=(960, 540, (900, 700)), pad_px=160, max_edge=640)
        assert len(raw) > 50
        assert mime in ("image/jpeg", "image/png")
        assert max(meta["width"], meta["height"]) <= 640

    def test_metadata_only_when_no_ocr_and_no_image(self) -> None:
        ctx = build_low_token_screen_context(
            "What app am I in?",
            metadata=WindowMetadata(app_name="Notes", window_title="Study Plan"),
        )
        assert ctx.mode == "metadata_only"
        assert ctx.roi_image_bytes is None
        assert "Notes" in ctx.text_context
        assert ctx.tokens_saved_pct >= 95.0

    def test_background_start_and_stop_cleanly(self) -> None:
        ticked = threading.Event()

        def _meta() -> dict[str, Any]:
            ticked.set()
            return {"app_name": "WhatsApp", "window_title": "Chat", "tab_url": ""}

        watcher = LowTokenScreenWatcher(poll_interval_s=0.1, window_meta_fn=_meta)
        watcher.start()
        assert watcher.is_running
        assert ticked.wait(timeout=2.0)
        watcher.stop(timeout=2.0)
        assert not watcher.is_running


# ===========================================================================
# 3-Tier Self-Healing Scroll & Tab Drift Anchor Engine Tests
# ===========================================================================

class TestSelfHealingAnchorTracker:
    def test_step0_detects_app_switched(self) -> None:
        tracker = SelfHealingAnchorTracker(
            active_app_fn=lambda: "Slack",
            browser_tab_fn=lambda _app: ("", "", ""),
        )
        anchor = StepAnchor(
            wid=101,
            app="Google Chrome",
            tab_url="https://www.screener.in/company/TCS/",
            dom_selector="#top-ratios",
        )
        res = tracker.resolve(anchor, fallback_x=500, fallback_y=300, fallback_box=(120, 40))
        assert res.status == "app_switched"
        assert res.source == "guard"
        assert res.tab_mismatch_app == "Slack"
        assert (res.x, res.y) == (500.0, 300.0)

    def test_step0_detects_tab_switched_and_allows_matching_subpath(self) -> None:
        assert urls_match("https://www.screener.in/company/TCS/", "https://screener.in/company/TCS/#ratios")
        assert not urls_match("https://www.screener.in/company/TCS/", "https://screener.in/company/INFY/")

        tracker = SelfHealingAnchorTracker(
            active_app_fn=lambda: "Google Chrome",
            browser_tab_fn=lambda _app: ("Google Chrome", "GitHub", "https://github.com/anthropics"),
        )
        anchor = StepAnchor(
            wid=101,
            app="Google Chrome",
            tab_url="https://www.screener.in/company/TCS/",
            dom_selector="#top-ratios",
        )
        res = tracker.resolve(anchor, fallback_x=400, fallback_y=250)
        assert res.status == "tab_switched"
        assert res.source == "guard"
        assert res.tab_mismatch_url == "https://github.com/anthropics"

    def test_tier1_dom_maps_rect_with_chrome_toolbar_offset(self) -> None:
        dom_calls: list[tuple[str, str, bool]] = []

        def _dom_query(app: str, selector: str, auto_scroll: bool) -> dict[str, Any]:
            dom_calls.append((app, selector, auto_scroll))
            return {
                "found": True,
                "left": 200.0,
                "top": 150.0,
                "right": 360.0,
                "bottom": 190.0,
                "width": 160.0,
                "height": 40.0,
                "scrollY": 320.0,
                "innerWidth": 1200.0,
                "innerHeight": 712.0,
                "outerWidth": 1200.0,
                "outerHeight": 800.0,  # chrome toolbar = 88px
                "screenX": 100.0,
                "screenY": 50.0,
                "scrolledIntoView": False,
            }

        tracker = SelfHealingAnchorTracker(
            active_app_fn=lambda: "Google Chrome",
            browser_tab_fn=lambda _app: ("Google Chrome", "TCS", "https://www.screener.in/company/TCS/"),
            window_bounds_fn=lambda _wid: (100.0, 50.0, 1200.0, 800.0),
            dom_query_fn=_dom_query,
        )
        anchor = StepAnchor(
            wid=42,
            app="Google Chrome",
            tab_url="https://www.screener.in/company/TCS/",
            dom_selector="li[data-metric='roce']",
        )
        res = tracker.resolve(anchor, fallback_x=10, fallback_y=10)

        # screen_left = 100 + 200 = 300, center_x = 300 + 80 = 380
        # screen_top = 50 + 88 + 150 = 288, center_y = 288 + 20 = 308
        assert res.status == "ok"
        assert res.source == "dom"
        assert res.x == 380.0
        assert res.y == 308.0
        assert res.box == (160.0, 40.0)
        assert dom_calls == [("Google Chrome", "li[data-metric='roce']", True)]

    def test_tier1_dom_triggers_scrolled_into_view_status(self) -> None:
        def _dom_query(_app: str, _selector: str, auto_scroll: bool) -> dict[str, Any]:
            assert auto_scroll is True
            return {
                "found": True,
                "left": 100.0,
                "top": 300.0,
                "width": 200.0,
                "height": 50.0,
                "innerHeight": 700.0,
                "outerHeight": 780.0,
                "screenX": 0.0,
                "screenY": 40.0,
                "scrolledIntoView": True,
            }

        tracker = SelfHealingAnchorTracker(
            active_app_fn=lambda: "Safari",
            browser_tab_fn=lambda _app: ("Safari", "Docs", "https://docs.python.org/3/library/"),
            dom_query_fn=_dom_query,
        )
        anchor = StepAnchor(
            app="Safari",
            tab_url="https://docs.python.org/3/",
            dom_selector="#asyncio-task",
        )
        res = tracker.resolve(anchor, auto_scroll=True)
        assert res.status == "scrolled_into_view"
        assert res.source == "dom_scroll"
        # x = 0 + 100 + 100 = 200; y = 40 + 80 + 300 + 25 = 445
        assert res.x == 200.0
        assert res.y == 445.0
        assert res.box == (200.0, 50.0)

    def test_dom_selector_escaping_prevents_js_injection(self) -> None:
        hostile = "div'); alert(\"pwned\"); //\n"
        js = build_dom_rect_js(hostile, auto_scroll=True)
        assert js is not None
        # Control char \n was stripped, and quotes are JSON-escaped inside var sel="...";
        assert 'var sel="div\'); alert(\\"pwned\\"); //";' in js
        assert "\n" not in js
        # Reject empty or oversized selectors
        assert build_dom_rect_js("   ") is None
        assert build_dom_rect_js("a" * 600) is None

    def test_tier2_ax_fallback_when_dom_unavailable(self) -> None:
        tracker = SelfHealingAnchorTracker(
            active_app_fn=lambda: "Xcode",
            browser_tab_fn=lambda _app: ("", "", ""),
            dom_query_fn=lambda *_a: None,
            ax_lookup_fn=lambda app, role, title, _wb: (
                (220.0, 140.0, 180.0, 36.0)
                if app == "Xcode" and role == "AXButton" and title == "Run"
                else None
            ),
        )
        anchor = StepAnchor(
            app="Xcode",
            dom_selector="#unused",
            ax_role="AXButton",
            ax_title="Run",
        )
        res = tracker.resolve(anchor, fallback_x=10, fallback_y=10)
        assert res.status == "ok"
        assert res.source == "ax"
        assert res.x == 310.0
        assert res.y == 158.0
        assert res.box == (180.0, 36.0)

    def test_tier3_ocr_fuzzy_regrounding_snaps_after_scroll(self) -> None:
        # User scrolled down so "ROCE 63.0 %" moved from y=320 up to y=195
        shifted_boxes = [
            OCRTextBox(text="Market Cap 14,50,000 Cr", x=120, y=110, w=210, h=24),
            OCRTextBox(text="ROCE 63.0 %", x=420, y=185, w=110, h=26),
            OCRTextBox(text="Dividend Yield 1.4%", x=420, y=260, w=150, h=24),
        ]
        tracker = SelfHealingAnchorTracker(
            active_app_fn=lambda: "Google Chrome",
            browser_tab_fn=lambda _app: ("Google Chrome", "TCS", "https://www.screener.in/company/TCS/"),
            window_bounds_fn=lambda _wid: (0.0, 0.0, 1440.0, 900.0),
            dom_query_fn=lambda *_a: None,  # Apple Events JS disabled -> fall through
            ax_lookup_fn=lambda *_a: None,  # AX unavailable -> fall through to Tier 3
            ocr_fn=lambda _roi: shifted_boxes,
        )
        anchor = StepAnchor(
            wid=99,
            app="Google Chrome",
            tab_url="https://www.screener.in/company/TCS/",
            dom_selector=".missing",
            anchor_text="ROCE 63.0%",  # slightly different spacing -> fuzzy matches!
        )
        res = tracker.resolve(anchor, fallback_x=475, fallback_y=320, fallback_box=(100, 24))
        assert res.status == "ok"
        assert res.source == "ocr"
        assert res.x == 475.0
        assert res.y == 198.0  # 185 + 26/2
        assert res.box == (110.0, 26.0)

        # Verify fuzzy matcher rejects unrelated text below 0.72
        assert fuzzy_match_ocr_boxes("Completely Different Metric", shifted_boxes, min_ratio=0.72) is None

    def test_tier4_window_relative_and_static_fallbacks(self) -> None:
        # Window-relative fallback when DOM, AX, and OCR all unavailable
        tracker = SelfHealingAnchorTracker(
            active_app_fn=lambda: "Preview",
            window_bounds_fn=lambda wid: (200.0, 100.0, 1000.0, 800.0) if wid == 77 else None,
            dom_query_fn=lambda *_a: None,
            ax_lookup_fn=lambda *_a: None,
            ocr_fn=lambda _roi: [],
        )
        anchor = StepAnchor(
            wid=77,
            app="Preview",
            rel_x=0.5,
            rel_y=0.25,
            rel_w=0.2,
            rel_h=0.1,
            anchor_text="Not Found Text",
        )
        res = tracker.resolve(anchor, fallback_x=50, fallback_y=50, fallback_box=(80, 40))
        assert res.status == "fallback"
        assert res.source == "window_relative"
        assert res.x == 700.0  # 200 + 0.5*1000
        assert res.y == 300.0  # 100 + 0.25*800
        assert res.box == (200.0, 80.0)

        # Static fallback when window bounds cannot be resolved
        anchor_missing_wid = StepAnchor(wid=999, app="Preview", rel_x=0.5, rel_y=0.5)
        res_static = tracker.resolve(
            anchor_missing_wid, fallback_x=333.0, fallback_y=444.0, fallback_box=(90.0, 30.0)
        )
        assert res_static == AnchorResolution(
            x=333.0,
            y=444.0,
            box=(90.0, 30.0),
            status="fallback",
            source="static",
        )

    def test_step_anchor_dict_roundtrip_and_map_dom_invalid_guard(self) -> None:
        raw = {
            "wid": 12,
            "app": "Google Chrome",
            "tab_url": "https://example.com/page",
            "rel_x": 0.4,
            "rel_y": 0.3,
            "dom_selector": "#hero",
            "scroll_y_at_capture": 120.0,
            "ax_role": "AXStaticText",
            "ax_title": "Hero",
            "anchor_text": "Hero Heading",
        }
        parsed = StepAnchor.from_dict(raw)
        assert parsed is not None
        assert parsed.to_dict() == raw
        assert map_dom_rect_to_screen({"found": False}) is None
        assert map_dom_rect_to_screen({"found": True, "left": 0, "top": 0, "width": 0, "height": 10}) is None

    def test_tier3_full_window_ocr_inside_tab_no_rel_and_retina_2x_scaling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Simulate a 2x Retina macOS capture of logical window (100, 50, 1200, 800) -> 2400x1600 PNG
        window_roi = (100.0, 50.0, 1200.0, 800.0)
        raw_retina_boxes = [
            OCRTextBox(text="Sales +", x=180.0, y=420.0, w=160.0, h=44.0, confidence=0.98),
            OCRTextBox(text="Net Profit +", x=400.0, y=900.0, w=220.0, h=48.0, confidence=0.99),
        ]

        # 1. Verify _default_ocr_roi_capture reads 2400x1600 PNG IHDR and maps 2x coords -> logical screen coords
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr("perla.ui.anchor_tracker.get_display_scale_factor", lambda: 2.0)
        monkeypatch.setattr("perla.ui.anchor_tracker.run_local_vision_ocr", lambda *_a, **_kw: raw_retina_boxes)

        def _fake_screencapture(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            out_path = Path(cmd[-1])
            # Minimal valid 24-byte PNG signature + IHDR chunk declaring 2400x1600 pixels
            ihdr = struct.pack(">IIBBBBB", 2400, 1600, 8, 2, 0, 0, 0)
            out_path.write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr)
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", _fake_screencapture)

        scanned_rois: list[tuple[float, float, float, float]] = []

        def _tracking_ocr(roi: tuple[float, float, float, float]) -> list[OCRTextBox]:
            scanned_rois.append(roi)
            return _default_ocr_roi_capture(roi)

        tracker = SelfHealingAnchorTracker(
            active_app_fn=lambda: "Google Chrome",
            browser_tab_fn=lambda _app: ("Google Chrome", "TCS P&L", "https://www.screener.in/company/TCS/"),
            window_bounds_fn=lambda _wid: window_roi,
            dom_query_fn=lambda *_a: None,
            ax_lookup_fn=lambda *_a: None,
            ocr_fn=_tracking_ocr,
        )
        # Newly revealed row inside Profit & Loss tab: rel_x/rel_y are absent!
        anchor = StepAnchor(
            wid=88,
            app="Google Chrome",
            tab_url="https://www.screener.in/company/TCS/",
            anchor_text="Net Profit +",
        )
        res = tracker.resolve(anchor)

        assert scanned_rois == [window_roi]
        assert res.status == "ok"
        assert res.source == "ocr"
        # Retina (400, 900, 220, 48) / 2.0 + window origin (100, 50) => (300, 500, 110, 24)
        # Center => (355.0, 512.0), padded highlight box => (110 + pad, 24 + pad)
        assert res.x == 355.0
        assert res.y == 512.0
        assert res.box == (110.0 + DEFAULT_OCR_BOX_PAD, 24.0 + DEFAULT_OCR_BOX_PAD)

        # Direct helper sanity check for backing_scale fallback when image_size is None
        scaled_fallback = scale_ocr_boxes_to_logical(
            [OCRTextBox(text="Add status", x=200.0, y=300.0, w=180.0, h=40.0)],
            (50.0, 25.0, 1000.0, 700.0),
            image_size=None,
            backing_scale=2.0,
        )
        assert (scaled_fallback[0].x, scaled_fallback[0].y) == (150.0, 175.0)
        assert (scaled_fallback[0].w, scaled_fallback[0].h) == (90.0, 20.0)

    def test_tier3_escalates_from_missed_local_roi_to_full_window_scan(self) -> None:
        window_roi = (0.0, 0.0, 1440.0, 900.0)
        seen_rois: list[tuple[float, float, float, float]] = []

        def _ocr_fn(roi: tuple[float, float, float, float]) -> list[OCRTextBox]:
            seen_rois.append(roi)
            # First call is localized ROI around top-left -> miss; second call is full window -> hit!
            if roi == window_roi:
                return [OCRTextBox(text="Sales +", x=1020.0, y=640.0, w=84.0, h=22.0, confidence=0.96)]
            return [OCRTextBox(text="Profit & Loss", x=120.0, y=90.0, w=110.0, h=20.0, confidence=0.95)]

        tracker = SelfHealingAnchorTracker(
            active_app_fn=lambda: "Google Chrome",
            browser_tab_fn=lambda _app: ("Google Chrome", "TCS", "https://www.screener.in/company/TCS/"),
            window_bounds_fn=lambda _wid: window_roi,
            dom_query_fn=lambda *_a: None,
            ax_lookup_fn=lambda *_a: None,
            ocr_fn=_ocr_fn,
        )
        anchor = StepAnchor(
            wid=55,
            app="Google Chrome",
            tab_url="https://www.screener.in/company/TCS/",
            rel_x=0.1,
            rel_y=0.1,
            anchor_text="Sales +",
        )
        res = tracker.resolve(anchor, fallback_x=144.0, fallback_y=90.0, fallback_box=(90.0, 24.0))

        assert len(seen_rois) == 2
        assert seen_rois[0] != window_roi
        assert seen_rois[1] == window_roi
        assert res.status == "ok"
        assert res.source == "ocr"
        assert res.x == 1062.0
        assert res.y == 651.0
        assert res.box == (84.0 + DEFAULT_OCR_BOX_PAD, 22.0 + DEFAULT_OCR_BOX_PAD)


# ===========================================================================
# Native Compiled `ui/perla-ocr` Binary Live UI Tests
# ===========================================================================

def _render_test_ocr_png(out_path: Path, lines: list[tuple[str, float, float]]) -> None:
    """Render crisp dark text on a white 1200x400 PNG using PIL or macOS CoreGraphics."""
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore[import-not-found]

        img = Image.new("RGB", (1200, 400), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()
        for text, x, y in lines:
            draw.text((x, y), text, fill=(0, 0, 0), font=font)
        img.save(out_path, format="PNG")
        return
    except Exception:
        pass

    swift_render = r"""
import AppKit
import Foundation

let outPath = CommandLine.arguments[1]
let payload = CommandLine.arguments[2]
let items = (try? JSONSerialization.jsonObject(with: Data(payload.utf8))) as? [[Any]] ?? []
let width = 1200
let height = 400
guard let rep = NSBitmapImageRep(
    bitmapDataPlanes: nil,
    pixelsWide: width,
    pixelsHigh: height,
    bitsPerSample: 8,
    samplesPerPixel: 4,
    hasAlpha: true,
    isPlanar: false,
    colorSpaceName: .deviceRGB,
    bytesPerRow: 0,
    bitsPerPixel: 0
) else { exit(1) }

NSGraphicsContext.saveGraphicsState()
guard let ctx = NSGraphicsContext(bitmapImageRep: rep) else { exit(1) }
NSGraphicsContext.current = ctx
NSColor.white.setFill()
NSRect(x: 0, y: 0, width: width, height: height).fill()

let attrs: [NSAttributedString.Key: Any] = [
    .font: NSFont.systemFont(ofSize: 44, weight: .semibold),
    .foregroundColor: NSColor.black,
]
for item in items {
    guard item.count == 3,
          let text = item[0] as? String,
          let x = item[1] as? Double,
          let topY = item[2] as? Double
    else { continue }
    let nsText = NSString(string: text)
    let drawY = Double(height) - topY - 56.0
    nsText.draw(at: NSPoint(x: x, y: drawY), withAttributes: attrs)
}
NSGraphicsContext.restoreGraphicsState()

guard let png = rep.representation(using: .png, properties: [:]) else { exit(1) }
try png.write(to: URL(fileURLWithPath: outPath))
"""
    proc = subprocess.run(
        ["swift", "-e", swift_render, str(out_path), json.dumps(lines)],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0, f"CoreGraphics PNG render failed: {proc.stderr}"
    assert out_path.is_file()


@pytest.mark.ui
@pytest.mark.skipif(sys.platform != "darwin", reason="Apple Vision OCR binary is macOS-only")
class TestNativePerlaOCRBinary:
    def test_perla_ocr_swift_typechecks_zero_warnings_and_runs_under_500ms(
        self, tmp_path: Path
    ) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        swift_src = repo_root / "ui" / "PerlaOCR.swift"
        ocr_bin = repo_root / "ui" / "perla-ocr"

        assert swift_src.is_file(), f"Missing {swift_src}"
        assert ocr_bin.is_file() and os.access(ocr_bin, os.X_OK), f"Missing executable {ocr_bin}"

        # 1. Verify swiftc -typecheck produces 0 warnings
        tc = subprocess.run(
            ["swiftc", "-typecheck", str(swift_src)],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        assert tc.returncode == 0, f"swiftc -typecheck failed:\n{tc.stderr}"
        assert "warning:" not in (tc.stdout + tc.stderr).lower(), (
            f"Unexpected swiftc warnings:\n{tc.stdout}{tc.stderr}"
        )

        # 2. Generate crisp test PNG with inside-tab financial row text
        test_png = tmp_path / "profit_loss_tab.png"
        _render_test_ocr_png(
            test_png,
            [
                ("Sales + 240893", 80.0, 80.0),
                ("Net Profit + 48500", 80.0, 220.0),
            ],
        )

        # 3. Warm up once (absorbs macOS AMFI first-launch check on freshly compiled binaries),
        #    then time steady-state execution of compiled ui/perla-ocr with --fast --scale 2.0
        warm = subprocess.run(
            [str(ocr_bin), str(test_png), "--fast", "--scale", "2.0"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        assert warm.returncode == 0, f"perla-ocr warmup failed: {warm.stderr}"

        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(ocr_bin), str(test_png), "--fast", "--scale", "2.0"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert proc.returncode == 0, f"perla-ocr failed: {proc.stderr}"
        assert elapsed_ms < 500.0, f"perla-ocr took {elapsed_ms:.1f}ms (expected < 500ms)"

        parsed = json.loads(proc.stdout.strip())
        assert isinstance(parsed, list) and len(parsed) >= 2
        texts = [str(item["text"]) for item in parsed]
        assert any("Net Profit" in t for t in texts), f"Missing 'Net Profit' in {texts}"
        assert any("Sales" in t for t in texts), f"Missing 'Sales' in {texts}"

        # Verify 2.0x Retina scaling maps 1200x400 image coords into logical [0..600, 0..200]
        for item in parsed:
            assert 0.0 <= float(item["x"]) <= 600.0
            assert 0.0 <= float(item["y"]) <= 200.0
            assert float(item["w"]) > 0.0
            assert float(item["h"]) > 0.0

        # 4. Also verify Python `run_local_vision_ocr` end-to-end uses native `ui/perla-ocr` < 500ms
        t1 = time.perf_counter()
        py_boxes = run_local_vision_ocr(test_png, scale=2.0, timeout=1.5)
        py_elapsed_ms = (time.perf_counter() - t1) * 1000.0
        assert py_elapsed_ms < 500.0, f"run_local_vision_ocr took {py_elapsed_ms:.1f}ms"
        assert any("Net Profit" in b.text for b in py_boxes)

        # 5. Verify non-zero exit + stderr on missing file
        bad = subprocess.run(
            [str(ocr_bin), str(tmp_path / "does_not_exist.png")],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        assert bad.returncode != 0
        assert (bad.stderr or "").strip() != ""
