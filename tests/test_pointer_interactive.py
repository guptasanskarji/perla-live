"""Comprehensive tests for Interactive Visual Tutor V2 Floating Pointer (Tier 1 + Tier 2)."""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from perla.ui.pointer import (
    MAX_DIM_BACKDROP,
    MIN_DURATION_S,
    PerlaPointerOverlay,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeStdinPipe(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[str] = []

    def write(self, s: str) -> int:
        self.chunks.append(s)
        return super().write(s)

    def captured_text(self) -> str:
        return "".join(self.chunks)


class _StreamingStdoutPipe:
    """Thread-safe line-by-line mock stdout pipe backed by an OS pipe for real blocking reads."""

    def __init__(self) -> None:
        r_fd, w_fd = os.pipe()
        self._reader = os.fdopen(r_fd, "r", encoding="utf-8", buffering=1)
        self._writer = os.fdopen(w_fd, "w", encoding="utf-8", buffering=1)
        self.closed = False

    def push_line(self, line: str) -> None:
        if not line.endswith("\n"):
            line += "\n"
        self._writer.write(line)
        self._writer.flush()

    def push_json(self, obj: dict[str, Any]) -> None:
        self.push_line(json.dumps(obj, ensure_ascii=False))

    def finish(self) -> None:
        try:
            self._writer.close()
        except OSError:
            pass

    def __iter__(self):
        return iter(self._reader)

    def close(self) -> None:
        self.closed = True
        self.finish()
        try:
            self._reader.close()
        except OSError:
            pass


class _FakeBidirectionalPopen:
    """Cross-platform mock subprocess.Popen supporting stdin capture and live stdout NDJSON events."""

    def __init__(self, cmd: list[str], *, kwargs: dict[str, Any]) -> None:
        self.cmd = cmd
        self.kwargs = kwargs
        self.pid = 7777
        self.stdin = _FakeStdinPipe()
        self.stdout = _StreamingStdoutPipe()
        self.stderr = None
        self._returncode: int | None = None

    def poll(self) -> int | None:
        return self._returncode

    def wait(self, timeout: float | None = None) -> int:
        self.stdout.finish()
        if self._returncode is None:
            self._returncode = 0
        return self._returncode

    def terminate(self) -> None:
        self.stdout.finish()
        self._returncode = -15

    def kill(self) -> None:
        self.stdout.finish()
        self._returncode = -9

    def sent_payloads(self) -> list[dict[str, Any]]:
        raw = self.stdin.captured_text()
        return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _make_fake_binary_dir(tmp_path: Path) -> Path:
    ui_dir = tmp_path / "ui"
    ui_dir.mkdir(parents=True, exist_ok=True)
    binary = ui_dir / "perla-pointer"
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)
    return tmp_path


class TestInteractivePointSerialization:
    def test_v2_interactive_point_payload_all_fields_and_zero_duration(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        spawned: list[_FakeBidirectionalPopen] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> _FakeBidirectionalPopen:
            p = _FakeBidirectionalPopen(cmd, kwargs=kwargs)
            spawned.append(p)
            return p

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        overlay = PerlaPointerOverlay(base_dir=base)
        quiz = {
            "question": "Is ROE > 20% with low debt a green flag?",
            "options": ["✅ Green Flag", "🚩 Red Flag", "🤔 Check Debt"],
            "feedback": {"selected": 0, "correct": True, "text": "Bilkul sahi! Strong capital efficiency."},
        }
        ok = overlay.point(
            420.5,
            260.25,
            label="ROE shows how efficiently the company turns equity into profit.",
            badge="ROE",
            duration=0.0,
            style="teach",
            glide=0.55,
            interactive=True,
            step_id="roe_metric",
            step_index=1,
            total_steps=7,
            box=(240.0, 96.5),
            dim_backdrop=0.9,  # should clamp to 0.55
            speaking=True,
            paused=False,
            explain_depth=1,
            max_explain_depth=2,
            explain_btn_title="Aur Deep",
            allow_dynamic_explain=True,
            has_prev=True,
            has_next=True,
            auto_advance_s=3.5,
            show_ask=True,
            quiz=quiz,
        )
        assert ok is True
        assert len(spawned) == 1
        assert spawned[0].kwargs.get("stdout") == subprocess.PIPE

        msg = spawned[0].sent_payloads()[0]
        assert msg["cmd"] == "point"
        assert msg["x"] == 420.5
        assert msg["y"] == 260.25
        assert msg["interactive"] is True
        assert msg["duration"] == 0.0
        assert msg["step_id"] == "roe_metric"
        assert msg["step_index"] == 1
        assert msg["total_steps"] == 7
        assert msg["box"] == [240.0, 96.5]
        assert msg["dim_backdrop"] == MAX_DIM_BACKDROP
        assert msg["speaking"] is True
        assert msg["paused"] is False
        assert msg["explain_depth"] == 1
        assert msg["max_explain_depth"] == 2
        assert msg["explain_btn_title"] == "Aur Deep"
        assert msg["allow_dynamic_explain"] is True
        assert msg["has_prev"] is True
        assert msg["has_next"] is True
        assert msg["auto_advance_s"] == 3.5
        assert msg["show_ask"] is True
        assert msg["quiz"] == quiz

        # Negative duration in interactive mode also maps cleanly to 0.0 (stay open)
        assert overlay.point(100, 100, interactive=True, duration=-5.0) is True
        assert spawned[0].sent_payloads()[1]["duration"] == 0.0

        overlay.close()

    def test_backward_compatibility_noninteractive_clamps_duration_and_omits_v2_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        spawned: list[_FakeBidirectionalPopen] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> _FakeBidirectionalPopen:
            p = _FakeBidirectionalPopen(cmd, kwargs=kwargs)
            spawned.append(p)
            return p

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        overlay = PerlaPointerOverlay(base_dir=base)
        ok = overlay.point(
            150,
            250,
            label="Classic point",
            badge="PERLA · TEACH MODE",
            duration=0.0,
            style="teach",
            box=(math.nan, 50.0),  # invalid box ignored
        )
        assert ok is True
        msg = spawned[0].sent_payloads()[0]
        assert msg["duration"] == MIN_DURATION_S
        assert "interactive" not in msg
        assert "box" not in msg
        assert "dim_backdrop" not in msg
        assert "quiz" not in msg
        assert "step_id" not in msg
        overlay.close()


class TestUpdatePillSerialization:
    def test_update_pill_only_sends_provided_fields_and_does_not_autostart(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        spawned: list[_FakeBidirectionalPopen] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> _FakeBidirectionalPopen:
            p = _FakeBidirectionalPopen(cmd, kwargs=kwargs)
            spawned.append(p)
            return p

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        overlay = PerlaPointerOverlay(base_dir=base)
        # Before start: returns False and never spawns
        assert overlay.update_pill(label="Not started yet") is False
        assert spawned == []

        assert overlay.point(300, 300, interactive=True, duration=0.0, label="Layer 0") is True
        assert len(spawned) == 1

        # Empty update_pill returns False without writing
        assert overlay.update_pill() is False
        assert len(spawned[0].sent_payloads()) == 1

        # Partial update sends ONLY the provided fields
        ok = overlay.update_pill(
            label="Layer 1: Simple desi analogy + green flag rule.",
            speaking=False,
            paused=True,
            explain_depth=1,
            explain_btn_title="Aur Deep",
            auto_advance_s=2.5,
        )
        assert ok is True
        upd = spawned[0].sent_payloads()[-1]
        assert upd == {
            "cmd": "update_pill",
            "label": "Layer 1: Simple desi analogy + green flag rule.",
            "speaking": False,
            "paused": True,
            "explain_depth": 1,
            "explain_btn_title": "Aur Deep",
            "auto_advance_s": 2.5,
        }

        # Explicitly clearing quiz sends `"quiz": None`
        assert overlay.update_pill(quiz=None) is True
        assert spawned[0].sent_payloads()[-1] == {"cmd": "update_pill", "quiz": None}

        overlay.close()


class TestBidirectionalEventsAndState:
    def test_stdout_ndjson_actions_bounds_hover_and_callback_exception_safety(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        spawned: list[_FakeBidirectionalPopen] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> _FakeBidirectionalPopen:
            p = _FakeBidirectionalPopen(cmd, kwargs=kwargs)
            spawned.append(p)
            return p

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        received: list[dict[str, Any]] = []
        done_ev = threading.Event()

        def flaky_callback(payload: dict[str, Any]) -> None:
            received.append(payload)
            if payload.get("action") == "pause":
                raise RuntimeError("boom inside user callback")
            if payload.get("action") == "stop":
                done_ev.set()

        overlay = PerlaPointerOverlay(base_dir=base, on_event=flaky_callback)
        assert overlay.get_pill_bounds() is None
        assert overlay.is_pill_hovered() is False

        assert overlay.point(400, 300, interactive=True, duration=0.0, step_id="s2", step_index=1) is True
        proc = spawned[0]

        events_to_emit: list[dict[str, Any]] = [
            {"event": "pill_bounds", "x": 450.5, "y": 360.25, "w": 356.0, "h": 148.0},
            {"event": "pill_hover", "hovered": True},
            {"action": "explain", "depth": 1, "step_id": "s2", "step_index": 1},
            {"action": "next", "step_id": "s2", "step_index": 1},
            {"action": "prev", "step_id": "s2", "step_index": 1},
            {"action": "pause", "step_id": "s2", "step_index": 1},  # triggers RuntimeError in cb
            {"action": "resume", "step_id": "s2", "step_index": 1},
            {"action": "ask", "step_id": "s2", "step_index": 1},
            {"action": "quiz_answer", "choice_index": 2, "step_id": "s2", "step_index": 1},
            {"action": "stop", "step_id": "s2", "step_index": 1},
        ]

        # Interleave malformed JSON & non-dict lines to verify resilience
        proc.stdout.push_line("not valid json {{{")
        proc.stdout.push_line("[1, 2, 3]")
        for ev in events_to_emit:
            proc.stdout.push_json(ev)

        assert done_ev.wait(timeout=3.0), f"Timed out waiting for events; got {received}"
        assert received == events_to_emit

        # Verify thread-safe getters and defensive copy
        bounds = overlay.get_pill_bounds()
        assert bounds == {"x": 450.5, "y": 360.25, "w": 356.0, "h": 148.0}
        assert overlay.is_pill_hovered() is True
        bounds["x"] = -999.0
        assert overlay.get_pill_bounds() == {"x": 450.5, "y": 360.25, "w": 356.0, "h": 148.0}

        # Dynamic callback replacement via set_event_callback
        second_cb_events: list[dict[str, Any]] = []
        hover_off_ev = threading.Event()

        def second_cb(payload: dict[str, Any]) -> None:
            second_cb_events.append(payload)
            if payload.get("event") == "pill_hover" and payload.get("hovered") is False:
                hover_off_ev.set()

        overlay.set_event_callback(second_cb)
        proc.stdout.push_json({"event": "pill_hover", "hovered": False})
        assert hover_off_ev.wait(timeout=2.0)
        assert overlay.is_pill_hovered() is False
        assert second_cb_events == [{"event": "pill_hover", "hovered": False}]

        # Re-hover then verify hide() clears both pill_hovered and pill_bounds
        hover_on_ev = threading.Event()
        overlay.set_event_callback(lambda p: hover_on_ev.set() if p.get("hovered") is True else None)
        proc.stdout.push_json({"event": "pill_hover", "hovered": True})
        assert hover_on_ev.wait(timeout=2.0)
        assert overlay.is_pill_hovered() is True

        assert overlay.hide() is True
        assert overlay.is_pill_hovered() is False
        assert overlay.get_pill_bounds() is None

        # close() cleans up reader thread & pipes cleanly
        reader = overlay._reader_thread
        overlay.close()
        assert proc.stdin.closed is True
        assert proc.stdout.closed is True
        if reader is not None:
            assert not reader.is_alive()


@pytest.mark.ui
class TestInteractiveSwiftContracts:
    def test_swift_interactive_tutor_architecture_and_hotkey_contracts(self) -> None:
        swift_src = REPO_ROOT / "ui" / "PerlaPointer.swift"
        assert swift_src.is_file(), "Missing ui/PerlaPointer.swift"
        text = swift_src.read_text(encoding="utf-8")

        # Window B non-activating panel & first-click button contracts
        assert "class InteractiveTutorPanel: NSPanel" in text
        assert ".nonactivatingPanel" in text
        assert "override var canBecomeKey: Bool { false }" in text
        assert "override var canBecomeMain: Bool { false }" in text
        assert "class FirstClickPillButton: NSButton" in text
        assert "override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }" in text
        assert "override var mouseDownCanMoveWindow: Bool { false }" in text
        assert "makeRoundedMaskImage" in text
        assert "NSVisualEffectView" in text
        assert "NSTrackingArea" in text

        # Window A box + even-odd dimmed cutout + click-through preserved
        assert "ignoresMouseEvents = true" in text
        assert "fillPath(using: .evenOdd)" in text
        assert "dim_backdrop" in text
        assert "highlightBoxSize" in text

        # IPC commands & events
        assert '"update_pill"' in text
        assert '"pill_hover"' in text
        assert '"pill_bounds"' in text
        assert '"quiz_answer"' in text
        assert "fflush(stdout)" in text

        # Carbon global tour hotkeys: ⌥→, ⌥←, ⌥E, ⌥P, ⌥Esc (ONLY with optionKey, never bare Esc!)
        assert "RegisterEventHotKey" in text
        assert "UnregisterEventHotKey" in text
        assert "kVK_RightArrow" in text
        assert "kVK_LeftArrow" in text
        assert "kVK_ANSI_E" in text
        assert "kVK_ANSI_P" in text
        assert "kVK_Escape" in text
        assert "(5, UInt32(kVK_Escape), UInt32(optionKey))" in text

    @pytest.mark.skipif(sys.platform != "darwin", reason="macOS swiftc typecheck only on darwin")
    def test_swiftc_typecheck_zero_warnings(self) -> None:
        swiftc = shutil.which("swiftc")
        if not swiftc:
            pytest.skip("swiftc not installed")
        swift_src = REPO_ROOT / "ui" / "PerlaPointer.swift"
        res = subprocess.run(
            [swiftc, "-typecheck", str(swift_src)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert res.returncode == 0, f"swiftc -typecheck failed:\n{res.stderr}"
        assert res.stderr.strip() == "", f"Expected 0 warnings from swiftc -typecheck, got:\n{res.stderr}"

    @pytest.mark.skipif(sys.platform != "darwin", reason="macOS compiled binary smoke check")
    def test_compiled_binary_interactive_smoke_quit(self) -> None:
        binary = REPO_ROOT / "ui" / "perla-pointer"
        assert binary.is_file(), "Missing compiled ui/perla-pointer binary"
        cmds = "\n".join(
            [
                json.dumps(
                    {
                        "cmd": "point",
                        "x": 420,
                        "y": 280,
                        "badge": "ROE",
                        "label": "Return on Equity",
                        "duration": 0.0,
                        "interactive": True,
                        "step_id": "roe",
                        "step_index": 0,
                        "total_steps": 3,
                        "box": [220, 90],
                        "dim_backdrop": 0.25,
                        "speaking": True,
                        "explain_depth": 0,
                        "max_explain_depth": 2,
                        "auto_advance_s": 2.5,
                        "show_ask": True,
                    }
                ),
                json.dumps({"cmd": "update_pill", "label": "Deep layer 1", "speaking": False, "paused": True}),
                json.dumps({"cmd": "hide"}),
                json.dumps({"cmd": "quit"}),
            ]
        ) + "\n"
        res = subprocess.run(
            [str(binary)],
            input=cmds,
            text=True,
            capture_output=True,
            timeout=8,
            check=False,
        )
        assert res.returncode == 0, f"perla-pointer exited with {res.returncode}: {res.stderr}"
        # Verify any emitted stdout lines are valid NDJSON
        for line in res.stdout.splitlines():
            if line.strip():
                parsed = json.loads(line)
                assert isinstance(parsed, dict)
        time.sleep(0.01)
