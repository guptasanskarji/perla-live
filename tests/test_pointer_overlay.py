"""Tests for Perla Visual Teaching Spotlight & Pilot Pointer overlay, CLI, and Brain tool."""

from __future__ import annotations

import atexit
import gc
import io
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from perla.brain.tools import BrainToolRegistry
from perla.memory.store import PersonalMemoryManager
from perla.ui import PerlaHUD, PerlaPointerOverlay, resolve_ui_asset
from perla.ui.pointer import (
    COORD_MAX,
    COORD_MIN,
    DEFAULT_DURATION_S,
    DEFAULT_GLIDE_S,
    MAX_BADGE_CHARS,
    MAX_DURATION_S,
    MAX_GLIDE_S,
    MAX_LABEL_CHARS,
    MAX_TOUR_STEPS,
    MIN_DURATION_S,
    MIN_GLIDE_S,
    build_arg_parser,
)
from perla.ui.pointer import main as pointer_cli_main
from perla.utils.notes_timers import NotesAndTimersManager

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakePipe(io.StringIO):
    """In-memory stdin pipe that can optionally simulate BrokenPipeError on write."""

    def __init__(self, *, fail_write: bool = False) -> None:
        super().__init__()
        self.fail_write = fail_write
        self.flushed = 0
        self.chunks: list[str] = []

    def write(self, s: str) -> int:
        if self.fail_write:
            raise BrokenPipeError("broken pipe")
        self.chunks.append(s)
        return super().write(s)

    def flush(self) -> None:
        self.flushed += 1
        super().flush()

    def captured_text(self) -> str:
        return "".join(self.chunks)


class _FakePopen:
    """Cross-platform mock subprocess.Popen capturing JSONL commands written to stdin."""

    def __init__(self, cmd: list[str], *, fail_write: bool = False, pid: int = 4242) -> None:
        self.cmd = cmd
        self.pid = pid
        self.stdin = _FakePipe(fail_write=fail_write)
        self.stdout = None
        self.stderr = None
        self._returncode: int | None = None
        self.terminated = False
        self.killed = False
        self.wait_calls = 0

    def poll(self) -> int | None:
        return self._returncode

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        if self._returncode is None:
            self._returncode = 0
        return self._returncode

    def terminate(self) -> None:
        self.terminated = True
        self._returncode = -15

    def kill(self) -> None:
        self.killed = True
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


class TestExports:
    def test_ui_package_exports(self) -> None:
        assert PerlaPointerOverlay is not None
        assert PerlaHUD is not None
        assert callable(resolve_ui_asset)


class TestValidationAndSanitization:
    def test_rejects_nan_inf_bool_and_non_numeric_without_spawning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        popen_mock = MagicMock()
        monkeypatch.setattr(subprocess, "Popen", popen_mock)

        overlay = PerlaPointerOverlay(base_dir=base)
        bad_pairs: list[tuple[Any, Any]] = [
            (math.nan, 100),
            (100, math.nan),
            (math.inf, 100),
            (100, -math.inf),
            (True, 100),
            (100, False),
            ("not-a-num", 100),
            (None, 200),
        ]
        for bx, by in bad_pairs:
            assert overlay.point(bx, by, label="test") is False

        popen_mock.assert_not_called()

    def test_clamps_coords_duration_glide_and_normalizes_style_and_text(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        spawned: list[_FakePopen] = []

        def fake_popen(cmd: list[str], **_kwargs: Any) -> _FakePopen:
            p = _FakePopen(cmd)
            spawned.append(p)
            return p

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        overlay = PerlaPointerOverlay(base_dir=base)
        # Extreme coords, out-of-range duration/glide, bad style, control chars & overlong text
        ok = overlay.point(
            999999.0,
            -999999.0,
            badge="PERLA\x00\x07\nTEACH\t" + "B" * 100,
            label="Click\r\nhere\x1b[31m\x7f " + "L" * 250,
            duration=999.0,
            glide=0.001,
            style="malicious\n{\"cmd\":\"quit\"}",
        )
        assert ok is True
        assert len(spawned) == 1
        sent = spawned[0].sent_payloads()
        assert len(sent) == 1
        msg = sent[0]
        assert msg["cmd"] == "point"
        assert msg["x"] == COORD_MAX
        assert msg["y"] == COORD_MIN
        assert msg["duration"] == MAX_DURATION_S
        assert msg["glide"] == MIN_GLIDE_S
        assert msg["style"] == "teach"
        assert len(msg["badge"]) <= MAX_BADGE_CHARS
        assert len(msg["label"]) <= MAX_LABEL_CHARS
        for ch in ("\n", "\r", "\t", "\x00", "\x07", "\x1b", "\x7f"):
            assert ch not in msg["badge"]
            assert ch not in msg["label"]

        # Test lower clamp on duration, upper clamp on glide, valid pilot/spotlight styles, negative monitor coords
        ok2 = overlay.point(
            -1200.5,
            -320.25,
            duration=0.01,
            glide=10.0,
            style="  PILOT ",
        )
        assert ok2 is True
        # Non-finite / bool duration & glide fall back to defaults
        ok3 = overlay.point(
            120,
            240,
            duration=math.nan,
            glide=True,  # type: ignore[arg-type]
            style="Spotlight",
        )
        assert ok3 is True

        # Reuses existing single subprocess
        assert len(spawned) == 1
        all_msgs = spawned[0].sent_payloads()
        assert all_msgs[1]["x"] == -1200.5
        assert all_msgs[1]["y"] == -320.25
        assert all_msgs[1]["duration"] == MIN_DURATION_S
        assert all_msgs[1]["glide"] == MAX_GLIDE_S
        assert all_msgs[1]["style"] == "pilot"

        assert all_msgs[2]["duration"] == DEFAULT_DURATION_S
        assert all_msgs[2]["glide"] == DEFAULT_GLIDE_S
        assert all_msgs[2]["style"] == "spotlight"
        overlay.stop()


class TestLifecycleAndRecovery:
    def test_lazy_spawn_hide_and_stop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        spawned: list[_FakePopen] = []

        def fake_popen(cmd: list[str], **_kwargs: Any) -> _FakePopen:
            p = _FakePopen(cmd)
            spawned.append(p)
            return p

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        overlay = PerlaPointerOverlay(base_dir=base)
        assert overlay.is_available() is True
        assert spawned == []

        # hide() before any point() does NOT spawn subprocess
        assert overlay.hide() is False
        assert spawned == []

        # First point() lazily spawns
        assert overlay.point(52, 460, label="Click the Key icon", badge="PERLA · TEACH MODE") is True
        assert len(spawned) == 1

        # hide() sends hide command without respawning
        assert overlay.hide() is True
        assert len(spawned) == 1
        cmds = [m["cmd"] for m in spawned[0].sent_payloads()]
        assert cmds == ["point", "hide"]

        # stop() sends quit, closes stdin, waits cleanly, and is idempotent
        overlay.stop()
        assert spawned[0].stdin.closed is True
        assert spawned[0].sent_payloads()[-1] == {"cmd": "quit"}
        assert spawned[0].wait_calls >= 1
        assert overlay._proc is None
        overlay.stop()  # idempotent

    def test_tour_payload_and_step_cap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        spawned: list[_FakePopen] = []

        def fake_popen(cmd: list[str], **_kwargs: Any) -> _FakePopen:
            p = _FakePopen(cmd)
            spawned.append(p)
            return p

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        overlay = PerlaPointerOverlay(base_dir=base)
        # Empty / invalid tours rejected without spawning
        assert overlay.tour([]) is False
        assert overlay.tour([{"x": math.nan, "y": 100}]) is False
        assert spawned == []

        # 16 steps capped to MAX_TOUR_STEPS (12)
        many_steps = [
            {
                "x": 100 + i * 20,
                "y": 200 + i * 10,
                "label": f"Step {i + 1}\nline2",
                "badge": f"STEP {i + 1}",
                "duration": 0.05 if i == 0 else 50.0,
                "style": "pilot" if i == 1 else "teach",
            }
            for i in range(16)
        ]
        assert overlay.tour(many_steps, style="teach") is True
        assert len(spawned) == 1
        msg = spawned[0].sent_payloads()[0]
        assert msg["cmd"] == "tour"
        assert msg["style"] == "teach"
        assert len(msg["steps"]) == MAX_TOUR_STEPS
        assert msg["steps"][0]["duration"] == MIN_DURATION_S
        assert msg["steps"][0]["label"] == "Step 1 line2"
        assert msg["steps"][1]["duration"] == MAX_DURATION_S
        assert msg["steps"][1]["style"] == "pilot"
        overlay.stop()

    def test_broken_pipe_recovery_respawns_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        spawned: list[_FakePopen] = []

        def fake_popen(cmd: list[str], **_kwargs: Any) -> _FakePopen:
            # First process simulates broken pipe on write; second succeeds
            fail_first = len(spawned) == 0
            p = _FakePopen(cmd, fail_write=fail_first, pid=1000 + len(spawned))
            spawned.append(p)
            return p

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        overlay = PerlaPointerOverlay(base_dir=base)
        assert overlay.point(300, 400, label="Recovered!") is True
        assert len(spawned) == 2
        assert spawned[0].stdin.closed is True
        assert spawned[1].sent_payloads()[0]["label"] == "Recovered!"
        overlay.stop()


class TestCrossPlatformFallback:
    @pytest.mark.parametrize("platform_name", ["linux", "win32"])
    def test_non_macos_returns_false_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform_name: str
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", platform_name)
        popen_mock = MagicMock()
        monkeypatch.setattr(subprocess, "Popen", popen_mock)

        overlay = PerlaPointerOverlay(base_dir=base)
        assert overlay.is_available() is False
        assert overlay.point(100, 200, label="hello") is False
        assert overlay.tour([{"x": 100, "y": 200, "label": "step"}]) is False
        assert overlay.hide() is False
        overlay.stop()
        popen_mock.assert_not_called()

    def test_missing_binary_on_macos_returns_false_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr("perla.ui.pointer.resolve_ui_asset", lambda *_a, **_k: None)
        popen_mock = MagicMock()
        monkeypatch.setattr(subprocess, "Popen", popen_mock)

        overlay = PerlaPointerOverlay(base_dir=tmp_path)
        assert overlay.is_available() is False
        assert overlay.point(50, 50, label="missing") is False
        assert overlay.tour([{"x": 50, "y": 50}]) is False
        popen_mock.assert_not_called()


class TestBrainToolIntegration:
    def _make_registry(
        self,
        tmp_path: Path,
        *,
        pointer_overlay: Any = None,
        allowed_tools: frozenset[str] | None = None,
    ) -> BrainToolRegistry:
        mem = PersonalMemoryManager(tmp_path / "memory")
        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        )
        return BrainToolRegistry(
            memory=mem,
            notes_timers=nt,
            pointer_overlay=pointer_overlay,
            allowed_tools=allowed_tools,
        )

    def test_point_on_screen_schema_and_execution(self, tmp_path: Path) -> None:
        mock_overlay = MagicMock()
        mock_overlay.point.return_value = True
        mock_overlay.tour.return_value = True

        reg = self._make_registry(tmp_path, pointer_overlay=mock_overlay)
        schemas = reg.schemas()
        by_name = {s["function"]["name"]: s["function"] for s in schemas}
        assert "point_on_screen" in by_name
        props = by_name["point_on_screen"]["parameters"]["properties"]
        for expected_key in ("x", "y", "label", "badge", "duration", "style", "glide", "steps"):
            assert expected_key in props

        # Single-point call
        out = reg.execute(
            "point_on_screen",
            {
                "x": 52,
                "y": 460,
                "label": "Click the Key icon",
                "badge": "PERLA · TEACH MODE",
                "duration": 5.0,
                "style": "teach",
            },
        )
        assert "52" in out and "460" in out
        mock_overlay.point.assert_called_once_with(
            52,
            460,
            label="Click the Key icon",
            badge="PERLA · TEACH MODE",
            duration=5.0,
            style="teach",
            glide=0.65,
        )

        # Multi-step tour call
        steps = [
            {"x": 52, "y": 460, "label": "Step 1"},
            {"x": 380, "y": 238, "label": "Step 2"},
        ]
        out_tour = reg.execute("point_on_screen", {"steps": steps, "style": "pilot"})
        assert "2 step" in out_tour
        mock_overlay.tour.assert_called_once_with(steps, style="pilot")

        # Missing coords & unavailable fallback
        out_missing = reg.execute("point_on_screen", {})
        assert "coordinates" in out_missing.lower()

        mock_overlay.point.return_value = False
        out_unavail = reg.execute("point_on_screen", {"x": 10, "y": 20})
        assert "could not be displayed" in out_unavail.lower()

        # close() stops pointer overlay cleanly
        reg.close()
        mock_overlay.stop.assert_called_once()

    def test_point_on_screen_empty_steps_fallthrough_style_and_valid_count(
        self, tmp_path: Path
    ) -> None:
        mock_overlay = MagicMock()
        mock_overlay.point.return_value = True
        mock_overlay.tour.return_value = True
        reg = self._make_registry(tmp_path, pointer_overlay=mock_overlay)

        # Empty steps=[] with x & y falls through cleanly to single-point mode
        out = reg.execute(
            "point_on_screen",
            {"x": 52, "y": 460, "label": "Click", "steps": [], "style": "unknown_theme"},
        )
        assert "52" in out and "460" in out
        assert "style=teach" in out
        mock_overlay.point.assert_called_once_with(
            52,
            460,
            label="Click",
            badge="",
            duration=4.5,
            style="teach",
            glide=0.65,
        )
        mock_overlay.tour.assert_not_called()

        # Empty steps=[] without x & y is rejected cleanly
        out_empty = reg.execute("point_on_screen", {"steps": []})
        assert "invalid steps" in out_empty.lower()

        # Partially invalid steps reports actual valid normalized step count & normalized style
        mixed_steps = [
            {"x": 52, "y": 460, "label": "Valid 1"},
            {"x": math.nan, "y": 100, "label": "Invalid"},
            {"x": 380, "y": 238, "label": "Valid 2"},
        ]
        out_mixed = reg.execute(
            "point_on_screen",
            {"steps": mixed_steps, "style": "bogus_style"},
        )
        assert "2 step(s)" in out_mixed
        assert "style=teach" in out_mixed
        mock_overlay.tour.assert_called_once_with(mixed_steps, style="teach")

    def test_remote_allowed_tools_filters_point_on_screen(self, tmp_path: Path) -> None:
        reg_remote = self._make_registry(
            tmp_path,
            allowed_tools=frozenset({"recall_memory", "list_todos"}),
        )
        names = {s["function"]["name"] for s in reg_remote.schemas()}
        assert "point_on_screen" not in names
        blocked = reg_remote.execute("point_on_screen", {"x": 10, "y": 20})
        assert "disabled" in blocked.lower()


class TestPointerCLI:
    def test_arg_parser_defaults_and_options(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--x", "52",
                "--y", "460",
                "--label", "Click here",
                "--badge", "PERLA · TEACH",
                "--duration", "3.5",
                "--glide", "0.5",
                "--style", "pilot",
                "--no-wait",
            ]
        )
        assert args.x == 52.0
        assert args.y == 460.0
        assert args.label == "Click here"
        assert args.badge == "PERLA · TEACH"
        assert args.duration == 3.5
        assert args.glide == 0.5
        assert args.style == "pilot"
        assert args.no_wait is True

    def test_cli_single_point_and_tour_json_dispatch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        spawned: list[_FakePopen] = []

        def fake_popen(cmd: list[str], **_kwargs: Any) -> _FakePopen:
            p = _FakePopen(cmd)
            spawned.append(p)
            return p

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        rc = pointer_cli_main(
            [
                "--base-dir", str(base),
                "--x", "52",
                "--y", "460",
                "--label", "Click here",
                "--duration", "4.0",
                "--no-wait",
            ]
        )
        assert rc == 0
        assert len(spawned) == 1
        assert spawned[0].cmd[-1] == "--oneshot"
        payloads_point = spawned[0].sent_payloads()
        assert [m["cmd"] for m in payloads_point] == ["point"]
        assert payloads_point[0]["x"] == 52.0
        assert spawned[0].stdin.closed is True
        assert spawned[0].terminated is False
        assert spawned[0].killed is False
        assert spawned[0].wait_calls == 0

        tour_json = json.dumps([
            {"x": 52, "y": 460, "label": "One"},
            {"x": 380, "y": 238, "label": "Two"},
        ])
        rc_tour = pointer_cli_main(
            [
                "--base-dir", str(base),
                "--tour-json", tour_json,
                "--no-wait",
            ]
        )
        assert rc_tour == 0
        assert len(spawned) == 2
        assert spawned[1].cmd[-1] == "--oneshot"
        payloads_tour = spawned[1].sent_payloads()
        assert [m["cmd"] for m in payloads_tour] == ["tour"]
        assert len(payloads_tour[0]["steps"]) == 2
        assert spawned[1].stdin.closed is True
        assert spawned[1].terminated is False
        assert spawned[1].killed is False
        assert spawned[1].wait_calls == 0

    def test_atexit_and_gc_cleanup_respects_detached_oneshot(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        spawned: list[_FakePopen] = []
        atexit_hooks: list[Any] = []

        def fake_popen(cmd: list[str], **_kwargs: Any) -> _FakePopen:
            p = _FakePopen(cmd)
            spawned.append(p)
            return p

        monkeypatch.setattr(subprocess, "Popen", fake_popen)
        monkeypatch.setattr(atexit, "register", atexit_hooks.append)

        # Persistent overlay registers atexit once and cleans up via GC finalizer if forgotten
        overlay: PerlaPointerOverlay | None = PerlaPointerOverlay(base_dir=base)
        assert overlay.point(100, 200, label="Leaked test") is True
        assert overlay.point(120, 220, label="Second point") is True
        assert len(atexit_hooks) == 1
        assert spawned[0].cmd[-1] != "--oneshot"

        # Drop reference & trigger GC -> weakref.finalize should send quit & close stdin
        overlay = None
        gc.collect()
        assert spawned[0].stdin.closed is True
        assert spawned[0].sent_payloads()[-1] == {"cmd": "quit"}

        # Detached oneshot overlay must NOT send quit or kill on atexit / GC
        oneshot: PerlaPointerOverlay | None = PerlaPointerOverlay(base_dir=base, oneshot=True)
        assert oneshot.point(50, 60, label="Fire and forget") is True
        assert spawned[1].cmd[-1] == "--oneshot"
        oneshot.detach()
        assert len(atexit_hooks) == 2
        atexit_hooks[1]()
        oneshot = None
        gc.collect()
        assert [m["cmd"] for m in spawned[1].sent_payloads()] == ["point"]
        assert spawned[1].terminated is False
        assert spawned[1].killed is False

    def test_cli_validation_errors(self) -> None:
        # Invalid JSON in --tour-json
        assert pointer_cli_main(["--tour-json", "{bad-json", "--no-wait"]) == 2
        # Empty list in --tour-json
        assert pointer_cli_main(["--tour-json", "[]", "--no-wait"]) == 2
        # Missing --x/--y and --tour-json triggers argparse exit code 2
        with pytest.raises(SystemExit) as exc_info:
            pointer_cli_main(["--no-wait"])
        assert exc_info.value.code == 2


class TestSwiftOverlayContracts:
    def test_swift_source_safety_and_features(self) -> None:
        swift_src = REPO_ROOT / "ui" / "PerlaPointer.swift"
        assert swift_src.is_file(), "Missing ui/PerlaPointer.swift"
        text = swift_src.read_text(encoding="utf-8")
        assert "ignoresMouseEvents = true" in text
        assert ".statusBar" in text
        assert ".canJoinAllSpaces" in text
        assert ".fullScreenAuxiliary" in text
        assert ".ignoresCycle" in text
        assert "NSScreen.main!" not in text
        assert "NSScreen.screens[0]" not in text
        assert "stopAnimationTimer()" in text
        assert "NSApp.terminate(nil)" in text
        assert "--oneshot" in text
        assert "exitAfterHide" in text

    def test_packaging_and_ci_parity(self) -> None:
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        install_sh = (REPO_ROOT / "install.sh").read_text(encoding="utf-8")
        ci_yml = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        assert "ui/PerlaPointer.swift" in pyproject
        assert "ui/PerlaPointer.swift" in install_sh
        assert "ui/PerlaPointer.swift" in ci_yml

    @pytest.mark.skipif(sys.platform != "darwin", reason="macOS native binary smoke check")
    def test_compiled_binary_present_up_to_date_and_exits_on_eof(self) -> None:
        swift_src = REPO_ROOT / "ui" / "PerlaPointer.swift"
        binary = REPO_ROOT / "ui" / "perla-pointer"
        assert binary.is_file(), "Missing compiled ui/perla-pointer binary"
        assert binary.stat().st_mtime >= swift_src.stat().st_mtime, (
            "ui/perla-pointer is older than ui/PerlaPointer.swift — recompile with swiftc!"
        )
        proc = subprocess.run(
            [str(binary)],
            input='{"cmd":"quit"}\n',
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )
        assert proc.returncode == 0
        proc_oneshot = subprocess.run(
            [str(binary), "--oneshot"],
            input="",
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )
        assert proc_oneshot.returncode == 0
