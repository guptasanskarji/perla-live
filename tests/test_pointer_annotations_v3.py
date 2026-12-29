"""Tests for Perla Pointer V3 Live Annotations, Doubt Mode & Feynman Check-In Pill."""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from perla.ui.pointer import (
    ALLOWED_POINTER_STYLES,
    MAX_ANNOTATION_TEXT_CHARS,
    MAX_ANNOTATIONS,
    MAX_FEYNMAN_REMAINING_S,
    MAX_HIGHLIGHT_PHRASE_CHARS,
    MAX_OCCLUSION_DIM,
    MIN_OCCLUSION_DIM,
    VALID_STYLES,
    PerlaPointerOverlay,
    _sanitize_annotations,
    build_arg_parser,
    normalize_pointer_style,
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
    def __init__(self) -> None:
        r_fd, w_fd = os.pipe()
        self._reader = os.fdopen(r_fd, "r", encoding="utf-8", buffering=1)
        self._writer = os.fdopen(w_fd, "w", encoding="utf-8", buffering=1)
        self.closed = False

    def push_json(self, obj: dict[str, Any]) -> None:
        self._writer.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self._writer.flush()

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


class _FakePopen:
    def __init__(self, cmd: list[str], *, kwargs: dict[str, Any]) -> None:
        self.cmd = cmd
        self.kwargs = kwargs
        self.pid = 8888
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


class TestDoubtStyleValidation:
    def test_doubt_in_valid_styles_and_cli(self) -> None:
        assert "doubt" in VALID_STYLES
        assert "doubt" in ALLOWED_POINTER_STYLES
        assert normalize_pointer_style("doubt") == "doubt"
        assert normalize_pointer_style("  DOUBT  ") == "doubt"
        assert normalize_pointer_style("invalid_style") == "teach"

        parser = build_arg_parser()
        args = parser.parse_args(["--x", "100", "--y", "200", "--style", "doubt", "--no-wait"])
        assert args.style == "doubt"

    def test_doubt_style_and_doubt_mode_serialization(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        spawned: list[_FakePopen] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> _FakePopen:
            p = _FakePopen(cmd, kwargs=kwargs)
            spawned.append(p)
            return p

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        overlay = PerlaPointerOverlay(base_dir=base)
        ok = overlay.point(
            520,
            340,
            label="What happens if Debt/Equity spikes?",
            badge="ROE",
            duration=0.0,
            style="doubt",
            interactive=True,
            doubt_mode=True,
        )
        assert ok is True
        msg = spawned[0].sent_payloads()[0]
        assert msg["style"] == "doubt"
        assert msg["doubt_mode"] is True

        assert overlay.update_pill(doubt_mode=False, style="teach") is True
        upd = spawned[0].sent_payloads()[-1]
        assert upd == {"cmd": "update_pill", "style": "teach", "doubt_mode": False}
        overlay.close()


class TestSanitizeAnnotations:
    def test_all_four_annotation_types_valid(self) -> None:
        raw = [
            {
                "type": "connector",
                "from": [120.123, 240.5],
                "to": [460.75, 310.25],
                "label": "Leverage Trap!\n\t",
                "color": "AMBER",
                "animated": True,
            },
            {
                "type": "badge_pin",
                "x": 300,
                "y": 180,
                "number": 2,
                "text": "Check Cash Flow",
                "color": "cyan",
            },
            {
                "type": "stamp",
                "x": 540,
                "y": 220,
                "kind": "green_flag",
                "text": "Moat ✓",
            },
            {
                "type": "occlusion",
                "x": 620,
                "y": 390,
                "w": 120,
                "h": 34,
                "prompt": "Predict? (10s)",
                "revealed": False,
                "countdown_s": 10.0,
            },
        ]
        clean = _sanitize_annotations(raw)
        assert len(clean) == 4
        assert clean[0] == {
            "type": "connector",
            "from": [120.12, 240.5],
            "to": [460.75, 310.25],
            "label": "Leverage Trap!",
            "color": "amber",
            "animated": True,
        }
        assert clean[1] == {
            "type": "badge_pin",
            "x": 300.0,
            "y": 180.0,
            "number": 2,
            "text": "Check Cash Flow",
            "color": "cyan",
        }
        assert clean[2] == {
            "type": "stamp",
            "x": 540.0,
            "y": 220.0,
            "kind": "green_flag",
            "text": "Moat ✓",
        }
        assert clean[3] == {
            "type": "occlusion",
            "x": 620.0,
            "y": 390.0,
            "w": 120.0,
            "h": 34.0,
            "prompt": "Predict? (10s)",
            "revealed": False,
            "countdown_s": 10.0,
        }

    def test_rejects_nan_inf_unknown_types_and_clamps_values(self) -> None:
        raw: list[Any] = [
            "not-a-dict",
            {"type": "unknown_widget", "x": 100, "y": 100},
            {"type": "connector", "from": [math.nan, 10], "to": [20, 30]},
            {"type": "connector", "from": [10, 20], "to": [math.inf, 30]},
            {"type": "connector", "from": [10], "to": [20, 30]},
            {"type": "badge_pin", "x": True, "y": 200, "number": 1},
            {"type": "stamp", "x": 100, "y": -math.inf, "kind": "red_flag"},
            {"type": "occlusion", "x": 100, "y": 100, "w": 0, "h": 40},
            {"type": "occlusion", "x": 100, "y": 100, "w": math.nan, "h": 40},
            {"type": "occlusion", "x": 100, "y": 100, "w": True, "h": 40},
            # Valid with out-of-range values that should be clamped/sanitized
            {
                "type": "occlusion",
                "x": 200,
                "y": 300,
                "w": 4.0,
                "h": 9999.0,
                "prompt": "X" * 200 + "\x00\x07",
                "revealed": True,
                "countdown_s": 999.0,
            },
            {
                "type": "badge_pin",
                "x": 150,
                "y": 250,
                "number": 999,
                "text": "P" * 150,
                "color": "neon_purple",
            },
            {
                "type": "stamp",
                "x": 400,
                "y": 500,
                "kind": "bogus_kind",
                "text": "Watch out",
            },
        ]
        clean = _sanitize_annotations(raw)
        assert len(clean) == 3

        occ = clean[0]
        assert occ["type"] == "occlusion"
        assert occ["w"] == MIN_OCCLUSION_DIM
        assert occ["h"] == MAX_OCCLUSION_DIM
        assert len(occ["prompt"]) == MAX_ANNOTATION_TEXT_CHARS
        assert occ["revealed"] is True
        assert occ["countdown_s"] == 120.0

        pin = clean[1]
        assert pin["number"] == 99
        assert pin["color"] == "cyan"
        assert len(pin["text"]) == MAX_ANNOTATION_TEXT_CHARS

        stamp = clean[2]
        assert stamp["kind"] == "warning"

    def test_caps_at_sixteen_annotations(self) -> None:
        many = [{"type": "badge_pin", "x": i * 20, "y": 100, "number": i + 1} for i in range(25)]
        clean = _sanitize_annotations(many)
        assert len(clean) == MAX_ANNOTATIONS == 16
        assert [c["number"] for c in clean] == list(range(1, 17))
        assert _sanitize_annotations(None) == []
        assert _sanitize_annotations("invalid") == []


class TestV3CommandsAndBackwardCompatibility:
    def test_update_annotations_and_feynman_pill_updates_and_event(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        spawned: list[_FakePopen] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> _FakePopen:
            p = _FakePopen(cmd, kwargs=kwargs)
            spawned.append(p)
            return p

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        events: list[dict[str, Any]] = []
        done_ev = threading.Event()

        def on_ev(ev: dict[str, Any]) -> None:
            events.append(ev)
            if ev.get("action") == "feynman_done":
                done_ev.set()

        overlay = PerlaPointerOverlay(base_dir=base, on_event=on_ev)

        # update_annotations does not auto-start before point()
        assert overlay.update_annotations([{"type": "stamp", "x": 100, "y": 100, "kind": "red_flag"}]) is False
        assert spawned == []

        ann = [
            {
                "type": "connector",
                "from": [200, 300],
                "to": [450, 320],
                "label": "Leverage Trap!",
                "color": "amber",
                "animated": True,
            },
            {
                "type": "occlusion",
                "x": 450,
                "y": 320,
                "w": 110,
                "h": 34,
                "prompt": "Predict? (10s)",
                "revealed": False,
                "countdown_s": 10.0,
            },
        ]
        assert (
            overlay.point(
                450,
                320,
                label="Explain ROE vs ROCE in your own words.",
                badge="FEYNMAN CHECK-IN",
                duration=0.0,
                interactive=True,
                step_id="feynman_1",
                step_index=3,
                total_steps=6,
                annotations=ann,
                feynman_mode=True,
                feynman_remaining_s=25.0,
                audio_level=0.42,
                highlight_phrase="ROE vs ROCE",
            )
            is True
        )
        point_msg = spawned[0].sent_payloads()[0]
        assert point_msg["annotations"] == _sanitize_annotations(ann)
        assert point_msg["feynman_mode"] is True
        assert point_msg["feynman_remaining_s"] == 25.0
        assert point_msg["audio_level"] == 0.42
        assert point_msg["highlight_phrase"] == "ROE vs ROCE"

        # Update pill live with clamped audio_level, countdown, doubt_mode, highlight_phrase
        assert (
            overlay.update_pill(
                feynman_mode=True,
                feynman_remaining_s=999.0,
                audio_level=1.8,
                doubt_mode=True,
                highlight_phrase="H" * 200,
            )
            is True
        )
        upd_pill = spawned[0].sent_payloads()[-1]
        assert upd_pill["cmd"] == "update_pill"
        assert upd_pill["feynman_mode"] is True
        assert upd_pill["feynman_remaining_s"] == MAX_FEYNMAN_REMAINING_S
        assert upd_pill["audio_level"] == 1.0
        assert upd_pill["doubt_mode"] is True
        assert len(upd_pill["highlight_phrase"]) == MAX_HIGHLIGHT_PHRASE_CHARS

        # Update annotations independently (e.g. reveal occlusion)
        revealed_ann = [{**ann[1], "revealed": True}, {"type": "invalid", "x": 1, "y": 1}]
        assert overlay.update_annotations(revealed_ann) is True
        upd_ann = spawned[0].sent_payloads()[-1]
        assert upd_ann == {
            "cmd": "update_annotations",
            "annotations": [
                {
                    "type": "occlusion",
                    "x": 450.0,
                    "y": 320.0,
                    "w": 110.0,
                    "h": 34.0,
                    "prompt": "Predict? (10s)",
                    "revealed": True,
                    "countdown_s": 10.0,
                }
            ],
        }

        # Clearing annotations via update_annotations([]) sends empty list cleanly
        assert overlay.update_annotations([]) is True
        assert spawned[0].sent_payloads()[-1] == {"cmd": "update_annotations", "annotations": []}

        # Verify feynman_done stdout action is routed cleanly to callback
        spawned[0].stdout.push_json({"action": "feynman_done", "step_id": "feynman_1", "step_index": 3})
        assert done_ev.wait(timeout=2.0)
        assert events[-1] == {"action": "feynman_done", "step_id": "feynman_1", "step_index": 3}

        overlay.close()

    def test_backward_compatibility_v1_v2_payloads_omit_v3_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = _make_fake_binary_dir(tmp_path)
        monkeypatch.setattr(sys, "platform", "darwin")
        spawned: list[_FakePopen] = []

        def fake_popen(cmd: list[str], **kwargs: Any) -> _FakePopen:
            p = _FakePopen(cmd, kwargs=kwargs)
            spawned.append(p)
            return p

        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        overlay = PerlaPointerOverlay(base_dir=base)
        assert overlay.point(120, 220, label="V1 point", badge="TEACH") is True
        v1 = spawned[0].sent_payloads()[0]
        for v3_key in (
            "annotations",
            "doubt_mode",
            "feynman_mode",
            "feynman_remaining_s",
            "audio_level",
            "highlight_phrase",
        ):
            assert v3_key not in v1

        assert (
            overlay.point(
                320,
                280,
                label="V2 interactive",
                interactive=True,
                duration=0.0,
                step_id="s1",
            )
            is True
        )
        v2 = spawned[0].sent_payloads()[1]
        for v3_key in (
            "annotations",
            "doubt_mode",
            "feynman_mode",
            "feynman_remaining_s",
            "audio_level",
            "highlight_phrase",
        ):
            assert v3_key not in v2

        assert overlay.update_pill(label="V2 update", paused=True) is True
        v2_upd = spawned[0].sent_payloads()[2]
        assert v2_upd == {"cmd": "update_pill", "label": "V2 update", "paused": True}
        overlay.close()


@pytest.mark.ui
class TestPointerV3SwiftContracts:
    def test_swift_v3_annotations_doubt_and_feynman_contracts(self) -> None:
        swift_src = REPO_ROOT / "ui" / "PerlaPointer.swift"
        assert swift_src.is_file(), "Missing ui/PerlaPointer.swift"
        text = swift_src.read_text(encoding="utf-8")

        # Doubt style & header indicator + Resume button
        assert 'case doubt = "doubt"' in text
        assert "DOUBT MODE · LISTENING" in text
        assert "▶ Resume" in text

        # 4 live annotation types + update_annotations command + marching dash + occlusion fade
        assert '"connector"' in text
        assert '"badge_pin"' in text
        assert '"stamp"' in text
        assert '"occlusion"' in text
        assert '"update_annotations"' in text
        assert "setLineDash" in text
        assert "addQuadCurve" in text
        assert "veilAlpha" in text

        # Voice Feynman Check-In Mode & active-beat highlight phrase
        assert "feynman_mode" in text
        assert "feynman_remaining_s" in text
        assert "audio_level" in text
        assert "highlight_phrase" in text
        assert '"feynman_done"' in text
        assert "🎙 Explain Back" in text
        assert "Done Speaking ✓" in text

    @pytest.mark.skipif(sys.platform != "darwin", reason="macOS swiftc typecheck only on darwin")
    def test_swiftc_typecheck_zero_warnings_v3(self) -> None:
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
    def test_compiled_binary_v3_annotations_feynman_doubt_smoke(self) -> None:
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
                        "label": "High ROE with low Debt/Equity is a green flag.",
                        "highlight_phrase": "High ROE",
                        "duration": 0.0,
                        "style": "doubt",
                        "interactive": True,
                        "doubt_mode": True,
                        "feynman_mode": True,
                        "feynman_remaining_s": 25.0,
                        "audio_level": 0.65,
                        "step_id": "roe_v3",
                        "step_index": 1,
                        "total_steps": 4,
                        "annotations": [
                            {
                                "type": "connector",
                                "from": [200, 220],
                                "to": [420, 280],
                                "label": "Leverage Trap!",
                                "color": "amber",
                                "animated": True,
                            },
                            {
                                "type": "badge_pin",
                                "x": 200,
                                "y": 220,
                                "number": 1,
                                "text": "Check Cash Flow",
                                "color": "cyan",
                            },
                            {
                                "type": "stamp",
                                "x": 520,
                                "y": 240,
                                "kind": "green_flag",
                                "text": "Moat ✓",
                            },
                            {
                                "type": "occlusion",
                                "x": 420,
                                "y": 280,
                                "w": 120,
                                "h": 34,
                                "prompt": "Predict? (10s)",
                                "revealed": False,
                                "countdown_s": 10.0,
                            },
                        ],
                    }
                ),
                json.dumps(
                    {
                        "cmd": "update_annotations",
                        "annotations": [
                            {
                                "type": "occlusion",
                                "x": 420,
                                "y": 280,
                                "w": 120,
                                "h": 34,
                                "prompt": "Predict? (10s)",
                                "revealed": True,
                                "countdown_s": 0.0,
                            },
                            {
                                "type": "stamp",
                                "x": 520,
                                "y": 240,
                                "kind": "red_flag",
                                "text": "Debt Spike",
                            },
                        ],
                    }
                ),
                json.dumps(
                    {
                        "cmd": "update_pill",
                        "doubt_mode": False,
                        "style": "teach",
                        "feynman_mode": True,
                        "feynman_remaining_s": 18.0,
                        "audio_level": 0.85,
                        "highlight_phrase": "low Debt/Equity",
                    }
                ),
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
        for line in res.stdout.splitlines():
            if line.strip():
                parsed = json.loads(line)
                assert isinstance(parsed, dict)
