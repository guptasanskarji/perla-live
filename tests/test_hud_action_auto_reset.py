"""Regression tests for HUD transient `action` (⚡) state auto-resetting to `idle`."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from perla.live_pty import PerlaLivePTY


class _RecordingHUD:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls: list[dict[str, object]] = []

    def update(self, **kwargs: object) -> None:
        with self.lock:
            self.calls.append(dict(kwargs))

    def snapshot(self) -> list[dict[str, object]]:
        with self.lock:
            return list(self.calls)


def _make_stub_app(reset_sec: float = 0.05) -> tuple[PerlaLivePTY, _RecordingHUD]:
    app = PerlaLivePTY.__new__(PerlaLivePTY)
    hud = _RecordingHUD()
    app.hud = hud  # type: ignore[assignment]
    app.backend = "agy"
    app.config = SimpleNamespace(wake=SimpleNamespace(phrase="hey perla"))  # type: ignore[assignment]
    app._stop_event = threading.Event()
    app._muted_event = threading.Event()
    app._speaking_event = threading.Event()
    app._follow_up_event = threading.Event()
    app._hud_reset_lock = threading.Lock()
    app._hud_reset_timer = None
    app._hud_state_gen = 0
    app._hud_action_reset_sec = reset_sec
    return app, hud


def _wait_for(predicate, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_action_state_auto_resets_to_idle() -> None:
    app, hud = _make_stub_app(reset_sec=0.04)
    try:
        app._hud("action", "Perla · Didn't catch that", "Dobara bol do...")
        assert hud.snapshot()[-1]["state"] == "action"

        assert _wait_for(lambda: len(hud.snapshot()) >= 2), "HUD did not auto-reset to idle"
        last = hud.snapshot()[-1]
        assert last["state"] == "idle"
        assert last["title"] == "Perla · Ready"
        assert "Hey Perla" in str(last["subtitle"])
    finally:
        app._cancel_hud_reset_timer()


def test_newer_hud_state_cancels_pending_action_reset() -> None:
    app, hud = _make_stub_app(reset_sec=0.06)
    try:
        app._hud("action", "Perla · Didn't catch that", "Dobara bol do...")
        time.sleep(0.015)
        app._hud("listening", "Perla · Listening", "Speak now...")
        time.sleep(0.10)

        states = [c["state"] for c in hud.snapshot()]
        assert states == ["action", "listening"]
    finally:
        app._cancel_hud_reset_timer()


def test_action_reset_skips_when_muted_speaking_or_stopped() -> None:
    for event_attr in ("_muted_event", "_speaking_event", "_follow_up_event", "_stop_event"):
        app, hud = _make_stub_app(reset_sec=0.03)
        try:
            app._hud("action", "Perla · Action", "Done")
            getattr(app, event_attr).set()
            time.sleep(0.08)
            states = [c["state"] for c in hud.snapshot()]
            assert states == ["action"], f"Should not reset to idle when {event_attr} is set"
        finally:
            app._cancel_hud_reset_timer()


def test_cancel_hud_reset_timer_and_bare_instance_safety() -> None:
    app, hud = _make_stub_app(reset_sec=0.06)
    app._hud("action", "Perla · Action", "Done")
    app._cancel_hud_reset_timer()
    time.sleep(0.10)
    assert [c["state"] for c in hud.snapshot()] == ["action"]

    # Bare __new__ harness without _hud_reset_lock must not crash
    bare = PerlaLivePTY.__new__(PerlaLivePTY)
    bare_hud = _RecordingHUD()
    bare.hud = bare_hud  # type: ignore[assignment]
    bare.backend = "agy"
    bare._hud("action", "Perla · Bare", "Safe")
    bare._cancel_hud_reset_timer()
    assert [c["state"] for c in bare_hud.snapshot()] == ["action"]
