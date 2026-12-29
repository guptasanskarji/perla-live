"""Travel mode (lid-closed awake + battery/thermal auto-off) and Telegram laptop control routing."""

from __future__ import annotations

from typing import Any

import pytest

from perla.actions.commands import InstantCommandResult
from perla.bridge import remote_control as rc
from perla.bridge.remote_control import LaptopControl, TravelMode, parse_travel_command


class _FakeRunner:
    def __init__(
        self,
        batt: str = "Now drawing from 'AC Power'\n -InternalBattery-0 80%; charging;",
        therm: str = "",
        sudo_ok: bool = True,
        low_power: str = "0",
        low_power_sudo_ok: bool = True,
    ):
        self.batt, self.therm, self.sudo_ok = batt, therm, sudo_ok
        self.low_power, self.low_power_sudo_ok = low_power, low_power_sudo_ok
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> tuple[int, str]:
        self.calls.append(argv)
        if argv[0] == "sudo":
            ok = self.sudo_ok and (self.low_power_sudo_ok or "lowpowermode" not in argv)
            return (0, "") if ok else (1, "sudo: a password is required")
        if argv[0] == "osascript":
            return 0, ""
        if argv[-1] == "batt":
            return 0, self.batt
        if argv[-1] == "-g":
            return 0, f" sleep 1\n lowpowermode         {self.low_power}\n"
        return 0, self.therm


@pytest.fixture(autouse=True)
def _darwin(monkeypatch):
    monkeypatch.setattr(rc.sys, "platform", "darwin")


def _sleep_calls(runner: _FakeRunner) -> list[str]:
    return [c[-1] for c in runner.calls if c[0] == "sudo" and "disablesleep" in c]


def _low_power_calls(runner: _FakeRunner) -> list[str]:
    return [c[-1] for c in runner.calls if c[0] == "sudo" and "lowpowermode" in c]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("/travel on", "on"), ("travel mode on karo", "on"), ("Travel mode", "status"), ("/travel", "status"),
        ("travel mode off kar do", "off"), ("/travel band", "off"), ("travel to goa kaise jaun", None),
    ],
)
def test_parse_travel_command(text, expected):
    assert parse_travel_command(text) == expected


def test_enable_disable_toggles_pmset_and_reports_status():
    runner = _FakeRunner()
    tm = TravelMode(runner=runner, check_interval_seconds=3600)
    msg = tm.enable()
    assert tm.enabled and "Travel mode ON" in msg and "Battery 80%" in msg
    assert tm.disable().startswith("Travel mode OFF")
    assert not tm.enabled and _sleep_calls(runner) == ["1", "0"]


def test_enable_without_sudoers_rule_gives_setup_command():
    tm = TravelMode(runner=_FakeRunner(sudo_ok=False), check_interval_seconds=3600)
    msg = tm.enable()
    assert not tm.enabled
    assert rc.SUDOERS_FILE in msg and "disablesleep 0" in msg and "disablesleep 1" in msg


def test_low_battery_auto_off():
    runner = _FakeRunner(batt="Now drawing from 'Battery Power'\n -InternalBattery-0 18%; discharging;")
    tm = TravelMode(runner=runner, min_battery=20, check_interval_seconds=3600)
    tm.enable()
    msg = tm.check_once()
    assert msg and "18%" in msg and not tm.enabled and _sleep_calls(runner)[-1] == "0"


def test_low_battery_on_charger_keeps_running():
    tm = TravelMode(runner=_FakeRunner(batt="'AC Power'\n 15%; charging;"), check_interval_seconds=3600)
    tm.enable()
    assert tm.check_once() is None and tm.enabled


def test_thermal_throttle_auto_off():
    tm = TravelMode(runner=_FakeRunner(therm="CPU_Scheduler_Limit = 100\nCPU_Speed_Limit = 50"), check_interval_seconds=3600)
    tm.enable()
    assert "garam" in (tm.check_once() or "") and not tm.enabled


def test_shutdown_restores_sleep():
    runner = _FakeRunner()
    tm = TravelMode(runner=runner, check_interval_seconds=3600)
    tm.enable()
    tm.shutdown()
    assert _sleep_calls(runner) == ["1", "0"]
    tm.shutdown()  # idempotent when already off
    assert _sleep_calls(runner) == ["1", "0"]


class _FakeEngine:
    def __init__(self, instant: set[str], pending: bool = False):
        self.instant, self.has_pending_confirmation, self.handled = instant, pending, []

    def is_instant_command(self, text: str) -> bool:
        return text.lower() in self.instant

    def handle(self, text: str) -> InstantCommandResult:
        self.handled.append(text)
        return InstantCommandResult(matched=True, executed=True, message=f"done {text}")


def test_laptop_control_matching():
    lc = LaptopControl(engine=_FakeEngine({"open chrome", "press enter", "kitne baje hain"}))  # type: ignore[arg-type]
    assert lc.match("open chrome") == "open chrome"
    assert lc.match("/pc press enter") == "press enter"
    assert lc.match("/pc") == "help"
    assert lc.match("hello kaise ho") is None
    assert lc.match("kitne baje hain") is None  # informational keeps its normal route
    assert lc.match("confirm") is None  # nothing pending


def test_laptop_control_confirmation_passthrough():
    eng = _FakeEngine(set(), pending=True)
    lc = LaptopControl(engine=eng)  # type: ignore[arg-type]
    assert lc.match("confirm") == "confirm"
    msg, executed = lc.execute("confirm")
    assert executed and eng.handled == ["confirm"]


def test_bridge_routes_travel_and_pc(tmp_path, monkeypatch):
    from perla.bridge import TelegramBridge
    from perla.bridge import telegram as telegram_mod
    from perla.memory import PersonalMemoryManager
    from perla.proactive import PersonalAutomationManager
    from perla.utils.notes_timers import NotesAndTimersManager

    class _API:
        def __init__(self) -> None:
            self.docs: list[Any] = []

        def send_message(self, *a: Any, **k: Any) -> dict[str, Any]:
            return {"ok": True}

        def send_document(self, chat_id: Any, path: Any, caption: str = "") -> dict[str, Any]:
            self.docs.append(path)
            return {"ok": True}

    shot = tmp_path / "s.png"

    def fake_capture(*_a: Any, **_k: Any):
        shot.write_bytes(b"png")
        return shot, None

    monkeypatch.setattr(telegram_mod, "capture_screen", fake_capture)
    monkeypatch.setattr(telegram_mod.time, "sleep", lambda *_: None)
    api = _API()
    bridge = TelegramBridge(
        bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
        allowed_chat_id="777001",
        memory=PersonalMemoryManager(memory_dir=tmp_path / "mem"),
        notes_timers=NotesAndTimersManager(notes_path=tmp_path / "n.md", state_path=tmp_path / "t.json"),
        chat_log_path=tmp_path / "chat.jsonl",
        api_client=api,  # type: ignore[arg-type]
        automations=PersonalAutomationManager(path=tmp_path / "auto.json"),
        laptop_control=True,
    )
    runner = _FakeRunner()
    bridge.travel_mode.run = runner
    eng = _FakeEngine({"open chrome"})
    bridge.laptop_control = LaptopControl(engine=eng)  # type: ignore[arg-type]

    def msg(text: str) -> dict[str, Any]:
        return {"update_id": 1, "message": {"chat": {"id": 777001}, "text": text}}

    assert "Travel mode ON" in bridge.handle_update(msg("/travel on"))
    assert "Travel mode OFF" in bridge.handle_update(msg("/travel off"))
    assert bridge.handle_update(msg("open chrome")) == "done open chrome"
    assert eng.handled == ["open chrome"] and len(api.docs) == 1  # screenshot after the action


def test_laptop_control_off_by_default(tmp_path):
    from perla.config import load_config

    assert load_config(None).bridge.telegram.laptop_control is False


def test_lite_low_power_on_and_restored():
    runner = _FakeRunner(low_power="0")
    tm = TravelMode(runner=runner, check_interval_seconds=3600)
    msg = tm.enable()
    assert tm.low_power_on and "Low Power ON" in msg
    tm.disable()
    assert _low_power_calls(runner) == ["1", "0"] and not tm.low_power_on


def test_lite_keeps_low_power_if_it_was_already_on():
    runner = _FakeRunner(low_power="1")
    tm = TravelMode(runner=runner, check_interval_seconds=3600)
    tm.enable()
    tm.disable()
    assert _low_power_calls(runner) == []  # never toggled the owner's own setting


def test_lite_low_power_failure_still_enables_travel():
    runner = _FakeRunner(low_power_sudo_ok=False)
    tm = TravelMode(runner=runner, check_interval_seconds=3600)
    msg = tm.enable()
    assert tm.enabled and not tm.low_power_on
    assert "Low Power Mode on nahi hua" in msg and "lowpowermode 1" in msg
    assert _sleep_calls(runner) == ["1"]


def test_lite_on_change_called_on_enable_disable_and_auto_off():
    events: list[bool] = []
    runner = _FakeRunner()
    tm = TravelMode(runner=runner, on_change=events.append, check_interval_seconds=3600)
    assert "Voice (mic/wake) paused" in tm.enable()
    tm.enable()  # idempotent: no second pause
    tm.disable()
    assert events == [True, False]

    runner.batt = "'Battery Power'\n 10%; discharging;"
    tm.enable()
    assert tm.check_once() is not None
    assert events == [True, False, True, False] and _low_power_calls(runner)[-1] == "0"


def test_lite_quits_configured_apps_and_shutdown_restores():
    events: list[bool] = []
    runner = _FakeRunner()
    tm = TravelMode(runner=runner, on_change=events.append, quit_apps=["Spotify", ' Bad"App '], check_interval_seconds=3600)
    tm.enable()
    quits = [c[-1] for c in runner.calls if c[0] == "osascript"]
    assert quits == ['quit app "Spotify"', 'quit app "BadApp"']
    tm.shutdown()
    assert events == [True, False] and _low_power_calls(runner) == ["1", "0"]


def test_travel_quit_apps_config_default_empty():
    from perla.config import load_config

    assert load_config(None).bridge.telegram.travel_quit_apps == []
