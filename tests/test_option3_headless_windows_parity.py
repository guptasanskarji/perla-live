"""Unit tests for Option 3: Headless mode, Windows browser URL/HUD/hotkey parity, autostart, and voice diagnostics."""

from __future__ import annotations

import ctypes
import plistlib
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import MagicMock

from perla.actions.diagnostics import (
    format_diagnostics_speech,
    is_diagnostics_request,
    run_voice_diagnostics,
)
from perla.audio.capture import (
    get_windows_comms_input_device,
    get_windows_loopback_device,
    is_windows_wasapi_available,
)
from perla.config import PerlaConfig, load_config
from perla.live_pty import PerlaLivePTY, resolve_launch_backend
from perla.ui.windows_hud import (
    ACTIVE_TICK_MS,
    IDLE_TICK_MS,
    MOD_CONTROL,
    MOD_NOREPEAT,
    MOD_SHIFT,
    VK_M,
    VK_SPACE,
    WM_HOTKEY,
    OrbCanvasRenderer,
    WindowsHotkeyManager,
    WindowsTrayController,
    compute_tick_interval_ms,
)
from perla.utils.autostart import (
    build_macos_launchagent_plist,
    build_windows_startup_bat,
    build_windows_startup_vbs,
    install_autostart,
    uninstall_autostart,
)
from perla.utils.context import (
    _get_windows_browser_url,
    _normalize_browser_url,
    gather_context,
    get_active_browser_tab,
    is_sensitive_url,
)


class TestWindowsBrowserURLExtraction:
    def test_normalize_browser_url_handles_schemes_bare_domains_and_blocks_internal(self):
        assert _normalize_browser_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == (
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        )
        assert _normalize_browser_url("youtube.com/watch?v=abc123XYZ") == (
            "https://youtube.com/watch?v=abc123XYZ"
        )
        assert _normalize_browser_url("http://docs.python.org/3/") == "http://docs.python.org/3/"
        assert _normalize_browser_url("chrome://settings") == ""
        assert _normalize_browser_url("edge://flags") == ""
        assert _normalize_browser_url("about:blank") == ""
        assert _normalize_browser_url("javascript:alert(1)") == ""
        assert _normalize_browser_url("not a url with spaces") == ""
        assert _normalize_browser_url("") == ""

    def test_windows_uia_url_extraction_and_privacy_guard(self, monkeypatch):
        import perla.utils.context as ctx_mod

        monkeypatch.setattr(sys, "platform", "win32")

        # 1. Valid YouTube URL extracted via UIA PowerShell
        seen_cmds: list[list[str]] = []

        def fake_run_yt(cmd, **kw):
            seen_cmds.append(list(cmd))
            assert kw.get("timeout", 0) <= 1.5
            return types.SimpleNamespace(returncode=0, stdout="youtube.com/watch?v=dQw4w9WgXcQ\r\n")

        monkeypatch.setattr(ctx_mod.subprocess, "run", fake_run_yt)
        url = _get_windows_browser_url(timeout=1.5)
        assert url == "https://youtube.com/watch?v=dQw4w9WgXcQ"
        assert seen_cmds and seen_cmds[0][0] == "powershell"

        browser, title, tab_url = get_active_browser_tab(
            frontmost_app="Python Tutorial - YouTube - Google Chrome"
        )
        assert browser == "Google Chrome"
        assert title == "Python Tutorial - YouTube"
        assert tab_url == "https://youtube.com/watch?v=dQw4w9WgXcQ"

        # 2. Sensitive banking URL extracted on Windows is caught by privacy guard in gather_context("page")
        monkeypatch.setattr(ctx_mod, "_get_windows_foreground_title", lambda: "HDFC NetBanking - Microsoft Edge")
        monkeypatch.setattr(
            ctx_mod.subprocess,
            "run",
            lambda cmd, **kw: types.SimpleNamespace(returncode=0, stdout="https://netbanking.hdfcbank.com/login\n"),
        )
        assert is_sensitive_url("https://netbanking.hdfcbank.com/login") is True
        ctx = gather_context("page")
        assert ctx.privacy_blocked is True
        assert ctx.snippet == ""

        # 3. PowerShell timeout / error falls back safely to ""
        def fake_timeout(cmd, **kw):
            raise TimeoutError("UIA timed out")

        monkeypatch.setattr(ctx_mod.subprocess, "run", fake_timeout)
        assert _get_windows_browser_url() == ""


class TestLowCPUWindowsHUDHotkeysAndTray:
    def test_idle_fps_throttling_and_persistent_canvas_items(self):
        # Idle/muted states throttle down to ~8 FPS (125ms); active states stay smooth (~28 FPS / 35ms)
        assert compute_tick_interval_ms("idle") == IDLE_TICK_MS == 125
        assert compute_tick_interval_ms("muted") == IDLE_TICK_MS
        assert compute_tick_interval_ms("listening") == ACTIVE_TICK_MS == 35
        assert compute_tick_interval_ms("speaking") == ACTIVE_TICK_MS
        assert compute_tick_interval_ms("processing") == ACTIVE_TICK_MS

        class FakeCanvas:
            def __init__(self) -> None:
                self._next_id = 1
                self.create_oval_calls = 0
                self.create_text_calls = 0
                self.coords_calls = 0
                self.itemconfig_calls = 0
                self.delete_calls = 0

            def create_oval(self, *args, **kwargs) -> int:
                self.create_oval_calls += 1
                oid = self._next_id
                self._next_id += 1
                return oid

            def create_text(self, *args, **kwargs) -> int:
                self.create_text_calls += 1
                oid = self._next_id
                self._next_id += 1
                return oid

            def coords(self, item_id: int, *args) -> None:
                self.coords_calls += 1

            def itemconfig(self, item_id: int, **kwargs) -> None:
                self.itemconfig_calls += 1

            def delete(self, *args) -> None:
                self.delete_calls += 1

        canvas = FakeCanvas()
        renderer = OrbCanvasRenderer(canvas, orb_size=84)

        # Render 10 frames in idle -> creates 4 items ONCE, zero delete("all"), updates coords in-place
        for i in range(10):
            renderer.render("idle", phase=i * 0.2, level=0.0)

        assert canvas.delete_calls == 0
        assert canvas.create_oval_calls == 3
        assert canvas.create_text_calls == 1
        assert canvas.coords_calls == 9 * 4
        assert canvas.itemconfig_calls == 0  # style unchanged across idle frames!

        # Transition to speaking -> updates style via itemconfig without recreating shapes
        renderer.render("speaking", phase=2.0, level=0.6)
        assert canvas.delete_calls == 0
        assert canvas.create_oval_calls == 3
        assert canvas.create_text_calls == 1
        assert canvas.itemconfig_calls == 3

    def test_windows_hotkey_manager_registers_dispatches_and_unregisters(self):
        registered: list[tuple[int, int, int]] = []
        unregistered: list[int] = []
        dispatched: list[str] = []
        dispatched_evt = threading.Event()
        queued_hotkeys = [WindowsHotkeyManager.HOTKEY_LISTEN_ID, WindowsHotkeyManager.HOTKEY_MUTE_ID]

        class FakeUser32:
            def RegisterHotKey(self, hwnd, hk_id, mods, vk):
                registered.append((hk_id, mods, vk))
                return 1

            def UnregisterHotKey(self, hwnd, hk_id):
                unregistered.append(hk_id)
                return 1

            def PeekMessageW(self, msg_ptr, hwnd, fmin, fmax, remove):
                if queued_hotkeys:
                    hk_id = queued_hotkeys.pop(0)
                    msg = ctypes.cast(msg_ptr, ctypes.POINTER(ctypes.c_byte))
                    # Set fields on underlying _WinMSG object via ctypes pointer
                    from perla.ui.windows_hud import _WinMSG

                    win_msg = ctypes.cast(msg, ctypes.POINTER(_WinMSG)).contents
                    win_msg.message = WM_HOTKEY
                    win_msg.wParam = hk_id
                    return 1
                return 0

        def _on_action(act: str) -> None:
            dispatched.append(act)
            if len(dispatched) >= 2:
                dispatched_evt.set()

        mgr = WindowsHotkeyManager(on_action=_on_action, user32=FakeUser32())
        assert mgr.start() is True
        assert (
            WindowsHotkeyManager.HOTKEY_LISTEN_ID,
            MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
            VK_SPACE,
        ) in registered
        assert (
            WindowsHotkeyManager.HOTKEY_MUTE_ID,
            MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
            VK_M,
        ) in registered

        assert dispatched_evt.wait(timeout=1.5) is True
        assert dispatched == ["push_to_talk", "toggle_mute"]

        mgr.stop()
        assert set(unregistered) == {
            WindowsHotkeyManager.HOTKEY_LISTEN_ID,
            WindowsHotkeyManager.HOTKEY_MUTE_ID,
            WindowsHotkeyManager.HOTKEY_DICTATE_ID,
        }

    def test_windows_tray_controller_graceful_fallback_when_pystray_missing(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "pystray", None)
        tray = WindowsTrayController(on_action=lambda a, v: None)
        assert tray.start() is False
        assert tray.is_active is False
        tray.stop()


class TestHeadlessModeAndAutostart:
    def test_resolve_launch_backend_and_headless_mode_skips_pty(self, tmp_path: Path, monkeypatch):
        cfg = PerlaConfig()
        cfg.gateway.active_backend = "agy"
        cfg.brain.provider = "gemini"

        assert resolve_launch_backend(None, cfg, headless=False) == "agy"
        assert resolve_launch_backend("claude", cfg, headless=False) == "claude"
        assert resolve_launch_backend(None, cfg, headless=True) == "gemini"
        assert resolve_launch_backend("agy", cfg, headless=True) == "gemini"
        assert resolve_launch_backend("groq", cfg, headless=True) == "groq"

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n", encoding="utf-8")
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path, headless=True)
        assert app.headless is True
        assert app.is_standalone is True
        assert app.backend == "auto"

        # Headless run never forks PTY and exits cleanly when HUD emits "quit"
        monkeypatch.setattr(app, "_start_voice_stack", lambda: None)
        monkeypatch.setattr(app, "_cleanup_runtime", lambda: None)

        def quit_soon():
            time.sleep(0.05)
            app.handle_hud_action("quit")

        t = threading.Thread(target=quit_soon)
        t.start()
        rc = app.run()
        t.join()
        assert rc == 0

        # perla.cli re-exports main and resolve_launch_backend cleanly
        import perla.cli as cli_mod

        assert callable(cli_mod.main)
        assert cli_mod.resolve_launch_backend is resolve_launch_backend

    def test_autostart_plist_and_windows_scripts_in_tmp_path(self, tmp_path: Path):
        cfg = tmp_path / "config.yaml"
        cfg.write_text("ui:\n  enabled: true\n", encoding="utf-8")

        # macOS LaunchAgent plist generation + install/uninstall
        plist_xml = build_macos_launchagent_plist(
            "/usr/local/bin/perla-live",
            config_path=cfg,
            backend="auto",
            log_dir=tmp_path / "logs",
        )
        parsed = plistlib.loads(plist_xml.encode("utf-8"))
        assert parsed["Label"] == "com.perla.assistant"
        assert parsed["RunAtLoad"] is True
        assert "--headless" in parsed["ProgramArguments"]
        assert str(cfg) in parsed["ProgramArguments"]

        ok, plist_path, msg = install_autostart(
            config_path=cfg,
            executable="/usr/local/bin/perla-live",
            platform="darwin",
            home_dir=tmp_path,
        )
        assert ok is True and plist_path.is_file()
        assert "LaunchAgent" in msg
        ok_rm, _, _ = uninstall_autostart(platform="darwin", home_dir=tmp_path)
        assert ok_rm is True and not plist_path.exists()

        # Windows Startup VBS & BAT generation + install/uninstall
        vbs = build_windows_startup_vbs(r"C:\Tools\perla-live.exe", config_path=cfg)
        assert "WScript.Shell" in vbs and "--headless" in vbs
        bat = build_windows_startup_bat(r"C:\Tools\perla-live.exe", config_path=cfg)
        assert "--headless" in bat

        win_ok, vbs_path, _ = install_autostart(
            config_path=cfg,
            executable=r"C:\Tools\perla-live.exe",
            platform="win32",
            appdata_dir=tmp_path / "AppData",
        )
        assert win_ok is True and vbs_path.is_file() and vbs_path.suffix == ".vbs"
        win_rm, _, _ = uninstall_autostart(platform="win32", appdata_dir=tmp_path / "AppData")
        assert win_rm is True and not vbs_path.exists()


class TestVoiceDiagnosticsAndWasapiScaffold:
    def test_voice_diagnostics_matcher_summary_and_quick_command(self, tmp_path: Path, monkeypatch):
        for phrase in (
            "diagnostics chalao",
            "audio check karo",
            "system check karo",
            "perla health check",
            "run diagnostics",
            "mic check karo",
        ):
            assert is_diagnostics_request(phrase) is True, f"Should match: {phrase!r}"

        assert is_diagnostics_request("How does VS Code diagnostics work?") is False
        assert is_diagnostics_request("Explain system check in Linux") is False

        ok_report = {
            "ok": True,
            "checks": [
                {"name": "Microphone", "ok": True, "detail": "MacBook Pro Mic", "fix": ""},
                {"name": "Silero ONNX VAD", "ok": True, "detail": "Ready", "fix": ""},
                {"name": "TTS Engine", "ok": True, "detail": "Edge Neural", "fix": ""},
                {"name": "Floating HUD & Hotkeys", "ok": True, "detail": "Compiled", "fix": ""},
            ],
            "latency": {},
        }
        spoken_ok = format_diagnostics_speech(ok_report)
        assert "4 out of 4" in spoken_ok and "badhiya" in spoken_ok.lower()

        warn_report = {
            "ok": False,
            "checks": [
                {"name": "Microphone", "ok": True, "detail": "OK", "fix": ""},
                {"name": "TTS Engine", "ok": False, "detail": "ffmpeg missing", "fix": "brew install ffmpeg"},
            ],
            "latency": {},
        }
        spoken_warn = format_diagnostics_speech(warn_report)
        assert "TTS Engine" in spoken_warn and "ffmpeg" in spoken_warn

        _, spoken_run = run_voice_diagnostics(
            tmp_path / "config.yaml",
            doctor_fn=lambda p, check_screen=False: ok_report,
        )
        assert "4 out of 4" in spoken_run

        # Live PTY quick command integration
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n", encoding="utf-8")
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        monkeypatch.setattr(
            "perla.live_pty.run_voice_diagnostics",
            lambda p, check_screen=False: (ok_report, spoken_ok),
        )
        assert app._handle_quick_command("diagnostics chalao") is True
        assert app._speak_queue.get_nowait() == spoken_ok

    def test_windows_wasapi_loopback_and_comms_scaffold(self, monkeypatch):
        # On non-Windows -> safely unavailable / None
        monkeypatch.setattr(sys, "platform", "darwin")
        assert is_windows_wasapi_available() is False
        assert get_windows_loopback_device() is None
        assert get_windows_comms_input_device() is None

        # On Windows without pyaudiowpatch -> safe None fallback
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr("perla.audio.capture.importlib.util.find_spec", lambda name: None)
        assert is_windows_wasapi_available() is False
        assert get_windows_loopback_device() is None

        # On Windows with mocked pyaudiowpatch -> returns loopback device dict & terminates cleanly
        terminated = {"count": 0}

        class FakePA:
            def get_default_wasapi_loopback(self):
                return {"index": 7, "name": "Speakers (Realtek) [Loopback]", "defaultSampleRate": 48000.0}

            def terminate(self):
                terminated["count"] += 1

        monkeypatch.setattr(
            "perla.audio.capture.importlib.util.find_spec",
            lambda name: object() if name == "pyaudiowpatch" else None,
        )
        monkeypatch.setitem(sys.modules, "pyaudiowpatch", types.SimpleNamespace(PyAudio=FakePA))
        assert is_windows_wasapi_available() is True
        dev = get_windows_loopback_device()
        assert dev is not None and dev["index"] == 7
        assert terminated["count"] == 1
