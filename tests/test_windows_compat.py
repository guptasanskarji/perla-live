"""Cross-platform Windows 10/11 compatibility test suite (runs on macOS/Linux/Windows via mocking)."""

from __future__ import annotations

import builtins
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# 1. FASTER-WHISPER STT ENGINE
# =============================================================================


class TestFasterWhisperEngine:
    def test_model_name_mapping_mlx_to_faster_whisper(self, tmp_path: Path):
        from perla.stt.faster_whisper_engine import map_mlx_model_to_faster_whisper

        assert map_mlx_model_to_faster_whisper("mlx-community/whisper-large-v3-turbo") == "large-v3-turbo"
        assert map_mlx_model_to_faster_whisper("mlx-community/whisper-small-mlx") == "small"
        assert map_mlx_model_to_faster_whisper("mlx-community/whisper-medium-mlx") == "medium"
        assert map_mlx_model_to_faster_whisper("mlx-community/whisper-base.en-mlx") == "base.en"
        assert map_mlx_model_to_faster_whisper("mlx-community/whisper-tiny-4bit") == "tiny"
        assert map_mlx_model_to_faster_whisper("mlx-community/distil-whisper-large-v3") == "distil-large-v3"
        # Standard names & non-MLX repos pass through untouched
        assert map_mlx_model_to_faster_whisper("small") == "small"
        assert map_mlx_model_to_faster_whisper("Systran/faster-whisper-small") == "Systran/faster-whisper-small"
        # Local model directory path passes through untouched
        local_dir = tmp_path / "my-local-whisper"
        local_dir.mkdir()
        assert map_mlx_model_to_faster_whisper(str(local_dir)) == str(local_dir)

    def test_device_and_compute_type_auto_selection(self, monkeypatch):
        import perla.stt.faster_whisper_engine as fw_mod

        monkeypatch.setattr(fw_mod, "_has_cuda_device", lambda: True)
        assert fw_mod.select_device_and_compute_type("auto", "auto") == ("cuda", "float16")

        monkeypatch.setattr(fw_mod, "_has_cuda_device", lambda: False)
        assert fw_mod.select_device_and_compute_type("auto", "auto") == ("cpu", "int8")
        assert fw_mod.select_device_and_compute_type("cuda", "auto") == ("cuda", "float16")
        assert fw_mod.select_device_and_compute_type("cpu", "float32") == ("cpu", "float32")

    def test_transcribe_fast_wake_primary_filters_and_romanization(self, monkeypatch):
        import perla.stt.faster_whisper_engine as fw_mod

        norm_called = {"count": 0}
        orig_norm = fw_mod.normalize_speech_audio

        def spy_norm(audio_f32, sample_rate=16000):
            norm_called["count"] += 1
            return orig_norm(audio_f32, sample_rate=sample_rate)

        monkeypatch.setattr(fw_mod, "normalize_speech_audio", spy_norm)

        wake_calls: list[dict] = []
        primary_calls: list[dict] = []

        class FakeWakeModel:
            def transcribe(self, audio, **kwargs):
                wake_calls.append(dict(kwargs))
                segs = [
                    types.SimpleNamespace(
                        text="Hey Perla",
                        no_speech_prob=0.1,
                        compression_ratio=1.2,
                        avg_logprob=-0.3,
                    )
                ]
                return iter(segs), types.SimpleNamespace(language="en")

        class FakePrimaryModel:
            def transcribe(self, audio, **kwargs):
                primary_calls.append(dict(kwargs))
                segs = [
                    types.SimpleNamespace(
                        text="ये code explain करो",
                        no_speech_prob=0.05,
                        compression_ratio=1.1,
                        avg_logprob=-0.25,
                    ),
                    # Noisy tail segment should be dropped by filter_segments
                    types.SimpleNamespace(
                        text="... uh",
                        no_speech_prob=0.95,
                        compression_ratio=1.0,
                        avg_logprob=-1.8,
                    ),
                ]
                return iter(segs), types.SimpleNamespace(language="hi")

        eng = fw_mod.FasterWhisperEngine(
            model="mlx-community/whisper-large-v3-turbo",
            wake_model="mlx-community/whisper-small-mlx",
            language=None,
            task="transcribe",
            romanize_devanagari=True,
            initial_prompt="Hey Perla, ye code check kar do.",
            wake_prompt="Hey Perla, Perla.",
        )
        eng._primary_model = FakePrimaryModel()
        eng._wake_model_inst = FakeWakeModel()
        eng._loaded = True

        # 1. fast_wake uses wake model, language="en", task="transcribe", wake_prompt
        wake_out = eng.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=True)
        assert wake_out == "Hey Perla"
        assert len(wake_calls) == 1
        assert wake_calls[0]["language"] == "en"
        assert wake_calls[0]["task"] == "transcribe"
        assert wake_calls[0]["initial_prompt"] == "Hey Perla, Perla."
        assert wake_calls[0]["no_speech_threshold"] == 0.85

        # 2. primary mode filters noisy tail & romanizes Devanagari
        primary_out = eng.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=False)
        assert len(primary_calls) == 1
        assert primary_calls[0]["initial_prompt"] == "Hey Perla, ye code check kar do."
        assert "language" not in primary_calls[0]
        assert "code explain" in primary_out
        assert "... uh" not in primary_out
        assert not any("\u0900" <= ch <= "\u097f" for ch in primary_out)
        assert norm_called["count"] == 2

        # 3. Empty audio returns ""
        assert eng.transcribe(np.empty(0, dtype=np.int16)) == ""


# =============================================================================
# 2. WINDOWS AUDIO PLAYBACK & CUES
# =============================================================================


class TestWindowsAudioPlayback:
    def test_sounddevice_play_async_stop_and_play_file(self, tmp_path: Path, monkeypatch):
        from perla.audio.playback import AudioPlayback

        monkeypatch.setattr(sys, "platform", "win32")

        state = {"playing": False, "played": [], "stopped": 0, "waited": 0}

        class FakeStream:
            @property
            def active(self):
                return state["playing"]

        fake_sd = types.ModuleType("sounddevice")
        fake_sd.play = lambda data, samplerate=16000, blocking=False: (  # type: ignore[attr-defined]
            state["played"].append((data.shape, samplerate, blocking)),
            state.__setitem__("playing", True),
        )
        fake_sd.stop = lambda: (  # type: ignore[attr-defined]
            state.__setitem__("playing", False),
            state.__setitem__("stopped", state["stopped"] + 1),
        )
        fake_sd.wait = lambda: (  # type: ignore[attr-defined]
            state.__setitem__("waited", state["waited"] + 1),
            state.__setitem__("playing", False),
        )
        fake_sd.get_stream = lambda: FakeStream()  # type: ignore[attr-defined]

        fake_sf = types.ModuleType("soundfile")
        fake_sf.read = lambda path, dtype="float32": (  # type: ignore[attr-defined]
            np.ones(2400, dtype=np.float32) * 0.2,
            24000,
        )

        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
        monkeypatch.setitem(sys.modules, "soundfile", fake_sf)

        pb = AudioPlayback()
        assert pb.is_playing is False

        pb.play_async(np.ones(1600, dtype=np.int16) * 1000, sample_rate=16000)
        assert pb.is_playing is True
        assert state["played"][-1] == ((1600,), 16000, False)

        pb.stop()
        assert pb.is_playing is False
        assert state["stopped"] == 1

        pb.play(np.ones(800, dtype=np.float32) * 0.1, sample_rate=24000, blocking=True)
        assert state["waited"] == 1
        assert pb.is_playing is False

        wav = tmp_path / "ding.wav"
        wav.write_bytes(b"RIFF")
        pb.play_file(wav, blocking=False)
        assert pb.is_playing is True
        assert state["played"][-1] == ((2400,), 24000, False)
        pb.stop()
        assert pb.is_playing is False

        # AudioCues on Windows delegates to playback.play_file instead of afplay
        from perla.audio.cues import AudioCues
        from perla.config import CuesConfig

        cues = AudioCues(CuesConfig(enabled=True, wake_detected=str(wav)), pb, tmp_path)
        cues.play_wake(blocking=False)
        assert pb.is_playing is True
        pb.stop()


# =============================================================================
# 3. WINDOWS SCREEN CAPTURE, CONTEXT & NOTIFICATIONS
# =============================================================================


class TestWindowsScreenContextAndNotifications:
    def test_windows_capture_screen_uses_pillow_imagegrab(self, tmp_path: Path, monkeypatch):
        from perla.utils.screen import capture_screen

        monkeypatch.setattr(sys, "platform", "win32")

        class FakeImage:
            def save(self, dest):
                Path(dest).write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")

        fake_imagegrab = types.ModuleType("PIL.ImageGrab")
        fake_imagegrab.grab = lambda: FakeImage()  # type: ignore[attr-defined]
        fake_pil = types.ModuleType("PIL")
        fake_pil.ImageGrab = fake_imagegrab  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "PIL", fake_pil)
        monkeypatch.setitem(sys.modules, "PIL.ImageGrab", fake_imagegrab)

        img_path, err = capture_screen(output_dir=tmp_path, keep_last=3)
        assert err is None
        assert img_path is not None and img_path.is_file()
        assert img_path.read_bytes().startswith(b"\x89PNG")

    def test_windows_context_active_window_and_clipboard(self, monkeypatch):
        import ctypes

        import perla.utils.context as ctx_mod

        monkeypatch.setattr(sys, "platform", "win32")

        # Mock ctypes.windll.user32
        win_title = "React Hooks Docs - Google Chrome"

        class FakeUser32:
            def GetForegroundWindow(self):
                return 42

            def GetWindowTextLengthW(self, hwnd):
                return len(win_title)

            def GetWindowTextW(self, hwnd, buf, max_len):
                buf.value = win_title
                return len(win_title)

        fake_windll = types.SimpleNamespace(user32=FakeUser32())
        monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)

        assert ctx_mod.get_frontmost_app() == win_title
        browser, title, url = ctx_mod.get_active_browser_tab(frontmost_app=win_title)
        assert browser == "Google Chrome"
        assert title == "React Hooks Docs"
        assert url == ""

        # PowerShell clipboard success
        monkeypatch.setattr(
            ctx_mod.subprocess,
            "run",
            lambda cmd, **kw: types.SimpleNamespace(returncode=0, stdout="const x = 1;\r\n"),
        )
        assert ctx_mod.read_clipboard() == "const x = 1;"

        # PowerShell failure -> tkinter fallback
        def fail_run(*a, **kw):
            raise OSError("powershell blocked")

        monkeypatch.setattr(ctx_mod.subprocess, "run", fail_run)

        class FakeTk:
            def withdraw(self):
                pass

            def clipboard_get(self):
                return "tk fallback text"

            def destroy(self):
                pass

        fake_tk = types.ModuleType("tkinter")
        fake_tk.Tk = FakeTk  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "tkinter", fake_tk)
        assert ctx_mod.read_clipboard() == "tk fallback text"

        prompt = ctx_mod.build_context_prompt(
            "explain this",
            ctx_mod.ActiveContext(app_name="Code", snippet="KeyError: 'id'", snippet_source="clipboard"),
        )
        assert prompt.startswith("[Windows Context —")
        assert "KeyError: 'id'" in prompt

    def test_windows_notification_uses_powershell_never_osascript(self, monkeypatch):
        import perla.utils.notes_timers as nt_mod

        monkeypatch.setattr(sys, "platform", "win32")
        launched: list[list[str]] = []

        def fake_popen(cmd, **kw):
            launched.append(list(cmd))
            return MagicMock()

        def fail_run(*a, **kw):
            raise AssertionError("osascript must never be called on win32")

        monkeypatch.setattr(nt_mod.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(nt_mod.subprocess, "run", fail_run)

        nt_mod.send_macos_notification("Perla · Timer", "Time up!")
        assert len(launched) == 1
        assert launched[0][0] == "powershell"
        assert "Time up!" in launched[0][-1]


# =============================================================================
# 4. WINDOWS DESKTOP ACTIONS (InstantCommandEngine)
# =============================================================================


class TestWindowsDesktopActions:
    def test_windows_accessibility_apps_scroll_click_type_hotkeys_and_safety(self, monkeypatch):
        import perla.actions.commands as cmd_mod
        from perla.actions.safety import SafetyGate

        monkeypatch.setattr(sys, "platform", "win32")
        assert cmd_mod.has_accessibility_permission() is True

        launched: list[str] = []
        monkeypatch.setattr(
            cmd_mod.os,
            "startfile",
            lambda target: launched.append(str(target)),
            raising=False,
        )

        gui_events: list[tuple] = []
        fake_gui = types.ModuleType("pyautogui")
        fake_gui.scroll = lambda amt: gui_events.append(("scroll", amt))  # type: ignore[attr-defined]
        fake_gui.click = lambda x, y: gui_events.append(("click", x, y))  # type: ignore[attr-defined]
        fake_gui.doubleClick = lambda x, y: gui_events.append(("doubleClick", x, y))  # type: ignore[attr-defined]
        fake_gui.write = lambda text, interval=0.0: gui_events.append(("write", text))  # type: ignore[attr-defined]
        fake_gui.hotkey = lambda *keys: gui_events.append(("hotkey", keys))  # type: ignore[attr-defined]
        fake_gui.press = lambda k: gui_events.append(("press", k))  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "pyautogui", fake_gui)

        eng = cmd_mod.InstantCommandEngine(SafetyGate(dry_run=False))

        # App launches (via os.startfile, zero cmd.exe shell parsing)
        assert eng.handle("open Chrome").executed is True
        assert launched[-1] == "chrome"

        assert eng.handle("open Edge").executed is True
        assert launched[-1] == "msedge"

        assert eng.handle("VS Code khol do").executed is True
        assert launched[-1] == "code"

        assert eng.handle("open Notepad").executed is True
        assert launched[-1] == "notepad"

        assert eng.handle("open Settings").executed is True
        assert launched[-1] == "ms-settings:"

        # Scroll, click, double-click, type, hotkeys
        assert eng.handle("scroll down").executed is True
        assert gui_events[-1] == ("scroll", -240)

        assert eng.handle("click at 500 300").executed is True
        assert gui_events[-1] == ("click", 500, 300)

        assert eng.handle("double click at 120, 240").executed is True
        assert gui_events[-1] == ("doubleClick", 120, 240)

        assert eng.handle("type hello windows").executed is True
        assert gui_events[-1] == ("write", "hello windows")

        assert eng.handle("next tab").executed is True
        assert gui_events[-1] == ("hotkey", ("ctrl", "tab"))

        assert eng.handle("press cmd+t").executed is True
        assert gui_events[-1] == ("hotkey", ("ctrl", "t"))

        # Dry-run & safety gate
        eng.safety.dry_run = True
        dr = eng.handle("open Calculator")
        assert dr.matched is True and dr.dry_run is True and dr.executed is False

        eng.safety.dry_run = False
        risky = eng.handle("type my password 1234")
        assert risky.matched is True and risky.needs_confirmation is True and risky.executed is False

    def test_windows_missing_pyautogui_returns_helpful_hint(self, monkeypatch):
        import perla.actions.commands as cmd_mod
        from perla.actions.safety import SafetyGate

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.delitem(sys.modules, "pyautogui", raising=False)

        real_import = builtins.__import__

        def block_pyautogui(name, *args, **kwargs):
            if name == "pyautogui":
                raise ImportError("No module named 'pyautogui'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", block_pyautogui)
        eng = cmd_mod.InstantCommandEngine(SafetyGate(dry_run=False))
        res = eng.handle("scroll down")
        assert res.matched is True
        assert res.executed is False
        assert "pyautogui" in res.message.lower()


# =============================================================================
# 5. WINDOWS FLOATING HUD & PERLA HUD COMMAND RESOLUTION
# =============================================================================


class TestWindowsHUD:
    def test_perla_hud_resolves_windows_module_command(self, tmp_path: Path, monkeypatch):
        from perla.ui.hud import PerlaHUD

        monkeypatch.setattr(sys, "platform", "win32")
        hud = PerlaHUD(tmp_path, enabled=True, position="bottom-right")
        assert hud.enabled is True
        assert hud._resolve_launch_command() == [
            sys.executable,
            "-m",
            "perla.ui.windows_hud",
            "--position",
            "bottom-right",
        ]

    def test_windows_hud_pure_state_geometry_and_ipc_helpers(self):
        from perla.ui.windows_hud import (
            compute_bubble_layout,
            compute_orb_position,
            format_action_event,
            get_state_palette,
            parse_ipc_message,
            resolve_orb_click_action,
        )

        # Idle state must remain badge-free; speaking/listening have contextual badges
        assert get_state_palette("idle")["badge"] == ""
        assert get_state_palette("listening")["badge"] == "🎙️"
        assert get_state_palette("speaking")["badge"] == "🔊"
        assert get_state_palette("muted")["badge"] == "🔇"
        assert get_state_palette("unknown_state") == get_state_palette("idle")

        # Initial orb corner positions
        x_tr, y_tr = compute_orb_position("top-right", 1920, 1080, orb_size=84)
        x_bl, y_bl = compute_orb_position("bottom-left", 1920, 1080, orb_size=84)
        assert x_tr > 1700 and y_tr == 24
        assert x_bl == 24 and y_bl > 900

        # Auto-flipping bubble geometry: orb on right expands left; orb on left expands right
        bx_r, by_r, side_r = compute_bubble_layout(1812, 24, 84, 290, 88, 1920, 1080)
        assert side_r == "left" and bx_r < 1812 and by_r >= 12

        bx_l, by_l, side_l = compute_bubble_layout(24, 500, 84, 290, 88, 1920, 1080)
        assert side_l == "right" and bx_l > 108 and by_l >= 12

        # IPC parsing & level clamping
        msg = parse_ipc_message(json.dumps({"state": "SPEAKING", "title": "Perla", "level": 1.8, "mode": "Brief"}))
        assert msg == {"state": "speaking", "title": "Perla", "level": 1.0, "mode": "brief"}
        assert parse_ipc_message("") is None
        assert parse_ipc_message("{invalid json") is None
        assert parse_ipc_message("[1, 2, 3]") is None

        # Direct orb click actions + JSONL action formatting
        assert resolve_orb_click_action("speaking") == "stop_now"
        assert resolve_orb_click_action("processing") == "stop_now"
        assert resolve_orb_click_action("muted") == "toggle_mute"
        assert resolve_orb_click_action("idle") == "push_to_talk"
        assert json.loads(format_action_event("set_mode", "brief")) == {"action": "set_mode", "value": "brief"}


# =============================================================================
# 6. WINDOWS LIVE PTY, SPEAKERS, VOLUME, PYPROJECT MARKERS & DOCTOR
# =============================================================================


class TestWindowsLivePTYDoctorAndPackaging:
    def test_live_pty_uses_faster_whisper_conpty_inject_and_win_volume(self, tmp_path: Path, monkeypatch):
        import perla.live_pty as live_mod
        from perla.config import load_config
        from perla.stt.faster_whisper_engine import FasterWhisperEngine

        monkeypatch.setattr(sys, "platform", "win32")

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "ui": {"enabled": False},
                    "conversation": {"vad_enabled": False},
                    "gateway": {"voice_style_prompt": False},
                }
            ),
            encoding="utf-8",
        )
        app = live_mod.PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        assert isinstance(app.stt, FasterWhisperEngine)

        # ConPTY prompt injection writes text + \r
        writes: list[str] = []
        app._win_pty = types.SimpleNamespace(write=writes.append)
        app._inject_prompt("! explain this bug")
        assert writes == ["explain this bug", "\r"]

        # Windows speaker detection
        fake_sd = types.ModuleType("sounddevice")
        fake_sd.default = types.SimpleNamespace(device=[0, 1])  # type: ignore[attr-defined]
        fake_sd.query_devices = lambda dev, kind=None: {"name": "Speakers (Realtek(R) Audio)"}  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
        assert live_mod.is_using_builtin_speakers() is True

        fake_sd.query_devices = lambda dev, kind=None: {"name": "Headphones (AirPods Pro Stereo)"}  # type: ignore[attr-defined]
        assert live_mod.is_using_builtin_speakers() is False

        # Quick volume command on Windows calls PowerShell and never osascript
        ps_calls: list[list[str]] = []
        monkeypatch.setattr(
            live_mod.subprocess,
            "Popen",
            lambda cmd, **kw: ps_calls.append(list(cmd)) or MagicMock(),
        )
        monkeypatch.setattr(
            live_mod.MultiCLIGateway,
            "_osascript",
            staticmethod(lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no osascript on win32"))),
        )
        assert app._handle_quick_command("volume up") is True
        assert len(ps_calls) == 1 and ps_calls[0][0] == "powershell"

    def test_run_windows_pty_spawns_conpty_and_shuts_down_cleanly(self, tmp_path: Path, monkeypatch):
        import perla.live_pty as live_mod
        from perla.config import load_config

        monkeypatch.setattr(sys, "platform", "win32")

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            yaml.safe_dump({"ui": {"enabled": False}, "conversation": {"vad_enabled": False}}),
            encoding="utf-8",
        )
        app = live_mod.PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        monkeypatch.setattr(app, "_start_voice_stack", lambda: None)
        monkeypatch.setattr(app.capture, "stop", lambda: None)
        monkeypatch.setattr(app.playback, "stop", lambda: None)
        monkeypatch.setattr(app.hud, "stop", lambda: None)

        spawned_cmds: list[list[str]] = []

        class FakePtyProcess:
            exitstatus = 0

            def __init__(self):
                self._chunks = ["hello from winpty\n"]
                self._alive = True

            def isalive(self):
                return self._alive

            def read(self, size=4096):
                if self._chunks:
                    return self._chunks.pop(0)
                self._alive = False
                raise EOFError

            def write(self, data):
                pass

            def terminate(self):
                self._alive = False

            def close(self):
                self._alive = False

        fake_winpty = types.ModuleType("winpty")
        fake_winpty.PtyProcess = types.SimpleNamespace(  # type: ignore[attr-defined]
            spawn=lambda cmd, dimensions=None: spawned_cmds.append(list(cmd)) or FakePtyProcess()
        )
        monkeypatch.setitem(sys.modules, "winpty", fake_winpty)
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

        rc = app._run_windows_pty(["agy"])
        assert rc == 0
        assert spawned_cmds == [["agy"]]
        assert app._stop_event.is_set() is True

    def test_pyproject_platform_dependency_markers(self):
        import tomllib

        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        deps: list[str] = data["project"]["dependencies"]

        def find_dep(pkg: str) -> str:
            for item in deps:
                if item.lower().startswith(pkg.lower()):
                    return item
            raise AssertionError(f"Dependency {pkg!r} not found in pyproject.toml")

        mlx_w = find_dep("mlx-whisper")
        mlx_a = find_dep("mlx-audio")
        assert "sys_platform == 'darwin'" in mlx_w and "platform_machine == 'arm64'" in mlx_w
        assert "sys_platform == 'darwin'" in mlx_a and "platform_machine == 'arm64'" in mlx_a

        for win_pkg in ("faster-whisper", "pywinpty", "pillow", "pyautogui"):
            spec = find_dep(win_pkg)
            assert "sys_platform == 'win32'" in spec

        for shared_pkg in ("edge-tts", "onnxruntime", "sounddevice", "soundfile", "numpy", "pyyaml", "rich", "kokoro-onnx"):
            spec = find_dep(shared_pkg)
            assert ";" not in spec

    def test_perla_doctor_windows_checks(self, monkeypatch):
        import perla.doctor as doc_mod

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(doc_mod.AudioCapture, "check_microphone", staticmethod(lambda: (True, "USB Mic (48000 Hz)")))
        monkeypatch.setattr(doc_mod.AudioCapture, "_resolve_input_device", lambda self: 0)
        monkeypatch.setattr(doc_mod, "is_using_builtin_speakers", lambda: True)
        monkeypatch.setattr(
            doc_mod.importlib.util,
            "find_spec",
            lambda name: object() if name in ("faster_whisper", "edge_tts", "tkinter", "winpty") else None,
        )
        monkeypatch.setattr(
            doc_mod.shutil,
            "which",
            lambda name: f"C:\\Tools\\{name}.exe" if name in ("ffmpeg", "agy") else None,
        )

        report = doc_mod.run_doctor(REPO_ROOT / "config.yaml", check_screen=False)
        by_name = {c["name"]: c for c in report["checks"]}

        assert "Microphone" in by_name and by_name["Microphone"]["ok"] is True
        assert "Faster-Whisper STT" in by_name and by_name["Faster-Whisper STT"]["ok"] is True
        assert "Silero ONNX VAD" in by_name and by_name["Silero ONNX VAD"]["ok"] is True
        assert "TTS Engine" in by_name and by_name["TTS Engine"]["ok"] is True
        assert "Windows HUD" in by_name and by_name["Windows HUD"]["ok"] is True
        assert "Windows ConPTY (pywinpty)" in by_name and by_name["Windows ConPTY (pywinpty)"]["ok"] is True
        assert "CLI Backends" in by_name and by_name["CLI Backends"]["ok"] is True
        assert report["ok"] is True
