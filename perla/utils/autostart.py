"""Opt-in login autostart helpers for macOS LaunchAgents and Windows Startup / Run registry.

NEVER invoked automatically — only installed or removed when the user explicitly runs
``perla-doctor --install-autostart`` or ``perla-doctor --uninstall-autostart``.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import sys
from pathlib import Path
from typing import Optional

MACOS_LAUNCHAGENT_LABEL = "com.perla.assistant"
WINDOWS_STARTUP_FILENAME = "PerlaAssistant.vbs"
WINDOWS_RUN_REG_PATH = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run"
WINDOWS_RUN_VALUE_NAME = "PerlaAssistant"


def resolve_perla_executable() -> str:
    """Resolve the best executable path to launch `perla-live --headless`."""
    found = shutil.which("perla-live")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "perla-live"
    if local_bin.is_file():
        return str(local_bin)
    return sys.executable


def build_headless_argv(
    executable: str,
    config_path: Optional[Path] = None,
    backend: Optional[str] = None,
) -> list[str]:
    """Build the command-line argv for headless menu-bar / tray startup."""
    exe = (executable or "").strip() or sys.executable
    if Path(exe).name.lower().startswith("python"):
        argv = [exe, "-m", "perla.live_pty", "--headless"]
    else:
        argv = [exe, "--headless"]

    if config_path is not None:
        argv.extend(["--config", str(Path(config_path).expanduser())])
    if backend and backend.strip():
        argv.extend(["--backend", backend.strip()])
    return argv


def build_macos_launchagent_plist(
    executable: str,
    config_path: Optional[Path] = None,
    *,
    backend: Optional[str] = None,
    label: str = MACOS_LAUNCHAGENT_LABEL,
    log_dir: Optional[Path] = None,
) -> str:
    """Generate a valid macOS LaunchAgent XML plist string for ``perla-live --headless``."""
    argv = build_headless_argv(executable, config_path=config_path, backend=backend)
    resolved_log_dir = (log_dir or (Path.home() / ".perla" / "logs")).expanduser()
    plist_dict = {
        "Label": label,
        "ProgramArguments": argv,
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ProcessType": "Interactive",
        "StandardOutPath": str(resolved_log_dir / "launchagent.out.log"),
        "StandardErrorPath": str(resolved_log_dir / "launchagent.err.log"),
    }
    return plistlib.dumps(plist_dict, fmt=plistlib.FMT_XML, sort_keys=True).decode("utf-8")


def _win_quote(arg: str) -> str:
    if not arg or any(ch in arg for ch in (' ', '\t', '"')):
        return '"' + arg.replace('"', '""') + '"'
    return arg


def build_windows_run_command(
    executable: str,
    config_path: Optional[Path] = None,
    *,
    backend: Optional[str] = None,
) -> str:
    """Build a Windows command string suitable for Startup scripts or HKCU\\...\\Run."""
    argv = build_headless_argv(executable, config_path=config_path, backend=backend)
    return " ".join(_win_quote(a) for a in argv)


def build_windows_startup_vbs(
    executable: str,
    config_path: Optional[Path] = None,
    *,
    backend: Optional[str] = None,
) -> str:
    """Generate a silent (hidden-console) VBScript launcher for the Windows Startup folder."""
    cmd = build_windows_run_command(executable, config_path=config_path, backend=backend)
    vbs_escaped = cmd.replace('"', '""')
    return (
        "' Perla Voice Assistant headless login launcher (opt-in)\r\n"
        'Set shell = CreateObject("WScript.Shell")\r\n'
        f'shell.Run "{vbs_escaped}", 0, False\r\n'
    )


def build_windows_startup_bat(
    executable: str,
    config_path: Optional[Path] = None,
    *,
    backend: Optional[str] = None,
) -> str:
    """Generate a lightweight `.bat` launcher for Windows Startup / Task Scheduler."""
    cmd = build_windows_run_command(executable, config_path=config_path, backend=backend)
    return f"@echo off\r\nstart \"\" /B {cmd}\r\n"


def get_autostart_path(
    *,
    platform: Optional[str] = None,
    home_dir: Optional[Path] = None,
    appdata_dir: Optional[Path] = None,
    label: str = MACOS_LAUNCHAGENT_LABEL,
) -> Path:
    """Return the standard per-user autostart file path for macOS or Windows."""
    plat = (platform or sys.platform).lower()
    home = (home_dir or Path.home()).expanduser()
    if plat == "win32":
        appdata = (
            appdata_dir
            if appdata_dir is not None
            else Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
        )
        return (
            Path(appdata)
            / "Microsoft"
            / "Windows"
            / "Start Menu"
            / "Programs"
            / "Startup"
            / WINDOWS_STARTUP_FILENAME
        )
    return home / "Library" / "LaunchAgents" / f"{label}.plist"


def install_autostart(
    config_path: Optional[Path] = None,
    *,
    executable: Optional[str] = None,
    backend: Optional[str] = None,
    platform: Optional[str] = None,
    home_dir: Optional[Path] = None,
    appdata_dir: Optional[Path] = None,
    label: str = MACOS_LAUNCHAGENT_LABEL,
) -> tuple[bool, Path, str]:
    """Write the opt-in login startup file for macOS LaunchAgents or Windows Startup folder."""
    plat = (platform or sys.platform).lower()
    exe = executable or resolve_perla_executable()
    target = get_autostart_path(
        platform=plat,
        home_dir=home_dir,
        appdata_dir=appdata_dir,
        label=label,
    )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if plat == "win32":
            content = build_windows_startup_vbs(exe, config_path=config_path, backend=backend)
            target.write_text(content, encoding="utf-8")
            msg = f"Installed Windows Startup launcher at {target}"
        elif plat == "darwin":
            log_dir = ((home_dir or Path.home()).expanduser()) / ".perla" / "logs"
            content = build_macos_launchagent_plist(
                exe,
                config_path=config_path,
                backend=backend,
                label=label,
                log_dir=log_dir,
            )
            target.write_text(content, encoding="utf-8")
            msg = (
                f"Installed macOS LaunchAgent at {target} "
                f"(activate now with: launchctl load -w {target})"
            )
        else:
            return False, target, f"Autostart is supported on macOS and Windows (current platform: {plat})"
        return True, target, msg
    except OSError as exc:
        return False, target, f"Failed to install autostart at {target}: {exc}"


def uninstall_autostart(
    *,
    platform: Optional[str] = None,
    home_dir: Optional[Path] = None,
    appdata_dir: Optional[Path] = None,
    label: str = MACOS_LAUNCHAGENT_LABEL,
) -> tuple[bool, Path, str]:
    """Remove the per-user login startup file if present."""
    plat = (platform or sys.platform).lower()
    target = get_autostart_path(
        platform=plat,
        home_dir=home_dir,
        appdata_dir=appdata_dir,
        label=label,
    )
    if not target.exists():
        return True, target, f"No autostart file found at {target} (already removed)"
    try:
        target.unlink()
        return True, target, f"Removed autostart file at {target}"
    except OSError as exc:
        return False, target, f"Failed to remove autostart file {target}: {exc}"
