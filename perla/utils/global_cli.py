"""Cross-platform global CLI installer for Perla (macOS, Linux, Windows).

Registers `perla`, `perla-live`, `perla-setup`, `perla-doctor`, `perla-bridge`,
and `perla-dashboard` globally so they can be invoked from ANY directory:
- macOS / Linux (POSIX): atomic symlinks in `~/.local/bin` + idempotent,
  symlink-safe, mode-preserving `# >>> perla-path >>>` block in `~/.zshrc` / `~/.bashrc`.
- Windows (`win32`): clean `.cmd` launcher shims in `%LOCALAPPDATA%\\Perla\\bin` +
  idempotent User `PATH` registration in `HKCU\\Environment`.
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Optional

GLOBAL_COMMANDS: tuple[str, ...] = (
    "perla",
    "perla-live",
    "perla-setup",
    "perla-doctor",
    "perla-bridge",
    "perla-dashboard",
)

PATH_MARKER_START = "# >>> perla-path >>>"
PATH_MARKER_END = "# <<< perla-path <<<"

WinPathUpdater = Callable[[Path, bool], bool]


def _is_windows(platform_name: Optional[str] = None) -> bool:
    plat = (platform_name or sys.platform).strip().lower()
    return plat.startswith("win")


def discover_venv_bin_dir() -> Path:
    """Auto-discover the active Python environment's script/bin directory.

    Prefers `Path(sys.executable).parent` (resolved) over `Path(sys.executable).resolve().parent`
    so virtualenvs whose `python` binary is a symlink (e.g. `uv venv` / `venv`) keep pointing
    at `.venv/bin` (or `.venv\\Scripts`) where console entrypoints live.
    """
    raw_parent = Path(sys.executable).parent
    try:
        raw_parent_resolved = raw_parent.resolve()
    except OSError:
        raw_parent_resolved = raw_parent

    if any(
        (raw_parent_resolved / name).exists()
        or (raw_parent_resolved / f"{name}.exe").exists()
        or (raw_parent_resolved / f"{name}.cmd").exists()
        for name in GLOBAL_COMMANDS
    ):
        return raw_parent_resolved

    try:
        exe_resolved_parent = Path(sys.executable).resolve().parent
    except OSError:
        exe_resolved_parent = raw_parent_resolved

    if any(
        (exe_resolved_parent / name).exists()
        or (exe_resolved_parent / f"{name}.exe").exists()
        or (exe_resolved_parent / f"{name}.cmd").exists()
        for name in GLOBAL_COMMANDS
    ):
        return exe_resolved_parent

    return raw_parent_resolved


def default_bin_dir(
    platform_name: Optional[str] = None,
    *,
    home_dir: Optional[Path] = None,
    localappdata_dir: Optional[Path] = None,
) -> Path:
    """Return the default per-user global bin directory for the target platform."""
    home = (home_dir or Path.home()).expanduser()
    if _is_windows(platform_name):
        base = (
            Path(localappdata_dir).expanduser()
            if localappdata_dir is not None
            else Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
        )
        return base / "Perla" / "bin"
    return home / ".local" / "bin"


def default_posix_rc_paths(
    *,
    home_dir: Optional[Path] = None,
    shell_env: Optional[str] = None,
    platform_name: Optional[str] = None,
) -> list[Path]:
    """Return the user's POSIX shell RC file(s) (`~/.zshrc` and/or `~/.bashrc`)."""
    home = (home_dir or Path.home()).expanduser()
    shell = (shell_env if shell_env is not None else os.environ.get("SHELL", "")).strip().lower()
    plat = (platform_name or sys.platform).strip().lower()

    zshrc = home / ".zshrc"
    bashrc = home / ".bashrc"
    paths: list[Path] = []

    if shell.endswith("zsh"):
        paths.append(zshrc)
        if bashrc.exists() or bashrc.is_symlink():
            paths.append(bashrc)
    elif shell.endswith("bash"):
        paths.append(bashrc)
        if zshrc.exists() or zshrc.is_symlink():
            paths.append(zshrc)
    else:
        if zshrc.exists() or zshrc.is_symlink():
            paths.append(zshrc)
        if bashrc.exists() or bashrc.is_symlink():
            paths.append(bashrc)
        if not paths:
            paths.append(zshrc if plat == "darwin" else bashrc)
    return paths


def _atomic_write_text_preserve_mode(target: Path, content: str) -> None:
    """Atomically write UTF-8 text while preserving the target file's POSIX permissions."""
    target.parent.mkdir(parents=True, exist_ok=True)
    existing_mode: Optional[int] = None
    if os.name == "posix" and target.exists():
        try:
            existing_mode = target.stat().st_mode & 0o777
        except OSError:
            existing_mode = None

    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        if existing_mode is not None and os.name == "posix":
            try:
                os.chmod(tmp, existing_mode)
            except OSError:
                pass
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _escape_posix_double_quoted(value: str) -> str:
    if any(ch in value for ch in ("\n", "\r", "\x00")):
        raise ValueError(f"Unsafe control character in path: {value!r}")
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("$", "\\$")
        .replace("`", "\\`")
    )


def _build_posix_path_block(bin_dir: Path) -> str:
    default_local_bin = (Path.home() / ".local" / "bin").resolve(strict=False)
    resolved = bin_dir.expanduser().resolve(strict=False)
    if resolved == default_local_bin:
        export_entry = "$HOME/.local/bin"
    else:
        export_entry = _escape_posix_double_quoted(str(resolved))
    return (
        f"{PATH_MARKER_START}\n"
        f'case ":$PATH:" in\n'
        f'  *":{export_entry}:"*) ;;\n'
        f'  *) export PATH="{export_entry}:$PATH" ;;\n'
        f"esac\n"
        f"{PATH_MARKER_END}"
    )


def _upsert_rc_path_block(rc_path: Path, block: str) -> tuple[Path, bool]:
    """Idempotently insert or update `# >>> perla-path >>>` in `rc_path`.

    Resolves symlinked dotfiles via `.resolve()` so dotfile managers (e.g. GNU Stow)
    keep their symlinks intact, and preserves original file permissions.
    """
    target_rc = Path(rc_path).expanduser()
    if target_rc.is_symlink():
        target_rc = target_rc.resolve(strict=False)

    orig = target_rc.read_text(encoding="utf-8", errors="replace") if target_rc.is_file() else ""
    if PATH_MARKER_START in orig and PATH_MARKER_END in orig:
        lines = orig.splitlines()
        out_lines: list[str] = []
        in_block = False
        replaced = False
        for line in lines:
            if line.strip() == PATH_MARKER_START:
                in_block = True
                if not replaced:
                    out_lines.extend(block.splitlines())
                    replaced = True
                continue
            if in_block and line.strip() == PATH_MARKER_END:
                in_block = False
                continue
            if not in_block:
                out_lines.append(line)
        new_rc = "\n".join(out_lines) + "\n"
    else:
        base = orig
        if base and not base.endswith("\n"):
            base = base + "\n"
        sep = "\n" if base.strip() else ""
        new_rc = f"{base}{sep}{block}\n"

    if new_rc == orig and target_rc.is_file():
        return target_rc, False

    _atomic_write_text_preserve_mode(target_rc, new_rc)
    return target_rc, True


def _remove_rc_path_block(rc_path: Path) -> tuple[Path, bool]:
    """Remove `# >>> perla-path >>>` block from `rc_path` if present (symlink- & mode-safe)."""
    target_rc = Path(rc_path).expanduser()
    if target_rc.is_symlink():
        target_rc = target_rc.resolve(strict=False)

    if not target_rc.is_file():
        return target_rc, False

    orig = target_rc.read_text(encoding="utf-8", errors="replace")
    if PATH_MARKER_START not in orig or PATH_MARKER_END not in orig:
        return target_rc, False

    lines = orig.splitlines()
    out_lines: list[str] = []
    in_block = False
    removed = False
    for line in lines:
        if line.strip() == PATH_MARKER_START:
            in_block = True
            removed = True
            continue
        if in_block and line.strip() == PATH_MARKER_END:
            in_block = False
            continue
        if not in_block:
            out_lines.append(line)

    if not removed:
        return target_rc, False

    while out_lines and not out_lines[-1].strip() and (not orig.endswith("\n\n")):
        out_lines.pop()

    new_rc = ("\n".join(out_lines) + "\n") if out_lines else ""
    _atomic_write_text_preserve_mode(target_rc, new_rc)
    return target_rc, True


def _validate_child_target(bin_dir_resolved: Path, filename: str) -> Path:
    """Ensure `filename` stays strictly inside `bin_dir_resolved` (no traversal)."""
    if not filename or "/" in filename or "\\" in filename or filename in (".", ".."):
        raise ValueError(f"Unsafe command filename: {filename!r}")
    candidate = bin_dir_resolved / filename
    if candidate.parent.resolve(strict=False) != bin_dir_resolved:
        raise ValueError(f"Refused symlink traversal outside {bin_dir_resolved}: {candidate}")
    return candidate


def _atomic_symlink(src: Path, dst: Path) -> None:
    """Atomically create or replace a POSIX symlink at `dst` pointing to `src`."""
    if dst.exists() and not dst.is_symlink() and dst.is_dir():
        raise IsADirectoryError(f"Refused to overwrite directory at {dst}")
    tmp_link = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        try:
            tmp_link.unlink(missing_ok=True)
        except OSError:
            pass
        os.symlink(str(src), str(tmp_link))
        os.replace(tmp_link, dst)
    except Exception:
        try:
            tmp_link.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _paths_same_location(src: Path, dst: Path, *, windows: bool = False) -> bool:
    """Return True if `src` and `dst` refer to the exact same filesystem path."""
    if src == dst:
        return True
    try:
        src_res = src.resolve(strict=False)
        dst_res = dst.resolve(strict=False)
    except OSError:
        src_res, dst_res = src, dst
    if src_res == dst_res:
        return True
    if windows:
        if os.path.normcase(os.path.normpath(str(src))) == os.path.normcase(
            os.path.normpath(str(dst))
        ):
            return True
        if os.path.normcase(os.path.normpath(str(src_res))) == os.path.normcase(
            os.path.normpath(str(dst_res))
        ):
            return True
    return False


def _looks_like_perla_file(path: Path) -> bool:
    """Return True if a regular file looks like a Perla entrypoint script or `.cmd` shim."""
    try:
        if not path.is_file():
            return False
        with path.open("rb") as fh:
            head = fh.read(1024)
        return b"perla" in head.lower()
    except OSError:
        return False


def build_windows_cmd_shim(executable_path: Path | str) -> str:
    """Build a clean, safely escaped Windows `.cmd` launcher shim."""
    raw = str(executable_path).strip()
    if not raw or any(ch in raw for ch in ("\r", "\n", "\x00", '"')):
        raise ValueError(f"Unsafe Windows executable path for .cmd shim: {executable_path!r}")
    # Escape `%` as `%%` so cmd.exe does not expand environment variables in paths,
    # and disable delayed expansion so paths containing `!` work even when enabled globally.
    escaped = raw.replace("%", "%%")
    return f'@echo off\r\nsetlocal DisableDelayedExpansion\r\n"{escaped}" %*\r\n'


def _update_windows_user_path(target_dir: Path, remove: bool = False) -> bool:
    """Idempotently add or remove `target_dir` in Windows `HKCU\\Environment\\Path`."""
    if sys.platform != "win32":
        return False

    import winreg  # type: ignore[import-not-found]

    target_str = str(target_dir.expanduser())
    norm_target = os.path.normcase(os.path.normpath(target_str.strip()))

    with winreg.OpenKey(
        winreg.HKEY_CURRENT_USER,
        "Environment",
        0,
        winreg.KEY_READ | winreg.KEY_SET_VALUE,
    ) as key:
        try:
            current_val, reg_type = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            current_val, reg_type = "", winreg.REG_EXPAND_SZ

        entries = [seg.strip() for seg in str(current_val or "").split(";") if seg.strip()]
        normalized = [os.path.normcase(os.path.normpath(seg)) for seg in entries]

        if remove:
            filtered = [
                seg
                for seg, norm in zip(entries, normalized)
                if norm != norm_target
            ]
            if len(filtered) == len(entries):
                return False
            new_val = ";".join(filtered)
        else:
            if norm_target in normalized:
                return False
            new_val = ";".join([*entries, target_str])

        winreg.SetValueEx(key, "Path", 0, reg_type, new_val)

    # Best-effort WM_SETTINGCHANGE broadcast so new terminals pick up the updated PATH
    try:
        import ctypes

        HWND_BROADCAST = 0xFFFF
        WM_SETTINGCHANGE = 0x001A
        SMTO_ABORTIFHUNG = 0x0002
        ctypes.windll.user32.SendMessageTimeoutW(  # type: ignore[attr-defined]
            HWND_BROADCAST,
            WM_SETTINGCHANGE,
            0,
            "Environment",
            SMTO_ABORTIFHUNG,
            2000,
            None,
        )
    except Exception:
        pass
    return True


def _resolve_windows_command_source(venv_bin_dir: Path, cmd: str) -> Optional[Path]:
    for candidate in (
        venv_bin_dir / f"{cmd}.exe",
        venv_bin_dir / f"{cmd}.cmd",
        venv_bin_dir / cmd,
    ):
        if candidate.is_file():
            return candidate.parent.resolve(strict=False) / candidate.name
    return None


def install_global_commands(
    *,
    venv_bin_dir: Path | None = None,
    bin_dir: Path | None = None,
    rc_paths: list[Path] | None = None,
    update_path: bool = True,
    platform_name: str | None = None,
    win_path_updater: WinPathUpdater | None = None,
) -> dict[str, Any]:
    """Install Perla CLI commands globally on macOS, Linux, or Windows.

    Returns a structured dict:
    `{"ok": bool, "installed": [...], "bin_dir": str, "path_updated": bool, "rc_files": [...], "message": str}`.
    """
    source_bin_dir = (
        Path(venv_bin_dir).expanduser().resolve(strict=False)
        if venv_bin_dir is not None
        else discover_venv_bin_dir()
    )
    target_bin_dir = (
        Path(bin_dir).expanduser()
        if bin_dir is not None
        else default_bin_dir(platform_name)
    )
    target_bin_dir.mkdir(parents=True, exist_ok=True)
    bin_dir_resolved = target_bin_dir.resolve()

    installed: list[str] = []
    already_installed: list[str] = []
    skipped_collisions: list[str] = []
    updated_rc_files: list[str] = []
    path_updated = False

    if _is_windows(platform_name):
        for cmd in GLOBAL_COMMANDS:
            src = _resolve_windows_command_source(source_bin_dir, cmd)
            if src is None:
                continue
            dst = _validate_child_target(bin_dir_resolved, f"{cmd}.cmd")
            if _paths_same_location(src, dst, windows=True) or (
                src.suffix.lower() in (".exe", ".cmd", ".bat")
                and _paths_same_location(src.parent, dst.parent, windows=True)
            ):
                already_installed.append(cmd)
                installed.append(cmd)
                continue
            if dst.exists() or dst.is_symlink():
                if not dst.is_file() or not _looks_like_perla_file(dst):
                    skipped_collisions.append(cmd)
                    continue
            shim = build_windows_cmd_shim(src)
            _atomic_write_bytes(dst, shim.encode("utf-8"))
            installed.append(cmd)

        if not installed:
            if skipped_collisions:
                return {
                    "ok": False,
                    "installed": [],
                    "already_installed": [],
                    "skipped_collisions": skipped_collisions,
                    "bin_dir": str(bin_dir_resolved),
                    "path_updated": False,
                    "rc_files": [],
                    "message": (
                        f"Refused to overwrite existing non-Perla file(s) in {bin_dir_resolved}: "
                        f"{', '.join(skipped_collisions)}."
                    ),
                }
            return {
                "ok": False,
                "installed": [],
                "already_installed": [],
                "skipped_collisions": [],
                "bin_dir": str(bin_dir_resolved),
                "path_updated": False,
                "rc_files": [],
                "message": (
                    f"No Perla CLI commands found in {source_bin_dir}. "
                    "Install Perla into your virtual environment first (`pip install -e .`)."
                ),
            }

        if update_path:
            updater = win_path_updater or _update_windows_user_path
            path_updated = bool(updater(bin_dir_resolved, False))

        newly_shimmed = [c for c in installed if c not in already_installed]
        if newly_shimmed and already_installed:
            msg = (
                f"Installed {len(newly_shimmed)} global Perla command shim(s) in {bin_dir_resolved} "
                f"({', '.join(newly_shimmed)}); {len(already_installed)} already in place "
                f"({', '.join(already_installed)})."
            )
        elif already_installed:
            msg = (
                f"{len(already_installed)} Perla command(s) already globally installed in place in "
                f"{bin_dir_resolved} ({', '.join(already_installed)})."
            )
        else:
            msg = (
                f"Installed {len(installed)} global Perla command shim(s) in {bin_dir_resolved} "
                f"({', '.join(installed)})."
            )
        if skipped_collisions:
            msg += (
                f" Warning: skipped existing non-Perla file(s) without overwriting: "
                f"{', '.join(skipped_collisions)}."
            )
        if update_path:
            if path_updated:
                msg += " Added to User PATH — open a new terminal to run `perla-live` from any folder."
            else:
                msg += " User PATH already includes this directory."
        return {
            "ok": True,
            "installed": installed,
            "already_installed": already_installed,
            "skipped_collisions": skipped_collisions,
            "bin_dir": str(bin_dir_resolved),
            "path_updated": path_updated,
            "rc_files": updated_rc_files,
            "message": msg,
        }

    # POSIX (macOS / Linux)
    for cmd in GLOBAL_COMMANDS:
        src_cand = source_bin_dir / cmd
        if not src_cand.is_file():
            continue
        src = src_cand.parent.resolve(strict=False) / src_cand.name
        dst = _validate_child_target(bin_dir_resolved, cmd)
        if _paths_same_location(src, dst, windows=False):
            already_installed.append(cmd)
            installed.append(cmd)
            continue
        if dst.exists() and not dst.is_symlink():
            if not dst.is_file() or not _looks_like_perla_file(dst):
                skipped_collisions.append(cmd)
                continue
        _atomic_symlink(src, dst)
        installed.append(cmd)

    if not installed:
        if skipped_collisions:
            return {
                "ok": False,
                "installed": [],
                "already_installed": [],
                "skipped_collisions": skipped_collisions,
                "bin_dir": str(bin_dir_resolved),
                "path_updated": False,
                "rc_files": [],
                "message": (
                    f"Refused to overwrite existing non-Perla binary(ies) in {bin_dir_resolved}: "
                    f"{', '.join(skipped_collisions)}."
                ),
            }
        return {
            "ok": False,
            "installed": [],
            "already_installed": [],
            "skipped_collisions": [],
            "bin_dir": str(bin_dir_resolved),
            "path_updated": False,
            "rc_files": [],
            "message": (
                f"No Perla CLI commands found in {source_bin_dir}. "
                "Install Perla into your virtual environment first (`pip install -e .`)."
            ),
        }

    if update_path:
        block = _build_posix_path_block(bin_dir_resolved)
        targets = (
            list(rc_paths)
            if rc_paths is not None
            else default_posix_rc_paths(platform_name=platform_name)
        )
        for rc in targets:
            resolved_rc, changed = _upsert_rc_path_block(rc, block)
            updated_rc_files.append(str(resolved_rc))
            if changed:
                path_updated = True

    newly_linked = [c for c in installed if c not in already_installed]
    if newly_linked and already_installed:
        msg = (
            f"Linked {len(newly_linked)} global Perla command(s) into {bin_dir_resolved} "
            f"({', '.join(newly_linked)}); {len(already_installed)} already in place "
            f"({', '.join(already_installed)})."
        )
    elif already_installed:
        msg = (
            f"{len(already_installed)} Perla command(s) already globally installed in place in "
            f"{bin_dir_resolved} ({', '.join(already_installed)})."
        )
    else:
        msg = (
            f"Linked {len(installed)} global Perla command(s) into {bin_dir_resolved} "
            f"({', '.join(installed)})."
        )
    if skipped_collisions:
        msg += (
            f" Warning: skipped existing non-Perla file(s) without overwriting: "
            f"{', '.join(skipped_collisions)}."
        )
    if updated_rc_files:
        if path_updated:
            msg += (
                f" Updated PATH in {', '.join(updated_rc_files)} — "
                "restart your terminal or source your shell RC file to run `perla-live` from any folder."
            )
        else:
            msg += f" PATH already configured in {', '.join(updated_rc_files)}."
    return {
        "ok": True,
        "installed": installed,
        "already_installed": already_installed,
        "skipped_collisions": skipped_collisions,
        "bin_dir": str(bin_dir_resolved),
        "path_updated": path_updated,
        "rc_files": updated_rc_files,
        "message": msg,
    }


def uninstall_global_commands(
    *,
    bin_dir: Path | None = None,
    rc_paths: list[Path] | None = None,
    update_path: bool = True,
    platform_name: str | None = None,
    win_path_updater: WinPathUpdater | None = None,
) -> dict[str, Any]:
    """Remove Perla global CLI symlinks/shims and `# >>> perla-path >>>` / User PATH entries."""
    target_bin_dir = (
        Path(bin_dir).expanduser()
        if bin_dir is not None
        else default_bin_dir(platform_name)
    )
    bin_dir_resolved = target_bin_dir.resolve(strict=False)

    removed: list[str] = []
    updated_rc_files: list[str] = []
    path_updated = False

    if _is_windows(platform_name):
        if bin_dir_resolved.is_dir():
            for cmd in GLOBAL_COMMANDS:
                dst = _validate_child_target(bin_dir_resolved, f"{cmd}.cmd")
                if dst.is_file():
                    try:
                        dst.unlink()
                        removed.append(cmd)
                    except OSError:
                        pass
        if update_path:
            updater = win_path_updater or _update_windows_user_path
            path_updated = bool(updater(bin_dir_resolved, True))

        msg = (
            f"Removed {len(removed)} global Perla shim(s) from {bin_dir_resolved}."
            if removed
            else f"No global Perla shims found in {bin_dir_resolved}."
        )
        if path_updated:
            msg += " Removed directory from User PATH."
        return {
            "ok": True,
            "removed": removed,
            "bin_dir": str(bin_dir_resolved),
            "path_updated": path_updated,
            "rc_files": updated_rc_files,
            "message": msg,
        }

    # POSIX (macOS / Linux)
    if bin_dir_resolved.is_dir():
        for cmd in GLOBAL_COMMANDS:
            dst = _validate_child_target(bin_dir_resolved, cmd)
            if dst.is_symlink():
                try:
                    dst.unlink()
                    removed.append(cmd)
                except OSError:
                    pass

    if update_path:
        targets = (
            list(rc_paths)
            if rc_paths is not None
            else default_posix_rc_paths(platform_name=platform_name)
        )
        for rc in targets:
            resolved_rc, changed = _remove_rc_path_block(rc)
            if changed:
                updated_rc_files.append(str(resolved_rc))
                path_updated = True

    msg = (
        f"Removed {len(removed)} global Perla symlink(s) from {bin_dir_resolved}."
        if removed
        else f"No global Perla symlinks found in {bin_dir_resolved}."
    )
    if updated_rc_files:
        msg += f" Cleaned PATH marker block from {', '.join(updated_rc_files)}."
    return {
        "ok": True,
        "removed": removed,
        "bin_dir": str(bin_dir_resolved),
        "path_updated": path_updated,
        "rc_files": updated_rc_files,
        "message": msg,
    }


def is_global_command_available(
    cmd: str = "perla-live",
    *,
    bin_dir: Path | None = None,
    platform_name: str | None = None,
) -> bool:
    """Return True if `cmd` is globally runnable on `PATH` (or present in `bin_dir`)."""
    if bin_dir is not None:
        base = Path(bin_dir).expanduser()
        if _is_windows(platform_name):
            return (base / f"{cmd}.cmd").is_file() or (base / f"{cmd}.exe").is_file()
        target = base / cmd
        return target.is_file() or target.is_symlink()
    return shutil.which(cmd) is not None
