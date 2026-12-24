"""Comprehensive unmocked tests for cross-platform global CLI installer & CWD-independent config."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from perla.config import resolve_base_dir, resolve_default_config_path
from perla.setup_wizard import run_setup_wizard
from perla.utils.global_cli import (
    GLOBAL_COMMANDS,
    PATH_MARKER_END,
    PATH_MARKER_START,
    build_windows_cmd_shim,
    install_global_commands,
    is_global_command_available,
    uninstall_global_commands,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_fake_posix_venv_bin(base: Path) -> Path:
    venv_bin = base / "venv" / "bin"
    venv_bin.mkdir(parents=True, exist_ok=True)
    for cmd in GLOBAL_COMMANDS:
        script = venv_bin / cmd
        script.write_text(f"#!/usr/bin/env sh\necho {cmd}\n", encoding="utf-8")
        if os.name == "posix":
            os.chmod(script, 0o755)
    return venv_bin


def _make_fake_windows_venv_scripts(base: Path) -> Path:
    scripts = base / "venv" / "Scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    for cmd in GLOBAL_COMMANDS:
        exe = scripts / f"{cmd}.exe"
        exe.write_bytes(b"MZfake")
    return scripts


class TestPosixGlobalCliInstaller:
    @pytest.mark.skipif(os.name != "posix", reason="POSIX symlink & chmod semantics")
    def test_install_idempotent_preserves_rc_and_mode_and_uninstall_cleans_up(self, tmp_path: Path):
        venv_bin = _make_fake_posix_venv_bin(tmp_path)
        bin_dir = tmp_path / "local_bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        # Keep an unrelated binary in bin_dir to verify uninstall never touches it
        unrelated = bin_dir / "my-other-tool"
        unrelated.write_text("#!/bin/sh\n", encoding="utf-8")

        zshrc = tmp_path / ".zshrc"
        zshrc.write_text("# Existing user config\nexport FOO=bar\n", encoding="utf-8")
        os.chmod(zshrc, 0o640)

        # First install
        res1 = install_global_commands(
            venv_bin_dir=venv_bin,
            bin_dir=bin_dir,
            rc_paths=[zshrc],
            update_path=True,
            platform_name="darwin",
        )
        assert res1["ok"] is True
        assert set(res1["installed"]) == set(GLOBAL_COMMANDS)
        assert len(res1["installed"]) == 6
        assert res1["path_updated"] is True
        assert str(zshrc) in res1["rc_files"]

        for cmd in GLOBAL_COMMANDS:
            link = bin_dir / cmd
            assert link.is_symlink()
            assert link.resolve() == (venv_bin / cmd).resolve()

        rc_text = zshrc.read_text(encoding="utf-8")
        assert "# Existing user config" in rc_text
        assert "export FOO=bar" in rc_text
        assert rc_text.count(PATH_MARKER_START) == 1
        assert rc_text.count(PATH_MARKER_END) == 1
        assert 'case ":$PATH:" in' in rc_text
        assert stat.S_IMODE(zshrc.stat().st_mode) == 0o640

        # Second install (idempotent: still 1 marker block, path_updated=False)
        res2 = install_global_commands(
            venv_bin_dir=venv_bin,
            bin_dir=bin_dir,
            rc_paths=[zshrc],
            update_path=True,
            platform_name="darwin",
        )
        assert res2["ok"] is True
        assert res2["path_updated"] is False
        rc_text_2 = zshrc.read_text(encoding="utf-8")
        assert rc_text_2.count(PATH_MARKER_START) == 1
        assert rc_text_2.count(PATH_MARKER_END) == 1
        assert rc_text_2 == rc_text

        # Helper availability check
        assert is_global_command_available("perla-live", bin_dir=bin_dir, platform_name="darwin")

        # Uninstall cleans up all 6 symlinks and marker block without touching unrelated content
        un = uninstall_global_commands(
            bin_dir=bin_dir,
            rc_paths=[zshrc],
            update_path=True,
            platform_name="darwin",
        )
        assert un["ok"] is True
        assert set(un["removed"]) == set(GLOBAL_COMMANDS)
        assert un["path_updated"] is True
        for cmd in GLOBAL_COMMANDS:
            assert not (bin_dir / cmd).exists()
            assert not (bin_dir / cmd).is_symlink()
        assert unrelated.is_file()

        rc_after = zshrc.read_text(encoding="utf-8")
        assert "# Existing user config" in rc_after
        assert "export FOO=bar" in rc_after
        assert PATH_MARKER_START not in rc_after
        assert PATH_MARKER_END not in rc_after
        assert stat.S_IMODE(zshrc.stat().st_mode) == 0o640

    @pytest.mark.skipif(os.name != "posix", reason="POSIX symlink semantics")
    def test_symlinked_dotfile_is_preserved_not_replaced(self, tmp_path: Path):
        venv_bin = _make_fake_posix_venv_bin(tmp_path)
        bin_dir = tmp_path / "bin"

        dotfiles = tmp_path / "dotfiles"
        dotfiles.mkdir()
        real_zshrc = dotfiles / "zshrc"
        real_zshrc.write_text("# Managed by GNU Stow\n", encoding="utf-8")
        os.chmod(real_zshrc, 0o600)

        symlink_zshrc = tmp_path / ".zshrc"
        os.symlink(real_zshrc, symlink_zshrc)

        res = install_global_commands(
            venv_bin_dir=venv_bin,
            bin_dir=bin_dir,
            rc_paths=[symlink_zshrc],
            update_path=True,
            platform_name="linux",
        )
        assert res["ok"] is True
        assert symlink_zshrc.is_symlink()
        assert symlink_zshrc.resolve() == real_zshrc.resolve()
        assert PATH_MARKER_START in real_zshrc.read_text(encoding="utf-8")
        assert stat.S_IMODE(real_zshrc.stat().st_mode) == 0o600

        # Uninstall also keeps symlink intact
        un = uninstall_global_commands(
            bin_dir=bin_dir,
            rc_paths=[symlink_zshrc],
            update_path=True,
            platform_name="linux",
        )
        assert un["ok"] is True
        assert symlink_zshrc.is_symlink()
        assert symlink_zshrc.resolve() == real_zshrc.resolve()
        assert PATH_MARKER_START not in real_zshrc.read_text(encoding="utf-8")
        assert "# Managed by GNU Stow" in real_zshrc.read_text(encoding="utf-8")

    def test_install_returns_error_when_venv_bin_has_no_perla_commands(self, tmp_path: Path):
        empty_venv = tmp_path / "empty_venv"
        empty_venv.mkdir()
        bin_dir = tmp_path / "bin"
        res = install_global_commands(
            venv_bin_dir=empty_venv,
            bin_dir=bin_dir,
            rc_paths=[tmp_path / ".zshrc"],
            update_path=True,
            platform_name="darwin",
        )
        assert res["ok"] is False
        assert res["installed"] == []
        assert not (tmp_path / ".zshrc").exists()

    @pytest.mark.skipif(os.name != "posix", reason="POSIX symlink semantics")
    def test_posix_same_source_and_target_dir_avoids_self_symlink_loop(self, tmp_path: Path):
        bin_dir = tmp_path / "local_bin"
        bin_dir.mkdir(parents=True)
        for cmd in GLOBAL_COMMANDS:
            script = bin_dir / cmd
            script.write_text(f"#!/usr/bin/env sh\n# perla entrypoint\necho {cmd}\n", encoding="utf-8")
            os.chmod(script, 0o755)

        zshrc = tmp_path / ".zshrc"
        res = install_global_commands(
            venv_bin_dir=bin_dir,
            bin_dir=bin_dir,
            rc_paths=[zshrc],
            update_path=True,
            platform_name="darwin",
        )
        assert res["ok"] is True
        assert set(res["installed"]) == set(GLOBAL_COMMANDS)
        assert set(res["already_installed"]) == set(GLOBAL_COMMANDS)
        assert res["skipped_collisions"] == []

        for cmd in GLOBAL_COMMANDS:
            target = bin_dir / cmd
            assert target.is_file()
            assert not target.is_symlink()
            # Must not raise ELOOP when reading/resolving
            assert f"echo {cmd}" in target.read_text(encoding="utf-8")

    @pytest.mark.skipif(os.name != "posix", reason="POSIX file/symlink semantics")
    def test_posix_refuses_to_clobber_unrelated_non_perla_binary(self, tmp_path: Path):
        venv_bin = _make_fake_posix_venv_bin(tmp_path)
        bin_dir = tmp_path / "local_bin"
        bin_dir.mkdir(parents=True)

        # Unrelated user binary named `perla` (does not mention perla)
        unrelated = bin_dir / "perla"
        unrelated_bytes = b"#!/bin/sh\necho custom-unrelated-binary\n"
        unrelated.write_bytes(unrelated_bytes)
        os.chmod(unrelated, 0o755)

        # Existing Perla Python entrypoint script at `perla-doctor` (mentions perla -> safe to replace)
        old_perla_script = bin_dir / "perla-doctor"
        old_perla_script.write_text(
            "#!/usr/bin/env python3\nfrom perla.doctor import main\nmain()\n",
            encoding="utf-8",
        )
        os.chmod(old_perla_script, 0o755)

        res = install_global_commands(
            venv_bin_dir=venv_bin,
            bin_dir=bin_dir,
            rc_paths=[tmp_path / ".zshrc"],
            update_path=True,
            platform_name="linux",
        )
        assert res["ok"] is True
        assert res["skipped_collisions"] == ["perla"]
        assert "perla" not in res["installed"]
        assert "perla-doctor" in res["installed"]
        assert "Warning" in res["message"]
        assert "perla" in res["message"]

        # Unrelated binary MUST be completely untouched and NOT a symlink
        assert not unrelated.is_symlink()
        assert unrelated.read_bytes() == unrelated_bytes

        # Old Perla script was cleanly replaced with symlink
        assert (bin_dir / "perla-doctor").is_symlink()
        assert (bin_dir / "perla-doctor").resolve() == (venv_bin / "perla-doctor").resolve()


class TestWindowsGlobalCliShims:
    def test_windows_cmd_shim_escaping_delayed_expansion_and_crlf(self):
        shim = build_windows_cmd_shim(r"C:\Users\Dev%1!bang!\perla\.venv\Scripts\perla-live.exe")
        assert shim == (
            "@echo off\r\n"
            "setlocal DisableDelayedExpansion\r\n"
            '"C:\\Users\\Dev%%1!bang!\\perla\\.venv\\Scripts\\perla-live.exe" %*\r\n'
        )

        with pytest.raises(ValueError):
            build_windows_cmd_shim('C:\\bad"path\\perla.exe')
        with pytest.raises(ValueError):
            build_windows_cmd_shim("C:\\bad\npath\\perla.exe")

    def test_windows_same_dir_avoids_cmd_recursion_and_refuses_non_perla_collision(
        self, tmp_path: Path
    ):
        # Case A: source_bin_dir == target_bin_dir with existing .cmd shims (no self-recursion)
        same_dir = tmp_path / "same_win_bin"
        same_dir.mkdir(parents=True)
        for cmd in GLOBAL_COMMANDS:
            (same_dir / f"{cmd}.cmd").write_bytes(
                f"@echo off\r\necho original-{cmd}\r\n".encode("utf-8")
            )

        res_same = install_global_commands(
            venv_bin_dir=same_dir,
            bin_dir=same_dir,
            update_path=False,
            platform_name="win32",
        )
        assert res_same["ok"] is True
        assert set(res_same["already_installed"]) == set(GLOBAL_COMMANDS)
        assert res_same["skipped_collisions"] == []
        # Original .cmd must NOT be overwritten to call itself
        assert (same_dir / "perla-live.cmd").read_bytes() == (
            b"@echo off\r\necho original-perla-live\r\n"
        )

        # Case B: unrelated non-Perla .cmd at destination is refused without clobbering
        scripts_dir = _make_fake_windows_venv_scripts(tmp_path)
        win_bin = tmp_path / "win_collision_bin"
        win_bin.mkdir(parents=True)
        unrelated_cmd = win_bin / "perla.cmd"
        unrelated_bytes = b"@echo off\r\necho my unrelated batch tool\r\n"
        unrelated_cmd.write_bytes(unrelated_bytes)

        res_col = install_global_commands(
            venv_bin_dir=scripts_dir,
            bin_dir=win_bin,
            update_path=False,
            platform_name="win32",
        )
        assert res_col["ok"] is True
        assert res_col["skipped_collisions"] == ["perla"]
        assert "perla" not in res_col["installed"]
        assert "perla-live" in res_col["installed"]
        assert unrelated_cmd.read_bytes() == unrelated_bytes
        assert b"setlocal DisableDelayedExpansion\r\n" in (win_bin / "perla-live.cmd").read_bytes()

    def test_windows_install_and_uninstall_with_injectable_path_updater(self, tmp_path: Path):
        scripts_dir = _make_fake_windows_venv_scripts(tmp_path)
        win_bin = tmp_path / "LocalAppData" / "Perla" / "bin"

        fake_registry_path: list[str] = [r"C:\Windows\System32"]
        calls: list[tuple[Path, bool]] = []

        def _fake_win_path_updater(target_dir: Path, remove: bool) -> bool:
            calls.append((target_dir, remove))
            norm = str(target_dir).lower()
            if remove:
                before = len(fake_registry_path)
                fake_registry_path[:] = [p for p in fake_registry_path if p.lower() != norm]
                return len(fake_registry_path) != before
            if any(p.lower() == norm for p in fake_registry_path):
                return False
            fake_registry_path.append(str(target_dir))
            return True

        res1 = install_global_commands(
            venv_bin_dir=scripts_dir,
            bin_dir=win_bin,
            update_path=True,
            platform_name="win32",
            win_path_updater=_fake_win_path_updater,
        )
        assert res1["ok"] is True
        assert set(res1["installed"]) == set(GLOBAL_COMMANDS)
        assert res1["path_updated"] is True
        assert len(calls) == 1
        assert calls[0][1] is False

        for cmd in GLOBAL_COMMANDS:
            shim_path = win_bin / f"{cmd}.cmd"
            assert shim_path.is_file()
            raw = shim_path.read_bytes()
            assert raw.startswith(b"@echo off\r\n")
            assert raw.endswith(b" %*\r\n")
            assert f"{cmd}.exe".encode("utf-8") in raw

        assert is_global_command_available("perla-live", bin_dir=win_bin, platform_name="win32")

        # Second install is idempotent on PATH updater
        res2 = install_global_commands(
            venv_bin_dir=scripts_dir,
            bin_dir=win_bin,
            update_path=True,
            platform_name="win32",
            win_path_updater=_fake_win_path_updater,
        )
        assert res2["ok"] is True
        assert res2["path_updated"] is False
        assert len(fake_registry_path) == 2

        # Uninstall cleans up all 6 shims and removes from fake registry PATH
        un = uninstall_global_commands(
            bin_dir=win_bin,
            update_path=True,
            platform_name="win32",
            win_path_updater=_fake_win_path_updater,
        )
        assert un["ok"] is True
        assert set(un["removed"]) == set(GLOBAL_COMMANDS)
        assert un["path_updated"] is True
        assert fake_registry_path == [r"C:\Windows\System32"]
        for cmd in GLOBAL_COMMANDS:
            assert not (win_bin / f"{cmd}.cmd").exists()


class TestDefaultConfigResolution:
    def test_editable_repo_root_takes_priority(self, tmp_path: Path):
        repo_dir = tmp_path / "repo"
        repo_dir.mkdir()
        repo_cfg = repo_dir / "config.yaml"
        repo_cfg.write_text("gateway:\n  active_backend: agy\n", encoding="utf-8")

        user_cfg = tmp_path / "home" / ".perla" / "config.yaml"
        bundled_cfg = tmp_path / "pkg" / "_bundled" / "config.yaml"

        resolved = resolve_default_config_path(
            repo_root=repo_dir,
            user_config_path=user_cfg,
            bundled_config_path=bundled_cfg,
        )
        assert resolved == repo_cfg
        assert not user_cfg.exists()

    def test_wheel_bundled_config_copies_atomically_with_0600_and_reuses_existing(self, tmp_path: Path):
        missing_repo = tmp_path / "no_repo"
        user_cfg = tmp_path / "home" / ".perla" / "config.yaml"
        bundled_cfg = tmp_path / "pkg" / "_bundled" / "config.yaml"
        bundled_cfg.parent.mkdir(parents=True)
        bundled_cfg.write_text("gateway:\n  active_backend: auto\n", encoding="utf-8")

        resolved1 = resolve_default_config_path(
            repo_root=missing_repo,
            user_config_path=user_cfg,
            bundled_config_path=bundled_cfg,
        )
        assert resolved1 == user_cfg
        assert user_cfg.is_file()
        assert "active_backend: auto" in user_cfg.read_text(encoding="utf-8")
        if os.name == "posix":
            assert stat.S_IMODE(user_cfg.stat().st_mode) == 0o600

        # User edits ~/.perla/config.yaml -> subsequent resolution MUST NOT overwrite it
        user_cfg.write_text("gateway:\n  active_backend: claude\n", encoding="utf-8")
        resolved2 = resolve_default_config_path(
            repo_root=missing_repo,
            user_config_path=user_cfg,
            bundled_config_path=bundled_cfg,
        )
        assert resolved2 == user_cfg
        assert "active_backend: claude" in user_cfg.read_text(encoding="utf-8")

    def test_pyproject_force_includes_config_yaml(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert '"config.yaml" = "perla/_bundled/config.yaml"' in pyproject

    @pytest.mark.skipif(os.name != "posix", reason="POSIX symlink semantics")
    def test_resolve_default_config_path_preserves_dangling_symlink(self, tmp_path: Path):
        missing_repo = tmp_path / "no_repo"
        dangling_target = tmp_path / "not_mounted_dotfiles" / "config.yaml"
        user_cfg = tmp_path / "home" / ".perla" / "config.yaml"
        user_cfg.parent.mkdir(parents=True)
        os.symlink(dangling_target, user_cfg)

        bundled_cfg = tmp_path / "pkg" / "_bundled" / "config.yaml"
        bundled_cfg.parent.mkdir(parents=True)
        bundled_cfg.write_text("gateway:\n  active_backend: auto\n", encoding="utf-8")

        resolved = resolve_default_config_path(
            repo_root=missing_repo,
            user_config_path=user_cfg,
            bundled_config_path=bundled_cfg,
        )
        assert resolved == user_cfg
        assert user_cfg.is_symlink()
        assert os.readlink(user_cfg) == str(dangling_target)
        assert not dangling_target.exists()

    def test_resolve_base_dir_falls_back_to_repo_root_and_bundled_dir(self, tmp_path: Path):
        # Custom config outside repo -> falls back to repo root containing ui/ & assets/
        custom_cfg = tmp_path / "custom" / "config.yaml"
        custom_cfg.parent.mkdir(parents=True)
        custom_cfg.write_text("gateway:\n  active_backend: agy\n", encoding="utf-8")

        resolved = resolve_base_dir(custom_cfg)
        assert resolved == REPO_ROOT
        assert (resolved / "ui").is_dir()
        assert (resolved / "assets").is_dir()

        # Config directory that directly contains assets/ takes priority
        local_assets_dir = tmp_path / "with_assets"
        (local_assets_dir / "assets").mkdir(parents=True)
        local_cfg = local_assets_dir / "config.yaml"
        assert resolve_base_dir(local_cfg) == local_assets_dir

        # Wheel/bundled fallback when neither config parent nor repo_root has ui/assets
        empty_repo = tmp_path / "empty_repo"
        empty_repo.mkdir()
        fake_bundled = tmp_path / "pkg_bundled"
        fake_bundled.mkdir()
        assert (
            resolve_base_dir(custom_cfg, repo_root=empty_repo, bundled_dir=fake_bundled)
            == fake_bundled
        )


class TestInstallersAndCliWiring:
    def test_install_sh_is_executable_valid_bash_and_private(self):
        script = REPO_ROOT / "install.sh"
        assert script.is_file()
        if os.name == "posix":
            assert os.access(script, os.X_OK)
            proc = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

        text = script.read_text(encoding="utf-8")
        assert "--no-wizard" in text
        assert "--install-global" in text
        assert "--no-global" in text
        assert "perla-setup" in text
        assert "PerlaHUD.swift" in text
        assert "(3, 10) <= sys.version_info[:2] < (3, 14)" in text
        assert "recreating .venv" in text
        assert "/Users/" not in text
        assert "C:\\Users\\" not in text

    def test_install_ps1_structure_literal_path_venv_check_and_privacy(self):
        script = REPO_ROOT / "install.ps1"
        assert script.is_file()
        text = script.read_text(encoding="utf-8")
        assert "-NoWizard" in text or "$NoWizard" in text
        assert "--install-global" in text
        assert "--no-global" in text
        assert "pip install -e ." in text
        assert "perla-setup.exe" in text
        assert "Set-Location -LiteralPath $RepoDir" in text
        assert "Test-Path -LiteralPath $venvPython" in text
        assert "(3, 10) <= sys.version_info[:2] < (3, 14)" in text
        assert "Where-Object { $_ -ieq $globalBin }" in text
        assert "-notlike" not in text
        assert "/Users/" not in text
        assert "C:\\Users\\" not in text

    def test_readme_has_updated_cli_and_doctor_counts(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        assert "6 CLI scripts (perla, perla-live, perla-setup," in readme
        assert "19-check diagnostics" in readme
        assert "19/19" in readme
        assert "5 CLI scripts" not in readme
        assert "18-check" not in readme
        assert "18/18" not in readme

    def test_setup_wizard_auto_install_global_wiring(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text('gateway:\n  active_backend: "agy"\n', encoding="utf-8")
        secrets_path = tmp_path / "secrets.env"

        called: list[bool] = []

        def _fake_global() -> dict[str, object]:
            called.append(True)
            return {"ok": True, "message": "Linked 6 global commands into ~/.local/bin."}

        # Default auto_install_global=False does not invoke callback
        answers_default = iter(["1", "n"])
        res_default = run_setup_wizard(
            config_path=cfg_path,
            secrets_path=secrets_path,
            input_fn=lambda _p: next(answers_default),
            print_fn=lambda *_a, **_kw: None,
            doctor_fn=lambda _p, _cs: {"ok": True, "checks": []},
            install_global_fn=_fake_global,
        )
        assert res_default["global_cli_installed"] is False
        assert called == []

        # auto_install_global=True invokes callback
        answers_auto = iter(["1", "n"])
        printed: list[str] = []
        res_auto = run_setup_wizard(
            config_path=cfg_path,
            secrets_path=secrets_path,
            input_fn=lambda _p: next(answers_auto),
            print_fn=lambda *a, **_kw: printed.append(" ".join(str(x) for x in a)),
            doctor_fn=lambda _p, _cs: {"ok": True, "checks": []},
            auto_install_global=True,
            install_global_fn=_fake_global,
        )
        assert res_auto["global_cli_installed"] is True
        assert called == [True]
        assert any("Global CLI:" in line for line in printed)

    def test_cli_help_flags_and_cwd_independent_tmp_execution(self):
        # perla-live --help MUST succeed from /tmp (outside repo!)
        proc_live = subprocess.run(
            [sys.executable, "-m", "perla.live_pty", "--help"],
            cwd="/tmp" if Path("/tmp").is_dir() else None,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc_live.returncode == 0, proc_live.stderr
        assert "perla-live" in proc_live.stdout

        # Also test console script directly from /tmp if present in active venv
        venv_live = Path(sys.executable).parent / "perla-live"
        if venv_live.is_file():
            proc_bin = subprocess.run(
                [str(venv_live), "--help"],
                cwd="/tmp" if Path("/tmp").is_dir() else None,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            assert proc_bin.returncode == 0, proc_bin.stderr
            assert "perla-live" in proc_bin.stdout

        # perla-setup --help and perla-doctor --help expose --install-global & --uninstall-global
        for module, expected_flags in (
            ("perla.setup_wizard", ("--install-global", "--uninstall-global", "--no-global")),
            ("perla.doctor", ("--install-global", "--uninstall-global")),
        ):
            proc = subprocess.run(
                [sys.executable, "-m", module, "--help"],
                cwd="/tmp" if Path("/tmp").is_dir() else None,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr
            for flag in expected_flags:
                assert flag in proc.stdout
