"""Unmocked tests for New-User Onboarding Wizard & Anti-Self-Upgrade Personal Assistant Grounding."""

from __future__ import annotations

import os
import select
import socket
import sys
import types
import webbrowser
from pathlib import Path

import pytest

from perla.brain import StandaloneBrain
from perla.brain.session import build_system_prompt
from perla.config import DashboardConfig, PerlaConfig, load_config
from perla.live_pty import (
    STARTUP_READY_MESSAGE,
    PerlaLivePTY,
    _build_arg_parser,
    apply_cli_overrides,
    build_pty_first_turn_grounding,
)
from perla.setup_wizard import (
    READY_HANDOFF_MESSAGE,
    run_setup_wizard,
    update_config_yaml_safe,
)
from perla.web import dashboard as dashboard_mod
from perla.web.dashboard import LOOPBACK_HOST, _PerlaHTTPServer


def _read_pipe_all(read_fd: int, timeout: float = 0.25) -> bytes:
    chunks: list[bytes] = []
    while True:
        r, _, _ = select.select([read_fd], [], [], timeout)
        if not r:
            break
        data = os.read(read_fd, 4096)
        if not data:
            break
        chunks.append(data)
        timeout = 0.03
    return b"".join(chunks)


class TestConfigYamlSafeBackendAndMentor:
    def test_update_active_backend_and_mentor_preserves_comments_and_siblings(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "# Global header comment\n"
            "gateway:\n"
            "  # Backend comment preserved\n"
            '  active_backend: "agy"\n'
            "  voice_style_prompt: true\n"
            "  timeout: 180\n"
            "mentor:\n"
            "  # Mentor comment preserved\n"
            "  enabled: true\n"
            "  experience_years: 5\n"
            "weather:\n"
            '  default_city: "Bengaluru"\n',
            encoding="utf-8",
        )

        updated = update_config_yaml_safe(
            cfg_path,
            active_backend="claude",
            mentor_enabled=False,
        )
        assert updated is True

        raw = cfg_path.read_text(encoding="utf-8")
        assert "# Global header comment" in raw
        assert "# Backend comment preserved" in raw
        assert "# Mentor comment preserved" in raw

        loaded = load_config(cfg_path)
        assert loaded.gateway.active_backend == "claude"
        assert loaded.gateway.voice_style_prompt is True
        assert loaded.gateway.timeout == 180
        assert loaded.mentor.enabled is False
        assert loaded.mentor.experience_years == 5
        assert loaded.weather.default_city == "Bengaluru"

    def test_update_active_backend_rejects_invalid_backend(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text('gateway:\n  active_backend: "agy"\n', encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported backend"):
            update_config_yaml_safe(cfg_path, active_backend="nonexistent-llm")
        # Original file must remain intact
        assert load_config(cfg_path).gateway.active_backend == "agy"

    def test_update_all_local_features_dashboard_and_nested_telegram_preserves_comments(
        self, tmp_path: Path
    ):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "# Root comment\n"
            "gateway:\n"
            '  active_backend: "agy"\n'
            "dashboard:\n"
            "  # Dashboard comment\n"
            "  enabled: false\n"
            "  port: 7799\n"
            "dictation:\n"
            "  enabled: false\n"
            '  hotkey_macos: "option+d"\n'
            "bridge:\n"
            "  # Bridge comment\n"
            "  telegram:\n"
            "    # Telegram comment\n"
            "    enabled: false\n"
            "    voice_replies: true\n"
            "    poll_timeout: 30\n"
            "    send_file_allowed_dirs:\n"
            '      - "~/Documents"\n',
            encoding="utf-8",
        )

        updated = update_config_yaml_safe(
            cfg_path,
            active_backend="claude",
            dashboard_enabled=True,
            telegram_enabled=True,
            mentor_enabled=False,
            enable_all_local_features=True,
        )
        assert updated is True

        raw = cfg_path.read_text(encoding="utf-8")
        assert "# Root comment" in raw
        assert "# Dashboard comment" in raw
        assert "# Bridge comment" in raw
        assert "# Telegram comment" in raw

        loaded = load_config(cfg_path)
        assert loaded.gateway.active_backend == "claude"
        assert loaded.dashboard.enabled is True
        assert loaded.dashboard.port == 7799
        assert loaded.ui.enabled is True
        assert loaded.memory.enabled is True
        assert loaded.proactive.enabled is True
        assert loaded.meetings.enabled is True
        assert loaded.rag.enabled is True
        assert loaded.github_watchdog.enabled is True
        assert loaded.dictation.enabled is True
        assert loaded.dictation.hotkey_macos == "option+d"
        assert loaded.shell_hook.enabled is True
        # Explicit mentor_enabled=False overrides enable_all_local_features=True
        assert loaded.mentor.enabled is False
        # Nested bridge.telegram.enabled updated without touching sibling keys
        assert loaded.bridge.telegram.enabled is True
        assert loaded.bridge.telegram.voice_replies is True
        assert loaded.bridge.telegram.poll_timeout == 30
        assert loaded.bridge.telegram.send_file_allowed_dirs == ["~/Documents"]

    def test_repo_default_config_has_all_local_features_on_and_telegram_opt_in_false(self):
        repo_cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
        assert DashboardConfig().enabled is True
        assert repo_cfg.ui.enabled is True
        assert repo_cfg.cues.enabled is True
        assert repo_cfg.memory.enabled is True
        assert repo_cfg.logging.enabled is True
        assert repo_cfg.proactive.enabled is True
        assert repo_cfg.meetings.enabled is True
        assert repo_cfg.dashboard.enabled is True
        assert repo_cfg.rag.enabled is True
        assert repo_cfg.github_watchdog.enabled is True
        assert repo_cfg.dictation.enabled is True
        assert repo_cfg.shell_hook.enabled is True
        assert repo_cfg.mentor.enabled is True
        # Unconfigured repo config keeps Telegram safely false until secrets exist
        assert repo_cfg.bridge.telegram.enabled is False

    def test_update_multiline_flow_mappings_top_level_and_nested_with_quotes_and_comments(
        self, tmp_path: Path
    ):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "# Top comment\n"
            "dashboard: {\n"
            "  # comment containing } closing brace\n"
            "  enabled: false,\n"
            "  port: 7799\n"
            "}\n"
            "bridge:\n"
            "  telegram: {\n"
            "    # nested } comment\n"
            "    enabled: false,\n"
            "    poll_timeout: 30\n"
            "  }\n"
            "weather:\n"
            '  default_city: "Pune"\n',
            encoding="utf-8",
        )

        updated = update_config_yaml_safe(
            cfg_path,
            dashboard_enabled=True,
            telegram_enabled=True,
        )
        assert updated is True

        raw = cfg_path.read_text(encoding="utf-8")
        assert "# Top comment" in raw
        loaded = load_config(cfg_path)
        assert loaded.dashboard.enabled is True
        assert loaded.dashboard.port == 7799
        assert loaded.bridge.telegram.enabled is True
        assert loaded.bridge.telegram.poll_timeout == 30
        assert loaded.weather.default_city == "Pune"

    def test_update_multiline_flow_mapping_with_quoted_braces_in_top_level_and_nested(
        self, tmp_path: Path
    ):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            'wake: {\n'
            '  phrase: "hey } \\"perla\\"",\n'
            "  aliases: ['hey }'' perla']\n"
            "}\n"
            "bridge: {\n"
            "  telegram: {\n"
            "    enabled: false,\n"
            "    poll_timeout: 40\n"
            "  }\n"
            "}\n",
            encoding="utf-8",
        )

        updated = update_config_yaml_safe(
            cfg_path,
            wake_phrase="hey perla",
            telegram_enabled=True,
        )
        assert updated is True

        loaded = load_config(cfg_path)
        assert loaded.wake.phrase == "hey perla"
        assert loaded.wake.aliases == ["hey }' perla"]
        assert loaded.bridge.telegram.enabled is True
        assert loaded.bridge.telegram.poll_timeout == 40


class TestOnboardingWizardFlow:
    @pytest.mark.parametrize(
        ("backend_input", "expected_backend", "expected_cmd_fragment"),
        [
            ("1", "agy", "perla-live"),
            ("2", "claude", "perla-live"),
            ("claude", "claude", "perla-live"),
            ("3", "auto", "perla-live"),
            ("auto", "auto", "perla-live"),
        ],
    )
    def test_wizard_backend_first_and_skip_optional_features(
        self,
        tmp_path: Path,
        backend_input: str,
        expected_backend: str,
        expected_cmd_fragment: str,
    ):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "# Keep me\n"
            "gateway:\n"
            '  active_backend: "agy"\n'
            "  voice_style_prompt: true\n"
            "wake:\n"
            '  phrase: "hey perla"\n',
            encoding="utf-8",
        )
        secrets_path = tmp_path / "secrets.env"
        prompts_seen: list[str] = []
        printed: list[str] = []
        answers = iter([backend_input, "n"])

        def _input(prompt: str) -> str:
            prompts_seen.append(prompt)
            return next(answers)

        res = run_setup_wizard(
            config_path=cfg_path,
            secrets_path=secrets_path,
            input_fn=_input,
            print_fn=lambda *args, **_kw: printed.append(" ".join(str(a) for a in args)),
            doctor_fn=lambda _p, _cs: {
                "ok": True,
                "checks": [{"name": "Microphone", "ok": True, "detail": "Mic OK"}],
            },
        )

        assert res["ok"] is True
        assert res["active_backend"] == expected_backend
        assert res["all_features_enabled"] is True
        assert res["telegram_enabled"] is False
        assert res["optional_configured"] is False
        assert res["saved_secrets"] == []
        assert res["config_updated"] is True
        assert res["wake_phrase"] == "hey perla"

        # Step 1 MUST ask backend choice first, followed by optional-features gate
        assert len(prompts_seen) == 2
        assert "1=agy, 2=claude, 3=auto" in prompts_seen[0]
        assert "optional features" in prompts_seen[1].lower()

        # Config persisted cleanly with comments intact AND all local features ON right after Step 1
        assert "# Keep me" in cfg_path.read_text(encoding="utf-8")
        loaded = load_config(cfg_path)
        assert loaded.gateway.active_backend == expected_backend
        assert loaded.dashboard.enabled is True
        assert loaded.mentor.enabled is True
        assert loaded.dictation.enabled is True
        assert loaded.shell_hook.enabled is True
        assert loaded.proactive.enabled is True
        assert loaded.memory.enabled is True
        assert loaded.rag.enabled is True
        assert loaded.meetings.enabled is True
        assert loaded.ui.enabled is True
        assert loaded.github_watchdog.enabled is True
        assert loaded.bridge.telegram.enabled is False

        joined = "\n".join(printed)
        assert READY_HANDOFF_MESSAGE in joined
        assert "Ab main ready hu aapki help ke liye" in joined
        assert expected_cmd_fragment in joined
        assert "optional — only if you want" in joined.lower()
        assert "upgrade" not in joined.lower()

    def test_wizard_enables_all_features_even_when_pressing_enter_to_skip_step_2(
        self, tmp_path: Path
    ):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "# User config header\n"
            "gateway:\n"
            '  active_backend: "agy"\n'
            "dashboard:\n"
            "  enabled: false\n"
            "  port: 7788\n"
            "mentor:\n"
            "  enabled: false\n"
            "dictation:\n"
            "  enabled: false\n"
            "shell_hook:\n"
            "  enabled: false\n"
            "proactive:\n"
            "  enabled: false\n"
            "memory:\n"
            "  enabled: false\n"
            "rag:\n"
            "  enabled: false\n"
            "meetings:\n"
            "  enabled: false\n"
            "bridge:\n"
            "  telegram:\n"
            "    enabled: false\n",
            encoding="utf-8",
        )
        secrets_path = tmp_path / "secrets.env"
        # Pick claude ("2"), then press Enter ("") to skip Step 2
        answers = iter(["2", ""])
        res = run_setup_wizard(
            config_path=cfg_path,
            secrets_path=secrets_path,
            input_fn=lambda _p: next(answers),
            print_fn=lambda *_a, **_kw: None,
            doctor_fn=lambda _p, _cs: {"ok": True, "checks": []},
        )

        assert res["ok"] is True
        assert res["active_backend"] == "claude"
        assert res["all_features_enabled"] is True
        assert res["telegram_enabled"] is False
        assert res["optional_configured"] is False

        assert "# User config header" in cfg_path.read_text(encoding="utf-8")
        loaded = load_config(cfg_path)
        assert loaded.gateway.active_backend == "claude"
        assert loaded.dashboard.enabled is True
        assert loaded.dashboard.port == 7788
        assert loaded.mentor.enabled is True
        assert loaded.dictation.enabled is True
        assert loaded.shell_hook.enabled is True
        assert loaded.proactive.enabled is True
        assert loaded.memory.enabled is True
        assert loaded.rag.enabled is True
        assert loaded.meetings.enabled is True
        # No Telegram creds exist -> stays safely false
        assert loaded.bridge.telegram.enabled is False

    def test_wizard_auto_enables_telegram_when_creds_present_or_saved(self, tmp_path: Path):
        # Case A: Telegram credentials ALREADY exist in secrets.env -> auto-enabled even when skipping Step 2
        cfg_pre = tmp_path / "config_pre.yaml"
        cfg_pre.write_text(
            "gateway:\n"
            '  active_backend: "agy"\n'
            "bridge:\n"
            "  # Keep telegram comment\n"
            "  telegram:\n"
            "    enabled: false\n"
            "    voice_replies: true\n",
            encoding="utf-8",
        )
        sec_pre = tmp_path / "secrets_pre.env"
        sec_pre.write_text(
            'TELEGRAM_BOT_TOKEN="123456:EXISTING_TOKEN"\n'
            'TELEGRAM_ALLOWED_CHAT_ID="987654321"\n',
            encoding="utf-8",
        )
        answers_a = iter(["1", ""])
        res_a = run_setup_wizard(
            config_path=cfg_pre,
            secrets_path=sec_pre,
            input_fn=lambda _p: next(answers_a),
            print_fn=lambda *_a, **_kw: None,
            doctor_fn=lambda _p, _cs: {"ok": True, "checks": []},
        )
        assert res_a["ok"] is True
        assert res_a["all_features_enabled"] is True
        assert res_a["telegram_enabled"] is True
        assert "# Keep telegram comment" in cfg_pre.read_text(encoding="utf-8")
        loaded_a = load_config(cfg_pre)
        assert loaded_a.bridge.telegram.enabled is True
        assert loaded_a.bridge.telegram.voice_replies is True

        # Case B: Telegram credentials entered during Step 2 -> auto-enabled
        cfg_step2 = tmp_path / "config_step2.yaml"
        cfg_step2.write_text(
            "gateway:\n"
            '  active_backend: "agy"\n'
            "bridge:\n"
            "  telegram:\n"
            "    enabled: false\n"
            "    poll_timeout: 25\n",
            encoding="utf-8",
        )
        sec_step2 = tmp_path / "secrets_step2.env"
        answers_b = iter(
            [
                "2",  # claude
                "y",  # opt-in step 2
                "",   # GROQ
                "",   # GEMINI
                "",   # NVIDIA
                "555555:STEP2_BOT_TOKEN",
                "11223344",
                "",   # wake phrase
                "",   # voice mode
                "",   # mentor
                "",   # shell hook
            ]
        )
        res_b = run_setup_wizard(
            config_path=cfg_step2,
            secrets_path=sec_step2,
            input_fn=lambda _p: next(answers_b),
            print_fn=lambda *_a, **_kw: None,
            doctor_fn=lambda _p, _cs: {"ok": True, "checks": []},
        )
        assert res_b["ok"] is True
        assert res_b["active_backend"] == "claude"
        assert res_b["all_features_enabled"] is True
        assert res_b["telegram_enabled"] is True
        loaded_b = load_config(cfg_step2)
        assert loaded_b.bridge.telegram.enabled is True
        assert loaded_b.bridge.telegram.poll_timeout == 25

        # Case C: Only TELEGRAM_BOT_TOKEN (missing chat ID) -> stays safely false
        cfg_partial = tmp_path / "config_partial.yaml"
        cfg_partial.write_text(
            "bridge:\n  telegram:\n    enabled: false\n",
            encoding="utf-8",
        )
        sec_partial = tmp_path / "secrets_partial.env"
        sec_partial.write_text('TELEGRAM_BOT_TOKEN="555555:ONLY_TOKEN"\n', encoding="utf-8")
        answers_c = iter(["1", ""])
        res_c = run_setup_wizard(
            config_path=cfg_partial,
            secrets_path=sec_partial,
            input_fn=lambda _p: next(answers_c),
            print_fn=lambda *_a, **_kw: None,
            doctor_fn=lambda _p, _cs: {"ok": True, "checks": []},
        )
        assert res_c["telegram_enabled"] is False
        assert load_config(cfg_partial).bridge.telegram.enabled is False

    def test_wizard_opt_in_optional_features_updates_secrets_mode_mentor_and_hook(
        self, tmp_path: Path
    ):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "gateway:\n"
            '  active_backend: "agy"\n'
            "wake:\n"
            '  phrase: "hey perla"\n'
            "conversation:\n"
            '  default_mode: "normal"\n'
            "mentor:\n"
            "  enabled: true\n",
            encoding="utf-8",
        )
        secrets_path = tmp_path / "secrets.env"
        printed: list[str] = []
        hook_called: list[bool] = []

        # Backend=2 (claude), optional=y, GROQ key, skip 4 other secrets,
        # wake phrase, mode=study, mentor=n, terminal hook=y
        answers = iter(
            [
                "2",
                "y",
                "gsk_test_onboarding_key",
                "",
                "",
                "",
                "",
                "hey perla",
                "study",
                "n",
                "y",
            ]
        )

        def _fake_hook() -> dict[str, object]:
            hook_called.append(True)
            return {"ok": True, "message": "Terminal hook installed cleanly."}

        res = run_setup_wizard(
            config_path=cfg_path,
            secrets_path=secrets_path,
            input_fn=lambda _p: next(answers),
            print_fn=lambda *args, **_kw: printed.append(" ".join(str(a) for a in args)),
            doctor_fn=lambda _p, _cs: {"ok": True, "checks": []},
            install_shell_hook_fn=_fake_hook,
        )

        assert res["ok"] is True
        assert res["active_backend"] == "claude"
        assert res["optional_configured"] is True
        assert res["saved_secrets"] == ["GROQ_API_KEY"]
        assert res["default_mode"] == "study"
        assert res["mentor_enabled"] is False
        assert res["all_features_enabled"] is False
        assert res["shell_hook_installed"] is True
        assert hook_called == [True]

        loaded = load_config(cfg_path)
        assert loaded.gateway.active_backend == "claude"
        assert loaded.conversation.default_mode == "study"
        assert loaded.mentor.enabled is False

        joined = "\n".join(printed)
        assert "Ab main ready hu aapki help ke liye" in joined
        assert "Senior SWE Mentor disabled" in joined
        assert "All Perla features are ON by default" not in joined
        assert "upgrade" not in joined.lower()


class TestAntiSelfUpgradePersonalAssistantGrounding:
    def test_system_prompt_contains_anti_self_upgrade_guardrail(self):
        prompt = build_system_prompt(user_query="Python list comprehension samjhao")
        assert "Personal AI Assistant" in prompt
        assert "NEVER proactively ask to upgrade, edit, or modify Perla's own codebase" in prompt
        assert "unless the user explicitly asks you to upgrade or change Perla" in prompt

    def test_build_pty_first_turn_grounding_single_line_and_idempotent(self):
        grounded = build_pty_first_turn_grounding("!  hello\nperla help with git")
        assert "\n" not in grounded
        assert grounded.startswith("[Perla Assistant:")
        assert "Do NOT offer to upgrade, edit, or modify Perla" in grounded
        assert grounded.endswith("hello perla help with git")
        # Calling twice must not double-prefix
        assert build_pty_first_turn_grounding(grounded) == grounded
        assert build_pty_first_turn_grounding("   ") == ""

    def test_pty_first_turn_grounding_fires_once_and_resets_on_backend_switch(
        self, tmp_path: Path
    ):
        cfg = PerlaConfig()
        cfg.ui.enabled = False
        cfg.proactive.enabled = False
        cfg.dashboard.enabled = False
        cfg.bridge.telegram.enabled = False
        cfg.gateway.voice_style_prompt = True

        app = PerlaLivePTY(cfg, tmp_path, backend="agy", headless=False)
        r_fd, w_fd = os.pipe()
        app._master_fd = w_fd
        try:
            assert app._pty_grounded_once is False

            # Turn 1 on agy -> grounded ONCE
            app._inject_prompt("Mera git diff explain karo")
            turn1 = _read_pipe_all(r_fd)
            assert turn1.startswith(b"[Perla Assistant:")
            assert b"Do NOT offer to upgrade, edit, or modify Perla" in turn1
            assert turn1.endswith(b"Mera git diff explain karo\r")
            assert app._pty_grounded_once is True

            # Turn 2 on agy -> clean, unprefixed
            app._inject_prompt("Ab pytest chalao")
            turn2 = _read_pipe_all(r_fd)
            assert turn2 == b"Ab pytest chalao\r"
            assert b"[Perla Assistant:" not in turn2

            # Switch backend agy -> claude resets _pty_grounded_once
            assert app.switch_backend("claude") is True
            assert app.backend == "claude"
            assert app._pty_grounded_once is False

            # First turn after switching to claude -> grounded ONCE again
            app._inject_prompt("Explain Docker Compose")
            turn3 = _read_pipe_all(r_fd)
            assert turn3.startswith(b"[Perla Assistant:")
            assert turn3.endswith(b"Explain Docker Compose\r")
            assert app._pty_grounded_once is True

            # Second turn on claude -> clean again
            app._inject_prompt("Thanks, add healthcheck")
            turn4 = _read_pipe_all(r_fd)
            assert turn4 == b"Thanks, add healthcheck\r"

            # Direct switch back to agy also resets grounding cleanly
            assert app.switch_backend("agy") is True
            assert app._pty_grounded_once is False
            app._inject_prompt("Back on agy")
            turn5 = _read_pipe_all(r_fd)
            assert turn5.startswith(b"[Perla Assistant:")
            assert turn5.endswith(b"Back on agy\r")
        finally:
            app._master_fd = None
            os.close(r_fd)
            os.close(w_fd)
            app.notes_timers.shutdown()

    def test_pty_grounding_respects_voice_style_prompt_disabled_and_winpty(
        self, tmp_path: Path
    ):
        cfg = PerlaConfig()
        cfg.ui.enabled = False
        cfg.proactive.enabled = False
        cfg.dashboard.enabled = False
        cfg.bridge.telegram.enabled = False
        cfg.gateway.voice_style_prompt = False

        app = PerlaLivePTY(cfg, tmp_path, backend="agy", headless=False)
        try:
            writes: list[str] = []
            app._win_pty = types.SimpleNamespace(write=writes.append)
            app._inject_prompt("Help with SQL")
            assert writes == ["Help with SQL", "\r"]
            assert app._pty_grounded_once is False

            # Re-enable voice_style_prompt -> ConPTY gets grounded once, then clean
            cfg.gateway.voice_style_prompt = True
            writes.clear()
            app._inject_prompt("First grounded WinPTY turn")
            assert len(writes) == 2
            assert writes[0].startswith("[Perla Assistant:")
            assert writes[0].endswith("First grounded WinPTY turn")
            assert writes[1] == "\r"
            assert app._pty_grounded_once is True

            writes.clear()
            app._inject_prompt("Second clean WinPTY turn")
            assert writes == ["Second clean WinPTY turn", "\r"]
        finally:
            app._win_pty = None
            app.notes_timers.shutdown()

    def test_startup_ready_message_warm_and_no_upgrade_nag(self):
        assert STARTUP_READY_MESSAGE == "Ab main ready hu aapki help ke liye"
        assert "upgrade" not in STARTUP_READY_MESSAGE.lower()


class TestLivePtyCliFeatureFlags:
    def test_no_dashboard_and_no_telegram_bridge_cli_opt_out_flags(self):
        parser = _build_arg_parser()

        # Default (no flags): preserves config.yaml defaults (dashboard=True, telegram=False)
        cfg_default = PerlaConfig()
        assert cfg_default.dashboard.enabled is True
        assert cfg_default.bridge.telegram.enabled is False
        apply_cli_overrides(cfg_default, parser.parse_args([]))
        assert cfg_default.dashboard.enabled is True
        assert cfg_default.bridge.telegram.enabled is False

        # --no-dashboard turns off dashboard even when enabled by default
        cfg_no_dash = PerlaConfig()
        apply_cli_overrides(cfg_no_dash, parser.parse_args(["--no-dashboard"]))
        assert cfg_no_dash.dashboard.enabled is False

        # --dashboard turns on dashboard when disabled in config
        cfg_force_dash = PerlaConfig()
        cfg_force_dash.dashboard.enabled = False
        apply_cli_overrides(cfg_force_dash, parser.parse_args(["--dashboard"]))
        assert cfg_force_dash.dashboard.enabled is True

        # --telegram-bridge enables Telegram bridge
        cfg_force_tg = PerlaConfig()
        cfg_force_tg.bridge.telegram.enabled = False
        apply_cli_overrides(cfg_force_tg, parser.parse_args(["--telegram-bridge"]))
        assert cfg_force_tg.bridge.telegram.enabled is True

        # --no-telegram-bridge disables Telegram bridge even when enabled in config
        cfg_no_tg = PerlaConfig()
        cfg_no_tg.bridge.telegram.enabled = True
        apply_cli_overrides(cfg_no_tg, parser.parse_args(["--no-telegram-bridge"]))
        assert cfg_no_tg.bridge.telegram.enabled is False

        # Combined opt-outs work together
        cfg_both_off = PerlaConfig()
        cfg_both_off.dashboard.enabled = True
        cfg_both_off.bridge.telegram.enabled = True
        apply_cli_overrides(
            cfg_both_off, parser.parse_args(["--no-dashboard", "--no-telegram-bridge"])
        )
        assert cfg_both_off.dashboard.enabled is False
        assert cfg_both_off.bridge.telegram.enabled is False


class TestRuntimeHardeningRegressions:
    def test_switch_backend_from_pty_to_standalone_lazily_inits_brain(self, tmp_path: Path):
        cfg = PerlaConfig()
        cfg.ui.enabled = False
        cfg.proactive.enabled = False
        cfg.dashboard.enabled = False
        cfg.bridge.telegram.enabled = False

        app = PerlaLivePTY(cfg, tmp_path, backend="agy", headless=False)
        try:
            assert app.is_standalone is False
            assert app.brain is None

            changed = app.switch_backend("auto")
            assert changed is True
            assert app.backend == "auto"
            assert app.is_standalone is True
            assert isinstance(app.brain, StandaloneBrain)
            assert app.meetings.brain is app.brain
        finally:
            app.notes_timers.shutdown()

    def test_dashboard_http_server_reuse_address_and_port_in_use_clean_exit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ):
        assert _PerlaHTTPServer.allow_reuse_address is (sys.platform != "win32")

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("dashboard:\n  enabled: true\n", encoding="utf-8")

        opened_urls: list[str] = []
        monkeypatch.setattr(webbrowser, "open", lambda u: opened_urls.append(u) or True)

        # Hold a real loopback TCP socket so dashboard.main() hits genuine EADDRINUSE
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            blocker.bind((LOOPBACK_HOST, 0))
            blocker.listen(1)
            busy_port = blocker.getsockname()[1]

            with pytest.raises(SystemExit) as exc_info:
                dashboard_mod.main(
                    ["--config", str(cfg_path), "--port", str(busy_port), "--open"]
                )

            assert exc_info.value.code == 1
            assert opened_urls == []
            captured = capsys.readouterr()
            assert f"Dashboard port {busy_port} is already in use" in captured.err
            assert "Traceback" not in captured.err
            assert "Traceback" not in captured.out
        finally:
            blocker.close()
