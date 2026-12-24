"""Unmocked tests for New-User Onboarding Wizard & Anti-Self-Upgrade Personal Assistant Grounding."""

from __future__ import annotations

import os
import select
import types
from pathlib import Path

import pytest

from perla.brain.session import build_system_prompt
from perla.config import PerlaConfig, load_config
from perla.live_pty import (
    STARTUP_READY_MESSAGE,
    PerlaLivePTY,
    build_pty_first_turn_grounding,
)
from perla.setup_wizard import (
    READY_HANDOFF_MESSAGE,
    run_setup_wizard,
    update_config_yaml_safe,
)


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


class TestOnboardingWizardFlow:
    @pytest.mark.parametrize(
        ("backend_input", "expected_backend", "expected_cmd_fragment"),
        [
            ("1", "agy", "perla-live"),
            ("2", "claude", "perla-live"),
            ("claude", "claude", "perla-live"),
            ("3", "auto", "perla-live --backend auto"),
            ("auto", "auto", "perla-live --backend auto"),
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
        assert res["optional_configured"] is False
        assert res["saved_secrets"] == []
        assert res["config_updated"] is True
        assert res["wake_phrase"] == "hey perla"

        # Step 1 MUST ask backend choice first, followed by optional-features gate
        assert len(prompts_seen) == 2
        assert "1=agy, 2=claude, 3=auto" in prompts_seen[0]
        assert "optional features" in prompts_seen[1].lower()

        # Config persisted cleanly with comments intact
        assert "# Keep me" in cfg_path.read_text(encoding="utf-8")
        assert load_config(cfg_path).gateway.active_backend == expected_backend

        joined = "\n".join(printed)
        assert READY_HANDOFF_MESSAGE in joined
        assert "Ab main ready hu aapki help ke liye" in joined
        assert expected_cmd_fragment in joined
        assert "optional — only if you want" in joined.lower()
        assert "upgrade" not in joined.lower()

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
        assert res["shell_hook_installed"] is True
        assert hook_called == [True]

        loaded = load_config(cfg_path)
        assert loaded.gateway.active_backend == "claude"
        assert loaded.conversation.default_mode == "study"
        assert loaded.mentor.enabled is False

        joined = "\n".join(printed)
        assert "Ab main ready hu aapki help ke liye" in joined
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
