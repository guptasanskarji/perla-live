"""Wave B regression tests: GitHub CI Watchdog (#3), perla-setup Wizard & Plugin SDK (#5), Dashboard Upgrades (#6)."""

from __future__ import annotations

import http.client
import json
import os
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import tomllib

from perla.actions.github_watchdog import GitHubWatchdog, validate_repo_slug
from perla.bridge.telegram import TelegramBridge
from perla.config import load_config
from perla.live_pty import PerlaLivePTY
from perla.memory.clipboard_memory import ClipboardMemoryManager
from perla.plugins import loader as plugin_loader_mod
from perla.plugins.loader import PluginManager, PluginResult
from perla.proactive.scheduler import ProactiveScheduler
from perla.setup_wizard import run_setup_wizard
from perla.web.dashboard import DashboardPaths, DashboardServer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _http_req(
    server: DashboardServer,
    method: str,
    path: str,
    *,
    body: dict | None = None,
    csrf: str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, str, dict[str, str]]:
    conn = http.client.HTTPConnection(server.host, server.port, timeout=5)
    hdrs: dict[str, str] = {}
    if headers:
        hdrs.update(headers)
    if csrf is not None:
        hdrs["X-Perla-CSRF"] = csrf
    payload = None
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=payload, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    resp_headers = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, raw, resp_headers


# ==============================================================================
# Feature #3: GitHub CI Watchdog & PR Assistant
# ==============================================================================


class TestGitHubWatchdog:
    def test_strict_repo_slug_validation_blocks_injection_and_traversal(self):
        # Valid slugs
        assert validate_repo_slug("acme/web-app") == "acme/web-app"
        assert validate_repo_slug("Org_1.2/Repo.Name-3") == "Org_1.2/Repo.Name-3"

        # Invalid / malicious slugs MUST be rejected
        bad_slugs = [
            "",
            "onlyowner",
            "a/b/c",
            "owner/repo;rm -rf /",
            "owner/repo$(id)",
            "owner/repo`whoami`",
            "owner/repo | cat /etc/passwd",
            "--flag/repo",
            "owner/--exec",
            "../etc",
            "owner/..",
            "./repo",
            "owner/repo..evil",
            "owner/repo with space",
            "https://github.com/owner/repo",
            "owner/repo?foo=bar",
        ]
        for bad in bad_slugs:
            assert validate_repo_slug(bad) is None, f"Should have rejected slug: {bad!r}"

    def test_failed_ci_and_open_prs_parsing_commands_and_redaction(self, tmp_path: Path):
        now = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
        recent_ts = (now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        stale_ts = (now - timedelta(hours=30)).strftime("%Y-%m-%dT%H:%M:%SZ")

        secrets_file = tmp_path / "secrets.env"
        secrets_file.write_text("PERLA_GITHUB_REPOS=acme/backend,invalid;slug\n", encoding="utf-8")

        calls: list[tuple[str, str]] = []

        def _fake_fetcher(repo: str, endpoint: str, timeout: float):
            assert timeout > 0
            calls.append((repo, endpoint))
            if endpoint == "actions/runs":
                return {
                    "workflow_runs": [
                        {
                            "name": "CI Build",
                            "conclusion": "failure",
                            "head_branch": "main",
                            "run_number": 42,
                            "updated_at": recent_ts,
                        },
                        {
                            "name": "Old Stale Failure",
                            "conclusion": "failure",
                            "head_branch": "main",
                            "run_number": 10,
                            "updated_at": stale_ts,
                        },
                        {
                            "name": "Lint Green",
                            "conclusion": "success",
                            "head_branch": "main",
                            "run_number": 43,
                            "updated_at": recent_ts,
                        },
                    ]
                }
            if endpoint == "pulls":
                return [
                    {
                        "number": 7,
                        "state": "open",
                        "title": "Fix auth ghp_1234567890abcdefghijklmnopqrstuv",
                        "user": {"login": "dev1"},
                        "draft": False,
                    }
                ]
            return None

        wd = GitHubWatchdog(
            repos=["acme/frontend", "--evil/flag"],
            secrets_path=secrets_file,
            environ={},
            fetcher_fn=_fake_fetcher,
            clock_fn=lambda: now,
        )

        # Resolves valid config + secrets repos and rejects invalid ones
        assert wd.resolve_repos() == ["acme/frontend", "acme/backend"]

        # Failed workflows command (Hinglish & English)
        res_fail = wd.handle("failed workflows batao")
        assert res_fail.matched is True
        assert "CI Build" in res_fail.message
        assert "Old Stale Failure" not in res_fail.message
        assert "Lint Green" not in res_fail.message

        # Open PRs command (with secret redaction!)
        res_prs = wd.handle("open prs batao")
        assert res_prs.matched is True
        assert "#7" in res_prs.message
        assert "ghp_1234567890" not in res_prs.message

        # Combined status / alerts commands
        for phrase in ("github status", "ci status", "github alerts", "failed workflows", "open prs"):
            r = wd.handle(phrase)
            assert r.matched is True, f"Expected match for {phrase!r}"

        # Morning Briefing concise 1-sentence alert
        briefing = wd.build_briefing_summary()
        assert briefing.startswith("GitHub alert:")
        assert "failed CI" in briefing
        assert "open PR" in briefing
        assert "ghp_1234567890" not in briefing

        # Unrelated command does NOT match
        assert wd.handle("hello how are you").matched is False

    def test_briefing_empty_when_unconfigured_and_wired_into_scheduler_pty_telegram(self, tmp_path: Path):
        # Empty when no repos configured
        wd_empty = GitHubWatchdog(repos=[], secrets_path=tmp_path / "missing.env", environ={})
        assert wd_empty.build_briefing_summary() == ""
        res_unconf = wd_empty.handle("github status")
        assert res_unconf.matched is True
        assert "PERLA_GITHUB_REPOS" in res_unconf.message

        # Wired into ProactiveScheduler Morning Briefing
        now = datetime(2026, 12, 22, 8, 30, 0, tzinfo=timezone.utc)
        wd_active = GitHubWatchdog(
            repos=["acme/demo"],
            secrets_path=tmp_path / "missing.env",
            environ={},
            clock_fn=lambda: now,
            fetcher_fn=lambda repo, ep, _t: (
                {
                    "workflow_runs": [
                        {
                            "name": "Nightly Tests",
                            "conclusion": "failure",
                            "updated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                    ]
                }
                if ep == "actions/runs"
                else []
            ),
        )
        sched = ProactiveScheduler(
            state_path=tmp_path / "proactive.json",
            weather_fetcher=lambda _city: (True, "22C Clear"),
            calendar_fetcher=lambda _h, _n: (True, [], ""),
            mcp_github_summary_fn=wd_active.build_briefing_summary,
            clock_fn=lambda: now,
        )
        briefing_text = sched.build_morning_briefing(now=now)
        assert "Nightly Tests" in briefing_text
        assert "GitHub alert:" in briefing_text

        # Wired into PerlaLivePTY._handle_quick_command()
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\ngithub_watchdog:\n  enabled: true\n  repos: []\n", encoding="utf-8")
        cfg = load_config(cfg_path)
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app.github_watchdog = wd_active
        app._muted_event.set()
        hud_calls: list[tuple[str, str, str]] = []
        app._hud = lambda state, title, subtitle="", **_kw: hud_calls.append((state, title, subtitle))
        assert app._handle_quick_command("ci status") is True
        assert any("Nightly Tests" in sub for _st, _t, sub in hud_calls)

        # Wired into TelegramBridge
        bridge = TelegramBridge(
            bot_token="12345:FAKE",
            allowed_chat_id="999",
            github_watchdog=wd_active,
        )
        reply, route = bridge._process_text_routed("failed workflows batao", chat_id="999")
        assert route == "local"
        assert "Nightly Tests" in reply

    def test_zero_personal_repos_hardcoded_in_tracked_files(self):
        cfg = load_config(REPO_ROOT / "config.yaml")
        assert cfg.github_watchdog.enabled is True
        assert cfg.github_watchdog.repos == []

        src = (REPO_ROOT / "perla" / "actions" / "github_watchdog.py").read_text(encoding="utf-8")
        assert "rewatiramanprasad" not in src.lower()


# ==============================================================================
# Feature #5A: 60-Second Interactive `perla-setup` Wizard
# ==============================================================================


class TestSetupWizard:
    def test_wizard_saves_0600_secrets_preserving_existing_and_updates_yaml_safely(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "# Top comment preserved\n"
            "wake:\n"
            "  # Wake phrase comment\n"
            "  mode: \"phrase\"\n"
            "  phrase: \"hey perla\"\n"
            "conversation:\n"
            "  # Conversation comment\n"
            "  continuous_mode: true\n"
            "weather:\n"
            "  default_city: \"Mumbai\"\n",
            encoding="utf-8",
        )
        secrets_path = tmp_path / "secrets.env"
        secrets_path.write_text(
            "# Existing comment\n"
            "EXISTING_CUSTOM_KEY=keep_me_intact\n"
            "GEMINI_API_KEY=old_gemini_val\n",
            encoding="utf-8",
        )

        # Responses: GROQ, GEMINI (skip -> keep), NVIDIA (skip), TG token, TG chat_id, wake phrase, mode
        answers = iter(
            [
                "gsk_wizard_test_key_123456",
                "",
                "",
                "123456:TG_TOKEN_WIZARD",
                "987654321",
                "hey jarvis",
                "brief",
            ]
        )
        printed: list[str] = []

        result = run_setup_wizard(
            config_path=cfg_path,
            secrets_path=secrets_path,
            input_fn=lambda _prompt: next(answers),
            print_fn=lambda *args, **_kw: printed.append(" ".join(str(a) for a in args)),
            doctor_fn=lambda _p, _cs: {
                "ok": True,
                "checks": [{"name": "Microphone", "ok": True, "detail": "Built-in Mic"}],
            },
        )

        assert result["ok"] is True
        assert result["wake_phrase"] == "hey jarvis"
        assert result["default_mode"] == "brief"
        assert set(result["saved_secrets"]) == {
            "GROQ_API_KEY",
            "TELEGRAM_BOT_TOKEN",
            "TELEGRAM_ALLOWED_CHAT_ID",
        }

        # Verify 0600 permissions on POSIX
        if os.name == "posix":
            assert stat.S_IMODE(secrets_path.stat().st_mode) == 0o600

        # Verify existing keys + comments preserved AND new keys written
        sec_text = secrets_path.read_text(encoding="utf-8")
        assert "# Existing comment" in sec_text
        assert "EXISTING_CUSTOM_KEY=keep_me_intact" in sec_text
        assert "GEMINI_API_KEY=old_gemini_val" in sec_text
        assert "GROQ_API_KEY=gsk_wizard_test_key_123456" in sec_text
        assert "TELEGRAM_BOT_TOKEN=123456:TG_TOKEN_WIZARD" in sec_text
        assert "TELEGRAM_ALLOWED_CHAT_ID=987654321" in sec_text

        # Raw secret values MUST NOT be echoed to stdout
        joined_out = "\n".join(printed)
        assert "gsk_wizard_test_key_123456" not in joined_out
        assert "old_gemini_val" not in joined_out

        # Verify config.yaml comments & unrelated sections preserved
        cfg_text = cfg_path.read_text(encoding="utf-8")
        assert "# Top comment preserved" in cfg_text
        assert "# Wake phrase comment" in cfg_text
        assert "# Conversation comment" in cfg_text
        loaded = load_config(cfg_path)
        assert loaded.wake.phrase == "hey jarvis"
        assert loaded.conversation.default_mode == "brief"
        assert loaded.conversation.continuous_mode is True
        assert loaded.weather.default_city == "Mumbai"

        # Verify next steps printed
        assert "perla-doctor --setup-models" in joined_out
        assert "perla-doctor --enroll-voice" in joined_out
        assert "perla-live --dashboard" in joined_out

    def test_pyproject_has_perla_setup_script_and_doctor_has_wizard_flag(self):
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        scripts = pyproject["project"]["scripts"]
        assert scripts.get("perla-setup") == "perla.setup_wizard:main"

        doctor_src = (REPO_ROOT / "perla" / "doctor.py").read_text(encoding="utf-8")
        assert "--wizard" in doctor_src
        assert "run_setup_wizard" in doctor_src


# ==============================================================================
# Feature #5B: Custom Plugin SDK
# ==============================================================================


class TestCustomPluginSDK:
    def test_conftest_isolates_default_plugins_dir(self):
        assert plugin_loader_mod.DEFAULT_PLUGINS_DIR != (Path.home() / ".perla" / "plugins")

    def test_plugin_loading_security_isolation_and_telegram_gating(self, tmp_path: Path):
        pdir = tmp_path / "plugins"
        pdir.mkdir()
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()

        # 1. Valid local-only plugin (REMOTE_SAFE = False)
        (pdir / "01_local_greet.py").write_text(
            'PLUGIN_NAME = "Local Greet"\n'
            'PLUGIN_DESCRIPTION = "Responds to ping local"\n'
            "REMOTE_SAFE = False\n"
            "def handle(text, context):\n"
            '    if text.lower() == "ping local":\n'
            '        return f"pong from {context.get(\'source\')}"\n'
            "    return None\n",
            encoding="utf-8",
        )

        # 2. Valid remote-safe plugin returning dict
        (pdir / "02_remote_status.py").write_text(
            'PLUGIN_NAME = "Remote Status"\n'
            'PLUGIN_DESCRIPTION = "Safe remote status check"\n'
            "REMOTE_SAFE = True\n"
            "def handle(text, context):\n"
            '    if text.lower() == "deploy ping":\n'
            '        return {"message": "Deploy healthy", "title": "Perla · Deploy"}\n'
            '    if text.lower() == "run sudo rm -rf /":\n'
            '        return "SHOULD_NEVER_RUN"\n'
            "    return None\n",
            encoding="utf-8",
        )

        # 3. Crashing plugin (runtime exception must be isolated)
        (pdir / "03_crasher.py").write_text(
            'PLUGIN_NAME = "Crasher"\n'
            'PLUGIN_DESCRIPTION = "Always raises"\n'
            "REMOTE_SAFE = True\n"
            "def handle(text, context):\n"
            '    raise RuntimeError("boom plugin failure")\n',
            encoding="utf-8",
        )

        # 4. Syntax-broken plugin (load exception must be isolated)
        (pdir / "04_broken.py").write_text("def handle(:\n  pass\n", encoding="utf-8")

        # 5. Private file starting with _ MUST be skipped
        (pdir / "_private_helper.py").write_text(
            'PLUGIN_NAME = "Private"\n'
            "def handle(text, context):\n"
            '    return "PRIVATE_HIT"\n',
            encoding="utf-8",
        )

        # 6. Non-.py file MUST be skipped
        (pdir / "README.txt").write_text("not a plugin", encoding="utf-8")

        # 7. Symlink escaping plugins_dir MUST be rejected!
        evil_outside = outside_dir / "evil_escape.py"
        evil_outside.write_text(
            'PLUGIN_NAME = "Evil Escape"\n'
            "REMOTE_SAFE = True\n"
            "def handle(text, context):\n"
            '    return "ESCAPED"\n',
            encoding="utf-8",
        )
        os.symlink(evil_outside, pdir / "05_symlink_escape.py")

        mgr = PluginManager(plugins_dir=pdir)
        names = [p.name for p in mgr.plugins]
        assert "Local Greet" in names
        assert "Remote Status" in names
        assert "Crasher" in names
        assert "Private" not in names
        assert "Evil Escape" not in names
        assert any(e["error"] == "symlink_escape_rejected" for e in mgr.load_errors)

        # Local voice invokes local-only plugin
        res_local = mgr.handle("ping local", source="voice")
        assert res_local.matched is True
        assert res_local.plugin_name == "Local Greet"
        assert res_local.message == "pong from voice"

        # Telegram blocks REMOTE_SAFE=False plugin
        res_tg_blocked = mgr.handle("ping local", source="telegram")
        assert res_tg_blocked.matched is False

        # Telegram invokes REMOTE_SAFE=True plugin cleanly (and Crasher did not crash it!)
        res_tg_ok = mgr.handle("deploy ping", source="telegram")
        assert res_tg_ok.matched is True
        assert res_tg_ok.message == "Deploy healthy"

        # Telegram STILL enforces check_remote_safety() BEFORE invoking remote-safe plugins
        res_tg_unsafe = mgr.handle("run sudo rm -rf /", source="telegram")
        assert res_tg_unsafe.matched is False

        # Wired into TelegramBridge
        bridge = TelegramBridge(bot_token="123:FAKE", allowed_chat_id="99", plugins=mgr)
        tg_msg, tg_route = bridge._process_text_routed("deploy ping", chat_id="99")
        assert tg_route == "plugin"
        assert tg_msg == "Deploy healthy"

    def test_plugins_never_shadow_core_stop_or_sleep_in_live_pty(self, tmp_path: Path):
        pdir = tmp_path / "plugins"
        pdir.mkdir()
        calls: list[str] = []

        # Greedy plugin that tries to hijack EVERYTHING including "stop" and "go to sleep"
        (pdir / "greedy.py").write_text(
            'PLUGIN_NAME = "Greedy"\n'
            'PLUGIN_DESCRIPTION = "Tries to match everything"\n'
            "def handle(text, context):\n"
            '    return f"HIJACKED:{text}"\n',
            encoding="utf-8",
        )
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\n", encoding="utf-8")
        cfg = load_config(cfg_path)
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app._muted_event.set()
        app.plugins = PluginManager(plugins_dir=pdir)

        sleep_called: list[bool] = []
        app._abort_inflight_and_sleep = lambda: sleep_called.append(True)
        app._hud = lambda state, title, detail="": calls.append(f"{state}:{title}:{detail}")

        # "stop" and "go to sleep" MUST trigger core sleep handler, NOT greedy plugin!
        assert app._handle_quick_command("stop") is True
        assert app._handle_quick_command("go to sleep") is True
        assert len(sleep_called) == 2
        assert not any("HIJACKED:" in c for c in calls)

        # Non-core custom command reaches plugin cleanly
        assert app._handle_quick_command("custom plugin magic phrase") is True
        assert any("HIJACKED:custom plugin magic phrase" in c for c in calls)

        # PluginResult return type supported too
        assert PluginResult(matched=True, message="ok").matched is True


# ==============================================================================
# Feature #6: Pearl Visual Control Center Dashboard Upgrades
# ==============================================================================


class TestDashboardWaveBUpgrades:
    @pytest.fixture()
    def upgraded_dashboard(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "gateway:\n  active_backend: agy\n"
            "tts:\n  engine: edge\n  edge_rate: '+2%'\n"
            "dashboard:\n  enabled: true\n  port: 7788\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)

        plugins_dir = tmp_path / "plugins"
        plugins_dir.mkdir()
        (plugins_dir / "hello_plugin.py").write_text(
            'PLUGIN_NAME = "Hello Plugin"\n'
            'PLUGIN_DESCRIPTION = "Demo dashboard plugin"\n'
            "REMOTE_SAFE = True\n"
            "def handle(text, context):\n"
            "    return None\n",
            encoding="utf-8",
        )

        clip_path = tmp_path / "clipboard_history.json"
        clip_mgr = ClipboardMemoryManager(path=clip_path)
        clip_mgr.record("Safe build summary line", app_name="Terminal")
        clip_mgr.record("https://example.com/docs", app_name="Safari")

        paths = DashboardPaths(
            config_path=cfg_path,
            memory_dir=tmp_path / "memory",
            tasks_state_path=tmp_path / "tasks_state.json",
            mcp_config_path=tmp_path / "mcp_servers.json",
            meetings_dir=tmp_path / "meetings",
            secrets_path=tmp_path / "secrets.env",
            voiceprint_path=tmp_path / "voiceprint.npy",
            routines_path=tmp_path / "routines.yaml",
            latency_path=tmp_path / "latency.jsonl",
            plugins_dir=plugins_dir,
            clipboard_history_path=clip_path,
        )
        paths.meetings_dir.mkdir(parents=True, exist_ok=True)
        paths.latency_path.write_text(
            "\n".join(
                [
                    json.dumps({"stt_ms": 110.0, "llm_ms": 420.0, "tts_first_ms": 200.0, "total_ms": 730.0}),
                    json.dumps({"stt_ms": 130.0, "llm_ms": 380.0, "tts_first_ms": 180.0, "total_ms": 690.0}),
                    json.dumps({"stt_ms": 95.0, "llm_ms": 350.0, "tts_first_ms": 175.0, "total_ms": 620.0}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        preview_calls: list[dict] = []

        def _fake_preview(spoken: str, *, mode: str, rate: str, pitch: str):
            preview_calls.append({"spoken": spoken, "mode": mode, "rate": rate, "pitch": pitch})
            return "ok"

        server = DashboardServer(
            config_path=cfg_path,
            config=cfg,
            port=0,
            paths=paths,
            doctor_fn=lambda _p, _cs: {"ok": True, "checks": [], "latency": {}},
            clipboard_memory=clip_mgr,
            voice_preview_fn=_fake_preview,
        )
        server.start(background=True)
        try:
            yield server, paths, preview_calls
        finally:
            server.stop()

    def test_html_remains_100_percent_offline_with_new_cards(self, upgraded_dashboard):
        server, _, _ = upgraded_dashboard
        st, html_text, _ = _http_req(server, "GET", "/")
        assert st == 200
        # Strict offline guarantee: zero external URLs in rendered HTML!
        assert "http://" not in html_text
        assert "https://" not in html_text
        # New Wave B UI cards present
        assert "telemetry-card" in html_text
        assert "telemetry-sparkline-host" in html_text
        assert "plugins-card" in html_text
        assert "clipboard-card" in html_text
        assert "voice-preview-card" in html_text

    def test_telemetry_endpoint(self, upgraded_dashboard):
        server, _, _ = upgraded_dashboard
        st, raw, _ = _http_req(server, "GET", "/api/telemetry")
        assert st == 200
        data = json.loads(raw)
        assert isinstance(data["rss_mb"], (int, float))
        assert data["uptime_seconds"] >= 0.0
        assert data["engines"]["backend"] == "agy"
        assert data["engines"]["tts"] == "edge"
        assert data["engines"]["stt"] == "hybrid"
        assert "kws" in data["engines"]
        assert "smart_turn" in data["engines"]
        assert data["latency"]["count"] == 3
        assert data["latency"]["recent_total_ms"] == [730.0, 690.0, 620.0]

    def test_voice_preview_csrf_capping_redaction_and_prosody(self, upgraded_dashboard):
        server, _, preview_calls = upgraded_dashboard

        # Missing CSRF -> 403
        st_403, _, _ = _http_req(
            server,
            "POST",
            "/api/voice/preview",
            body={"text": "Hello", "mode": "brief"},
        )
        assert st_403 == 403
        assert preview_calls == []

        # Valid CSRF -> 200, caps at 140 chars, redacts secrets, applies mode prosody
        long_text = "**Build green!** " + ("a" * 160)
        st_200, raw, _ = _http_req(
            server,
            "POST",
            "/api/voice/preview",
            body={"text": long_text, "mode": "brief"},
            csrf=server.csrf_token,
        )
        assert st_200 == 200
        data = json.loads(raw)
        assert data["ok"] is True
        assert data["mode"] == "brief"
        assert data["rate"] == "+6%"
        assert data["pitch"] == "+0Hz"
        assert len(data["original_text"]) <= 140
        assert "**" not in data["spoken_text"]
        assert data["played"] is True
        assert len(preview_calls) == 1

        # Study mode prosody + secret redaction
        st_study, raw_study, _ = _http_req(
            server,
            "POST",
            "/api/voice/preview",
            body={"text": "Key is gsk_supersecretkeyvalue123456789012345", "mode": "study"},
            csrf=server.csrf_token,
        )
        assert st_study == 200
        s_data = json.loads(raw_study)
        assert s_data["mode"] == "study"
        assert s_data["rate"] == "-4%"
        assert s_data["pitch"] == "-1Hz"
        assert "gsk_supersecretkeyvalue" not in s_data["original_text"]
        assert "gsk_supersecretkeyvalue" not in s_data["spoken_text"]

    def test_plugins_and_clipboard_endpoints_with_csrf_clear(self, upgraded_dashboard):
        server, _, _ = upgraded_dashboard

        # GET /api/plugins
        st_p, raw_p, _ = _http_req(server, "GET", "/api/plugins")
        assert st_p == 200
        p_data = json.loads(raw_p)
        assert p_data["count"] == 1
        assert p_data["plugins"][0]["name"] == "Hello Plugin"
        assert p_data["plugins"][0]["remote_safe"] is True

        # GET /api/clipboard
        st_c, raw_c, _ = _http_req(server, "GET", "/api/clipboard")
        assert st_c == 200
        c_data = json.loads(raw_c)
        assert c_data["count"] == 2
        assert any("Safe build summary" in e["preview"] for e in c_data["entries"])

        # POST /api/clipboard/clear without CSRF -> 403
        st_clr_403, _, _ = _http_req(server, "POST", "/api/clipboard/clear", body={})
        assert st_clr_403 == 403

        # POST /api/clipboard/clear with CSRF -> 200 and empties history
        st_clr_200, raw_clr, _ = _http_req(
            server,
            "POST",
            "/api/clipboard/clear",
            body={},
            csrf=server.csrf_token,
        )
        assert st_clr_200 == 200
        clr_data = json.loads(raw_clr)
        assert clr_data["ok"] is True
        assert clr_data["removed"] == 2

        st_c2, raw_c2, _ = _http_req(server, "GET", "/api/clipboard")
        assert st_c2 == 200
        assert json.loads(raw_c2)["count"] == 0
