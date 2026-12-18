"""Integration & security tests for V2-3: Zero-Dependency Local Visual Control Center."""

from __future__ import annotations

import http.client
import json
import os
import stat
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from perla.audio.voiceprint import OwnerVoiceprintVerifier
from perla.config import load_config
from perla.live_pty import PerlaLivePTY
from perla.web.dashboard import DashboardPaths, DashboardServer


@pytest.fixture()
def live_dashboard(tmp_path: Path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "ui:\n  enabled: false\n"
        "gateway:\n  active_backend: agy\n"
        "dashboard:\n  enabled: true\n  port: 7788\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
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
    )
    paths.meetings_dir.mkdir(parents=True, exist_ok=True)
    paths.latency_path.write_text(
        json.dumps({"stt_ms": 120.0, "llm_ms": 450.0, "tts_first_ms": 220.0, "total_ms": 790.0}) + "\n",
        encoding="utf-8",
    )

    server = DashboardServer(
        config_path=cfg_path,
        config=cfg,
        port=0,  # ephemeral localhost port
        paths=paths,
        doctor_fn=lambda p, cs: {
            "ok": True,
            "checks": [{"name": "Microphone", "ok": True, "detail": "OK (mock)", "fix": ""}],
            "latency": {},
        },
        heartbeat_interval_s=0.3,
    )
    server.start(background=True)
    try:
        yield server, paths
    finally:
        server.stop()


def _req(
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


class TestDashboardSecurityAndOfflineUI:
    def test_binds_strictly_localhost_and_serves_offline_html(self, live_dashboard):
        server, _ = live_dashboard
        assert server.host == "127.0.0.1"
        assert server.port > 0

        status, html_text, headers = _req(server, "GET", "/")
        assert status == 200
        assert "text/html" in headers.get("content-type", "")
        assert "Perla Control Center" in html_text
        assert server.csrf_token in html_text
        # Must be 100% offline: zero external CDN stylesheet/script tags
        assert "https://" not in html_text
        assert "http://" not in html_text

    def test_csrf_origin_and_host_protection(self, live_dashboard):
        server, _ = live_dashboard

        # POST without CSRF token -> 403
        st, raw, _ = _req(server, "POST", "/api/tasks/todos", body={"text": "hack"})
        assert st == 403
        assert "csrf" in raw.lower()

        # POST with wrong CSRF token -> 403
        st2, _, _ = _req(server, "POST", "/api/tasks/todos", body={"text": "hack"}, csrf="wrong-token")
        assert st2 == 403

        # POST with valid CSRF token but external Origin -> 403
        st3, raw3, _ = _req(
            server,
            "POST",
            "/api/tasks/todos",
            body={"text": "hack"},
            csrf=server.csrf_token,
            headers={"Origin": "https://evil.example.com"},
        )
        assert st3 == 403
        assert "origin" in raw3.lower()

        # Non-localhost Host header (DNS rebinding attempt) -> 403
        st4, raw4, _ = _req(
            server,
            "GET",
            "/api/overview",
            headers={"Host": "evil.attacker.test:7788"},
        )
        assert st4 == 403
        assert "host" in raw4.lower()

    def test_overview_and_sse_live_heartbeat(self, live_dashboard):
        server, _ = live_dashboard
        st, raw, _ = _req(server, "GET", "/api/overview")
        assert st == 200
        data = json.loads(raw)
        assert data["active_backend"] == "agy"
        assert data["latency"]["count"] == 1
        assert data["checks"][0]["name"] == "Microphone"

        # Read first SSE heartbeat frame cleanly
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5)
        conn.request("GET", "/api/events")
        resp = conn.getresponse()
        assert resp.status == 200
        assert "text/event-stream" in (resp.getheader("Content-Type") or "")
        line1 = resp.readline().decode("utf-8")
        line2 = resp.readline().decode("utf-8")
        conn.close()
        assert line1.strip() == "event: heartbeat"
        assert line2.startswith("data: ")
        hb = json.loads(line2[len("data: ") :])
        assert hb["backend"] == "agy"
        assert hb["latency_turns"] == 1


class TestDashboardAPIs:
    def test_memory_read_write_search_and_secret_refusal(self, live_dashboard):
        server, paths = live_dashboard

        # Valid USER.md write
        st, _, _ = _req(
            server,
            "POST",
            "/api/memory/user",
            body={"content": "# User\n- Name: Raman\n- Prefers concise Hinglish\n"},
            csrf=server.csrf_token,
        )
        assert st == 200
        assert (paths.memory_dir / "USER.md").is_file()

        # Secret inside USER.md or MEMORY.md MUST be refused (400)
        st_bad_u, raw_bad_u, _ = _req(
            server,
            "POST",
            "/api/memory/user",
            body={"content": "My key is sk-proj-abcdefghijklmnopqrstuvwxyz123456"},
            csrf=server.csrf_token,
        )
        assert st_bad_u == 400
        assert "refused" in raw_bad_u.lower()

        st_bad_m, _, _ = _req(
            server,
            "POST",
            "/api/memory/memory",
            body={"content": "GROQ_API_KEY=gsk_supersecretkeyvalue123456789012345"},
            csrf=server.csrf_token,
        )
        assert st_bad_m == 400

        # Remember fact + search
        st_rem, _, _ = _req(
            server,
            "POST",
            "/api/memory/remember",
            body={"fact": "I prefer ginger masala chai in the evening"},
            csrf=server.csrf_token,
        )
        assert st_rem == 200

        st_get, raw_get, _ = _req(server, "GET", "/api/memory?q=masala+chai")
        assert st_get == 200
        mem = json.loads(raw_get)
        assert "Raman" in mem["user_md"]
        assert any("masala chai" in f["fact"].lower() for f in mem["facts"])

    def test_todos_crud_via_api(self, live_dashboard):
        server, _ = live_dashboard

        # Create
        st_add, raw_add, _ = _req(
            server,
            "POST",
            "/api/tasks/todos",
            body={"text": "Ship Perla V2 dashboard"},
            csrf=server.csrf_token,
        )
        assert st_add == 201
        todo_id = json.loads(raw_add)["todo"]["id"]

        # Read
        st_list, raw_list, _ = _req(server, "GET", "/api/tasks")
        assert st_list == 200
        todos = json.loads(raw_list)["todos"]
        assert len(todos) == 1 and todos[0]["done"] is False

        # Toggle done
        st_tog, raw_tog, _ = _req(
            server,
            "POST",
            f"/api/tasks/todos/{todo_id}/toggle",
            body={},
            csrf=server.csrf_token,
        )
        assert st_tog == 200
        assert json.loads(raw_tog)["todo"]["done"] is True

        # Delete
        st_del, _, _ = _req(
            server,
            "DELETE",
            f"/api/tasks/todos/{todo_id}",
            csrf=server.csrf_token,
        )
        assert st_del == 200
        _, raw_after, _ = _req(server, "GET", "/api/tasks")
        assert json.loads(raw_after)["todos"] == []

    def test_mcp_preset_apply_and_toggle(self, live_dashboard):
        server, paths = live_dashboard

        st_p, raw_p, _ = _req(
            server,
            "POST",
            "/api/mcp/preset",
            body={"preset": "google"},
            csrf=server.csrf_token,
        )
        assert st_p == 200
        assert paths.mcp_config_path.is_file()

        st_g, raw_g, _ = _req(server, "GET", "/api/mcp")
        assert st_g == 200
        servers = json.loads(raw_g)["servers"]
        assert len(servers) >= 1
        first_name = servers[0]["name"]
        was_disabled = servers[0]["disabled"]

        st_t, raw_t, _ = _req(
            server,
            "POST",
            "/api/mcp/toggle",
            body={"name": first_name},
            csrf=server.csrf_token,
        )
        assert st_t == 200
        assert json.loads(raw_t)["disabled"] is (not was_disabled)

    def test_meeting_transcript_read_and_path_traversal_blocked(self, live_dashboard):
        server, paths = live_dashboard
        sample = paths.meetings_dir / "2026-12-18_standup.md"
        sample.write_text("# Standup\n- Action: deploy V2\n", encoding="utf-8")

        st_list, raw_list, _ = _req(server, "GET", "/api/meetings")
        assert st_list == 200
        names = [m["name"] for m in json.loads(raw_list)["meetings"]]
        assert "2026-12-18_standup.md" in names

        st_ok, raw_ok, _ = _req(server, "GET", "/api/meetings/2026-12-18_standup.md")
        assert st_ok == 200
        assert "deploy V2" in json.loads(raw_ok)["content"]

        # Direct & URL-encoded path traversal MUST be rejected
        for bad_path in (
            "/api/meetings/../../etc/passwd",
            "/api/meetings/%2e%2e%2f%2e%2e%2fetc%2fpasswd",
            "/api/meetings/..%2fsecrets.env",
            "/api/meetings/not_markdown.txt",
        ):
            st_bad, _, _ = _req(server, "GET", bad_path)
            assert st_bad in (400, 403), f"Expected 400/403 for {bad_path}, got {st_bad}"

    def test_secrets_write_only_0600_never_leaks_values(self, live_dashboard, monkeypatch):
        server, paths = live_dashboard
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        secret_val = "gsk_super_secret_dashboard_test_9876543210"

        # Save secret
        st_set, raw_set, _ = _req(
            server,
            "POST",
            "/api/secrets",
            body={"key": "GROQ_API_KEY", "value": secret_val},
            csrf=server.csrf_token,
        )
        assert st_set == 200
        assert secret_val not in raw_set
        assert paths.secrets_path.is_file()

        # Verify 0600 permissions on POSIX
        if os.name == "posix":
            mode = stat.S_IMODE(paths.secrets_path.stat().st_mode)
            assert mode == 0o600

        # GET /api/secrets MUST show Configured=True and NEVER contain the secret value!
        st_get, raw_get, _ = _req(server, "GET", "/api/secrets")
        assert st_get == 200
        assert secret_val not in raw_get
        assert "gsk_" not in raw_get
        by_key = {item["key"]: item for item in json.loads(raw_get)["secrets"]}
        assert by_key["GROQ_API_KEY"]["configured"] is True
        assert by_key["GROQ_API_KEY"]["source"] == "secrets.env"

        # Disallowed key rejected
        st_bad, _, _ = _req(
            server,
            "POST",
            "/api/secrets",
            body={"key": "PATH", "value": "/tmp/evil"},
            csrf=server.csrf_token,
        )
        assert st_bad == 400

        # Clear secret
        st_clr, _, _ = _req(
            server,
            "POST",
            "/api/secrets",
            body={"key": "GROQ_API_KEY", "action": "clear"},
            csrf=server.csrf_token,
        )
        assert st_clr == 200
        _, raw_after, _ = _req(server, "GET", "/api/secrets")
        by_key_after = {item["key"]: item for item in json.loads(raw_after)["secrets"]}
        assert by_key_after["GROQ_API_KEY"]["configured"] is False

    def test_voiceprint_clear_routines_and_voice_command(self, live_dashboard, monkeypatch, tmp_path: Path):
        server, paths = live_dashboard
        vp = OwnerVoiceprintVerifier(voiceprint_path=paths.voiceprint_path, enabled=True)
        t = np.arange(16000, dtype=np.float32) / 16000.0
        vp.enroll_from_samples([0.2 * np.sin(2.0 * np.pi * 150.0 * t)], sr=16000)

        st_vp, raw_vp, _ = _req(server, "GET", "/api/voiceprint")
        assert st_vp == 200
        assert json.loads(raw_vp)["enrolled"] is True

        st_clr, _, _ = _req(server, "POST", "/api/voiceprint/clear", body={}, csrf=server.csrf_token)
        assert st_clr == 200
        assert vp.is_enrolled() is False

        st_rt, raw_rt, _ = _req(server, "GET", "/api/routines")
        assert st_rt == 200
        assert len(json.loads(raw_rt)["routines"]) >= 3

        # Voice command "dashboard kholo" opens running dashboard in browser
        opened: list[str] = []
        monkeypatch.setattr("perla.live_pty.webbrowser.open", lambda url: opened.append(url) or True)
        cfg = load_config(paths.config_path)
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=paths.config_path)
        app.hud = MagicMock()
        app.dashboard = server

        assert app._handle_quick_command("dashboard kholo") is True
        assert opened == [server.url]
