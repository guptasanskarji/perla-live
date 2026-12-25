"""Real HTTP integration & security tests for Multi-Persona Voice Studio Dashboard API & UI."""

from __future__ import annotations

import http.client
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from perla.config import load_config
from perla.tts.personas import VoicePersonaManager
from perla.web.dashboard import DashboardPaths, DashboardServer

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


@dataclass
class _FakePersona:
    name: str
    display_name: str
    description: str
    prompt_prefix: str = ""
    edge_voice: str = "en-IN-NeerjaExpressiveNeural"
    rate: str = "+2%"
    pitch: str = "+0Hz"
    chatterbox_exaggeration: float = 0.5
    custom: bool = False
    has_ref_wav: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "prompt_prefix": self.prompt_prefix,
            "edge_voice": self.edge_voice,
            "rate": self.rate,
            "pitch": self.pitch,
            "chatterbox_exaggeration": self.chatterbox_exaggeration,
            "custom": self.custom,
            "has_ref_wav": self.has_ref_wav,
        }


class _FakePersonaManager:
    """Lightweight duck-typed persona manager matching the Voice Studio protocol."""

    def __init__(self, *, voices_dir: str = "~/.perla/voices") -> None:
        self.voices_dir = voices_dir
        self._active = "perla"
        self._personas: dict[str, _FakePersona] = {
            "perla": _FakePersona(
                name="perla",
                display_name="Perla (Default)",
                description="Warm, friendly Hinglish voice assistant.",
                edge_voice="en-IN-NeerjaExpressiveNeural",
                rate="+2%",
                pitch="+0Hz",
                chatterbox_exaggeration=0.5,
                custom=False,
                has_ref_wav=False,
            ),
            "jarvis": _FakePersona(
                name="jarvis",
                display_name="Jarvis",
                description="Crisp, calm systems architect.",
                prompt_prefix="Speak crisply like a calm engineering chief of staff.",
                edge_voice="en-GB-RyanNeural",
                rate="+0%",
                pitch="-2Hz",
                chatterbox_exaggeration=0.35,
                custom=False,
                has_ref_wav=True,
            ),
        }

    def status_summary(self) -> dict[str, Any]:
        items = []
        for p in self._personas.values():
            d = p.to_dict()
            d["active"] = p.name == self._active
            items.append(d)
        return {
            "active": self._active,
            "voices_dir": self.voices_dir,
            "personas": items,
        }

    def get_active(self) -> _FakePersona:
        return self._personas[self._active]

    def set_active(self, name: str) -> _FakePersona:
        key = str(name or "").strip().lower()
        if key not in self._personas:
            raise ValueError(f"Unknown voice persona: {name!r}")
        self._active = key
        return self._personas[key]

    def save_custom_persona(
        self,
        *,
        name: str,
        display_name: str = "",
        description: str = "",
        prompt_prefix: str = "",
        edge_voice: str = "en-IN-NeerjaExpressiveNeural",
        rate: str = "+0%",
        pitch: str = "+0Hz",
        chatterbox_exaggeration: float = 0.5,
    ) -> _FakePersona:
        key = str(name or "").strip().lower()
        if not _SLUG_RE.fullmatch(key):
            raise ValueError(f"Invalid persona name slug: {name!r}")
        existing = self._personas.get(key)
        if existing is not None and not existing.custom:
            raise ValueError(f"Cannot overwrite built-in persona: {key!r}")
        persona = _FakePersona(
            name=key,
            display_name=display_name or key.title(),
            description=description,
            prompt_prefix=prompt_prefix,
            edge_voice=edge_voice,
            rate=rate,
            pitch=pitch,
            chatterbox_exaggeration=float(chatterbox_exaggeration),
            custom=True,
            has_ref_wav=False,
        )
        self._personas[key] = persona
        return persona

    def delete_custom_persona(self, name: str) -> bool:
        key = str(name or "").strip().lower()
        persona = self._personas.get(key)
        if persona is None:
            return False
        if not persona.custom:
            raise ValueError(f"Cannot delete built-in persona: {key!r}")
        del self._personas[key]
        if self._active == key:
            self._active = "perla"
        return True


def _http_req(
    server: DashboardServer,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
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


def _read_first_heartbeat(server: DashboardServer) -> dict[str, Any]:
    conn = http.client.HTTPConnection(server.host, server.port, timeout=5)
    conn.request("GET", "/api/events")
    resp = conn.getresponse()
    assert resp.status == 200
    line1 = resp.readline().decode("utf-8")
    line2 = resp.readline().decode("utf-8")
    conn.close()
    assert line1.strip() == "event: heartbeat"
    assert line2.startswith("data: ")
    return json.loads(line2[len("data: ") :])


@pytest.fixture()
def make_dashboard(tmp_path: Path):
    servers: list[DashboardServer] = []

    def _factory(
        *,
        persona_manager: Any = None,
        on_persona_change: Any = None,
    ) -> DashboardServer:
        cfg_path = tmp_path / "config.yaml"
        if not cfg_path.exists():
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
        server = DashboardServer(
            config_path=cfg_path,
            config=cfg,
            port=0,
            paths=paths,
            doctor_fn=lambda p, cs: {"ok": True, "checks": [], "latency": {}},
            heartbeat_interval_s=0.25,
            persona_manager=persona_manager,
            on_persona_change=on_persona_change,
        )
        server.start(background=True)
        servers.append(server)
        return server

    yield _factory

    for srv in servers:
        srv.stop()


class TestVoiceStudioDashboardAPI:
    def test_get_personas_list_and_secret_redaction_and_heartbeat(self, make_dashboard):
        mgr = _FakePersonaManager()
        mgr._personas["jarvis"].description = (
            "Architect with GROQ_API_KEY=gsk_supersecretleak123456789012345"
        )
        server = make_dashboard(persona_manager=mgr)

        st, raw, _ = _http_req(server, "GET", "/api/personas")
        assert st == 200
        assert "gsk_supersecretleak123456789012345" not in raw
        data = json.loads(raw)
        assert data["available"] is True
        assert data["active"] == "perla"
        assert data["voices_dir"] == "~/.perla/voices"
        names = [p["name"] for p in data["personas"]]
        assert names == ["perla", "jarvis"]

        hb = _read_first_heartbeat(server)
        assert hb["active_persona"] == "perla"

        # Detach manager -> available False and 503 on mutations
        server.set_persona_manager(None)
        st_off, raw_off, _ = _http_req(server, "GET", "/api/personas")
        assert st_off == 200
        assert json.loads(raw_off) == {
            "available": False,
            "active": "perla",
            "personas": [],
        }

        st_503, _, _ = _http_req(
            server,
            "POST",
            "/api/personas/select",
            body={"name": "jarvis"},
            csrf=server.csrf_token,
        )
        assert st_503 == 503

    def test_select_persona_csrf_callback_and_validation(self, make_dashboard):
        mgr = _FakePersonaManager()
        changed: list[Any] = []
        server = make_dashboard(persona_manager=mgr, on_persona_change=changed.append)

        # Missing CSRF -> 403
        st_no_csrf, raw_no_csrf, _ = _http_req(
            server,
            "POST",
            "/api/personas/select",
            body={"name": "jarvis"},
        )
        assert st_no_csrf == 403
        assert "csrf" in raw_no_csrf.lower()

        # Cross-origin with valid CSRF -> 403
        st_origin, _, _ = _http_req(
            server,
            "POST",
            "/api/personas/select",
            body={"name": "jarvis"},
            csrf=server.csrf_token,
            headers={"Origin": "https://evil.example.com"},
        )
        assert st_origin == 403

        # Non-localhost Host -> 403
        st_host, _, _ = _http_req(
            server,
            "GET",
            "/api/personas",
            headers={"Host": "evil.attacker.test:7788"},
        )
        assert st_host == 403

        # Empty / invalid name -> 400
        for bad_body in ({}, {"name": ""}, {"name": "   "}, {"name": 123}):
            st_bad, _, _ = _http_req(
                server,
                "POST",
                "/api/personas/select",
                body=bad_body,
                csrf=server.csrf_token,
            )
            assert st_bad == 400

        # Unknown persona -> 400
        st_unk, raw_unk, _ = _http_req(
            server,
            "POST",
            "/api/personas/select",
            body={"name": "nonexistent"},
            csrf=server.csrf_token,
        )
        assert st_unk == 400
        assert "unknown" in raw_unk.lower()

        # Valid selection -> 200, triggers on_persona_change, updates SSE heartbeat
        st_ok, raw_ok, _ = _http_req(
            server,
            "POST",
            "/api/personas/select",
            body={"name": "jarvis"},
            csrf=server.csrf_token,
        )
        assert st_ok == 200
        data = json.loads(raw_ok)
        assert data["ok"] is True
        assert data["active"] == "jarvis"
        assert data["summary"]["active"] == "jarvis"
        assert len(changed) == 1
        assert changed[0].name == "jarvis"

        hb = _read_first_heartbeat(server)
        assert hb["active_persona"] == "jarvis"

        # Callback raising exception must not fail the HTTP response
        def _boom(_p: Any) -> None:
            raise RuntimeError("audio engine temporarily busy")

        server.set_persona_manager(mgr, on_change=_boom)
        st_safe, raw_safe, _ = _http_req(
            server,
            "POST",
            "/api/personas/select",
            body={"name": "perla"},
            csrf=server.csrf_token,
        )
        assert st_safe == 200
        assert json.loads(raw_safe)["active"] == "perla"

    def test_custom_persona_create_secret_blocking_and_validation(self, make_dashboard):
        mgr = _FakePersonaManager()
        server = make_dashboard(persona_manager=mgr)

        # Missing CSRF -> 403
        st_csrf, _, _ = _http_req(
            server,
            "POST",
            "/api/personas/custom",
            body={"name": "mentor_pro", "display_name": "Mentor Pro"},
        )
        assert st_csrf == 403

        # Secret in prompt_prefix -> 400
        st_sec1, raw_sec1, _ = _http_req(
            server,
            "POST",
            "/api/personas/custom",
            body={
                "name": "leaky_one",
                "display_name": "Leaky",
                "description": "Normal description",
                "prompt_prefix": "Use key sk-proj-abcdefghijklmnopqrstuvwxyz123456 when answering",
            },
            csrf=server.csrf_token,
        )
        assert st_sec1 == 400
        assert "refused" in raw_sec1.lower()

        # Secret in description -> 400
        st_sec2, raw_sec2, _ = _http_req(
            server,
            "POST",
            "/api/personas/custom",
            body={
                "name": "leaky_two",
                "display_name": "Leaky 2",
                "description": "GROQ_API_KEY=gsk_supersecretkeyvalue123456789012345",
                "prompt_prefix": "Friendly tone",
            },
            csrf=server.csrf_token,
        )
        assert st_sec2 == 400
        assert "refused" in raw_sec2.lower()

        # Invalid slug name -> 400
        st_bad_slug, _, _ = _http_req(
            server,
            "POST",
            "/api/personas/custom",
            body={"name": "../evil persona!", "display_name": "Bad"},
            csrf=server.csrf_token,
        )
        assert st_bad_slug == 400

        # Attempting to overwrite built-in persona -> 400
        st_builtin, raw_builtin, _ = _http_req(
            server,
            "POST",
            "/api/personas/custom",
            body={"name": "perla", "display_name": "Hijacked Perla"},
            csrf=server.csrf_token,
        )
        assert st_builtin == 400
        assert "built-in" in raw_builtin.lower()

        # Invalid chatterbox_exaggeration (> 1.5 or < 0.0) -> 400
        for bad_exag in (-0.1, 1.51, 2.0, 9.5):
            st_exag, _, _ = _http_req(
                server,
                "POST",
                "/api/personas/custom",
                body={"name": "mentor_bad", "chatterbox_exaggeration": bad_exag},
                csrf=server.csrf_token,
            )
            assert st_exag == 400

        # Valid custom persona creation -> 200
        st_ok, raw_ok, _ = _http_req(
            server,
            "POST",
            "/api/personas/custom",
            body={
                "name": "coach_ravi",
                "display_name": "Coach Ravi",
                "description": "Energetic coding coach.",
                "prompt_prefix": "Be encouraging, crisp, and tactical.",
                "edge_voice": "en-IN-PrabhatNeural",
                "rate": "+5%",
                "pitch": "+2Hz",
                "chatterbox_exaggeration": 0.65,
            },
            csrf=server.csrf_token,
        )
        assert st_ok == 200
        data = json.loads(raw_ok)
        assert data["ok"] is True
        assert data["persona"]["name"] == "coach_ravi"
        assert data["persona"]["display_name"] == "Coach Ravi"
        assert data["persona"]["custom"] is True
        assert data["persona"]["rate"] == "+5%"
        assert data["persona"]["pitch"] == "+2Hz"
        assert data["persona"]["chatterbox_exaggeration"] == pytest.approx(0.65)
        assert any(p["name"] == "coach_ravi" for p in data["summary"]["personas"])

    def test_delete_custom_persona_and_refuse_builtin(self, make_dashboard):
        mgr = _FakePersonaManager()
        changed: list[Any] = []
        server = make_dashboard(persona_manager=mgr, on_persona_change=changed.append)

        # Create and activate custom persona
        st_c, _, _ = _http_req(
            server,
            "POST",
            "/api/personas/custom",
            body={"name": "temp_voice", "display_name": "Temp Voice"},
            csrf=server.csrf_token,
        )
        assert st_c == 200

        st_s, _, _ = _http_req(
            server,
            "POST",
            "/api/personas/select",
            body={"name": "temp_voice"},
            csrf=server.csrf_token,
        )
        assert st_s == 200
        assert len(changed) == 1

        # Missing CSRF -> 403
        st_csrf, _, _ = _http_req(
            server,
            "POST",
            "/api/personas/delete",
            body={"name": "temp_voice"},
        )
        assert st_csrf == 403

        # Refuses built-in persona deletion -> 400
        st_bi, raw_bi, _ = _http_req(
            server,
            "POST",
            "/api/personas/delete",
            body={"name": "perla"},
            csrf=server.csrf_token,
        )
        assert st_bi == 400
        assert "built-in" in raw_bi.lower()

        # Deletes active custom persona -> 200, falls back to perla, triggers on_persona_change
        st_del, raw_del, _ = _http_req(
            server,
            "POST",
            "/api/personas/delete",
            body={"name": "temp_voice"},
            csrf=server.csrf_token,
        )
        assert st_del == 200
        data = json.loads(raw_del)
        assert data["ok"] is True
        assert data["deleted"] is True
        assert data["summary"]["active"] == "perla"
        assert all(p["name"] != "temp_voice" for p in data["summary"]["personas"])
        assert len(changed) == 2
        assert changed[1].name == "perla"

        # Deleting already-deleted custom persona -> 200 with deleted=False
        st_again, raw_again, _ = _http_req(
            server,
            "POST",
            "/api/personas/delete",
            body={"name": "temp_voice"},
            csrf=server.csrf_token,
        )
        assert st_again == 200
        assert json.loads(raw_again)["deleted"] is False

    def test_real_persona_manager_editing_active_custom_fires_callback_and_exag_bound(
        self, make_dashboard, tmp_path: Path
    ):
        real_mgr = VoicePersonaManager(
            personas_path=tmp_path / "real_personas.yaml",
            state_path=tmp_path / "real_persona_state.json",
            voices_dir=tmp_path / "real_voices",
        )
        changed: list[Any] = []
        server = make_dashboard(persona_manager=real_mgr, on_persona_change=changed.append)

        # Boundary check: 1.6 rejected (400), 1.5 accepted (200)
        st_over, raw_over, _ = _http_req(
            server,
            "POST",
            "/api/personas/custom",
            body={
                "name": "live_coach",
                "display_name": "Live Coach",
                "chatterbox_exaggeration": 1.6,
            },
            csrf=server.csrf_token,
        )
        assert st_over == 400
        assert "1.5" in raw_over

        # Create inactive custom persona -> does NOT fire on_persona_change
        st_create, _, _ = _http_req(
            server,
            "POST",
            "/api/personas/custom",
            body={
                "name": "live_coach",
                "display_name": "Live Coach v1",
                "rate": "+2%",
                "pitch": "+0Hz",
                "chatterbox_exaggeration": 1.5,
            },
            csrf=server.csrf_token,
        )
        assert st_create == 200
        assert len(changed) == 0

        # Activate live_coach -> fires on_persona_change (#1)
        st_sel, _, _ = _http_req(
            server,
            "POST",
            "/api/personas/select",
            body={"name": "live_coach"},
            csrf=server.csrf_token,
        )
        assert st_sel == 200
        assert len(changed) == 1
        assert changed[0].name == "live_coach"
        assert changed[0].rate == "+2%"

        # Edit the CURRENTLY ACTIVE custom persona -> immediately fires on_persona_change (#2)
        st_edit, raw_edit, _ = _http_req(
            server,
            "POST",
            "/api/personas/custom",
            body={
                "name": "live_coach",
                "display_name": "Live Coach v2",
                "rate": "+10%",
                "pitch": "-3Hz",
                "chatterbox_exaggeration": 0.85,
            },
            csrf=server.csrf_token,
        )
        assert st_edit == 200
        data = json.loads(raw_edit)
        assert data["persona"]["display_name"] == "Live Coach v2"
        assert len(changed) == 2
        assert changed[1].name == "live_coach"
        assert changed[1].display_name == "Live Coach v2"
        assert changed[1].rate == "+10%"
        assert changed[1].pitch == "-3Hz"
        assert changed[1].chatterbox_exaggeration == pytest.approx(0.85)

        # Heartbeat reads active_name in O(1) without calling status_summary()
        summary_calls = 0
        orig_summary = real_mgr.status_summary

        def _counting_summary() -> dict[str, Any]:
            nonlocal summary_calls
            summary_calls += 1
            return orig_summary()

        real_mgr.status_summary = _counting_summary  # type: ignore[method-assign]
        hb = _read_first_heartbeat(server)
        assert hb["active_persona"] == "live_coach"
        assert summary_calls == 0

    def test_lazy_persona_manager_uses_config_tts_paths(self, tmp_path: Path):
        custom_dir = tmp_path / "custom_voice_cfg"
        personas_file = custom_dir / "my_personas.yaml"
        voices_dir = custom_dir / "my_voices"
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "tts:\n"
            "  default_persona: mentor\n"
            f"  personas_path: {json.dumps(str(personas_file))}\n"
            f"  voices_dir: {json.dumps(str(voices_dir))}\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        server = DashboardServer(
            config_path=cfg_path,
            config=cfg,
            port=0,
            doctor_fn=lambda p, cs: {"ok": True, "checks": [], "latency": {}},
        )
        mgr = server._get_persona_manager()
        assert isinstance(mgr, VoicePersonaManager)
        assert mgr.personas_path == personas_file
        assert mgr.state_path == personas_file.parent / "persona_state.json"
        assert mgr.voices_dir == voices_dir
        assert mgr.active_name == "mentor"


class TestVoiceStudioDashboardUI:
    def test_ui_html_serves_voice_studio_offline_and_xss_safe(self, make_dashboard):
        server = make_dashboard(persona_manager=_FakePersonaManager())

        st, html_text, headers = _http_req(server, "GET", "/")
        assert st == 200
        assert "text/html" in headers.get("content-type", "")
        # Strictly offline: zero external HTTP(S) URLs
        assert "https://" not in html_text
        assert "http://" not in html_text

        # Voice Studio card, controls & API wiring
        assert 'id="panel-voice"' in html_text
        assert 'id="voice-studio-card"' in html_text
        assert 'id="active-persona-badge"' in html_text
        assert 'id="personas-list"' in html_text
        assert 'id="voice-preview-card"' in html_text
        assert "api('/api/personas')" in html_text
        assert "/api/personas/select" in html_text
        assert "/api/personas/custom" in html_text
        assert "/api/personas/delete" in html_text
        assert "active_persona" in html_text
        assert "Ref WAV Ready" in html_text
        assert "Default Voice" in html_text

        # Strict XSS safety: zero innerHTML anywhere in Voice Studio rendering/actions
        start_idx = html_text.index("function updateActivePersonaBadge(")
        end_idx = html_text.index("// SSE Live Heartbeat")
        voice_studio_js = html_text[start_idx:end_idx]
        assert "innerHTML" not in voice_studio_js
        assert "document.createElement" in voice_studio_js
        assert ".textContent" in voice_studio_js
