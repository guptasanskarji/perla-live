"""Zero-dependency localhost-only Visual Control Center (`http://127.0.0.1:7788`).

Security invariants:
- Strictly binds to `127.0.0.1` only (never `0.0.0.0` or external interfaces).
- Validates `Host` and `Origin` headers against localhost/127.0.0.1 on every request.
- Requires a per-process `X-Perla-CSRF` header token on all mutating (`POST`/`PUT`/`DELETE`) requests.
- `~/.perla/secrets.env` is strictly write-only (`0600`): GET returns only `Configured` / `Not set`
  metadata and NEVER leaks raw secret values over HTTP.
- Memory edits (`USER.md` / `MEMORY.md`) are strictly guarded by `contains_sensitive_secret()`.
- Meeting transcript reads enforce strict path-traversal rejection.
"""

from __future__ import annotations

import argparse
import hmac
import inspect
import json
import logging
import math
import os
import re
import secrets
import sys
import threading
import time
import urllib.parse
import webbrowser
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import resource
except ImportError:  # pragma: no cover - Windows fallback
    resource = None  # type: ignore[assignment]

from perla.actions.routines import RoutineManager
from perla.audio.voiceprint import (
    DEFAULT_VOICEPRINT_PATH,
    VoiceprintRegistry,
    resolve_voiceprints_dir,
)
from perla.brain.providers import DEFAULT_SECRETS_PATH, load_secrets_env
from perla.bridge import (
    clear_telegram_chat_history,
    load_telegram_chat_history,
    resolve_telegram_credentials,
)
from perla.bridge import telegram as telegram_mod
from perla.config import PerlaConfig, load_config, resolve_default_config_path
from perla.gateway.session_watcher import MultiSessionManager
from perla.mcp import DEFAULT_MCP_CONFIG_PATH, setup_mcp_config
from perla.memory import (
    ClipboardMemoryManager,
    PersonalMemoryManager,
    contains_sensitive_secret,
)
from perla.memory import clipboard_memory as clipboard_memory_mod
from perla.plugins import PluginManager
from perla.plugins import loader as plugin_loader_mod
from perla.proactive import automations as automations_mod
from perla.proactive.automations import PersonalAutomationManager
from perla.rag import DEFAULT_RAG_DB_PATH, SecondBrainIndex
from perla.tts.sherpa_tts import discover_offline_tts_layout
from perla.tts.text_cleaner import clean_for_speech
from perla.utils.latency import LatencyProfiler
from perla.utils.logging_manager import SECRET_PATTERNS, redact_secrets
from perla.utils.model_provisioner import (
    get_models_dir,
    get_models_status,
    normalize_model_keys,
    provision_models,
)
from perla.utils.modes import VoiceModeManager
from perla.utils.notes_timers import NotesAndTimersManager, _get_tasks_file_lock
from perla.web.ui_html import render_dashboard_html

logger = logging.getLogger(__name__)

LOOPBACK_HOST = "127.0.0.1"
DEFAULT_DASHBOARD_PORT = 7788

ALLOWED_SECRET_KEYS: tuple[str, ...] = (
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "NVIDIA_API_KEY",
    "SARVAM_API_KEY",
    "GOOGLE_CALENDAR_ICS_URL",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_ALLOWED_CHAT_ID",
    "GMAIL_ADDRESS",
    "GMAIL_APP_PASSWORD",
)

_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})


def _get_process_rss_mb() -> float:
    """Return current process max RSS in MB using stdlib `resource` (zero dependencies)."""
    if resource is None:
        return 0.0
    try:
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if rss <= 0:
            return 0.0
        if sys.platform == "darwin":
            return round(rss / (1024.0 * 1024.0), 1)
        return round(rss / 1024.0, 1)
    except Exception:
        return 0.0


@dataclass
class DashboardPaths:
    """Filesystem locations served by `DashboardServer` (overridable for tests)."""

    config_path: Path
    memory_dir: Path
    tasks_state_path: Path
    mcp_config_path: Path
    meetings_dir: Path
    secrets_path: Path
    voiceprint_path: Path
    routines_path: Path
    latency_path: Path
    rag_db_path: Optional[Path] = None
    telegram_chat_path: Optional[Path] = None
    automations_path: Optional[Path] = None
    models_dir: Optional[Path] = None
    agy_brain_dir: Optional[Path] = None
    claude_projects_dir: Optional[Path] = None
    pinned_sessions_path: Optional[Path] = None
    plugins_dir: Optional[Path] = None
    clipboard_history_path: Optional[Path] = None

    @classmethod
    def from_config(cls, config_path: Path, cfg: PerlaConfig) -> "DashboardPaths":
        perla_home = Path.home() / ".perla"
        return cls(
            config_path=config_path,
            memory_dir=perla_home / "memory",
            tasks_state_path=perla_home / "tasks_state.json",
            mcp_config_path=DEFAULT_MCP_CONFIG_PATH,
            meetings_dir=Path(cfg.meetings.dir).expanduser(),
            secrets_path=Path(cfg.brain.secrets_file).expanduser()
            if cfg.brain.secrets_file
            else DEFAULT_SECRETS_PATH,
            voiceprint_path=Path(cfg.wake.voiceprint_path).expanduser()
            if cfg.wake.voiceprint_path
            else DEFAULT_VOICEPRINT_PATH,
            routines_path=perla_home / "routines.yaml",
            latency_path=Path.home() / ".cache" / "perla" / "latency.jsonl",
            rag_db_path=Path(cfg.rag.db_path).expanduser()
            if cfg.rag.db_path
            else DEFAULT_RAG_DB_PATH,
            telegram_chat_path=telegram_mod.DEFAULT_TELEGRAM_CHAT_PATH,
            automations_path=automations_mod.DEFAULT_AUTOMATIONS_PATH,
            models_dir=get_models_dir(),
            plugins_dir=plugin_loader_mod.DEFAULT_PLUGINS_DIR,
            clipboard_history_path=clipboard_memory_mod.DEFAULT_CLIPBOARD_HISTORY_PATH,
        )


def _is_localhost_host_header(host_header: Optional[str]) -> bool:
    if not host_header:
        return True
    raw = host_header.strip().lower()
    if not raw:
        return True
    if raw.startswith("[::1]"):
        rest = raw[5:]
        return rest == "" or (rest.startswith(":") and rest[1:].isdigit())
    host_only = raw.split(":", 1)[0]
    return host_only in _LOCAL_HOSTS


def _is_localhost_origin(origin_header: Optional[str]) -> bool:
    if not origin_header:
        return True
    parsed = urllib.parse.urlparse(origin_header.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    hostname = (parsed.hostname or "").lower()
    return hostname in _LOCAL_HOSTS


_EXTRA_SECRET_RE = re.compile(
    r"\b[A-Z0-9_]*(?:API_KEY|BOT_TOKEN|SECRET_KEY|ACCESS_TOKEN)\s*=\s*\S+",
    re.IGNORECASE,
)


def _has_secret_in_document(content: str) -> bool:
    if not content:
        return False
    if (
        contains_sensitive_secret(content)
        or any(pat.search(content) for pat in SECRET_PATTERNS)
        or _EXTRA_SECRET_RE.search(content)
    ):
        return True
    for line in content.splitlines():
        if line.strip() and (
            contains_sensitive_secret(line)
            or any(pat.search(line) for pat in SECRET_PATTERNS)
            or _EXTRA_SECRET_RE.search(line)
        ):
            return True
    return False


_SECRET_LINEBREAK_RE = re.compile(r"[\r\n\v\f\x1c-\x1e\x85\u2028\u2029\x00]+")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _chmod_private(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _update_secrets_env_file(
    path: Path,
    key: str,
    value: Optional[str],
) -> None:
    """Atomically set or clear a whitelisted key in `secrets.env` with `0600` permissions."""
    if key not in ALLOWED_SECRET_KEYS or not _ENV_KEY_RE.fullmatch(key):
        raise ValueError(f"Unsupported secret key: {key}")

    existing_lines: list[str] = []
    if path.is_file():
        existing_lines = path.read_text(encoding="utf-8").splitlines()

    new_lines: list[str] = []
    replaced = False
    clean_val = None if value is None else _SECRET_LINEBREAK_RE.sub("", value).strip()

    for line in existing_lines:
        stripped = line.strip()
        check = stripped[7:].strip() if stripped.startswith("export ") else stripped
        if check.startswith(f"{key}="):
            if clean_val is not None:
                new_lines.append(f"{key}={clean_val}")
                replaced = True
            # If clearing (clean_val is None), drop the existing line
            continue
        new_lines.append(line)

    if clean_val is not None and not replaced:
        new_lines.append(f"{key}={clean_val}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    content = ("\n".join(new_lines) + "\n") if new_lines else ""
    try:
        if os.name == "posix":
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
        else:
            tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
        _chmod_private(path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_tasks_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"version": 1, "timers": [], "todos": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("version", 1)
            if not isinstance(data.get("timers"), list):
                data["timers"] = []
            if not isinstance(data.get("todos"), list):
                data["todos"] = []
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"version": 1, "timers": [], "todos": []}


def _write_tasks_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class _PerlaHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = sys.platform != "win32"
    daemon_threads = True


class DashboardServer:
    """Pure-stdlib localhost Control Center server for Perla (`127.0.0.1` only)."""

    def __init__(
        self,
        *,
        config_path: Optional[str | Path] = None,
        config: Optional[PerlaConfig] = None,
        port: int = DEFAULT_DASHBOARD_PORT,
        paths: Optional[DashboardPaths] = None,
        doctor_fn: Optional[Callable[[Path, bool], dict[str, Any]]] = None,
        heartbeat_interval_s: float = 5.0,
        session_watcher: Optional[MultiSessionManager] = None,
        automations: Optional[PersonalAutomationManager] = None,
        notes_timers: Optional[NotesAndTimersManager] = None,
        provision_models_fn: Optional[Callable[..., list[Any]]] = None,
        plugins: Optional[PluginManager] = None,
        clipboard_memory: Optional[ClipboardMemoryManager] = None,
        voice_preview_fn: Optional[Callable[..., Any]] = None,
        mentor_manager: Optional[Any] = None,
        worker_pool: Optional[Any] = None,
        persona_manager: Optional[Any] = None,
        on_persona_change: Optional[Callable[[Any], None]] = None,
        savings_telemetry: Optional[Any] = None,
        skill_registry: Optional[Any] = None,
        connector_manager: Optional[Any] = None,
    ) -> None:
        self.config_path = (
            Path(config_path)
            if config_path is not None
            else resolve_default_config_path()
        )
        self.config = config if config is not None else load_config(str(self.config_path))
        self._has_custom_rag_db: bool = bool(paths is not None and paths.rag_db_path is not None)
        self.paths = paths if paths is not None else DashboardPaths.from_config(self.config_path, self.config)
        self._requested_port = int(port)
        self._doctor_fn = doctor_fn
        self._provision_models_fn = provision_models_fn or provision_models
        self._voice_preview_fn = voice_preview_fn
        self._heartbeat_interval_s = max(0.2, float(heartbeat_interval_s))
        self.csrf_token: str = secrets.token_urlsafe(32)
        self._started_monotonic: float = time.monotonic()

        self._lock = threading.Lock()
        self._rag_lock = threading.Lock()
        self._models_lock = threading.Lock()
        self._models_downloading: bool = False
        self._models_progress: dict[str, Any] = {}
        self._models_last_results: list[dict[str, Any]] = []
        self._models_last_error: str = ""
        self._models_thread: Optional[threading.Thread] = None
        self._owns_session_watcher: bool = session_watcher is None
        self._automations: Optional[PersonalAutomationManager] = automations
        self._notes_timers: Optional[NotesAndTimersManager] = notes_timers
        self._plugins: Optional[PluginManager] = plugins
        self._plugins_sig: Optional[tuple[Any, ...]] = None
        self._clipboard_memory: Optional[ClipboardMemoryManager] = clipboard_memory
        self._mentor_manager: Optional[Any] = mentor_manager
        self._worker_pool: Optional[Any] = worker_pool
        self._persona_manager: Optional[Any] = persona_manager
        self._on_persona_change: Optional[Callable[[Any], None]] = on_persona_change
        self._persona_manager_detached: bool = False
        self._savings_telemetry: Optional[Any] = savings_telemetry
        self._skill_registry: Optional[Any] = skill_registry
        self._connector_manager: Optional[Any] = connector_manager
        self._custom_rag_index: Optional[SecondBrainIndex] = None
        self._session_watcher: MultiSessionManager = (
            session_watcher
            if session_watcher is not None
            else MultiSessionManager(
                agy_brain_dir=self.paths.agy_brain_dir,
                claude_projects_dir=self.paths.claude_projects_dir,
                pinned_sessions_path=self.paths.pinned_sessions_path,
            )
        )
        self._stop_event = threading.Event()
        self._httpd: Optional[_PerlaHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def host(self) -> str:
        return LOOPBACK_HOST

    @property
    def port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self._requested_port

    @property
    def url(self) -> str:
        return f"http://{LOOPBACK_HOST}:{self.port}"

    @property
    def is_running(self) -> bool:
        return self._httpd is not None and not self._stop_event.is_set()

    def set_worker_pool(self, pool: Any) -> None:
        """Attach or detach the background orchestrator worker pool."""
        with self._lock:
            self._worker_pool = pool

    def set_persona_manager(
        self,
        manager: Any,
        *,
        on_change: Optional[Callable[[Any], None]] = None,
    ) -> None:
        """Attach or detach the multi-persona Voice Studio manager."""
        with self._lock:
            self._persona_manager = manager
            self._persona_manager_detached = manager is None
            if on_change is not None or manager is None:
                self._on_persona_change = on_change

    def set_telemetry_and_skills(
        self,
        *,
        savings_telemetry: Any = None,
        skill_registry: Any = None,
        connector_manager: Any = None,
        rag_index: Any = None,
    ) -> None:
        """Thread-safely attach savings telemetry, skill registry, connectors, and/or RAG index."""
        with self._lock:
            if savings_telemetry is not None:
                self._savings_telemetry = savings_telemetry
            if skill_registry is not None:
                self._skill_registry = skill_registry
            if connector_manager is not None:
                self._connector_manager = connector_manager
            if rag_index is not None:
                self._custom_rag_index = rag_index

    def _run_doctor_checks(self) -> list[dict[str, Any]]:
        if self._doctor_fn is not None:
            report = self._doctor_fn(self.paths.config_path, False)
            return list(report.get("checks", []))
        from perla.doctor import run_doctor

        report = run_doctor(self.paths.config_path, check_screen=False)
        return list(report.get("checks", []))

    def _get_shared_notes_timers(self) -> Optional[NotesAndTimersManager]:
        if self._notes_timers is None:
            return None
        target = self.paths.tasks_state_path
        try:
            if self._notes_timers.state_path.resolve(strict=False) == target.resolve(strict=False):
                return self._notes_timers
        except OSError:
            if self._notes_timers.state_path == target:
                return self._notes_timers
        return None

    def _build_heartbeat_payload(self) -> dict[str, Any]:
        shared = self._get_shared_notes_timers()
        if shared is not None:
            pending_todos = shared.pending_todo_count()
        else:
            with _get_tasks_file_lock(self.paths.tasks_state_path):
                tasks = _read_tasks_state(self.paths.tasks_state_path)
            pending_todos = sum(
                1 for t in tasks.get("todos", []) if isinstance(t, dict) and not t.get("done")
            )
        profiler = LatencyProfiler(log_path=self.paths.latency_path)
        lat = profiler.summarize(limit=30)
        vp = self._voiceprint_registry()
        est_usd_saved, local_ratio_pct = self._get_savings_heartbeat_fields()
        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "backend": self.config.gateway.active_backend,
            "stt_engine": self.config.stt.engine,
            "tts_engine": self.config.tts.engine,
            "pending_todos": pending_todos,
            "latency_turns": int(lat.get("count", 0)),
            "voiceprint_active": bool(self.config.wake.voiceprint_enabled and vp.is_enrolled()),
            "workers_active": self._get_workers_active_count(),
            "active_persona": self._get_active_persona_name(),
            "estimated_usd_saved": est_usd_saved,
            "local_ratio_pct": local_ratio_pct,
        }

    def _get_overview(self) -> dict[str, Any]:
        profiler = LatencyProfiler(log_path=self.paths.latency_path)
        latency = profiler.summarize(limit=30)
        checks = self._run_doctor_checks()
        return {
            "active_backend": self.config.gateway.active_backend,
            "stt_engine": self.config.stt.engine,
            "tts_engine": self.config.tts.engine,
            "latency": latency,
            "checks": checks,
            "url": self.url,
        }

    def _get_memory(self, query: str = "") -> dict[str, Any]:
        mem = PersonalMemoryManager(memory_dir=self.paths.memory_dir)
        user_md = mem.user_path.read_text(encoding="utf-8") if mem.user_path.is_file() else ""
        memory_md = mem.memory_path.read_text(encoding="utf-8") if mem.memory_path.is_file() else ""
        entries = mem.search_facts(query, limit=25) if query.strip() else mem.list_facts(limit=50)
        return {
            "user_md": user_md,
            "memory_md": memory_md,
            "fact_count": mem.count_facts(),
            "facts": [
                {"id": e.id, "fact": e.fact, "created_at": e.created_at}
                for e in entries
            ],
        }

    def _save_memory_doc(self, kind: str, content: str) -> tuple[int, dict[str, Any]]:
        if _has_secret_in_document(content):
            return (
                HTTPStatus.BAD_REQUEST,
                {"error": "Refused: sensitive secret/API key/token detected. Store secrets in ~/.perla/secrets.env instead."},
            )
        mem = PersonalMemoryManager(memory_dir=self.paths.memory_dir)
        if kind == "user":
            target = mem.user_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return HTTPStatus.OK, {"ok": True, "path": str(target)}

        sync_res = mem.import_memory_markdown(content)
        if not sync_res.get("ok"):
            return (
                HTTPStatus.BAD_REQUEST,
                {"error": str(sync_res.get("error") or "Failed to sync MEMORY.md.")},
            )
        return HTTPStatus.OK, {
            "ok": True,
            "path": str(mem.memory_path),
            "fact_count": int(sync_res.get("count", 0)),
        }

    def _remember_fact(self, fact: str) -> tuple[int, dict[str, Any]]:
        clean = (fact or "").strip()
        if not clean:
            return HTTPStatus.BAD_REQUEST, {"error": "Fact cannot be empty."}
        if contains_sensitive_secret(clean):
            return (
                HTTPStatus.BAD_REQUEST,
                {"error": "Refused: sensitive secret/API key detected in memory fact."},
            )
        mem = PersonalMemoryManager(memory_dir=self.paths.memory_dir)
        res = mem.remember(clean)
        return HTTPStatus.OK, {"ok": True, "message": res.message}

    def _get_tasks(self) -> dict[str, Any]:
        with _get_tasks_file_lock(self.paths.tasks_state_path):
            state = _read_tasks_state(self.paths.tasks_state_path)
        now = time.time()
        timers_out: list[dict[str, Any]] = []
        for tm in state.get("timers", []):
            if not isinstance(tm, dict):
                continue
            fire_at = float(tm.get("fire_at_epoch") or 0.0)
            iso = (
                datetime.fromtimestamp(fire_at, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                if fire_at > 0
                else ""
            )
            timers_out.append(
                {
                    "id": tm.get("id"),
                    "label": str(tm.get("label") or "Reminder"),
                    "fire_at_epoch": fire_at,
                    "fire_at_iso": iso,
                    "upcoming": fire_at > now,
                }
            )
        todos_out = [
            {
                "id": int(td.get("id", idx + 1)),
                "text": str(td.get("text") or ""),
                "done": bool(td.get("done", False)),
                "created_at": str(td.get("created_at") or ""),
            }
            for idx, td in enumerate(state.get("todos", []))
            if isinstance(td, dict) and str(td.get("text") or "").strip()
        ]
        return {"todos": todos_out, "timers": timers_out}

    def _add_todo(self, text: str) -> tuple[int, dict[str, Any]]:
        clean = (text or "").strip()
        if not clean:
            return HTTPStatus.BAD_REQUEST, {"error": "Todo text cannot be empty."}
        shared = self._get_shared_notes_timers()
        if shared is not None:
            item = shared.add_todo_item(clean)
            return HTTPStatus.CREATED, {"ok": True, "todo": item}
        with _get_tasks_file_lock(self.paths.tasks_state_path):
            state = _read_tasks_state(self.paths.tasks_state_path)
            todos = state.setdefault("todos", [])
            next_id = max((int(t.get("id", 0)) for t in todos if isinstance(t, dict)), default=0) + 1
            item = {
                "id": next_id,
                "text": clean,
                "done": False,
                "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            }
            todos.append(item)
            _write_tasks_state(self.paths.tasks_state_path, state)
        return HTTPStatus.CREATED, {"ok": True, "todo": item}

    def _toggle_todo(self, todo_id: int) -> tuple[int, dict[str, Any]]:
        shared = self._get_shared_notes_timers()
        if shared is not None:
            updated = shared.toggle_todo_item(todo_id)
            if updated is None:
                return HTTPStatus.NOT_FOUND, {"error": f"Todo #{todo_id} not found."}
            return HTTPStatus.OK, {"ok": True, "todo": updated}
        with _get_tasks_file_lock(self.paths.tasks_state_path):
            state = _read_tasks_state(self.paths.tasks_state_path)
            for td in state.get("todos", []):
                if isinstance(td, dict) and int(td.get("id", -1)) == todo_id:
                    td["done"] = not bool(td.get("done", False))
                    _write_tasks_state(self.paths.tasks_state_path, state)
                    return HTTPStatus.OK, {"ok": True, "todo": td}
        return HTTPStatus.NOT_FOUND, {"error": f"Todo #{todo_id} not found."}

    def _delete_todo(self, todo_id: int) -> tuple[int, dict[str, Any]]:
        shared = self._get_shared_notes_timers()
        if shared is not None:
            if not shared.delete_todo_item(todo_id):
                return HTTPStatus.NOT_FOUND, {"error": f"Todo #{todo_id} not found."}
            return HTTPStatus.OK, {"ok": True, "deleted_id": todo_id}
        with _get_tasks_file_lock(self.paths.tasks_state_path):
            state = _read_tasks_state(self.paths.tasks_state_path)
            todos = state.get("todos", [])
            kept = [t for t in todos if not (isinstance(t, dict) and int(t.get("id", -1)) == todo_id)]
            if len(kept) == len(todos):
                return HTTPStatus.NOT_FOUND, {"error": f"Todo #{todo_id} not found."}
            state["todos"] = kept
            _write_tasks_state(self.paths.tasks_state_path, state)
        return HTTPStatus.OK, {"ok": True, "deleted_id": todo_id}

    def _get_mcp(self) -> dict[str, Any]:
        servers_out: list[dict[str, Any]] = []
        if self.paths.mcp_config_path.is_file():
            try:
                raw = json.loads(self.paths.mcp_config_path.read_text(encoding="utf-8"))
                mcp_map = raw.get("mcpServers") if isinstance(raw, dict) else {}
                if isinstance(mcp_map, dict):
                    for name, spec in mcp_map.items():
                        if not isinstance(spec, dict):
                            continue
                        servers_out.append(
                            {
                                "name": str(name),
                                "command": str(spec.get("command") or ""),
                                "args": list(spec.get("args") or []),
                                "disabled": bool(spec.get("disabled", False)),
                                "write_lock": True,
                            }
                        )
            except (OSError, json.JSONDecodeError):
                pass
        return {
            "path": str(self.paths.mcp_config_path),
            "servers": servers_out,
            "presets": ["google", "mac"],
        }

    def _toggle_mcp(self, name: str) -> tuple[int, dict[str, Any]]:
        target_name = (name or "").strip()
        if not target_name:
            return HTTPStatus.BAD_REQUEST, {"error": "Server name is required."}
        with self._lock:
            if not self.paths.mcp_config_path.is_file():
                return HTTPStatus.NOT_FOUND, {"error": "mcp_servers.json not found."}
            try:
                raw = json.loads(self.paths.mcp_config_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": f"Invalid mcp_servers.json: {exc}"}
            servers = raw.get("mcpServers") if isinstance(raw, dict) else None
            if not isinstance(servers, dict) or target_name not in servers:
                return HTTPStatus.NOT_FOUND, {"error": f"MCP server '{target_name}' not found."}
            entry = servers[target_name]
            new_disabled = not bool(entry.get("disabled", False))
            entry["disabled"] = new_disabled
            tmp = self.paths.mcp_config_path.with_name(
                f".{self.paths.mcp_config_path.name}.{os.getpid()}.tmp"
            )
            tmp.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.paths.mcp_config_path)
        return HTTPStatus.OK, {"ok": True, "name": target_name, "disabled": new_disabled}

    def _apply_mcp_preset(self, preset: str) -> tuple[int, dict[str, Any]]:
        clean = (preset or "").strip().lower()
        if not clean:
            return HTTPStatus.BAD_REQUEST, {"error": "Preset name is required."}
        with self._lock:
            ok, target, msg = setup_mcp_config([clean], config_path=self.paths.mcp_config_path)
        if not ok:
            return HTTPStatus.BAD_REQUEST, {"error": msg}
        return HTTPStatus.OK, {"ok": True, "message": msg, "path": str(target)}

    def _list_meetings(self) -> dict[str, Any]:
        mdir = self.paths.meetings_dir
        items: list[dict[str, Any]] = []
        if mdir.is_dir():
            for f in sorted(mdir.iterdir(), key=lambda p: p.stat().st_mtime if p.is_file() else 0.0, reverse=True):
                if f.is_file() and f.suffix.lower() == ".md":
                    st = f.stat()
                    items.append(
                        {
                            "name": f.name,
                            "size_bytes": st.st_size,
                            "modified_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                        }
                    )
        return {"dir": str(mdir), "meetings": items}

    def _read_meeting(self, raw_name: str) -> tuple[int, dict[str, Any]]:
        decoded = urllib.parse.unquote(raw_name or "")
        # Strict path-traversal validation before touching the filesystem
        if (
            not decoded
            or "\x00" in decoded
            or "/" in decoded
            or "\\" in decoded
            or ".." in decoded
            or not decoded.lower().endswith(".md")
        ):
            return HTTPStatus.FORBIDDEN, {"error": "Invalid meeting filename (path traversal rejected)."}

        mdir = self.paths.meetings_dir.resolve()
        candidate = (mdir / decoded).resolve()
        if candidate.parent != mdir:
            return HTTPStatus.FORBIDDEN, {"error": "Path traversal rejected."}
        if not candidate.is_file():
            return HTTPStatus.NOT_FOUND, {"error": "Meeting transcript not found."}
        content = candidate.read_text(encoding="utf-8", errors="replace")
        return HTTPStatus.OK, {"name": candidate.name, "content": content}

    def _get_secrets_status(self) -> dict[str, Any]:
        """Return write-only masked status (NEVER returns any raw secret value!)."""
        file_map = load_secrets_env(self.paths.secrets_path)
        items: list[dict[str, Any]] = []
        for key in ALLOWED_SECRET_KEYS:
            in_file = bool(file_map.get(key))
            in_env = bool(os.environ.get(key))
            source = "secrets.env" if in_file else ("env" if in_env else "unset")
            items.append(
                {
                    "key": key,
                    "configured": bool(in_file or in_env),
                    "source": source,
                }
            )
        return {"path": str(self.paths.secrets_path), "secrets": items}

    def _update_secret(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        key = str(payload.get("key") or "").strip()
        action = str(payload.get("action") or "set").strip().lower()
        if key not in ALLOWED_SECRET_KEYS:
            return HTTPStatus.BAD_REQUEST, {"error": f"Key '{key}' is not in the allowed secrets whitelist."}
        with self._lock:
            if action == "clear":
                _update_secrets_env_file(self.paths.secrets_path, key, None)
                return HTTPStatus.OK, {"ok": True, "key": key, "configured": False}
            value = str(payload.get("value") or "").strip()
            if not value:
                return HTTPStatus.BAD_REQUEST, {"error": "Secret value cannot be empty."}
            _update_secrets_env_file(self.paths.secrets_path, key, value)
        return HTTPStatus.OK, {"ok": True, "key": key, "configured": True}

    def _voiceprint_registry(self) -> VoiceprintRegistry:
        legacy = Path(self.paths.voiceprint_path)
        return VoiceprintRegistry(
            resolve_voiceprints_dir(self.config.wake.voiceprints_dir, legacy),
            legacy_path=legacy,
            legacy_name=self.config.wake.voiceprint_owner_name,
            enabled=self.config.wake.voiceprint_enabled,
            threshold=self.config.wake.voiceprint_threshold,
            sherpa_model_path=self.config.wake.voiceprint_model_path,
        )

    def _get_voiceprint(self) -> dict[str, Any]:
        vp = self._voiceprint_registry()
        return vp.status_summary()

    def _clear_voiceprint(self) -> dict[str, Any]:
        vp = self._voiceprint_registry()
        removed = vp.clear()
        return {"ok": True, "removed": bool(removed), "removed_speakers": removed}

    def _get_routines(self) -> dict[str, Any]:
        rm = RoutineManager(routines_path=self.paths.routines_path)
        routines = [
            {
                "name": r.name,
                "triggers": list(r.triggers),
                "custom": bool(r.custom),
            }
            for r in rm.list_routines()
        ]
        raw_yaml = (
            self.paths.routines_path.read_text(encoding="utf-8")
            if self.paths.routines_path.is_file()
            else ""
        )
        return {
            "path": str(self.paths.routines_path),
            "routines": routines,
            "raw_yaml": raw_yaml,
        }

    def _reload_rag_config(self) -> None:
        """Reload `rag` config live from config.yaml so newly added folders & db_path work without restart."""
        cfg_path = self.paths.config_path if self.paths.config_path is not None else self.config_path
        if cfg_path is None or not cfg_path.is_file():
            return
        try:
            fresh = load_config(str(cfg_path))
            self.config.rag = fresh.rag
            if not self._has_custom_rag_db:
                self.paths.rag_db_path = (
                    Path(fresh.rag.db_path).expanduser()
                    if fresh.rag.db_path
                    else DEFAULT_RAG_DB_PATH
                )
        except Exception as exc:
            logger.debug("Dashboard live RAG config reload skipped: %s", exc)

    def _get_rag_index(self) -> SecondBrainIndex:
        with self._lock:
            if self._custom_rag_index is not None:
                return self._custom_rag_index
        db_path = (
            self.paths.rag_db_path
            if self.paths.rag_db_path is not None
            else (Path(self.config.rag.db_path).expanduser() if self.config.rag.db_path else DEFAULT_RAG_DB_PATH)
        )
        return SecondBrainIndex(
            db_path=db_path,
            max_file_mb=self.config.rag.max_file_mb,
            max_chunks_per_file=self.config.rag.max_chunks_per_file,
            max_files=self.config.rag.max_files,
        )

    def _get_rag_status(self) -> dict[str, Any]:
        self._reload_rag_config()
        idx = self._get_rag_index()
        stats = idx.get_stats()
        configured = [str(f) for f in self.config.rag.folders if str(f).strip()]
        return {
            "enabled": bool(self.config.rag.enabled),
            "configured_folders": configured,
            **stats,
        }

    def _search_rag(self, query: str, top_k: int = 5) -> tuple[int, dict[str, Any]]:
        self._reload_rag_config()
        clean = (query or "").strip()
        if not clean:
            return HTTPStatus.BAD_REQUEST, {"error": "Search query cannot be empty."}
        eff_k = max(1, min(15, int(top_k)))
        idx = self._get_rag_index()
        hits = idx.search(clean, top_k=eff_k)
        return HTTPStatus.OK, {
            "ok": True,
            "query": clean,
            "count": len(hits),
            "hits": [
                {
                    "file_path": h.file_path,
                    "filename": h.filename,
                    "chunk_index": h.chunk_index,
                    "heading": h.heading,
                    "snippet": h.snippet,
                    "score": h.score,
                }
                for h in hits
            ],
        }

    def _reindex_rag(self) -> tuple[int, dict[str, Any]]:
        self._reload_rag_config()
        if not self.config.rag.enabled:
            return HTTPStatus.BAD_REQUEST, {"error": "Second Brain RAG is disabled in config.yaml."}
        idx = self._get_rag_index()
        from perla.rag.connectors import effective_rag_folders

        with self._lock:
            conn_mgr = self._connector_manager
        conn_cache = getattr(conn_mgr, "cache_dir", None) if conn_mgr is not None else None
        folders = effective_rag_folders(
            self.config.rag.folders,
            cache_dir=conn_cache,
            rag_index=idx,
        )
        if not folders:
            return HTTPStatus.OK, {
                "ok": True,
                "message": "No folders configured in rag.folders yet. Run `perla-doctor --index-folder <path>`.",
                "indexed_files": 0,
                "skipped_unchanged": 0,
                "pruned_files": 0,
                "total_files": 0,
                "total_chunks": 0,
                "stats": idx.get_stats(),
            }
        with self._rag_lock:
            stats = idx.index_folders(folders, cancel_event=self._stop_event)
        return HTTPStatus.OK, {
            "ok": True,
            "message": f"Synced {stats.total_files} file(s), {stats.total_chunks} chunk(s).",
            "indexed_files": stats.indexed_files,
            "skipped_unchanged": stats.skipped_unchanged,
            "pruned_files": stats.pruned_files,
            "total_files": stats.total_files,
            "total_chunks": stats.total_chunks,
            "elapsed_ms": stats.elapsed_ms,
            "stats": idx.get_stats(),
        }

    def _get_telegram_chat_path(self) -> Path:
        if self.paths.telegram_chat_path is not None:
            return Path(self.paths.telegram_chat_path).expanduser()
        return telegram_mod.DEFAULT_TELEGRAM_CHAT_PATH

    def _get_telegram_chat(self, limit: int = 100) -> dict[str, Any]:
        chat_path = self._get_telegram_chat_path()
        messages = load_telegram_chat_history(chat_path, limit=limit)
        tg_cfg = self.config.bridge.telegram
        cfg_path = self.paths.config_path if self.paths.config_path is not None else self.config_path
        if cfg_path is not None and cfg_path.is_file():
            try:
                fresh = load_config(str(cfg_path))
                tg_cfg = fresh.bridge.telegram
            except Exception:
                pass
        tok, cid = resolve_telegram_credentials(secrets_path=self.paths.secrets_path)
        return {
            "status": {
                "enabled": bool(tg_cfg.enabled),
                "configured": bool(tok and cid),
                "route_to_agy": bool(tg_cfg.route_to_agy),
                "agy_timeout_seconds": float(tg_cfg.agy_timeout_seconds),
                "voice_replies": bool(tg_cfg.voice_replies),
            },
            "count": len(messages),
            "messages": messages,
        }

    def _clear_telegram_chat(self) -> dict[str, Any]:
        removed = clear_telegram_chat_history(self._get_telegram_chat_path())
        return {"ok": True, "cleared": True, "removed": removed}

    def _get_automations_path(self) -> Path:
        if self.paths.automations_path is not None:
            return Path(self.paths.automations_path).expanduser()
        return automations_mod.DEFAULT_AUTOMATIONS_PATH

    def _get_automations_manager(self) -> PersonalAutomationManager:
        target_path = self._get_automations_path()
        if self._automations is not None:
            try:
                if self._automations.path.resolve(strict=False) == target_path.resolve(strict=False):
                    return self._automations
            except OSError:
                if self._automations.path == target_path:
                    return self._automations
        return PersonalAutomationManager(path=target_path)

    def _get_automations(self) -> dict[str, Any]:
        mgr = self._get_automations_manager()
        rules = [r.to_dict() for r in mgr.list_rules()]
        return {
            "path": str(mgr.path),
            "count": len(rules),
            "automations": rules,
        }

    def _toggle_automation(self, rule_id: int) -> tuple[int, dict[str, Any]]:
        with self._lock:
            mgr = self._get_automations_manager()
            updated = mgr.toggle_rule(rule_id)
        if updated is None:
            return HTTPStatus.NOT_FOUND, {"error": f"Automation #{rule_id} not found."}
        return HTTPStatus.OK, {"ok": True, "automation": updated.to_dict()}

    def _delete_automation(self, rule_id: int) -> tuple[int, dict[str, Any]]:
        with self._lock:
            mgr = self._get_automations_manager()
            removed = mgr.delete_rule(rule_id)
        if not removed:
            return HTTPStatus.NOT_FOUND, {"error": f"Automation #{rule_id} not found."}
        return HTTPStatus.OK, {"ok": True, "deleted_id": rule_id}

    def _get_sessions(self, limit: int = 10) -> dict[str, Any]:
        cap = max(1, min(30, int(limit)))
        return self._session_watcher.get_state(limit=cap)

    def _watch_session(self, ref: str, *, add: bool = False) -> tuple[int, dict[str, Any]]:
        clean_ref = (ref or "").strip()
        if not clean_ref:
            return HTTPStatus.BAD_REQUEST, {"error": "Session reference ('ref') is required."}
        ok, msg = self._session_watcher.watch_session(clean_ref, add=bool(add))
        if not ok:
            status = HTTPStatus.CONFLICT if "maximum" in msg.lower() else HTTPStatus.NOT_FOUND
            return status, {"error": msg}
        return HTTPStatus.OK, {"ok": True, "message": msg, **self._get_sessions(limit=10)}

    def _unwatch_session(self, ref: Optional[str] = None) -> tuple[int, dict[str, Any]]:
        clean_ref = (ref or "").strip() or None
        msg = self._session_watcher.unwatch_session(clean_ref)
        return HTTPStatus.OK, {"ok": True, "message": msg, **self._get_sessions(limit=10)}

    def _pin_session(self, ref: str) -> tuple[int, dict[str, Any]]:
        clean_ref = (ref or "").strip()
        if not clean_ref:
            return HTTPStatus.BAD_REQUEST, {"error": "Session reference ('ref') is required."}
        ok, msg = self._session_watcher.pin_session(clean_ref)
        if not ok:
            return HTTPStatus.NOT_FOUND, {"error": msg}
        return HTTPStatus.OK, {"ok": True, "message": msg, **self._get_sessions(limit=10)}

    def _unpin_session(self, ref: str) -> tuple[int, dict[str, Any]]:
        clean_ref = (ref or "").strip()
        if not clean_ref:
            return HTTPStatus.BAD_REQUEST, {"error": "Session reference ('ref') is required."}
        ok, msg = self._session_watcher.unpin_session(clean_ref)
        if not ok:
            return HTTPStatus.NOT_FOUND, {"error": msg}
        return HTTPStatus.OK, {"ok": True, "message": msg, **self._get_sessions(limit=10)}

    def _get_models_dir(self) -> Path:
        if self.paths.models_dir is not None:
            return Path(self.paths.models_dir).expanduser()
        return get_models_dir()

    def _get_telemetry(self) -> dict[str, Any]:
        profiler = LatencyProfiler(log_path=self.paths.latency_path)
        summary = profiler.summarize(limit=30)
        recent = profiler.read_recent(limit=30)
        recent_total_ms = [
            round(float(e["total_ms"]), 1)
            for e in recent
            if isinstance(e, dict) and e.get("total_ms") is not None
        ]
        summary["recent_total_ms"] = recent_total_ms
        return {
            "rss_mb": _get_process_rss_mb(),
            "uptime_seconds": round(max(0.0, time.monotonic() - self._started_monotonic), 1),
            "engines": {
                "backend": self.config.gateway.active_backend,
                "tts": self.config.tts.engine,
                "stt": self.config.stt.engine,
                "kws": self.config.wake.kws_engine,
                "smart_turn": bool(self.config.stt.smart_turn_enabled),
            },
            "latency": summary,
        }

    def _voice_preview(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_text = str(payload.get("text") or "").strip()
        if not raw_text:
            return HTTPStatus.BAD_REQUEST, {"error": "Preview text cannot be empty."}
        redacted = redact_secrets(raw_text[:2048])[:140]
        raw_mode = str(payload.get("mode") or "normal").strip().lower()
        mode = raw_mode if raw_mode in ("normal", "brief", "study", "focus") else "normal"
        spoken_text = clean_for_speech(redacted, apply_lexicon=True)
        rate, pitch = VoiceModeManager(initial_mode=mode).get_tts_prosody(
            default_rate=self.config.tts.edge_rate,
            default_pitch="+0Hz",
        )
        played = False
        preview_note = "Dry preview generated (non-blocking)."
        if self._voice_preview_fn is not None:
            try:
                fn_out = self._voice_preview_fn(spoken_text, mode=mode, rate=rate, pitch=pitch)
                played = True
                if isinstance(fn_out, str) and fn_out.strip():
                    preview_note = redact_secrets(fn_out.strip()[:200])
                else:
                    preview_note = "Voice preview dispatched."
            except TypeError:
                try:
                    self._voice_preview_fn(spoken_text, mode)
                    played = True
                    preview_note = "Voice preview dispatched."
                except Exception as exc:
                    return HTTPStatus.INTERNAL_SERVER_ERROR, {
                        "error": f"Voice preview failed: {redact_secrets(str(exc))}"
                    }
            except Exception as exc:
                return HTTPStatus.INTERNAL_SERVER_ERROR, {
                    "error": f"Voice preview failed: {redact_secrets(str(exc))}"
                }

        eng_low = self.config.tts.engine.strip().lower()
        if eng_low == "edge":
            voice_label = self.config.tts.edge_voice
        elif eng_low == "sarvam":
            voice_label = f"{self.config.tts.sarvam_model}:{self.config.tts.sarvam_speaker}"
        elif eng_low == "chatterbox":
            voice_label = self.config.tts.chatterbox_model
        elif eng_low in ("sherpa", "sherpa-offline", "sherpa_offline"):
            layout = discover_offline_tts_layout(self.config.tts.offline_model_dir)
            if layout is not None:
                voice_label = f"{layout.kind}:{layout.model_dir.name}"
            elif self.config.tts.offline_model_dir:
                voice_label = Path(self.config.tts.offline_model_dir).expanduser().name
            else:
                voice_label = "sherpa-offline (unprovisioned)"
        elif eng_low == "qwen3":
            voice_label = self.config.tts.qwen3_model
        elif eng_low in ("macos", "say", "macos-say"):
            voice_label = self.config.tts.macos_voice
        else:
            voice_label = self.config.tts.voice

        return HTTPStatus.OK, {
            "ok": True,
            "mode": mode,
            "engine": self.config.tts.engine,
            "voice": voice_label,
            "original_text": redacted,
            "spoken_text": spoken_text,
            "rate": rate,
            "pitch": pitch,
            "played": played,
            "note": preview_note,
        }

    def _get_plugins_dir(self) -> Path:
        if self.paths.plugins_dir is not None:
            return Path(self.paths.plugins_dir).expanduser()
        return plugin_loader_mod.DEFAULT_PLUGINS_DIR

    @staticmethod
    def _compute_plugins_dir_signature(pdir: Path) -> tuple[Any, ...]:
        try:
            if not pdir.is_dir():
                return (False,)
            dir_st = pdir.stat()
            items: list[tuple[str, int, int]] = []
            for entry in sorted(pdir.iterdir(), key=lambda p: p.name.lower()):
                if entry.name.startswith("_") or entry.suffix.lower() != ".py":
                    continue
                try:
                    st = entry.stat()
                    items.append((entry.name, st.st_mtime_ns, st.st_size))
                except OSError:
                    items.append((entry.name, -1, -1))
            return (True, dir_st.st_mtime_ns, tuple(items))
        except OSError:
            return (False,)

    def _get_plugins_manager(self) -> PluginManager:
        target = self._get_plugins_dir()
        sig = self._compute_plugins_dir_signature(target)
        with self._lock:
            if self._plugins is not None:
                same_dir = False
                try:
                    same_dir = self._plugins.plugins_dir.resolve(strict=False) == target.resolve(strict=False)
                except OSError:
                    same_dir = self._plugins.plugins_dir == target
                if same_dir:
                    if self._plugins_sig is None:
                        self._plugins_sig = sig
                    elif self._plugins_sig != sig:
                        self._plugins.reload()
                        self._plugins_sig = sig
                    return self._plugins
            self._plugins = PluginManager(plugins_dir=target)
            self._plugins_sig = sig
            return self._plugins

    def _get_plugins(self) -> dict[str, Any]:
        mgr = self._get_plugins_manager()
        items = mgr.list_plugins()
        return {
            "plugins_dir": str(mgr.plugins_dir),
            "count": len(items),
            "plugins": items,
            "errors": mgr.load_errors,
        }

    def _get_clipboard_path(self) -> Path:
        if self.paths.clipboard_history_path is not None:
            return Path(self.paths.clipboard_history_path).expanduser()
        return clipboard_memory_mod.DEFAULT_CLIPBOARD_HISTORY_PATH

    def _get_clipboard_manager(self) -> ClipboardMemoryManager:
        target = self._get_clipboard_path()
        if self._clipboard_memory is not None:
            try:
                if self._clipboard_memory.path.resolve(strict=False) == target.resolve(strict=False):
                    return self._clipboard_memory
            except OSError:
                if self._clipboard_memory.path == target:
                    return self._clipboard_memory
        return ClipboardMemoryManager(path=target)

    def _get_clipboard(self, limit: int = 20) -> dict[str, Any]:
        cap = max(1, min(60, int(limit)))
        mgr = self._get_clipboard_manager()
        entries = mgr.list_entries(limit=cap)
        out: list[dict[str, Any]] = []
        for e in entries:
            compact = " ".join(redact_secrets(e.text).split())
            preview = compact if len(compact) <= 140 else compact[:139].rstrip() + "…"
            out.append(
                {
                    "id": e.id,
                    "kind": e.kind,
                    "preview": preview,
                    "app_name": redact_secrets(e.app_name),
                    "copied_at": e.copied_at,
                    "urls_count": len(e.urls),
                }
            )
        return {
            "path": str(mgr.path),
            "count": len(out),
            "entries": out,
        }

    def _clear_clipboard(self) -> dict[str, Any]:
        with self._lock:
            mgr = self._get_clipboard_manager()
            removed = mgr.clear()
        return {"ok": True, "cleared": True, "removed": removed}

    # ------------------------------------------------------------------
    # Senior SWE Mentor & Weakness Radar API
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_strict_positive_int(value: Any, *, field_name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{field_name} must be a positive integer.")
        return int(value)

    def _get_mentor_radar(self) -> dict[str, Any]:
        mgr = self._mentor_manager
        if mgr is None:
            return {
                "enabled": False,
                "stats": {
                    "avg_elo": 1000.0,
                    "due_cards": 0,
                    "reviews_7d": 0,
                    "pass_rate_7d": None,
                    "unresolved_weak_points": 0,
                    "total_cards": 0,
                    "blind_spots_count": 0,
                },
                "pillars": [],
                "due_cards": [],
                "weak_points": [],
                "blind_spots": [],
                "friction_suggestions": [],
            }
        store = getattr(mgr, "store", mgr)
        return store.get_dashboard_radar_payload()

    def _mentor_review(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        mgr = self._mentor_manager
        if mgr is None:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Senior SWE Mentor is disabled."}
        store = getattr(mgr, "store", mgr)
        try:
            card_id = self._parse_strict_positive_int(payload.get("card_id"), field_name="card_id")
            raw_rating = payload.get("rating")
            if isinstance(raw_rating, bool) or not isinstance(raw_rating, int) or raw_rating not in (1, 2, 3, 4):
                raise ValueError("rating must be an integer between 1 and 4.")
            raw_hints = payload.get("hints_used", 0)
            if isinstance(raw_hints, bool) or not isinstance(raw_hints, int):
                raise ValueError("hints_used must be an integer between 0 and 3.")
            hints_used = max(0, min(3, raw_hints))
            raw_conf = payload.get("self_confidence")
            self_conf: Optional[int] = None
            if raw_conf is not None:
                if isinstance(raw_conf, bool) or not isinstance(raw_conf, int) or raw_conf not in (1, 2, 3, 4):
                    raise ValueError("self_confidence must be an integer between 1 and 4.")
                self_conf = raw_conf
            error_pattern = str(payload.get("error_pattern") or "").strip()[:200]
            res = store.record_review(
                card_id=card_id,
                rating=raw_rating,
                hints_used=hints_used,
                self_confidence=self_conf,
                error_pattern=error_pattern,
                channel="dashboard",
            )
            return HTTPStatus.OK, {"ok": True, "review": res}
        except ValueError as exc:
            err_msg = str(exc)
            if "not found" in err_msg.lower():
                return HTTPStatus.NOT_FOUND, {"error": err_msg}
            return HTTPStatus.BAD_REQUEST, {"error": err_msg}

    def _mentor_card_action(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        mgr = self._mentor_manager
        if mgr is None:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Senior SWE Mentor is disabled."}
        store = getattr(mgr, "store", mgr)
        action = str(payload.get("action") or "").strip().lower()

        if action == "create":
            concept_id = str(payload.get("concept_id") or "").strip()
            prompt = str(payload.get("prompt") or "").strip()
            mental_model = str(payload.get("mental_model") or "").strip()
            memory_trick = str(payload.get("memory_trick") or "").strip()
            hint_1 = str(payload.get("hint_1") or "").strip()
            hint_2 = str(payload.get("hint_2") or "").strip()
            if not concept_id or not prompt or not mental_model:
                return HTTPStatus.BAD_REQUEST, {
                    "error": "concept_id, prompt, and mental_model are required."
                }
            if len(prompt) > 1000:
                return HTTPStatus.BAD_REQUEST, {"error": "prompt must be at most 1000 characters."}
            if len(mental_model) > 1000:
                return HTTPStatus.BAD_REQUEST, {"error": "mental_model must be at most 1000 characters."}
            if len(memory_trick) > 400:
                return HTTPStatus.BAD_REQUEST, {"error": "memory_trick must be at most 400 characters."}
            if len(hint_1) > 400:
                return HTTPStatus.BAD_REQUEST, {"error": "hint_1 must be at most 400 characters."}
            if len(hint_2) > 400:
                return HTTPStatus.BAD_REQUEST, {"error": "hint_2 must be at most 400 characters."}
            resolved_cid, resolve_err = store.resolve_concept_id(
                concept_id, fallback_text=f"{prompt} {mental_model}"
            )
            if resolved_cid is None:
                return HTTPStatus.BAD_REQUEST, {"error": resolve_err}
            raw_expected = payload.get("expected_points")
            if isinstance(raw_expected, str):
                expected_points = [ln.strip()[:400] for ln in raw_expected.splitlines() if ln.strip()][:8]
            elif isinstance(raw_expected, list):
                expected_points = [str(x).strip()[:400] for x in raw_expected if str(x).strip()][:8]
            else:
                expected_points = []
            raw_bloom = payload.get("bloom_level", 3)
            if isinstance(raw_bloom, bool) or not isinstance(raw_bloom, int):
                return HTTPStatus.BAD_REQUEST, {"error": "bloom_level must be an integer 1..5."}
            try:
                card = store.create_card(
                    concept_id=resolved_cid,
                    prompt=prompt,
                    expected_points=expected_points,
                    mental_model=mental_model,
                    memory_trick=memory_trick,
                    hint_1=hint_1,
                    hint_2=hint_2,
                    card_type=str(payload.get("card_type") or "scenario").strip(),
                    bloom_level=max(1, min(5, raw_bloom)),
                    source="manual",
                )
            except ValueError as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            return HTTPStatus.CREATED, {"ok": True, "card": card}

        if action in ("suspend", "unsuspend"):
            try:
                card_id = self._parse_strict_positive_int(payload.get("card_id"), field_name="card_id")
                updated = store.set_card_suspended(card_id, action == "suspend")
            except ValueError as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            if not updated:
                return HTTPStatus.NOT_FOUND, {"error": f"Card #{card_id} not found."}
            return HTTPStatus.OK, {
                "ok": True,
                "card_id": card_id,
                "suspended": action == "suspend",
            }

        if action == "snooze":
            try:
                card_id = self._parse_strict_positive_int(payload.get("card_id"), field_name="card_id")
                raw_hours = payload.get("hours", 4.0)
                if isinstance(raw_hours, bool) or not isinstance(raw_hours, (int, float)):
                    raise ValueError("hours must be a finite number.")
                hours = float(raw_hours)
                if not math.isfinite(hours) or hours < 0.05 or hours > 8760:
                    raise ValueError("hours must be between 0.05 and 8760.")
                updated = store.snooze_card(card_id, hours=hours)
            except ValueError as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            if not updated:
                return HTTPStatus.NOT_FOUND, {"error": f"Card #{card_id} not found or suspended."}
            return HTTPStatus.OK, {"ok": True, "card_id": card_id, "hours": hours}

        return HTTPStatus.BAD_REQUEST, {
            "error": "Unsupported card action. Expected 'create', 'suspend', 'unsuspend', or 'snooze'."
        }

    def _mentor_weak_point_action(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        mgr = self._mentor_manager
        if mgr is None:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Senior SWE Mentor is disabled."}
        store = getattr(mgr, "store", mgr)
        action = str(payload.get("action") or "").strip().lower()

        if action == "log":
            concept_id = str(payload.get("concept_id") or "").strip()
            pattern = str(payload.get("pattern") or "").strip()
            if not concept_id or not pattern:
                return HTTPStatus.BAD_REQUEST, {"error": "concept_id and pattern are required."}
            if len(pattern) > 240:
                return HTTPStatus.BAD_REQUEST, {"error": "pattern must be at most 240 characters."}
            raw_sev = payload.get("severity", 2)
            if isinstance(raw_sev, bool) or not isinstance(raw_sev, int) or raw_sev not in (1, 2, 3):
                return HTTPStatus.BAD_REQUEST, {"error": "severity must be an integer 1..3."}
            raw_create = payload.get("create_card", True)
            if not isinstance(raw_create, bool):
                return HTTPStatus.BAD_REQUEST, {"error": "create_card must be a boolean."}
            resolved_cid, resolve_err = store.resolve_concept_id(
                concept_id, fallback_text=pattern
            )
            if resolved_cid is None:
                return HTTPStatus.BAD_REQUEST, {"error": resolve_err}
            try:
                logged = store.log_weak_point(
                    concept_id=resolved_cid,
                    pattern=pattern,
                    evidence="Logged via Dashboard",
                    severity=raw_sev,
                    create_card=raw_create,
                )
            except ValueError as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            return HTTPStatus.CREATED, {"ok": True, "weak_point": logged}

        if action == "resolve":
            try:
                wp_id = self._parse_strict_positive_int(
                    payload.get("weak_point_id"), field_name="weak_point_id"
                )
                resolved = store.resolve_weak_point(wp_id)
            except ValueError as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            if not resolved:
                return HTTPStatus.NOT_FOUND, {"error": f"Weak point #{wp_id} not found or already resolved."}
            return HTTPStatus.OK, {"ok": True, "weak_point_id": wp_id, "resolved": True}

        return HTTPStatus.BAD_REQUEST, {
            "error": "Unsupported weak-point action. Expected 'log' or 'resolve'."
        }

    def _mentor_friction_action(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        mgr = self._mentor_manager
        if mgr is None:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Senior SWE Mentor is disabled."}
        store = getattr(mgr, "store", mgr)
        action = str(payload.get("action") or "").strip().lower()
        try:
            sug_id = self._parse_strict_positive_int(
                payload.get("suggestion_id"), field_name="suggestion_id"
            )
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

        if action == "accept":
            res = store.accept_friction_suggestion(sug_id)
            if res is None:
                return HTTPStatus.NOT_FOUND, {"error": f"Pending friction suggestion #{sug_id} not found."}
            return HTTPStatus.OK, {"ok": True, "result": res}

        if action == "dismiss":
            ok = store.dismiss_friction_suggestion(sug_id)
            if not ok:
                return HTTPStatus.NOT_FOUND, {"error": f"Pending friction suggestion #{sug_id} not found."}
            return HTTPStatus.OK, {"ok": True, "suggestion_id": sug_id, "dismissed": True}

        return HTTPStatus.BAD_REQUEST, {
            "error": "Unsupported friction action. Expected 'accept' or 'dismiss'."
        }

    # ------------------------------------------------------------------
    # Orchestrator Live Workers Pool API (duck-typed)
    # ------------------------------------------------------------------

    @classmethod
    def _sanitize_worker_value(cls, value: Any) -> Any:
        if isinstance(value, str):
            return redact_secrets(value)
        if isinstance(value, list):
            return [cls._sanitize_worker_value(item) for item in value]
        if isinstance(value, dict):
            return {str(k): cls._sanitize_worker_value(v) for k, v in value.items()}
        return value

    def _get_workers_active_count(self) -> int:
        with self._lock:
            pool = self._worker_pool
        if pool is None:
            return 0
        snapshot_fn = getattr(pool, "status_snapshot", None)
        if callable(snapshot_fn):
            try:
                snap = snapshot_fn()
                if isinstance(snap, dict) and snap.get("active_count") is not None:
                    return max(0, int(snap["active_count"]))
            except Exception:
                return 0
        raw_active = getattr(pool, "active_count", 0)
        try:
            return max(0, int(raw_active() if callable(raw_active) else raw_active))
        except Exception:
            return 0

    def _get_workers_status(self) -> dict[str, Any]:
        with self._lock:
            pool = self._worker_pool
        if pool is None:
            return {
                "available": False,
                "active_count": 0,
                "max_concurrent": 0,
                "tasks": [],
            }
        snapshot_fn = getattr(pool, "status_snapshot", None)
        if not callable(snapshot_fn):
            return {
                "available": False,
                "active_count": 0,
                "max_concurrent": 0,
                "tasks": [],
            }
        try:
            raw = snapshot_fn()
        except Exception as exc:
            logger.warning("Failed to read worker_pool status_snapshot: %s", exc)
            return {
                "available": True,
                "active_count": 0,
                "max_concurrent": 0,
                "tasks": [],
                "error": redact_secrets(str(exc)),
            }
        snap = raw if isinstance(raw, dict) else {}
        raw_tasks = snap.get("tasks")
        tasks_out: list[dict[str, Any]] = []
        if isinstance(raw_tasks, list):
            for item in raw_tasks:
                if hasattr(item, "to_dict") and callable(item.to_dict):
                    task_dict = item.to_dict()
                elif isinstance(item, dict):
                    task_dict = dict(item)
                else:
                    continue
                if isinstance(task_dict, dict):
                    task_dict.pop("prompt", None)
                    tasks_out.append(self._sanitize_worker_value(task_dict))
        try:
            active_count = max(0, int(snap.get("active_count", 0)))
        except (TypeError, ValueError):
            active_count = 0
        try:
            max_concurrent = max(0, int(snap.get("max_concurrent", 0)))
        except (TypeError, ValueError):
            max_concurrent = 0
        return {
            "available": True,
            "active_count": active_count,
            "max_concurrent": max_concurrent,
            "tasks": tasks_out,
        }

    def _cancel_worker_task(self, raw_task_id: Any) -> tuple[int, dict[str, Any]]:
        try:
            task_id = self._parse_strict_positive_int(raw_task_id, field_name="task_id")
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        with self._lock:
            pool = self._worker_pool
        cancel_fn = getattr(pool, "cancel", None) if pool is not None else None
        if pool is None or not callable(cancel_fn):
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Worker pool is not available."}
        try:
            cancelled = bool(cancel_fn(task_id))
        except Exception as exc:
            logger.warning("Worker cancel(%s) failed: %s", task_id, exc)
            return HTTPStatus.INTERNAL_SERVER_ERROR, {
                "error": f"Failed to cancel worker task #{task_id}: {redact_secrets(str(exc))}"
            }
        return HTTPStatus.OK, {"ok": True, "cancelled": cancelled, "task_id": task_id}

    def _cancel_all_workers(self) -> tuple[int, dict[str, Any]]:
        with self._lock:
            pool = self._worker_pool
        cancel_all_fn = getattr(pool, "cancel_all", None) if pool is not None else None
        if pool is None or not callable(cancel_all_fn):
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Worker pool is not available."}
        try:
            cancelled_count = max(0, int(cancel_all_fn()))
        except Exception as exc:
            logger.warning("Worker cancel_all() failed: %s", exc)
            return HTTPStatus.INTERNAL_SERVER_ERROR, {
                "error": f"Failed to cancel all workers: {redact_secrets(str(exc))}"
            }
        return HTTPStatus.OK, {"ok": True, "cancelled_count": cancelled_count}

    # ------------------------------------------------------------------
    # Multi-Persona Voice Studio API (duck-typed)
    # ------------------------------------------------------------------

    @classmethod
    def _sanitize_persona_value(cls, value: Any) -> Any:
        if isinstance(value, str):
            return redact_secrets(value)
        if isinstance(value, Path):
            return redact_secrets(str(value))
        if isinstance(value, (list, tuple)):
            return [cls._sanitize_persona_value(item) for item in value]
        if isinstance(value, dict):
            return {str(k): cls._sanitize_persona_value(v) for k, v in value.items()}
        return value

    @classmethod
    def _serialize_persona(cls, persona: Any) -> Any:
        if persona is None:
            return None
        if isinstance(persona, dict):
            return cls._sanitize_persona_value(dict(persona))
        to_dict = getattr(persona, "to_dict", None)
        if callable(to_dict):
            return cls._sanitize_persona_value(to_dict())
        if is_dataclass(persona) and not isinstance(persona, type):
            return cls._sanitize_persona_value(asdict(persona))
        if hasattr(persona, "__dict__"):
            raw = {k: v for k, v in vars(persona).items() if not str(k).startswith("_")}
            return cls._sanitize_persona_value(raw)
        return cls._sanitize_persona_value(str(persona))

    @staticmethod
    def _adapt_persona_save_kwargs(
        save_fn: Callable[..., Any],
        candidate_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            sig = inspect.signature(save_fn)
        except (TypeError, ValueError):
            return dict(candidate_kwargs)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return dict(candidate_kwargs)
        adapted: dict[str, Any] = {}
        for k, v in candidate_kwargs.items():
            if k in params:
                adapted[k] = v
            elif k == "rate" and "edge_rate" in params:
                adapted["edge_rate"] = v
            elif k == "pitch" and "edge_pitch" in params:
                adapted["edge_pitch"] = v
        return adapted

    def _get_persona_manager(self) -> Optional[Any]:
        with self._lock:
            if self._persona_manager is not None:
                return self._persona_manager
            if self._persona_manager_detached:
                return None
        try:
            from perla.tts.personas import VoicePersonaManager  # type: ignore[import-not-found]
        except ImportError:
            return None
        try:
            personas_path = Path(self.config.tts.personas_path).expanduser()
            mgr = VoicePersonaManager(
                personas_path=self.config.tts.personas_path,
                state_path=personas_path.parent / "persona_state.json",
                voices_dir=self.config.tts.voices_dir,
                default_persona=self.config.tts.default_persona,
            )
        except Exception as exc:
            logger.debug("Lazy VoicePersonaManager initialization failed: %s", exc)
            return None
        with self._lock:
            if self._persona_manager is None and not self._persona_manager_detached:
                self._persona_manager = mgr
            return self._persona_manager

    def _notify_persona_change(self, persona: Any) -> None:
        with self._lock:
            cb = self._on_persona_change
        if cb is None:
            return
        try:
            cb(persona)
        except Exception as exc:
            logger.warning("on_persona_change callback failed: %s", exc)

    def _get_active_persona_name(self) -> str:
        mgr = self._get_persona_manager()
        if mgr is None:
            return "perla"
        raw_active_name = getattr(mgr, "active_name", None)
        if raw_active_name is not None:
            try:
                val = raw_active_name() if callable(raw_active_name) else raw_active_name
                if isinstance(val, str) and val.strip():
                    return redact_secrets(val.strip())
            except Exception:
                pass
        summary_fn = getattr(mgr, "status_summary", None)
        if callable(summary_fn):
            try:
                summary = summary_fn()
                if isinstance(summary, dict) and summary.get("active"):
                    return redact_secrets(str(summary["active"]))
            except Exception:
                pass
        raw_active = getattr(mgr, "active", "perla")
        try:
            val = raw_active() if callable(raw_active) else raw_active
            if hasattr(val, "name"):
                val = getattr(val, "name")
            return redact_secrets(str(val or "perla"))
        except Exception:
            return "perla"

    def _get_active_persona_object(self, mgr: Any, active_name: str, summary: dict[str, Any]) -> Any:
        for attr in ("get_active", "active_persona"):
            val = getattr(mgr, attr, None)
            if callable(val):
                try:
                    res = val()
                    if res is not None:
                        return res
                except Exception:
                    pass
            elif val is not None:
                return val
        for attr in ("get_persona", "get"):
            fn = getattr(mgr, attr, None)
            if callable(fn):
                try:
                    res = fn(active_name)
                    if res is not None:
                        return res
                except Exception:
                    pass
        for item in summary.get("personas", []):
            if isinstance(item, dict) and str(item.get("name") or "") == active_name:
                return dict(item)
        return {"name": active_name}

    def _get_personas_status(self) -> dict[str, Any]:
        mgr = self._get_persona_manager()
        summary_fn = getattr(mgr, "status_summary", None) if mgr is not None else None
        if mgr is None or not callable(summary_fn):
            return {
                "available": False,
                "active": "perla",
                "personas": [],
            }
        try:
            raw = summary_fn()
        except Exception as exc:
            logger.warning("Failed to read persona_manager status_summary: %s", exc)
            return {
                "available": False,
                "active": "perla",
                "personas": [],
                "error": redact_secrets(str(exc)),
            }
        snap = self._sanitize_persona_value(raw) if isinstance(raw, dict) else {}
        raw_personas = snap.get("personas")
        personas_out: list[dict[str, Any]] = []
        if isinstance(raw_personas, list):
            for item in raw_personas:
                serialized = self._serialize_persona(item)
                if isinstance(serialized, dict):
                    personas_out.append(serialized)
        return {
            "available": True,
            "active": str(snap.get("active") or "perla"),
            "voices_dir": str(snap.get("voices_dir") or ""),
            "personas": personas_out,
        }

    def _select_persona(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_name = payload.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            return HTTPStatus.BAD_REQUEST, {"error": "Persona name must be a non-empty string."}
        clean_name = raw_name.strip()

        mgr = self._get_persona_manager()
        select_fn = getattr(mgr, "set_active", None) if mgr is not None else None
        if mgr is None or not callable(select_fn):
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Voice persona manager is not available."}
        try:
            with self._lock:
                persona = select_fn(clean_name)
        except (ValueError, KeyError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": redact_secrets(str(exc))}
        except Exception as exc:
            logger.warning("set_active(%r) failed: %s", clean_name, exc)
            return HTTPStatus.INTERNAL_SERVER_ERROR, {
                "error": f"Failed to activate persona: {redact_secrets(str(exc))}"
            }

        self._notify_persona_change(persona)
        summary = self._get_personas_status()
        active_name = str(summary.get("active") or clean_name)
        return HTTPStatus.OK, {
            "ok": True,
            "active": active_name,
            "summary": summary,
        }

    def _save_custom_persona(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        mgr = self._get_persona_manager()
        save_fn = getattr(mgr, "save_custom_persona", None) if mgr is not None else None
        if mgr is None or not callable(save_fn):
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Voice persona manager is not available."}

        raw_name = payload.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            return HTTPStatus.BAD_REQUEST, {"error": "Persona name must be a non-empty string."}
        clean_name = raw_name.strip()

        raw_display = payload.get("display_name")
        display_name = raw_display.strip() if isinstance(raw_display, str) else ""
        raw_desc = payload.get("description")
        description = raw_desc.strip() if isinstance(raw_desc, str) else ""
        raw_prefix = payload.get("prompt_prefix")
        prompt_prefix = raw_prefix.strip() if isinstance(raw_prefix, str) else ""
        raw_voice = payload.get("edge_voice")
        edge_voice = raw_voice.strip() if isinstance(raw_voice, str) else ""
        raw_rate = payload.get("rate")
        rate = raw_rate.strip() if isinstance(raw_rate, str) else ""
        raw_pitch = payload.get("pitch")
        pitch = raw_pitch.strip() if isinstance(raw_pitch, str) else ""

        exag: Optional[float] = None
        raw_exag = payload.get("chatterbox_exaggeration")
        if raw_exag is not None and raw_exag != "":
            if isinstance(raw_exag, bool):
                return HTTPStatus.BAD_REQUEST, {"error": "chatterbox_exaggeration must be a finite number."}
            try:
                exag_val = float(raw_exag)
            except (TypeError, ValueError):
                return HTTPStatus.BAD_REQUEST, {"error": "chatterbox_exaggeration must be a finite number."}
            if not math.isfinite(exag_val) or exag_val < 0.0 or exag_val > 1.5:
                return HTTPStatus.BAD_REQUEST, {"error": "chatterbox_exaggeration must be between 0.0 and 1.5."}
            exag = exag_val

        for field_label, field_val in (
            ("prompt_prefix", prompt_prefix),
            ("description", description),
            ("display_name", display_name),
            ("name", clean_name),
        ):
            if field_val and _has_secret_in_document(field_val):
                return HTTPStatus.BAD_REQUEST, {
                    "error": (
                        f"Refused: sensitive secret/API key/token detected in {field_label}. "
                        "Store secrets in ~/.perla/secrets.env instead."
                    )
                }

        candidate_kwargs: dict[str, Any] = {
            "name": clean_name,
            "display_name": display_name,
            "description": description,
            "prompt_prefix": prompt_prefix,
        }
        if edge_voice:
            candidate_kwargs["edge_voice"] = edge_voice
        if rate:
            candidate_kwargs["rate"] = rate
        if pitch:
            candidate_kwargs["pitch"] = pitch
        if exag is not None:
            candidate_kwargs["chatterbox_exaggeration"] = exag

        call_kwargs = self._adapt_persona_save_kwargs(save_fn, candidate_kwargs)
        try:
            with self._lock:
                persona = save_fn(**call_kwargs)
        except (ValueError, KeyError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": redact_secrets(str(exc))}
        except Exception as exc:
            logger.warning("save_custom_persona(%r) failed: %s", clean_name, exc)
            return HTTPStatus.INTERNAL_SERVER_ERROR, {
                "error": f"Failed to save custom persona: {redact_secrets(str(exc))}"
            }

        summary = self._get_personas_status()
        saved_name = (
            str(persona.get("name") or "")
            if isinstance(persona, dict)
            else str(getattr(persona, "name", "") or "")
        )
        if saved_name and str(summary.get("active") or "") == saved_name:
            self._notify_persona_change(persona)
        return HTTPStatus.OK, {
            "ok": True,
            "persona": self._serialize_persona(persona),
            "summary": summary,
        }

    def _delete_custom_persona(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_name = payload.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            return HTTPStatus.BAD_REQUEST, {"error": "Persona name must be a non-empty string."}
        clean_name = raw_name.strip()

        mgr = self._get_persona_manager()
        delete_fn = getattr(mgr, "delete_custom_persona", None) if mgr is not None else None
        if mgr is None or not callable(delete_fn):
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Voice persona manager is not available."}

        prev_active = self._get_active_persona_name()
        try:
            with self._lock:
                deleted = bool(delete_fn(clean_name))
        except (ValueError, KeyError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": redact_secrets(str(exc))}
        except Exception as exc:
            logger.warning("delete_custom_persona(%r) failed: %s", clean_name, exc)
            return HTTPStatus.INTERNAL_SERVER_ERROR, {
                "error": f"Failed to delete custom persona: {redact_secrets(str(exc))}"
            }

        summary = self._get_personas_status()
        new_active = str(summary.get("active") or "perla")
        if new_active != prev_active:
            active_obj = self._get_active_persona_object(mgr, new_active, summary)
            self._notify_persona_change(active_obj)

        return HTTPStatus.OK, {
            "ok": True,
            "deleted": deleted,
            "summary": summary,
        }

    # ------------------------------------------------------------------
    # Intelligence Per Watt ($ Saved), Open Skills & Local Connectors API
    # ------------------------------------------------------------------

    _SKILL_REMOVE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")

    @classmethod
    def _redact_json_value(cls, value: Any) -> Any:
        if isinstance(value, str):
            return redact_secrets(value)
        if isinstance(value, Path):
            return redact_secrets(str(value))
        if isinstance(value, (list, tuple)):
            return [cls._redact_json_value(item) for item in value]
        if isinstance(value, dict):
            return {str(k): cls._redact_json_value(v) for k, v in value.items()}
        return value

    def _get_savings_telemetry(self) -> Optional[Any]:
        with self._lock:
            if self._savings_telemetry is not None:
                return self._savings_telemetry
        try:
            from perla.brain.smart_router import SavingsTelemetry
        except ImportError:
            return None
        try:
            stats_path = getattr(getattr(self.config, "brain", None), "savings_stats_path", None)
            inst = SavingsTelemetry(path=stats_path if stats_path else None)
        except Exception as exc:
            logger.debug("Lazy SavingsTelemetry initialization failed: %s", exc)
            return None
        with self._lock:
            if self._savings_telemetry is None:
                self._savings_telemetry = inst
            return self._savings_telemetry

    def _get_skill_registry(self) -> Optional[Any]:
        with self._lock:
            if self._skill_registry is not None:
                return self._skill_registry
        try:
            from perla.plugins.skill_importer import DEFAULT_SKILLS_DIR, SkillRegistry
        except ImportError:
            return None
        try:
            conn_cfg = getattr(self.config, "connectors", None)
            skills_dir = getattr(conn_cfg, "skills_dir", None) if conn_cfg is not None else None
            inst = SkillRegistry(skills_dir=skills_dir if skills_dir else DEFAULT_SKILLS_DIR)
        except Exception as exc:
            logger.debug("Lazy SkillRegistry initialization failed: %s", exc)
            return None
        with self._lock:
            if self._skill_registry is None:
                self._skill_registry = inst
            return self._skill_registry

    def _get_connector_manager(self) -> Optional[Any]:
        with self._lock:
            if self._connector_manager is not None:
                return self._connector_manager
        try:
            from perla.rag.connectors import LocalConnectorManager
        except ImportError:
            return None
        try:
            conn_cfg = getattr(self.config, "connectors", None)
            apple_notes_enabled = bool(getattr(conn_cfg, "apple_notes_enabled", True))
            obsidian_vaults = list(getattr(conn_cfg, "obsidian_vaults", []) or [])
            kwargs: dict[str, Any] = {
                "apple_notes_enabled": apple_notes_enabled,
                "obsidian_vaults": obsidian_vaults,
            }
            state_path = getattr(conn_cfg, "state_path", None) if conn_cfg is not None else None
            cache_dir = getattr(conn_cfg, "cache_dir", None) if conn_cfg is not None else None
            if state_path:
                kwargs["state_path"] = state_path
            if cache_dir:
                kwargs["cache_dir"] = cache_dir
            inst = LocalConnectorManager(**kwargs)
        except Exception as exc:
            logger.debug("Lazy LocalConnectorManager initialization failed: %s", exc)
            return None
        with self._lock:
            if self._connector_manager is None:
                self._connector_manager = inst
            return self._connector_manager

    def _get_savings_heartbeat_fields(self) -> tuple[float, float]:
        """Fast in-memory read of ($ saved, local ratio %) for SSE heartbeat."""
        tel = self._get_savings_telemetry()
        summary_fn = getattr(tel, "summary", None) if tel is not None else None
        if not callable(summary_fn):
            return 0.0, 0.0
        try:
            data = summary_fn()
            if isinstance(data, dict):
                raw_usd = float(data.get("estimated_usd_saved", 0.0) or 0.0)
                raw_ratio = float(data.get("local_ratio_pct", 0.0) or 0.0)
                return (
                    round(raw_usd, 6) if math.isfinite(raw_usd) else 0.0,
                    round(raw_ratio, 1) if math.isfinite(raw_ratio) else 0.0,
                )
        except Exception:
            pass
        return 0.0, 0.0

    def _get_savings_summary(self) -> dict[str, Any]:
        tel = self._get_savings_telemetry()
        summary_fn = getattr(tel, "summary", None) if tel is not None else None
        if tel is None or not callable(summary_fn):
            return {
                "available": False,
                "total_turns": 0,
                "local_turns": 0,
                "cloud_turns": 0,
                "local_ratio_pct": 0.0,
                "estimated_usd_saved": 0.0,
                "hedged_wins": 0,
                "latency_p50_ms": 0.0,
                "latency_p95_ms": 0.0,
                "by_provider": {},
            }
        try:
            raw = summary_fn()
        except Exception as exc:
            logger.warning("Failed to read savings telemetry summary: %s", exc)
            return {
                "available": False,
                "total_turns": 0,
                "local_turns": 0,
                "cloud_turns": 0,
                "local_ratio_pct": 0.0,
                "estimated_usd_saved": 0.0,
                "hedged_wins": 0,
                "latency_p50_ms": 0.0,
                "latency_p95_ms": 0.0,
                "by_provider": {},
                "error": redact_secrets(str(exc)),
            }
        out = self._redact_json_value(dict(raw)) if isinstance(raw, dict) else {}
        out["available"] = True
        return out

    def _get_skills_status(self) -> dict[str, Any]:
        reg = self._get_skill_registry()
        summary_fn = getattr(reg, "status_summary", None) if reg is not None else None
        if reg is None or not callable(summary_fn):
            return {
                "available": False,
                "skills_dir": "",
                "total_count": 0,
                "safe_count": 0,
                "quarantined_count": 0,
                "skills": [],
                "load_errors": [],
            }
        try:
            raw = summary_fn()
        except Exception as exc:
            logger.warning("Failed to read skill_registry status_summary: %s", exc)
            return {
                "available": False,
                "skills_dir": "",
                "total_count": 0,
                "safe_count": 0,
                "quarantined_count": 0,
                "skills": [],
                "load_errors": [],
                "error": redact_secrets(str(exc)),
            }
        out = self._redact_json_value(dict(raw)) if isinstance(raw, dict) else {}
        out["available"] = True
        return out

    def _remove_skill(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_name = payload.get("name")
        if not isinstance(raw_name, str):
            return HTTPStatus.BAD_REQUEST, {"error": "Skill name must be a non-empty string."}
        clean_name = raw_name.strip()
        if (
            not clean_name
            or "/" in clean_name
            or "\\" in clean_name
            or ".." in clean_name
            or "\x00" in clean_name
            or not self._SKILL_REMOVE_NAME_RE.fullmatch(clean_name)
        ):
            return HTTPStatus.BAD_REQUEST, {"error": f"Invalid skill name: {redact_secrets(clean_name)!r}"}

        reg = self._get_skill_registry()
        remove_fn = getattr(reg, "remove_skill", None) if reg is not None else None
        if reg is None or not callable(remove_fn):
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Skill registry is not available."}
        try:
            with self._lock:
                removed = bool(remove_fn(clean_name))
        except Exception as exc:
            logger.warning("remove_skill(%r) failed: %s", clean_name, exc)
            return HTTPStatus.INTERNAL_SERVER_ERROR, {
                "error": f"Failed to remove skill: {redact_secrets(str(exc))}"
            }

        return HTTPStatus.OK, {
            "ok": True,
            "removed": removed,
            "name": clean_name,
            "summary": self._get_skills_status(),
        }

    def _get_connectors_status(self) -> dict[str, Any]:
        mgr = self._get_connector_manager()
        summary_fn = getattr(mgr, "status_summary", None) if mgr is not None else None
        if mgr is None or not callable(summary_fn):
            return {
                "available": False,
                "connectors": {},
            }
        try:
            raw = summary_fn()
        except Exception as exc:
            logger.warning("Failed to read connector_manager status_summary: %s", exc)
            return {
                "available": False,
                "connectors": {},
                "error": redact_secrets(str(exc)),
            }
        out = self._redact_json_value(dict(raw)) if isinstance(raw, dict) else {}
        out["available"] = True
        return out

    def _sync_connectors(self) -> tuple[int, dict[str, Any]]:
        mgr = self._get_connector_manager()
        sync_fn = getattr(mgr, "sync_into_second_brain", None) if mgr is not None else None
        if mgr is None or not callable(sync_fn):
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Local connector manager is not available."}
        rag_index = self._get_rag_index()
        if not self._rag_lock.acquire(blocking=False):
            return HTTPStatus.CONFLICT, {"error": "Connector sync or RAG reindex already in progress."}
        try:
            raw = sync_fn(rag_index)
        except Exception as exc:
            logger.warning("sync_into_second_brain failed: %s", exc)
            return HTTPStatus.INTERNAL_SERVER_ERROR, {
                "error": f"Connector sync failed: {redact_secrets(str(exc))}"
            }
        finally:
            self._rag_lock.release()
        out = self._redact_json_value(dict(raw)) if isinstance(raw, dict) else {"ok": True}
        out.setdefault("ok", True)
        out["status"] = self._get_connectors_status()
        return HTTPStatus.OK, out

    def _get_models(self) -> dict[str, Any]:
        mdir = self._get_models_dir()
        items = get_models_status(models_dir=mdir)
        with self._models_lock:
            downloading = bool(self._models_downloading)
            progress = dict(self._models_progress)
            last_results = list(self._models_last_results)
            last_error = str(self._models_last_error)
        return {
            "models_dir": str(mdir),
            "downloading": downloading,
            "progress": progress,
            "last_results": last_results,
            "last_error": last_error,
            "models": items,
        }

    def _start_models_setup(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_keys = payload.get("models")
        if raw_keys is None:
            raw_keys = payload.get("keys")
        if isinstance(raw_keys, str):
            raw_list: Optional[list[str]] = [raw_keys]
        elif isinstance(raw_keys, list):
            raw_list = [str(k) for k in raw_keys if str(k).strip()]
        elif raw_keys is None:
            raw_list = None
        else:
            return HTTPStatus.BAD_REQUEST, {"error": "Expected 'models' to be a list or string."}

        try:
            selected_keys = normalize_model_keys(raw_list)
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

        force = bool(payload.get("force", False))
        target_dir = self._get_models_dir()

        with self._models_lock:
            if self._models_downloading:
                return (
                    HTTPStatus.CONFLICT,
                    {"error": "Model download already in progress.", "downloading": True},
                )
            self._models_downloading = True
            self._models_last_error = ""
            self._models_last_results = []
            self._models_progress = {
                "stage": "starting",
                "keys": list(selected_keys),
                "percent": 0,
                "message": "Starting neural model provisioning...",
            }

        def _on_progress(ev: dict[str, Any]) -> None:
            with self._models_lock:
                self._models_progress = dict(ev)

        def _worker() -> None:
            try:
                results = self._provision_models_fn(
                    selected_keys,
                    models_dir=target_dir,
                    force=force,
                    on_progress=_on_progress,
                    cancel_event=self._stop_event,
                )
                serialized = [
                    r.to_dict() if hasattr(r, "to_dict") else dict(r)
                    for r in (results or [])
                ]
                failures = [r for r in serialized if not r.get("ok")]
                with self._models_lock:
                    self._models_last_results = serialized
                    self._models_last_error = (
                        "; ".join(str(f.get("message") or "failed") for f in failures)
                        if failures
                        else ""
                    )
                    self._models_progress = {
                        "stage": "error" if failures else "done",
                        "percent": 100 if not failures else 0,
                        "message": (
                            self._models_last_error
                            if failures
                            else f"Ready ({len(serialized)} model(s) verified)"
                        ),
                    }
            except Exception as exc:
                logger.warning("Background model setup failed: %s", exc)
                with self._models_lock:
                    self._models_last_error = str(exc)
                    self._models_progress = {
                        "stage": "error",
                        "percent": 0,
                        "message": str(exc),
                    }
            finally:
                with self._models_lock:
                    self._models_downloading = False

        worker = threading.Thread(target=_worker, name="perla-models-setup", daemon=True)
        with self._models_lock:
            self._models_thread = worker
        worker.start()
        return HTTPStatus.ACCEPTED, {
            "ok": True,
            "started": True,
            "downloading": True,
            "keys": selected_keys,
            "models_dir": str(target_dir),
        }

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        dash = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                logger.debug("Dashboard HTTP: " + fmt, *args)

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(int(status))
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def _send_html(self, html_body: str) -> None:
                body = html_body.encode("utf-8")
                self.send_response(int(HTTPStatus.OK))
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def _check_localhost_and_csrf(self, *, require_csrf: bool) -> bool:
                if not _is_localhost_host_header(self.headers.get("Host")):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Non-localhost Host rejected."})
                    return False
                if require_csrf:
                    if not _is_localhost_origin(self.headers.get("Origin")):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-origin request rejected."})
                        return False
                    provided = (self.headers.get("X-Perla-CSRF") or "").strip()
                    if not provided or not hmac.compare_digest(provided, dash.csrf_token):
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Missing or invalid CSRF token."})
                        return False
                return True

            def _read_json_body(self) -> Optional[dict[str, Any]]:
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length."})
                    return None
                if length > 2 * 1024 * 1024:
                    self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Payload too large."})
                    return None
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    def _reject_non_finite_json(val: str) -> Any:
                        raise ValueError(f"Non-standard JSON constant: {val}")

                    parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_non_finite_json)
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body."})
                    return None
                if not isinstance(parsed, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Expected JSON object."})
                    return None
                return parsed

            def _handle_sse(self) -> None:
                self.send_response(int(HTTPStatus.OK))
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    while not dash._stop_event.is_set():
                        payload = json.dumps(dash._build_heartbeat_payload(), ensure_ascii=False)
                        frame = f"event: heartbeat\ndata: {payload}\n\n".encode("utf-8")
                        self.wfile.write(frame)
                        self.wfile.flush()
                        if dash._stop_event.wait(timeout=dash._heartbeat_interval_s):
                            break
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            def do_GET(self) -> None:  # noqa: N802
                if not self._check_localhost_and_csrf(require_csrf=False):
                    return
                parsed = urllib.parse.urlparse(self.path)
                route = parsed.path
                qs = urllib.parse.parse_qs(parsed.query)

                if route in ("/", "/index.html"):
                    self._send_html(render_dashboard_html(csrf_token=dash.csrf_token, port=dash.port))
                    return
                if route == "/api/overview":
                    self._send_json(HTTPStatus.OK, dash._get_overview())
                    return
                if route == "/api/events":
                    self._handle_sse()
                    return
                if route == "/api/memory":
                    q = (qs.get("q") or [""])[0]
                    self._send_json(HTTPStatus.OK, dash._get_memory(query=q))
                    return
                if route == "/api/tasks":
                    self._send_json(HTTPStatus.OK, dash._get_tasks())
                    return
                if route == "/api/mcp":
                    self._send_json(HTTPStatus.OK, dash._get_mcp())
                    return
                if route == "/api/meetings":
                    self._send_json(HTTPStatus.OK, dash._list_meetings())
                    return
                if route.startswith("/api/meetings/"):
                    raw_name = route[len("/api/meetings/") :]
                    status, data = dash._read_meeting(raw_name)
                    self._send_json(status, data)
                    return
                if route == "/api/secrets":
                    self._send_json(HTTPStatus.OK, dash._get_secrets_status())
                    return
                if route == "/api/voiceprint":
                    self._send_json(HTTPStatus.OK, dash._get_voiceprint())
                    return
                if route == "/api/routines":
                    self._send_json(HTTPStatus.OK, dash._get_routines())
                    return
                if route == "/api/rag":
                    self._send_json(HTTPStatus.OK, dash._get_rag_status())
                    return
                if route == "/api/telegram/chat":
                    raw_limit = (qs.get("limit") or ["100"])[0]
                    try:
                        limit = max(1, min(500, int(raw_limit)))
                    except (TypeError, ValueError):
                        limit = 100
                    self._send_json(HTTPStatus.OK, dash._get_telegram_chat(limit=limit))
                    return
                if route == "/api/automations":
                    self._send_json(HTTPStatus.OK, dash._get_automations())
                    return
                if route == "/api/sessions":
                    raw_limit = (qs.get("limit") or ["10"])[0]
                    try:
                        limit = max(1, min(30, int(raw_limit)))
                    except (TypeError, ValueError):
                        limit = 10
                    self._send_json(HTTPStatus.OK, dash._get_sessions(limit=limit))
                    return
                if route == "/api/models":
                    self._send_json(HTTPStatus.OK, dash._get_models())
                    return
                if route == "/api/telemetry":
                    self._send_json(HTTPStatus.OK, dash._get_telemetry())
                    return
                if route == "/api/telemetry/savings":
                    self._send_json(HTTPStatus.OK, dash._get_savings_summary())
                    return
                if route == "/api/skills":
                    self._send_json(HTTPStatus.OK, dash._get_skills_status())
                    return
                if route == "/api/connectors":
                    self._send_json(HTTPStatus.OK, dash._get_connectors_status())
                    return
                if route == "/api/plugins":
                    self._send_json(HTTPStatus.OK, dash._get_plugins())
                    return
                if route == "/api/clipboard":
                    raw_limit = (qs.get("limit") or ["20"])[0]
                    try:
                        limit = max(1, min(60, int(raw_limit)))
                    except (TypeError, ValueError):
                        limit = 20
                    self._send_json(HTTPStatus.OK, dash._get_clipboard(limit=limit))
                    return
                if route == "/api/mentor/radar":
                    self._send_json(HTTPStatus.OK, dash._get_mentor_radar())
                    return
                if route == "/api/workers":
                    self._send_json(HTTPStatus.OK, dash._get_workers_status())
                    return
                if route == "/api/personas":
                    self._send_json(HTTPStatus.OK, dash._get_personas_status())
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._check_localhost_and_csrf(require_csrf=True):
                    return
                parsed = urllib.parse.urlparse(self.path)
                route = parsed.path
                body = self._read_json_body()
                if body is None:
                    return

                if route == "/api/memory/user":
                    status, data = dash._save_memory_doc("user", str(body.get("content") or ""))
                    self._send_json(status, data)
                    return
                if route == "/api/memory/memory":
                    status, data = dash._save_memory_doc("memory", str(body.get("content") or ""))
                    self._send_json(status, data)
                    return
                if route == "/api/memory/remember":
                    status, data = dash._remember_fact(str(body.get("fact") or ""))
                    self._send_json(status, data)
                    return
                if route == "/api/tasks/todos":
                    status, data = dash._add_todo(str(body.get("text") or ""))
                    self._send_json(status, data)
                    return
                if route.startswith("/api/tasks/todos/") and route.endswith("/toggle"):
                    mid = route[len("/api/tasks/todos/") : -len("/toggle")]
                    if mid.isdigit():
                        status, data = dash._toggle_todo(int(mid))
                        self._send_json(status, data)
                        return
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid todo ID."})
                    return
                if route == "/api/mcp/toggle":
                    status, data = dash._toggle_mcp(str(body.get("name") or ""))
                    self._send_json(status, data)
                    return
                if route == "/api/mcp/preset":
                    status, data = dash._apply_mcp_preset(str(body.get("preset") or ""))
                    self._send_json(status, data)
                    return
                if route == "/api/secrets":
                    status, data = dash._update_secret(body)
                    self._send_json(status, data)
                    return
                if route == "/api/voiceprint/clear":
                    self._send_json(HTTPStatus.OK, dash._clear_voiceprint())
                    return
                if route == "/api/rag/search":
                    try:
                        top_k = int(body.get("top_k") or 5)
                    except (TypeError, ValueError):
                        top_k = 5
                    status, data = dash._search_rag(str(body.get("query") or ""), top_k=top_k)
                    self._send_json(status, data)
                    return
                if route == "/api/rag/reindex":
                    status, data = dash._reindex_rag()
                    self._send_json(status, data)
                    return
                if route.startswith("/api/automations/") and route.endswith("/toggle"):
                    mid = route[len("/api/automations/") : -len("/toggle")]
                    if mid.isdigit():
                        status, data = dash._toggle_automation(int(mid))
                        self._send_json(status, data)
                        return
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid automation ID."})
                    return
                if route == "/api/sessions/watch":
                    status, data = dash._watch_session(
                        str(body.get("ref") or ""),
                        add=bool(body.get("add", False)),
                    )
                    self._send_json(status, data)
                    return
                if route == "/api/sessions/unwatch":
                    raw_ref = body.get("ref")
                    status, data = dash._unwatch_session(
                        str(raw_ref).strip() if raw_ref is not None else None
                    )
                    self._send_json(status, data)
                    return
                if route == "/api/sessions/pin":
                    status, data = dash._pin_session(str(body.get("ref") or ""))
                    self._send_json(status, data)
                    return
                if route == "/api/sessions/unpin":
                    status, data = dash._unpin_session(str(body.get("ref") or ""))
                    self._send_json(status, data)
                    return
                if route == "/api/models/setup":
                    status, data = dash._start_models_setup(body)
                    self._send_json(status, data)
                    return
                if route == "/api/voice/preview":
                    status, data = dash._voice_preview(body)
                    self._send_json(status, data)
                    return
                if route == "/api/clipboard/clear":
                    self._send_json(HTTPStatus.OK, dash._clear_clipboard())
                    return
                if route == "/api/mentor/review":
                    status, data = dash._mentor_review(body)
                    self._send_json(status, data)
                    return
                if route == "/api/mentor/card":
                    status, data = dash._mentor_card_action(body)
                    self._send_json(status, data)
                    return
                if route == "/api/mentor/weak-point":
                    status, data = dash._mentor_weak_point_action(body)
                    self._send_json(status, data)
                    return
                if route == "/api/mentor/friction":
                    status, data = dash._mentor_friction_action(body)
                    self._send_json(status, data)
                    return
                if route == "/api/workers/cancel":
                    status, data = dash._cancel_worker_task(body.get("task_id"))
                    self._send_json(status, data)
                    return
                if route == "/api/workers/cancel-all":
                    status, data = dash._cancel_all_workers()
                    self._send_json(status, data)
                    return
                if route.startswith("/api/workers/") and route.endswith("/cancel"):
                    mid = route[len("/api/workers/") : -len("/cancel")]
                    if mid.isascii() and mid.isdigit() and int(mid) > 0:
                        status, data = dash._cancel_worker_task(int(mid))
                        self._send_json(status, data)
                        return
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid worker task ID."})
                    return
                if route == "/api/personas/select":
                    status, data = dash._select_persona(body)
                    self._send_json(status, data)
                    return
                if route == "/api/personas/custom":
                    status, data = dash._save_custom_persona(body)
                    self._send_json(status, data)
                    return
                if route == "/api/personas/delete":
                    status, data = dash._delete_custom_persona(body)
                    self._send_json(status, data)
                    return
                if route == "/api/skills/remove":
                    status, data = dash._remove_skill(body)
                    self._send_json(status, data)
                    return
                if route == "/api/connectors/sync":
                    status, data = dash._sync_connectors()
                    self._send_json(status, data)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})

            def do_DELETE(self) -> None:  # noqa: N802
                if not self._check_localhost_and_csrf(require_csrf=True):
                    return
                parsed = urllib.parse.urlparse(self.path)
                route = parsed.path
                if route == "/api/telegram/chat":
                    self._send_json(HTTPStatus.OK, dash._clear_telegram_chat())
                    return
                if route.startswith("/api/tasks/todos/"):
                    mid = route[len("/api/tasks/todos/") :]
                    if mid.isdigit():
                        status, data = dash._delete_todo(int(mid))
                        self._send_json(status, data)
                        return
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid todo ID."})
                    return
                if route.startswith("/api/automations/"):
                    mid = route[len("/api/automations/") :]
                    if mid.isdigit():
                        status, data = dash._delete_automation(int(mid))
                        self._send_json(status, data)
                        return
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid automation ID."})
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})

        return _Handler

    def start(self, *, background: bool = True) -> str:
        """Start listening strictly on `127.0.0.1:<port>`."""
        if self._httpd is not None:
            return self.url
        self._stop_event.clear()
        handler_cls = self._make_handler()
        self._httpd = _PerlaHTTPServer((LOOPBACK_HOST, self._requested_port), handler_cls)
        if background:
            self._thread = threading.Thread(
                target=self._httpd.serve_forever,
                kwargs={"poll_interval": 0.2},
                name="perla-dashboard",
                daemon=True,
            )
            self._thread.start()
            logger.info("Perla Local Control Center listening on %s", self.url)
            return self.url
        try:
            self._httpd.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()
        return self.url

    def stop(self) -> None:
        """Shut down the local dashboard server cleanly."""
        self._stop_event.set()
        with self._models_lock:
            models_thread = self._models_thread
        if models_thread is not None and models_thread.is_alive():
            models_thread.join(timeout=2.0)
        if self._owns_session_watcher and self._session_watcher is not None:
            try:
                self._session_watcher.stop(timeout=2.0)
            except Exception:
                pass
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="perla-dashboard — Zero-dependency localhost Control Center for Perla (127.0.0.1)",
        prog="perla-dashboard",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (auto-resolved if omitted)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Localhost port to bind on 127.0.0.1 (default from config.yaml: {DEFAULT_DASHBOARD_PORT})",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        dest="open_browser",
        help="Open the dashboard URL in your default web browser",
    )
    args = parser.parse_args(argv)

    cfg_path = Path(args.config).expanduser() if args.config else resolve_default_config_path()
    cfg = load_config(str(cfg_path))
    port = int(args.port) if args.port is not None else int(cfg.dashboard.port)

    mentor_mgr = None
    if cfg.mentor.enabled:
        from perla.mentor import MentorManager

        mentor_mgr = MentorManager(
            db_path=cfg.mentor.db_path,
            desired_retention=cfg.mentor.desired_retention,
            experience_years=cfg.mentor.experience_years,
        )

    server = DashboardServer(
        config_path=cfg_path,
        config=cfg,
        port=port,
        mentor_manager=mentor_mgr,
    )
    try:
        url = server.start(background=True)
    except OSError as exc:
        print(
            f"Dashboard port {port} is already in use "
            f"(Perla may already be running it at http://{LOOPBACK_HOST}:{port}, "
            f"or pass --port <other>). ({exc})",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Perla Control Center running locally at {url} (127.0.0.1 only, Ctrl+C to stop)")
    if args.open_browser:
        webbrowser.open(url)
    try:
        while server.is_running:
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
