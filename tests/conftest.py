"""Shared pytest fixtures: isolate diagnostic logs & latency telemetry from real user home."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pytest

from perla.audio import sherpa_kws
from perla.brain import providers as brain_providers
from perla.brain import session as brain_session
from perla.brain import smart_router as brain_smart_router
from perla.bridge import telegram as telegram_mod
from perla.gateway import session_watcher as session_watcher_mod
from perla.mcp import client as mcp_client_mod
from perla.memory import clipboard_memory as clipboard_memory_mod
from perla.plugins import loader as plugin_loader_mod
from perla.proactive import automations as automations_mod
from perla.utils import latency as latency_mod
from perla.utils import logging_manager
from perla.utils import model_provisioner as model_provisioner_mod

# Capture real user ~/.perla telemetry targets once at import time (before any test monkeypatches Path.home)
_REAL_PERLA_DIR = (Path.home() / ".perla").resolve(strict=False)
_REAL_LOG_DIR = (_REAL_PERLA_DIR / "logs").resolve(strict=False)
_REAL_SAVINGS_PATH = (_REAL_PERLA_DIR / "savings_stats.json").resolve(strict=False)

_PERLA_CONFIG_ENV_VARS: tuple[str, ...] = (
    "PERLA_BACKEND",
    "PERLA_STT_ENGINE",
    "PERLA_STT_MODEL",
    "PERLA_STT_LANGUAGE",
    "PERLA_TTS_ENGINE",
    "PERLA_TTS_OFFLINE_MODEL_DIR",
    "PERLA_TTS_VOICE",
    "PERLA_QWEN3_MODEL",
    "PERLA_QWEN3_VOICE",
    "PERLA_QWEN3_DUAL_SCRIPT_HINGLISH",
    "PERLA_QWEN3_STREAMING_INTERVAL",
    "PERLA_WAKE_PHRASE",
    "PERLA_VOICEPRINT_ENABLED",
    "PERLA_VOICEPRINT_THRESHOLD",
    "PERLA_LOG_LEVEL",
    "PERLA_LOG_DIR",
    "PERLA_SAVINGS_STATS_PATH",
    "PERLA_BRAIN_PROVIDER",
    "PERLA_BRAIN_MODEL",
    "PERLA_AGY_CONVERSATION",
)


def _is_real_log_target(raw_path: Optional[str | Path]) -> bool:
    if raw_path is None:
        return False
    try:
        resolved = Path(raw_path).expanduser().resolve(strict=False)
    except OSError:
        return False
    return resolved == _REAL_LOG_DIR or _REAL_LOG_DIR in resolved.parents


def _is_real_savings_target(raw_path: Optional[str | Path]) -> bool:
    if raw_path is None:
        return False
    try:
        resolved = Path(raw_path).expanduser().resolve(strict=False)
    except OSError:
        return False
    return resolved == _REAL_SAVINGS_PATH


@pytest.fixture(autouse=True)
def _isolate_perla_runtime_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Redirect active log dir, events.jsonl, SavingsTelemetry, latency log & Brain sessions into tmp_path."""
    for env_key in _PERLA_CONFIG_ENV_VARS:
        monkeypatch.delenv(env_key, raising=False)

    iso_logs = tmp_path / "_pytest_logs"
    iso_cache = tmp_path / "_pytest_cache"
    iso_perla = tmp_path / "_pytest_perla"
    iso_latency = iso_cache / "latency.jsonl"
    iso_savings = iso_perla / "savings_stats.json"
    iso_tg_chat = iso_perla / "telegram_chat.jsonl"
    iso_automations = iso_perla / "automations.json"
    iso_sessions = iso_perla / "sessions"
    iso_models = iso_perla / "models"
    iso_pinned_sessions = iso_perla / "pinned_sessions.json"
    iso_mcp_config = iso_perla / "mcp_servers.json"
    iso_clipboard_history = iso_perla / "clipboard_history.json"
    iso_plugins_dir = iso_perla / "plugins"
    iso_secrets = iso_perla / "secrets.env"

    monkeypatch.setenv("PERLA_LOG_DIR", str(iso_logs))
    monkeypatch.setenv("PERLA_SAVINGS_STATS_PATH", str(iso_savings))

    monkeypatch.setattr(logging_manager, "_ACTIVE_LOG_DIR", iso_logs)
    monkeypatch.setattr(logging_manager, "DEFAULT_LOG_DIR", iso_logs)
    monkeypatch.setattr(logging_manager, "DEFAULT_LATENCY_LOG", iso_latency)
    monkeypatch.setattr(latency_mod, "DEFAULT_LATENCY_LOG", iso_latency)
    monkeypatch.setattr(brain_smart_router, "DEFAULT_SAVINGS_PATH", iso_savings)
    monkeypatch.setattr(sherpa_kws, "DEFAULT_KWS_CACHE_DIR", iso_cache)
    monkeypatch.setattr(telegram_mod, "DEFAULT_TELEGRAM_CHAT_PATH", iso_tg_chat)
    monkeypatch.setattr(automations_mod, "DEFAULT_AUTOMATIONS_PATH", iso_automations)
    monkeypatch.setattr(brain_session, "DEFAULT_SESSIONS_DIR", iso_sessions)
    monkeypatch.setattr(model_provisioner_mod, "DEFAULT_MODELS_DIR", iso_models)
    monkeypatch.setattr(session_watcher_mod, "DEFAULT_PINNED_SESSIONS_PATH", iso_pinned_sessions)
    monkeypatch.setattr(mcp_client_mod, "DEFAULT_MCP_CONFIG_PATH", iso_mcp_config)
    monkeypatch.setattr(clipboard_memory_mod, "DEFAULT_CLIPBOARD_HISTORY_PATH", iso_clipboard_history)
    monkeypatch.setattr(plugin_loader_mod, "DEFAULT_PLUGINS_DIR", iso_plugins_dir)
    monkeypatch.setattr(brain_providers, "DEFAULT_SECRETS_PATH", iso_secrets)

    # Guard against callers passing literal "~/.perla/logs" or "~/.perla/savings_stats.json"
    orig_resolve_log_dir = logging_manager.resolve_log_dir
    orig_init_logging = logging_manager.init_logging
    orig_enqueue = logging_manager._EVENT_WRITER.enqueue
    orig_savings_init = brain_smart_router.SavingsTelemetry.__init__

    def _safe_resolve_log_dir(log_dir: Optional[str | Path] = None) -> Path:
        if _is_real_log_target(log_dir):
            return iso_logs
        resolved = orig_resolve_log_dir(log_dir)
        return iso_logs if _is_real_log_target(resolved) else resolved

    def _safe_init_logging(
        cfg: Any = None,
        *,
        log_dir: Optional[str | Path] = None,
        **kwargs: Any,
    ) -> Optional[Path]:
        if _is_real_log_target(log_dir):
            log_dir = iso_logs
        elif log_dir is None and (cfg is None or _is_real_log_target(getattr(cfg, "dir", None))):
            log_dir = iso_logs
        return orig_init_logging(cfg, log_dir=log_dir, **kwargs)

    def _safe_enqueue(path: Path, line: str) -> bool:
        target = (iso_logs / Path(path).name) if _is_real_log_target(path) else path
        return orig_enqueue(target, line)

    def _safe_savings_init(
        self: Any,
        path: Optional[str | Path] = None,
        *,
        max_latency_samples: int = 200,
    ) -> None:
        if path is None or _is_real_savings_target(path):
            path = iso_savings
        orig_savings_init(self, path=path, max_latency_samples=max_latency_samples)

    monkeypatch.setattr(logging_manager, "resolve_log_dir", _safe_resolve_log_dir)
    monkeypatch.setattr(logging_manager, "init_logging", _safe_init_logging)
    monkeypatch.setattr(logging_manager._EVENT_WRITER, "enqueue", _safe_enqueue)
    monkeypatch.setattr(brain_smart_router.SavingsTelemetry, "__init__", _safe_savings_init)

    yield
    # Drain any async queued events into tmp_path before teardown
    try:
        logging_manager._EVENT_WRITER.flush(timeout=1.0)
    except Exception:
        pass
