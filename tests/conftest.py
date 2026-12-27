"""Shared pytest fixtures: isolate diagnostic logs & latency telemetry from real user home."""

from __future__ import annotations

from pathlib import Path

import pytest

from perla.audio import sherpa_kws
from perla.brain import providers as brain_providers
from perla.brain import session as brain_session
from perla.bridge import telegram as telegram_mod
from perla.gateway import session_watcher as session_watcher_mod
from perla.mcp import client as mcp_client_mod
from perla.memory import clipboard_memory as clipboard_memory_mod
from perla.plugins import loader as plugin_loader_mod
from perla.proactive import automations as automations_mod
from perla.utils import latency as latency_mod
from perla.utils import logging_manager
from perla.utils import model_provisioner as model_provisioner_mod

_PERLA_CONFIG_ENV_VARS: tuple[str, ...] = (
    "PERLA_BACKEND",
    "PERLA_STT_ENGINE",
    "PERLA_STT_MODEL",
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
    "PERLA_BRAIN_PROVIDER",
    "PERLA_BRAIN_MODEL",
    "PERLA_AGY_CONVERSATION",
)


@pytest.fixture(autouse=True)
def _isolate_perla_runtime_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Redirect active log dir, latency log, Telegram chat log, automations, models & Brain sessions into tmp_path."""
    for env_key in _PERLA_CONFIG_ENV_VARS:
        monkeypatch.delenv(env_key, raising=False)

    iso_logs = tmp_path / "_pytest_logs"
    iso_cache = tmp_path / "_pytest_cache"
    iso_perla = tmp_path / "_pytest_perla"
    iso_latency = iso_cache / "latency.jsonl"
    iso_tg_chat = iso_perla / "telegram_chat.jsonl"
    iso_automations = iso_perla / "automations.json"
    iso_sessions = iso_perla / "sessions"
    iso_models = iso_perla / "models"
    iso_pinned_sessions = iso_perla / "pinned_sessions.json"
    iso_mcp_config = iso_perla / "mcp_servers.json"
    iso_clipboard_history = iso_perla / "clipboard_history.json"
    iso_plugins_dir = iso_perla / "plugins"
    iso_secrets = iso_perla / "secrets.env"

    monkeypatch.setattr(logging_manager, "_ACTIVE_LOG_DIR", iso_logs)
    monkeypatch.setattr(logging_manager, "DEFAULT_LOG_DIR", iso_logs)
    monkeypatch.setattr(logging_manager, "DEFAULT_LATENCY_LOG", iso_latency)
    monkeypatch.setattr(latency_mod, "DEFAULT_LATENCY_LOG", iso_latency)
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
    yield
    # Drain any async queued events into tmp_path before teardown
    try:
        logging_manager._EVENT_WRITER.flush(timeout=1.0)
    except Exception:
        pass
