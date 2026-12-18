"""Shared pytest fixtures: isolate diagnostic logs & latency telemetry from real user home."""

from __future__ import annotations

from pathlib import Path

import pytest

from perla.audio import sherpa_kws
from perla.utils import latency as latency_mod
from perla.utils import logging_manager


@pytest.fixture(autouse=True)
def _isolate_perla_runtime_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Redirect active log dir & default latency log into tmp_path so pytest never pollutes ~/.perla."""
    iso_logs = tmp_path / "_pytest_logs"
    iso_cache = tmp_path / "_pytest_cache"
    iso_latency = iso_cache / "latency.jsonl"

    monkeypatch.setattr(logging_manager, "_ACTIVE_LOG_DIR", iso_logs)
    monkeypatch.setattr(logging_manager, "DEFAULT_LOG_DIR", iso_logs)
    monkeypatch.setattr(logging_manager, "DEFAULT_LATENCY_LOG", iso_latency)
    monkeypatch.setattr(latency_mod, "DEFAULT_LATENCY_LOG", iso_latency)
    monkeypatch.setattr(sherpa_kws, "DEFAULT_KWS_CACHE_DIR", iso_cache)
    yield
    # Drain any async queued events into tmp_path before teardown
    try:
        logging_manager._EVENT_WRITER.flush(timeout=1.0)
    except Exception:
        pass
