"""Tests for V3-4: macOS 26 Native Apple FoundationModels Local Brain (`--backend apple-fm`)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from perla.brain import (
    APPLE_FM_CONTEXT_TOKENS,
    AppleFoundationModelsClient,
    ProviderUnavailableError,
    StandaloneBrain,
    compact_messages_to_summary,
    estimate_tokens,
    is_standalone_backend,
    resolve_provider_chain,
)
from perla.config import BrainConfig
from perla.doctor import _check_apple_foundation_models, run_doctor
from perla.memory.store import PersonalMemoryManager
from perla.utils.notes_timers import NotesAndTimersManager

REPO_ROOT = Path(__file__).resolve().parent.parent
APPLE_FM_BINARY = REPO_ROOT / "ui" / "perla-apple-llm"
APPLE_FM_SWIFT = REPO_ROOT / "ui" / "PerlaAppleLLM.swift"


def _is_macos_26_plus() -> bool:
    if sys.platform != "darwin":
        return False
    ver = platform.mac_ver()[0] or ""
    try:
        return int(ver.split(".", 1)[0]) >= 26
    except ValueError:
        return False


def _make_stub_client(tmp_path: Path, script_body: str, **client_kwargs: Any) -> AppleFoundationModelsClient:
    """Create an AppleFoundationModelsClient backed by a real cross-platform Python NDJSON subprocess."""
    script = tmp_path / "stub_apple_llm.py"
    script.write_text(script_body, encoding="utf-8")

    client = AppleFoundationModelsClient(binary_path=script, **client_kwargs)

    def _spawn_stub() -> subprocess.Popen[str]:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        client._proc = proc
        client._session_tokens = 0
        client._session_primed = False
        client._last_instructions = ""
        return proc

    client._spawn_process = _spawn_stub  # type: ignore[method-assign]
    return client


class TestAppleFMNativeHelperAndAvailability:
    def test_swift_source_guards_foundation_models_for_older_sdks(self):
        src = APPLE_FM_SWIFT.read_text(encoding="utf-8")
        assert "#if canImport(FoundationModels)" in src
        assert "if #available(macOS 26.0, *)" in src
        assert "SystemLanguageModel.default" in src
        assert "streamResponse(to:" in src
        assert "context_window_exceeded" in src

    def test_ci_workflow_compiles_apple_fm_swift_helper(self):
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        assert "ui/PerlaAppleLLM.swift" in ci_text
        assert "-framework FoundationModels" in ci_text

    @pytest.mark.skipif(
        bool(os.environ.get("CI")) or not _is_macos_26_plus() or not APPLE_FM_BINARY.is_file(),
        reason="Requires local macOS 26+ with compiled ui/perla-apple-llm binary",
    )
    def test_native_binary_check_json_contract(self):
        res = subprocess.run(
            [str(APPLE_FM_BINARY), "--check"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        assert res.returncode == 0
        payload = json.loads(res.stdout.strip().splitlines()[-1])
        assert isinstance(payload["available"], bool)
        assert isinstance(payload["reason"], str) and payload["reason"]
        assert isinstance(payload["context_tokens"], int) and payload["context_tokens"] >= 1024

        client = AppleFoundationModelsClient(binary_path=APPLE_FM_BINARY)
        avail, reason = client.check_availability()
        assert avail == payload["available"]
        assert reason == payload["reason"]
        assert client.context_window_tokens == payload["context_tokens"]

    def test_cross_platform_check_availability_non_macos_and_old_macos(self, monkeypatch):
        client = AppleFoundationModelsClient(binary_path=APPLE_FM_BINARY)

        monkeypatch.setattr("perla.brain.apple_fm.sys.platform", "win32")
        ok, reason = client.check_availability()
        assert ok is False
        assert "macOS 26+" in reason

        monkeypatch.setattr("perla.brain.apple_fm.sys.platform", "linux")
        ok, reason = client.check_availability()
        assert ok is False
        assert "macOS 26+" in reason

        monkeypatch.setattr("perla.brain.apple_fm.sys.platform", "darwin")
        monkeypatch.setattr("perla.brain.apple_fm._macos_major_version", lambda: 15)
        ok, reason = client.check_availability()
        assert ok is False
        assert "macOS 26+" in reason


class TestAppleFMStreamingCancelAndRotation:
    def test_ndjson_streaming_deltas_and_persistent_session(self, tmp_path: Path):
        stub = """
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    prompt = req.get("prompt", "")
    for chunk in ["Hello ", "from ", "Apple ", "ANE. ", f"Echo: {prompt}"]:
        print(json.dumps({"type": "delta", "text": chunk}), flush=True)
    print(json.dumps({"type": "done", "text": f"Hello from Apple ANE. Echo: {prompt}"}), flush=True)
"""
        client = _make_stub_client(tmp_path, stub)
        try:
            deltas: list[str] = []
            res = client.stream_chat(
                [
                    {"role": "system", "content": "You are Perla, concise voice assistant."},
                    {"role": "user", "content": "Hi Perla"},
                ],
                on_delta=deltas.append,
            )
            assert res.cancelled is False
            assert len(deltas) == 5
            assert res.content == "Hello from Apple ANE. Echo: Hi Perla"
            assert res.ttft_ms is not None

            pid_first = client._proc.pid if client._proc else None
            assert pid_first is not None

            # Second turn reuses the warm subprocess
            deltas2: list[str] = []
            res2 = client.stream_chat(
                [
                    {"role": "system", "content": "You are Perla, concise voice assistant."},
                    {"role": "user", "content": "Hi Perla"},
                    {"role": "assistant", "content": res.content},
                    {"role": "user", "content": "Second turn"},
                ],
                on_delta=deltas2.append,
            )
            assert client._proc is not None and client._proc.pid == pid_first
            assert "Second turn" in res2.content
        finally:
            client.close()
            assert client._proc is None

    def test_cancel_event_aborts_stream_and_reaps_process(self, tmp_path: Path):
        stub = """
import json, sys, time
for line in sys.stdin:
    _ = json.loads(line)
    print(json.dumps({"type": "delta", "text": "Part one "}), flush=True)
    time.sleep(5.0)
    print(json.dumps({"type": "done", "text": "Part one done"}), flush=True)
"""
        client = _make_stub_client(tmp_path, stub)
        cancel_ev = threading.Event()
        got_first = threading.Event()
        deltas: list[str] = []

        def _on_delta(chunk: str) -> None:
            deltas.append(chunk)
            got_first.set()

        def _trigger_cancel() -> None:
            got_first.wait(timeout=3.0)
            time.sleep(0.05)
            cancel_ev.set()

        t = threading.Thread(target=_trigger_cancel, daemon=True)
        t.start()
        try:
            t0 = time.monotonic()
            res = client.stream_chat(
                [{"role": "user", "content": "Tell me a very long story"}],
                on_delta=_on_delta,
                cancel_event=cancel_ev,
                timeout=10.0,
            )
            elapsed = time.monotonic() - t0
            assert res.cancelled is True
            assert deltas == ["Part one "]
            assert elapsed < 3.0
            # Subprocess must have been terminated & reaped cleanly
            assert client._proc is None
        finally:
            t.join(timeout=1.0)
            client.close()

    def test_context_window_exceeded_compacts_summary_resets_and_retries(self, tmp_path: Path):
        log_file = tmp_path / "requests.jsonl"
        stub = f"""
import json, sys
log_path = {str(log_file)!r}
for line in sys.stdin:
    req = json.loads(line)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(req) + "\\n")
    if not req.get("reset", False):
        print(json.dumps({{
            "type": "error",
            "code": "context_window_exceeded",
            "error": "Exceeded 4096 token context window"
        }}), flush=True)
    else:
        print(json.dumps({{"type": "delta", "text": "Recovered cleanly! "}}), flush=True)
        print(json.dumps({{"type": "delta", "text": "Session rotated."}}), flush=True)
        print(json.dumps({{"type": "done", "text": "Recovered cleanly! Session rotated."}}), flush=True)
"""
        client = _make_stub_client(tmp_path, stub)
        try:
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": "You are Perla, helpful voice assistant."},
            ]
            for i in range(12):
                messages.append({"role": "user", "content": f"Turn {i}: discussing architecture module {i} " * 8})
                messages.append({"role": "assistant", "content": f"Reply {i}: noted details about module {i} " * 8})
            messages.append({"role": "user", "content": "Give me the final status."})

            deltas: list[str] = []
            res = client.stream_chat(messages, on_delta=deltas.append)
            assert res.cancelled is False
            assert res.content == "Recovered cleanly! Session rotated."
            assert client.rotation_count >= 1

            reqs = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
            assert any(r.get("reset") is True for r in reqs)
            retry_req = next(r for r in reqs if r.get("reset") is True)
            assert "Context summary:" in retry_req["prompt"]
            # Rolling summary portion stays strictly < 250 tokens
            summary_part = retry_req["prompt"].split("\n\nUser:", 1)[0]
            assert estimate_tokens(summary_part) < 250
        finally:
            client.close()

    def test_proactive_soft_cap_rotation_and_compact_summary_bound(self):
        long_history: list[dict[str, Any]] = []
        for i in range(30):
            long_history.append({"role": "user", "content": f"Long user query {i} " * 25})
            long_history.append({"role": "assistant", "content": f"Long assistant answer {i} " * 25})
        summary = compact_messages_to_summary(long_history, max_tokens=240)
        assert summary
        assert estimate_tokens(summary) < 250
        assert APPLE_FM_CONTEXT_TOKENS == 4096

    def test_unavailable_error_maps_to_provider_unavailable(self, tmp_path: Path):
        stub = """
import json, sys
for line in sys.stdin:
    _ = json.loads(line)
    print(json.dumps({
        "type": "error",
        "code": "unavailable",
        "error": "Apple FoundationModels unavailable: appleIntelligenceNotEnabled"
    }), flush=True)
"""
        client = _make_stub_client(tmp_path, stub)
        try:
            with pytest.raises(ProviderUnavailableError):
                client.stream_chat([{"role": "user", "content": "Hello"}])
        finally:
            client.close()


class TestAppleFMBrainWiringAndDoctor:
    def test_standalone_backend_registration_and_fallback_order(self, tmp_path: Path):
        assert is_standalone_backend("apple-fm") is True

        # Explicit provider="apple-fm"
        explicit = resolve_provider_chain(
            BrainConfig(provider="apple-fm", secrets_file=str(tmp_path / "missing.env")),
            environ={},
        )
        assert [p.name for p in explicit] == ["apple-fm"]
        assert explicit[0].requires_api_key is False

        # Included in fallback_order when available
        cfg = BrainConfig(
            provider="auto",
            fallback_order=["groq", "apple-fm"],
            secrets_file=str(tmp_path / "missing.env"),
        )
        chain_avail = resolve_provider_chain(
            cfg,
            environ={},
            ollama_probe=lambda _u: False,
            apple_fm_probe=lambda: True,
        )
        assert [p.name for p in chain_avail] == ["apple-fm"]

        chain_unavail = resolve_provider_chain(
            cfg,
            environ={},
            ollama_probe=lambda _u: False,
            apple_fm_probe=lambda: False,
        )
        assert chain_unavail == []

    def test_standalone_brain_apple_fm_streams_clauses_end_to_end(self, tmp_path: Path):
        stub = """
import json, sys
for line in sys.stdin:
    _ = json.loads(line)
    for tok in ["Aaj weather ", "mast hai. ", "Subah dhoop ", "nikli hui hai!"]:
        print(json.dumps({"type": "delta", "text": tok}), flush=True)
    print(json.dumps({"type": "done", "text": "Aaj weather mast hai. Subah dhoop nikli hui hai!"}), flush=True)
"""
        fm_client = _make_stub_client(tmp_path, stub)
        brain = StandaloneBrain(
            provider="apple-fm",
            apple_fm_client=fm_client,
            memory=PersonalMemoryManager(tmp_path / "mem"),
            notes_timers=NotesAndTimersManager(
                notes_path=tmp_path / "notes.md",
                state_path=tmp_path / "state.json",
            ),
            environ={},
        )
        brain.session.sessions_dir = tmp_path / "sessions"

        tokens: list[str] = []
        clauses: list[str] = []
        try:
            res = brain.respond(
                "Weather kaisa hai?",
                on_token=tokens.append,
                on_clause=clauses.append,
            )
            assert res.provider == "apple-fm"
            assert res.error == ""
            assert res.text == "Aaj weather mast hai. Subah dhoop nikli hui hai!"
            assert len(tokens) == 4
            assert len(clauses) >= 2
            assert "".join(tokens) == res.text
        finally:
            brain.close()

    def test_perla_doctor_apple_fm_check_stays_ok_with_hint(self, monkeypatch, tmp_path: Path):
        # Case 1: appleIntelligenceNotEnabled -> stays [OK] with System Settings hint
        monkeypatch.setattr(
            AppleFoundationModelsClient,
            "check_availability",
            lambda self: (False, "appleIntelligenceNotEnabled"),
        )
        chk = _check_apple_foundation_models(tmp_path)
        assert chk["name"] == "Apple FoundationModels"
        assert chk["ok"] is True
        assert "System Settings" in chk["detail"]
        assert "--backend apple-fm" in chk["detail"]

        # Case 2: available -> stays [OK] and reports Ready
        monkeypatch.setattr(
            AppleFoundationModelsClient,
            "check_availability",
            lambda self: (True, "available"),
        )
        chk_ok = _check_apple_foundation_models(tmp_path)
        assert chk_ok["ok"] is True
        assert "Ready" in chk_ok["detail"]

        # Full run_doctor includes Apple FoundationModels check
        report = run_doctor(REPO_ROOT / "config.yaml", check_screen=False)
        names = [c["name"] for c in report["checks"]]
        assert "Apple FoundationModels" in names
        fm_row = next(c for c in report["checks"] if c["name"] == "Apple FoundationModels")
        assert fm_row["ok"] is True
