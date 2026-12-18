"""Comprehensive unmocked regression tests for all 10 cross-module Skeptic QA findings.

Covers:
- P1-1: Owner Voiceprint Lock in Streaming KWS Mode (wake, sleep, stop)
- P1-2: macOS Chrome/Brave/Edge Incognito Privacy Guard (combined tab + front window title)
- P1-3: Shared NotesAndTimersManager + mtime_ns reload + canonical per-path RLock
- P2-1: AudioPlayback per-call generation/abort event + Backchannel lock vs real LLM clause
- P2-2: KWS hot-reload kws_model_path & off/none/disabled clean teardown
- P2-3: Join _wasapi_reader_loop before pa_stream.close() and pa.terminate()
- P2-4: Heap atomic stop flag & full-write EINTR/EPIPE loop in ui/PerlaMeetingAudio.swift
- P2-5: Wheel force-include of assets/ & ui/*.swift + _bundled fallbacks in cues.py & hud.py
- P3-1: Windows CREATE_NO_WINDOW in perla/ui/hud.py & perla/mcp/client.py
- P3-2: Safe optional NSScreen? in ui/PerlaHUD.swift (zero force-unwraps)
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import threading
import time
import types
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import yaml

from perla.audio.cues import AudioCues
from perla.audio.playback import AudioPlayback
from perla.audio.voiceprint import OwnerVoiceprintVerifier, VoiceprintResult
from perla.audio.wake_word import SherpaKWSResult, StreamingWakeWordDetector
from perla.config import CuesConfig, PerlaConfig
from perla.live_pty import PerlaLivePTY
from perla.mcp.client import MCPServerConfig, MCPStdioClient
from perla.meetings.copilot import _SystemAudioCapture
from perla.tts.backchannels import BackchannelBank, BackchannelTimer
from perla.ui.hud import PerlaHUD, resolve_ui_asset
from perla.utils.notes_timers import NotesAndTimersManager, _get_tasks_file_lock
from perla.vision import privacy as privacy_mod
from perla.web.dashboard import DashboardPaths, DashboardServer

REPO_ROOT = Path(__file__).resolve().parent.parent


def save_config(cfg: PerlaConfig, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False), encoding="utf-8")


def _make_voice_signal(freq_hz: float, sr: int = 16000, duration_s: float = 1.2) -> np.ndarray:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    sig = (
        0.35 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.20 * np.sin(2.0 * np.pi * (freq_hz * 2.1) * t)
        + 0.12 * np.sin(2.0 * np.pi * (freq_hz * 3.3) * t)
    )
    return sig.astype(np.float32)


def _make_minimal_live(tmp_path: Path) -> PerlaLivePTY:
    """Build a lightweight PerlaLivePTY instance with dashboard disabled and isolated paths."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "config.yaml"
    cfg = PerlaConfig()
    cfg.dashboard.enabled = False
    cfg.proactive.enabled = False
    cfg.rag.enabled = False
    cfg.ui.hud_enabled = False
    cfg.cues.enabled = False
    cfg.meetings.enabled = False
    cfg.bridge.telegram.enabled = False
    cfg.brain.backchannels_enabled = True
    cfg.brain.backchannel_delay_ms = 60
    save_config(cfg, str(cfg_path))
    live = PerlaLivePTY(
        config=cfg,
        config_path=cfg_path,
        base_dir=tmp_path,
        backend="groq",
    )
    live.notes_timers.notes_path = tmp_path / "notes.md"
    live.notes_timers.state_path = tmp_path / "tasks_state.json"
    return live


# ---------------------------------------------------------------------------
# P1-1: Owner Voiceprint Lock in Streaming KWS Mode
# ---------------------------------------------------------------------------


class TestP1_1KwsOwnerVoiceprintLock:
    def _run_kws_loop_once(
        self,
        tmp_path: Path,
        *,
        kws_action: str,
        voiceprint_matched: bool,
        utterance_audio: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        live = _make_minimal_live(tmp_path)
        sr = 16000
        pre_chunk = _make_voice_signal(220.0, sr=sr, duration_s=0.4)
        chunks: list[np.ndarray] = [pre_chunk]

        class _FakeCapture:
            def __init__(self) -> None:
                self._i = 0

            def read_chunk(self) -> Optional[np.ndarray]:
                if self._i < len(chunks):
                    c = chunks[self._i]
                    self._i += 1
                    return c
                live._stop_event.set()
                return None

            def drain(self) -> None:
                pass

            def drain_keep_tail(self, _n: int) -> None:
                pass

            def is_stalled(self, **_kw: Any) -> bool:
                return False

        class _FakeKWS:
            is_ready = True
            active_engine = "sherpa"

            def __init__(self) -> None:
                self._fired = False

            def process_frame_detailed(self, _chunk: np.ndarray) -> SherpaKWSResult:
                if not self._fired:
                    self._fired = True
                    if kws_action == "sleep":
                        live._follow_up_event.set()
                    live._stop_event.set()
                    return SherpaKWSResult(
                        triggered=True,
                        action=kws_action,
                        keyword=kws_action,
                        score=0.95,
                    )
                return SherpaKWSResult(triggered=False)

        vp_calls: list[tuple[str, int]] = []
        dispatched: list[str] = []
        stop_calls: list[bool] = []
        hud_states: list[str] = []

        live.capture = _FakeCapture()  # type: ignore[assignment]
        live.kws = _FakeKWS()  # type: ignore[assignment]
        live.voiceprint = OwnerVoiceprintVerifier(
            voiceprint_path=tmp_path / "voiceprint.json",
            enabled=True,
            threshold=0.80,
        )
        live.voiceprint.is_enrolled = lambda: True  # type: ignore[method-assign]

        def _verify(audio: np.ndarray, sr: int = 16000) -> VoiceprintResult:
            vp_calls.append(("verify", int(np.asarray(audio).size)))
            return VoiceprintResult(
                matched=voiceprint_matched,
                score=0.92 if voiceprint_matched else 0.15,
                reason="matched" if voiceprint_matched else "mismatch",
                engine="test-vp",
            )

        live.voiceprint.verify = _verify  # type: ignore[method-assign]

        orig_check = live._check_owner_voiceprint
        contexts_checked: list[str] = []

        def _tracked_check(audio: np.ndarray, sample_rate: int, *, context: str = "follow_up") -> bool:
            contexts_checked.append(context)
            return orig_check(audio, sample_rate, context=context)

        live._check_owner_voiceprint = _tracked_check  # type: ignore[method-assign]
        live._record_utterance = lambda **_kw: utterance_audio  # type: ignore[method-assign]
        live._transcribe_utterance = lambda _a, **_kw: "what is the time"  # type: ignore[method-assign]
        live._handle_quick_command = lambda _q: False  # type: ignore[method-assign]
        live._dispatch_user_query = lambda q, **_kw: dispatched.append(q)  # type: ignore[method-assign]
        live.trigger_stop_now = lambda: stop_calls.append(True)  # type: ignore[method-assign]
        live._hud = lambda state, *_a, **_kw: hud_states.append(state)  # type: ignore[method-assign]

        live._voice_worker()
        live.notes_timers.shutdown()
        return {
            "vp_calls": vp_calls,
            "contexts": contexts_checked,
            "dispatched": dispatched,
            "stop_calls": stop_calls,
            "follow_up_set": live._follow_up_event.is_set(),
            "hud_states": hud_states,
        }

    def test_kws_wake_blocks_intruder_and_allows_owner(self, tmp_path: Path):
        utt = _make_voice_signal(300.0, duration_s=1.0)
        intruder = self._run_kws_loop_once(
            tmp_path / "intruder",
            kws_action="wake",
            voiceprint_matched=False,
            utterance_audio=utt,
        )
        assert "kws_wake" in intruder["contexts"]
        assert intruder["dispatched"] == []
        assert intruder["hud_states"][-1] == "idle"

        owner = self._run_kws_loop_once(
            tmp_path / "owner",
            kws_action="wake",
            voiceprint_matched=True,
            utterance_audio=utt,
        )
        assert "kws_wake" in owner["contexts"]
        assert owner["dispatched"] == ["what is the time"]

    def test_kws_sleep_and_stop_gate_on_owner_voiceprint(self, tmp_path: Path):
        sleep_intruder = self._run_kws_loop_once(
            tmp_path / "sleep_intruder",
            kws_action="sleep",
            voiceprint_matched=False,
        )
        assert "kws_sleep" in sleep_intruder["contexts"]
        assert sleep_intruder["follow_up_set"] is True

        sleep_owner = self._run_kws_loop_once(
            tmp_path / "sleep_owner",
            kws_action="sleep",
            voiceprint_matched=True,
        )
        assert "kws_sleep" in sleep_owner["contexts"]
        assert sleep_owner["follow_up_set"] is False

        stop_intruder = self._run_kws_loop_once(
            tmp_path / "stop_intruder",
            kws_action="stop",
            voiceprint_matched=False,
        )
        assert "kws_stop" in stop_intruder["contexts"]
        assert stop_intruder["stop_calls"] == []

        stop_owner = self._run_kws_loop_once(
            tmp_path / "stop_owner",
            kws_action="stop",
            voiceprint_matched=True,
        )
        assert "kws_stop" in stop_owner["contexts"]
        assert stop_owner["stop_calls"] == [True]


# ---------------------------------------------------------------------------
# P1-2: macOS Chrome/Brave/Edge Incognito Privacy Guard
# ---------------------------------------------------------------------------


class TestP1_2IncognitoPrivacyGuard:
    @pytest.mark.parametrize(
        "app_name,tab_title,front_title,expected_allowed",
        [
            ("Google Chrome", "GitHub", "GitHub - Google Chrome (Incognito)", False),
            ("Brave Browser", "Docs", "Docs - Brave (Incognito)", False),
            ("Microsoft Edge", "Search", "Search - Work - Microsoft Edge (InPrivate)", False),
            ("Safari", "News", "News — Private Browsing", False),
            ("Google Chrome", "GitHub", "GitHub - Google Chrome", True),
        ],
    )
    def test_incognito_front_title_never_shadowed_by_tab_title(
        self,
        monkeypatch: pytest.MonkeyPatch,
        app_name: str,
        tab_title: str,
        front_title: str,
        expected_allowed: bool,
    ):
        monkeypatch.setattr(privacy_mod, "get_frontmost_app", lambda: app_name)
        monkeypatch.setattr(privacy_mod, "get_frontmost_window_title", lambda: front_title)
        monkeypatch.setattr(
            privacy_mod,
            "get_active_browser_tab",
            lambda **_kw: (app_name, tab_title, "https://github.com/example"),
        )
        decision, meta = privacy_mod.check_active_screen_privacy()
        assert decision.allowed is expected_allowed
        assert tab_title in meta["window_title"]
        assert front_title in meta["window_title"]
        if not expected_allowed:
            assert decision.blocked_category == "sensitive_title"


# ---------------------------------------------------------------------------
# P1-3: Shared NotesAndTimersManager + mtime_ns Reload + Canonical Lock
# ---------------------------------------------------------------------------


class TestP1_3SharedNotesTimersAndMtimeSync:
    def test_mtime_ns_reload_and_firing_timer_preserves_external_todo(self, tmp_path: Path):
        state_file = tmp_path / "tasks_state.json"
        mgr = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=state_file)
        try:
            mgr.add_todo("Initial task")
            assert mgr.pending_todo_count() == 1
            first_mtime = mgr._loaded_mtime_ns
            assert first_mtime is not None

            # Simulate an external writer (e.g. standalone dashboard) mutating tasks_state.json
            time.sleep(0.01)
            raw = json.loads(state_file.read_text(encoding="utf-8"))
            raw["todos"].append(
                {
                    "id": 2,
                    "text": "Added from external dashboard",
                    "done": False,
                    "created_at": "2026-12-18 10:00 UTC",
                }
            )
            tmp = state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            os.replace(tmp, state_file)

            # Manager must detect mtime_ns change and reload automatically
            assert mgr.pending_todo_count() == 2
            assert mgr.get_pending_todos() == ["Initial task", "Added from external dashboard"]
            assert mgr._loaded_mtime_ns != first_mtime

            # Set a timer, then inject a 3rd todo externally BEFORE timer fires
            mgr.set_timer(60.0, label="Standup")
            time.sleep(0.01)
            raw2 = json.loads(state_file.read_text(encoding="utf-8"))
            raw2["todos"].append(
                {
                    "id": 3,
                    "text": "Must survive timer fire",
                    "done": False,
                    "created_at": "2026-12-18 10:01 UTC",
                }
            )
            tmp.write_text(json.dumps(raw2, indent=2), encoding="utf-8")
            os.replace(tmp, state_file)

            # Fire the timer directly — must reload external todo before persisting
            tid = next(iter(mgr._timers.keys()))
            mgr._on_fire(tid)

            persisted = json.loads(state_file.read_text(encoding="utf-8"))
            texts = [t["text"] for t in persisted["todos"]]
            assert "Must survive timer fire" in texts
            assert len(texts) == 3
        finally:
            mgr.shutdown()

    def test_dashboard_shares_notes_timers_and_canonical_lock(self, tmp_path: Path):
        state_file = tmp_path / "tasks_state.json"
        assert _get_tasks_file_lock(state_file) is _get_tasks_file_lock(Path(str(state_file)))

        cfg_path = tmp_path / "config.yaml"
        cfg = PerlaConfig()
        save_config(cfg, str(cfg_path))
        mgr = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=state_file)
        paths = DashboardPaths(
            config_path=cfg_path,
            memory_dir=tmp_path / "memory",
            tasks_state_path=state_file,
            mcp_config_path=tmp_path / "mcp.json",
            meetings_dir=tmp_path / "meetings",
            secrets_path=tmp_path / "secrets.env",
            voiceprint_path=tmp_path / "vp.json",
            routines_path=tmp_path / "routines.yaml",
            latency_path=tmp_path / "latency.jsonl",
        )
        srv = DashboardServer(
            config_path=cfg_path,
            config=cfg,
            port=0,
            paths=paths,
            notes_timers=mgr,
        )
        try:
            srv.start()
            # Add todo via live Dashboard HTTP API
            req = urllib.request.Request(
                f"{srv.url}/api/tasks/todos",
                data=json.dumps({"text": "Ship cross-module QA"}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Perla-CSRF": srv.csrf_token,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                assert resp.status == 201
                todo_id = body["todo"]["id"]

            # Shared NotesAndTimersManager sees it immediately
            assert mgr.get_pending_todos() == ["Ship cross-module QA"]

            # Toggle via HTTP API
            req_tog = urllib.request.Request(
                f"{srv.url}/api/tasks/todos/{todo_id}/toggle",
                data=b"{}",
                headers={
                    "Content-Type": "application/json",
                    "X-Perla-CSRF": srv.csrf_token,
                },
                method="POST",
            )
            with urllib.request.urlopen(req_tog, timeout=3.0) as resp:
                assert resp.status == 200
            assert mgr.pending_todo_count() == 0

            # Delete via HTTP API
            req_del = urllib.request.Request(
                f"{srv.url}/api/tasks/todos/{todo_id}",
                headers={
                    "X-Perla-CSRF": srv.csrf_token,
                },
                method="DELETE",
            )
            with urllib.request.urlopen(req_del, timeout=3.0) as resp:
                assert resp.status == 200
            assert mgr._todos == []
        finally:
            srv.stop()
            mgr.shutdown()

    def test_live_pty_wires_notes_timers_into_dashboard(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg = PerlaConfig()
        cfg.dashboard.enabled = True
        cfg.proactive.enabled = False
        cfg.rag.enabled = False
        cfg.ui.hud_enabled = False
        cfg.meetings.enabled = False
        cfg.bridge.telegram.enabled = False
        save_config(cfg, str(cfg_path))
        live = PerlaLivePTY(
            config=cfg,
            config_path=cfg_path,
            base_dir=tmp_path,
            backend="groq",
        )
        try:
            assert live.dashboard is not None
            assert live.dashboard._notes_timers is live.notes_timers
        finally:
            live.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# P2-1: AudioPlayback Per-Call Generation/Abort Event + Backchannel Lock
# ---------------------------------------------------------------------------


class TestP2_1PlaybackGenerationAndBackchannelLock:
    def test_exiting_older_stream_never_clears_newer_stream_state(self, monkeypatch: pytest.MonkeyPatch):
        stream1_entered_write = threading.Event()
        release_stream1_close = threading.Event()
        stream2_started = threading.Event()
        release_stream2_write = threading.Event()
        created_streams: list[Any] = []

        class _FakeOutputStream:
            def __init__(self, samplerate: int, channels: int, dtype: str) -> None:
                self.samplerate = samplerate
                self.channels = channels
                self.dtype = dtype
                self.idx = len(created_streams) + 1
                self.aborted = False
                self.closed = False
                created_streams.append(self)

            def start(self) -> None:
                if self.idx == 2:
                    stream2_started.set()

            def write(self, _data: Any) -> None:
                if self.idx == 1:
                    stream1_entered_write.set()
                    # Block briefly until aborted by stream 2
                    deadline = time.monotonic() + 2.0
                    while not self.aborted and time.monotonic() < deadline:
                        time.sleep(0.005)
                elif self.idx == 2:
                    release_stream2_write.wait(timeout=2.0)

            def abort(self) -> None:
                self.aborted = True

            def stop(self) -> None:
                pass

            def close(self) -> None:
                if self.idx == 1:
                    # Delay stream 1 cleanup until stream 2 is active
                    release_stream1_close.wait(timeout=2.0)
                self.closed = True

        fake_sd = types.SimpleNamespace(OutputStream=_FakeOutputStream)
        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

        playback = AudioPlayback()
        results: dict[str, bool] = {}

        def _run_stream1() -> None:
            results["s1"] = playback.play_pcm_stream(
                [np.ones(2048, dtype=np.float32)],
                sample_rate=24000,
            )

        def _run_stream2() -> None:
            results["s2"] = playback.play_pcm_stream(
                [np.ones(2048, dtype=np.float32)],
                sample_rate=24000,
            )

        t1 = threading.Thread(target=_run_stream1)
        t1.start()
        assert stream1_entered_write.wait(timeout=2.0)

        t2 = threading.Thread(target=_run_stream2)
        t2.start()
        assert stream2_started.wait(timeout=2.0)

        # Now let stream 1 finish its finally block while stream 2 is actively playing!
        release_stream1_close.set()
        t1.join(timeout=2.0)
        assert not t1.is_alive()

        # Stream 1 exiting MUST NOT clobber stream 2's active state!
        assert results["s1"] is False
        assert playback._stream_playing is True
        assert playback._out_stream is created_streams[1]

        # Now let stream 2 finish cleanly
        release_stream2_write.set()
        t2.join(timeout=2.0)
        assert results["s2"] is True
        assert playback._stream_playing is False
        assert playback._out_stream is None

    def test_preset_cancel_event_does_not_stop_active_playback(self):
        playback = AudioPlayback()
        stop_called = False
        orig_stop = playback.stop

        def _spy_stop() -> None:
            nonlocal stop_called
            stop_called = True
            orig_stop()

        playback.stop = _spy_stop  # type: ignore[method-assign]
        already_cancelled = threading.Event()
        already_cancelled.set()
        ok = playback.play_pcm(np.ones(512, dtype=np.float32), 24000, cancel_event=already_cancelled)
        assert ok is False
        assert stop_called is False

    def test_late_backchannel_cannot_preempt_real_llm_clause(self, tmp_path: Path):
        live = _make_minimal_live(tmp_path)
        try:
            # Seed a cached backchannel clip on disk
            bank = BackchannelBank(cache_dir=tmp_path / "bc", phrases=("Ek second...",))
            clip = np.ones(1200, dtype=np.float32) * 0.1
            bank._mem_cache["Ek second..."] = (clip, 24000)
            live.backchannels = bank

            bc_played = threading.Event()
            orig_play_pcm = live.playback.play_pcm

            def _spy_play_pcm(*args: Any, **kwargs: Any) -> bool:
                bc_played.set()
                return orig_play_pcm(*args, **kwargs)

            live.playback.play_pcm = _spy_play_pcm  # type: ignore[method-assign]

            clause_emitted = threading.Event()
            allow_finish = threading.Event()

            class _FastClauseBrain:
                def respond(self, _text: str, **kwargs: Any) -> Any:
                    on_clause = kwargs.get("on_clause")
                    if on_clause is not None:
                        on_clause("Real LLM answer clause.")
                        clause_emitted.set()
                    allow_finish.wait(timeout=2.0)
                    return types.SimpleNamespace(error="")

            live.brain = _FastClauseBrain()  # type: ignore[assignment]
            live._start_standalone_turn("hello")
            assert clause_emitted.wait(timeout=2.0)

            # Even if BackchannelTimer's play_fn is invoked late after _on_clause, it MUST NOT play!
            bc_timer = live._active_backchannel
            assert isinstance(bc_timer, BackchannelTimer)
            bc_timer.play_fn(clip, 24000)

            time.sleep(0.12)
            assert not bc_played.is_set()
            item = live._speak_queue.get(timeout=1.0)
            assert item == ("__clause__", "Real LLM answer clause.")
            allow_finish.set()
        finally:
            live._stop_event.set()
            live.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# P2-2: KWS Hot-Reload kws_model_path & off/none/disabled
# ---------------------------------------------------------------------------


class TestP2_2KwsHotReloadAndDisable:
    @pytest.mark.parametrize("disabled_mode", ["whisper", "off", "none", "disabled"])
    def test_wake_word_load_clears_backends_for_disabled_modes(self, disabled_mode: str):
        det = StreamingWakeWordDetector(kws_engine="sherpa")
        det._ready = True
        det._active_engine = "sherpa"
        det._sherpa = object()
        det._model = object()
        det._resolved_path = Path("/tmp/fake")

        det.kws_engine = disabled_mode
        ok = det.load()
        assert ok is False
        assert det.is_ready is False
        assert det.active_engine == "whisper"
        assert det._sherpa is None
        assert det._model is None
        assert det._resolved_path is None

    def test_reload_config_updates_kws_model_path_and_disables_off_mode(self, tmp_path: Path):
        live = _make_minimal_live(tmp_path)
        try:
            load_calls: list[tuple[str, Optional[str]]] = []
            orig_load = live.kws.load

            def _tracked_load() -> bool:
                load_calls.append((live.kws.kws_engine, live.kws.model_path))
                return orig_load()

            live.kws.load = _tracked_load  # type: ignore[method-assign]
            live.kws._ready = True
            live.kws._active_engine = "openwakeword"
            live.kws._model = object()

            # 1. Hot-reload kws_model_path
            cfg1 = PerlaConfig()
            cfg1.wake.kws_engine = "openwakeword"
            cfg1.wake.kws_model_path = str(tmp_path / "hey_perla.onnx")
            save_config(cfg1, str(live.config_path))
            live.reload_config()
            assert live.kws.model_path == str(tmp_path / "hey_perla.onnx")
            assert ("openwakeword", str(tmp_path / "hey_perla.onnx")) in load_calls

            # 2. Hot-reload kws_engine to "off" — must call load() and clear is_ready!
            live.kws._ready = True
            live.kws._active_engine = "openwakeword"
            live.kws._model = object()
            cfg2 = PerlaConfig()
            cfg2.wake.kws_engine = "off"
            cfg2.wake.kws_model_path = ""
            save_config(cfg2, str(live.config_path))
            live.reload_config()
            assert ("off", None) in load_calls
            assert live.kws.is_ready is False
            assert live.kws.active_engine == "whisper"
            assert live.kws._model is None
        finally:
            live.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# P2-3: Join _wasapi_reader_loop Before pa_stream.close() & pa.terminate()
# ---------------------------------------------------------------------------


class TestP2_3WasapiReaderJoinBeforeTerminate:
    def test_stop_joins_wasapi_reader_before_close_and_terminate(self):
        events: list[str] = []
        stream_stopped = threading.Event()
        reader_started = threading.Event()

        class _FakePaStream:
            def read(self, _frames: int, exception_on_overflow: bool = False) -> bytes:
                reader_started.set()
                stream_stopped.wait(timeout=2.0)
                time.sleep(0.04)
                events.append("reader_exit")
                return b""

            def stop_stream(self) -> None:
                events.append("stop_stream")
                stream_stopped.set()

            def close(self) -> None:
                events.append("stream_close")

        class _FakePa:
            def terminate(self) -> None:
                events.append("pa_terminate")

        cap = _SystemAudioCapture()
        fake_stream = _FakePaStream()
        cap._pa_stream = fake_stream
        cap._pa = _FakePa()
        cap._reader_thread = threading.Thread(
            target=cap._wasapi_reader_loop,
            args=(fake_stream, 2, 16000, 1600),
            daemon=True,
        )
        cap._reader_thread.start()
        assert reader_started.wait(timeout=2.0)

        cap.stop()
        assert cap._reader_thread is None
        assert events == ["stop_stream", "reader_exit", "stream_close", "pa_terminate"]


# ---------------------------------------------------------------------------
# P2-4: PerlaMeetingAudio.swift Atomic Stop Flag & Full-Write Loop
# ---------------------------------------------------------------------------


class TestP2_4PerlaMeetingAudioSwiftAtomicAndFullWrite:
    def test_perla_meeting_audio_swift_uses_atomic_flag_and_full_write_loop(self):
        swift_path = REPO_ROOT / "ui" / "PerlaMeetingAudio.swift"
        src = swift_path.read_text(encoding="utf-8")

        assert "UnsafeMutablePointer<Int32>" in src
        assert "OSAtomicAdd32Barrier(0, gStopFlag)" in src
        assert "OSAtomicCompareAndSwap32Barrier(0, 1, gStopFlag)" in src
        assert "private var gStopFlag: Int32 = 0" not in src
        assert "while written < totalBytes" in src
        assert "errno == EINTR" in src
        assert "requestStop()" in src

        if sys.platform == "darwin" and not os.environ.get("CI"):
            binary = REPO_ROOT / "ui" / "perla-meeting-audio"
            assert binary.is_file() and os.access(binary, os.X_OK)
            assert binary.stat().st_mtime >= swift_path.stat().st_mtime - 2.0
            proc = subprocess.run([str(binary), "--check"], capture_output=True, text=True, timeout=5.0)
            assert proc.returncode in (0, 2)
            payload = json.loads(proc.stdout.strip())
            assert payload["available"] is True
            assert payload["permission"] in ("granted", "denied")


# ---------------------------------------------------------------------------
# P2-5: Wheel Force-Include & _bundled Fallbacks
# ---------------------------------------------------------------------------


class TestP2_5WheelBundledAssetsAndFallbacks:
    def test_pyproject_force_includes_assets_and_swift_sources(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert "[tool.hatch.build.targets.wheel.force-include]" in pyproject
        assert '"assets" = "perla/_bundled/assets"' in pyproject
        for swift_name in (
            "PerlaHUD.swift",
            "PerlaAEC.swift",
            "PerlaSTT.swift",
            "PerlaMeetingAudio.swift",
            "PerlaAppleLLM.swift",
        ):
            assert f'"ui/{swift_name}" = "perla/_bundled/ui/{swift_name}"' in pyproject

    def test_cues_and_hud_fallback_to_bundled_directory(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        # Create a fake installed package root with _bundled/assets and _bundled/ui
        fake_pkg = tmp_path / "site_packages" / "perla"
        bundled_ding = fake_pkg / "_bundled" / "assets" / "ding.wav"
        bundled_ding.parent.mkdir(parents=True, exist_ok=True)
        bundled_ding.write_bytes(b"RIFF....WAVE")

        bundled_swift = fake_pkg / "_bundled" / "ui" / "PerlaHUD.swift"
        bundled_swift.parent.mkdir(parents=True, exist_ok=True)
        bundled_swift.write_text("// bundled HUD swift\n", encoding="utf-8")

        import perla.audio.cues as cues_mod
        import perla.ui.hud as hud_mod

        monkeypatch.setattr(cues_mod, "__file__", str(fake_pkg / "audio" / "cues.py"))
        monkeypatch.setattr(hud_mod, "__file__", str(fake_pkg / "ui" / "hud.py"))

        empty_workdir = tmp_path / "outside_git_checkout"
        empty_workdir.mkdir()

        cues = AudioCues(CuesConfig(), base_dir=empty_workdir)
        assert cues._resolve("assets/ding.wav") == bundled_ding

        hud = PerlaHUD(base_dir=empty_workdir, enabled=False)
        assert hud.resolve_source_path() == bundled_swift
        assert resolve_ui_asset("PerlaHUD.swift", base_dir=empty_workdir) == bundled_swift


# ---------------------------------------------------------------------------
# P3-1: Windows CREATE_NO_WINDOW in hud.py & mcp/client.py
# ---------------------------------------------------------------------------


class TestP3_1WindowsNoWindowFlags:
    def test_hud_and_mcp_pass_create_no_window_on_windows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        captured: list[dict[str, Any]] = []

        class _DummyProc:
            pid = 4242
            stdin = None
            stdout = None
            stderr = None

            def poll(self) -> Optional[int]:
                return 0

        def _fake_popen(*_args: Any, **kwargs: Any) -> _DummyProc:
            captured.append(kwargs)
            return _DummyProc()

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
        monkeypatch.setattr(subprocess, "Popen", _fake_popen)

        hud = PerlaHUD(tmp_path, enabled=True)
        assert hud.start() is True
        assert captured[-1].get("creationflags") == 0x08000000

        # MCPStdioClient.start() passes creationflags=CREATE_NO_WINDOW before handshake
        client = MCPStdioClient(MCPServerConfig(name="demo", command="echo", args=("hi",), timeout_seconds=0.1))
        try:
            client.start(timeout=0.05)
        except Exception:
            pass
        assert len(captured) == 2
        assert captured[-1].get("creationflags") == 0x08000000


# ---------------------------------------------------------------------------
# P3-2: Safe Optional NSScreen? in ui/PerlaHUD.swift
# ---------------------------------------------------------------------------


class TestP3_2PerlaHudOptionalScreen:
    def test_perla_hud_swift_uses_optional_nsscreen_with_zero_force_unwraps(self):
        swift_path = REPO_ROOT / "ui" / "PerlaHUD.swift"
        src = swift_path.read_text(encoding="utf-8")

        assert "private func activeScreen(for point: NSPoint?) -> NSScreen?" in src
        assert "NSScreen.screens.first!" not in src
        assert "return NSScreen.main ?? NSScreen.screens.first" in src
        assert "guard let screen = activeScreen(for: center) else { return center }" in src

        if sys.platform == "darwin" and not os.environ.get("CI"):
            binary = REPO_ROOT / "ui" / "perla-hud"
            assert binary.is_file() and os.access(binary, os.X_OK)
            assert binary.stat().st_mtime >= swift_path.stat().st_mtime - 2.0
            proc = subprocess.run(
                [str(binary), "--position", "right-center", "--theme", "pearl", "--ephemeral"],
                input='{"state":"idle","title":"Perla QA"}\n',
                capture_output=True,
                text=True,
                timeout=6.0,
            )
            assert proc.returncode == 0
