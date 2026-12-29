"""Cross-platform unit tests for Perla Study Sync V3.

Covers:
1. Frame-accurate lock-free sample-index playback markers (`perla/audio/playback.py`).
2. `MentorStore` `"visual_tour"` channel and `lesson_checkpoints` CRUD (`perla/mentor/store.py`).
3. Dual-coding anti-redundancy (`format_concise_visual_cue`) & `GuidedBeat`/`GuidedStep` V3 schema.
4. MLX-safe post-synthesis idle-window `AudioPrefetchCache` (zero TTS lock overlap, 0ms hits, prompt cancel).
5. Sub-step `GuidedBeat` choreography (both hardware `_TurnAudioStream` marker path and fallback path).
6. Unified `MentorStore` + `MentorVaultSync` + `handoff_file` telemetry.
7. Adaptive Pacing & Cognitive Friction Index (CFI) + prerequisite Elo detour detection.
8. In-process Bidirectional Doubt Mode (`doubt_pause` / `doubt_resume`), `challenge_mode="predict"`
   occlusion reveal, `feynman_check` pill mode, and `anchor_tracker` `tab_switched` auto-pause.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import pytest

from perla.audio.playback import (
    AudioPlayback,
    _CallbackStreamState,
    _make_audio_callback,
)
from perla.mentor.store import VALID_REVIEW_CHANNELS, MentorStore
from perla.ui.anchor_tracker import SelfHealingAnchorTracker, StepAnchor
from perla.ui.guided_tour import (
    AudioPrefetchCache,
    GuidedBeat,
    GuidedStep,
    GuidedTeachingRunner,
    format_concise_visual_cue,
    normalize_guided_steps,
    resolve_step_coordinates,
)
from perla.ui.pointer import _sanitize_annotations

# ---------------------------------------------------------------------------
# Shared test doubles
# ---------------------------------------------------------------------------


class _FakeCallbackStop(Exception):
    pass


class _FakeTimeInfo:
    def __init__(self, current_time: float, dac_time: float) -> None:
        self.currentTime = current_time
        self.outputBufferDacTime = dac_time


class _SimCallbackOutputStream:
    """Simulated PortAudio callback-driven OutputStream running callback on its own audio thread."""

    def __init__(
        self,
        *,
        samplerate: int = 24000,
        channels: int = 1,
        dtype: str = "float32",
        callback: Any = None,
        blocksize: int = 256,
    ) -> None:
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.callback = callback
        self.blocksize = blocksize
        self.active = False
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.callback_thread_ids: list[int] = []

    def start(self) -> None:
        self.active = True

        def _drive() -> None:
            buf = np.zeros((self.blocksize, self.channels), dtype=np.float32)
            while not self._stop_ev.is_set():
                self.callback_thread_ids.append(threading.get_ident())
                try:
                    self.callback(buf, self.blocksize, _FakeTimeInfo(1.0, 1.04), None)
                except _FakeCallbackStop:
                    self.active = False
                    return
                time.sleep(0.002)
            self.active = False

        self._thread = threading.Thread(target=_drive, name="fake-portaudio-cb", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.active = False

    def abort(self) -> None:
        self.stop()

    def close(self) -> None:
        self.stop()


class _V3MockPointer:
    """Interactive V3 pointer mock recording points, pill updates, and live annotations."""

    def __init__(self) -> None:
        self.point_calls: list[dict[str, Any]] = []
        self.update_calls: list[dict[str, Any]] = []
        self.annotation_calls: list[list[dict[str, Any]]] = []
        self.hide_count: int = 0
        self._cb: Optional[Any] = None

    def set_event_callback(self, cb: Any) -> None:
        self._cb = cb

    def emit(self, payload: dict[str, Any]) -> None:
        if self._cb is not None:
            self._cb(payload)

    def point(self, x: float, y: float, **kwargs: Any) -> bool:
        self.point_calls.append({"x": x, "y": y, **kwargs})
        return True

    def update_pill(self, **kwargs: Any) -> bool:
        self.update_calls.append(dict(kwargs))
        return True

    def update_annotations(self, annotations: list[dict[str, Any]]) -> bool:
        self.annotation_calls.append([dict(a) for a in annotations])
        return True

    def hide(self) -> bool:
        self.hide_count += 1
        return True

    def stop(self) -> None:
        pass


class _StrictLockTTS:
    """TTS engine mock that asserts ZERO concurrent synthesis overlap (MLX Metal GPU invariant)."""

    def __init__(
        self,
        *,
        chunk_delay_s: float = 0.01,
        chunks_per_call: int = 3,
        chunk_samples: int = 512,
    ) -> None:
        self._in_use_lock = threading.Lock()
        self.overlap_detected = False
        self.calls: list[str] = []
        self.completed_calls: list[str] = []
        self.cancelled_calls: list[str] = []
        self.chunk_delay_s = chunk_delay_s
        self.chunks_per_call = chunks_per_call
        self.chunk_samples = chunk_samples
        self.on_call_started: Optional[Any] = None

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[tuple[np.ndarray, int]]:
        acquired = self._in_use_lock.acquire(blocking=False)
        if not acquired:
            self.overlap_detected = True
            self._in_use_lock.acquire()
        try:
            self.calls.append(text)
            if self.on_call_started is not None:
                self.on_call_started(text)
            for idx in range(self.chunks_per_call):
                if cancel_event is not None and cancel_event.is_set():
                    self.cancelled_calls.append(text)
                    return
                if self.chunk_delay_s > 0:
                    if cancel_event is not None:
                        if cancel_event.wait(self.chunk_delay_s):
                            self.cancelled_calls.append(text)
                            return
                    else:
                        time.sleep(self.chunk_delay_s)
                tone = np.full(self.chunk_samples, 0.15 + 0.02 * idx, dtype=np.float32)
                yield tone, 24000
            self.completed_calls.append(text)
        finally:
            self._in_use_lock.release()


class _SimpleStreamPlayback:
    """Mock playback supporting `play_pcm_stream` with configurable play duration & hooks."""

    def __init__(
        self,
        *,
        play_delay_s: float = 0.0,
        on_play_start: Optional[Any] = None,
    ) -> None:
        self.play_delay_s = play_delay_s
        self.on_play_start = on_play_start
        self.play_count = 0
        self.stop_count = 0
        self.played_sample_counts: list[int] = []

    def play_pcm_stream(
        self,
        chunk_iter: Any,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        idx = self.play_count
        self.play_count += 1
        total_samples = 0
        for item in chunk_iter:
            if cancel_event is not None and cancel_event.is_set():
                return False
            arr = item[0] if isinstance(item, tuple) else item
            total_samples += int(np.asarray(arr).size)
        self.played_sample_counts.append(total_samples)
        if self.on_play_start is not None:
            self.on_play_start(idx)
        if self.play_delay_s > 0:
            if cancel_event is not None:
                if cancel_event.wait(self.play_delay_s):
                    return False
            else:
                time.sleep(self.play_delay_s)
        return not (cancel_event is not None and cancel_event.is_set())

    def stop(self) -> None:
        self.stop_count += 1


# ---------------------------------------------------------------------------
# 1. Audio Playback Sample-Index Markers (Real-Time Audio Safe)
# ---------------------------------------------------------------------------


class TestAudioHardwareBeatSyncMarkers:
    def test_callback_state_markers_fire_off_audio_thread_and_isolate_exceptions(self) -> None:
        state = _CallbackStreamState(max_samples=24000, sample_rate=24000)
        audio_cb = _make_audio_callback(state, lambda: False, _FakeCallbackStop)

        callback_tid = threading.get_ident()
        fired_events: list[tuple[str, int, int]] = []
        done_m2 = threading.Event()

        def marker_1_raises() -> None:
            fired_events.append(("m1", threading.get_ident(), state.samples_emitted))
            raise RuntimeError("marker callback exploded!")

        def marker_2_ok() -> None:
            fired_events.append(("m2", threading.get_ident(), state.samples_emitted))
            done_m2.set()

        # m1 at 512 samples (no pre-shift); m2 at 1280 samples with 10ms (240 samples) pre-shift -> target 1040
        t1 = state.add_marker(512, marker_1_raises, pre_shift_ms=0.0)
        t2 = state.add_marker(1280, marker_2_ok, pre_shift_ms=10.0)
        assert t1 == 512
        assert t2 == 1040

        pcm = np.full(2048, 0.25, dtype=np.float32)
        with state.cond:
            state.buf.append(pcm)
            state.buf_samples += pcm.size
            state.samples_pushed += pcm.size

        out = np.zeros((256, 1), dtype=np.float32)
        # Emit 1 block (256 samples): neither marker should have fired
        audio_cb(out, 256, _FakeTimeInfo(10.0, 10.05), None)
        assert state.samples_emitted == 256
        assert state.dac_latency_samples == 1200  # 0.05s * 24000
        time.sleep(0.02)
        assert fired_events == []

        # Emit block 2 (512 samples): m1 fires off callback thread
        audio_cb(out, 256, _FakeTimeInfo(10.01, 10.06), None)
        assert state.samples_emitted == 512

        # Emit blocks 3..5 (768, 1024, 1280 samples): m2 fires once samples_emitted >= 1040
        audio_cb(out, 256, _FakeTimeInfo(10.02, 10.07), None)
        audio_cb(out, 256, _FakeTimeInfo(10.03, 10.08), None)
        audio_cb(out, 256, _FakeTimeInfo(10.04, 10.09), None)

        assert done_m2.wait(timeout=1.0), "Second marker must still fire after first raised!"
        state.close_markers(drain=True)

        assert [name for name, _, _ in fired_events] == ["m1", "m2"]
        # CRITICAL REAL-TIME SAFETY: neither callback executed on the audio callback thread!
        assert all(tid != callback_tid for _, tid, _ in fired_events)
        assert fired_events[0][2] >= 512
        assert fired_events[1][2] >= 1040

        # DAC latency clamping check (huge value clamped to sample_rate)
        audio_cb(out, 256, _FakeTimeInfo(1.0, 99.0), None)
        assert state.dac_latency_samples == 24000

    def test_turn_audio_stream_feed_clause_markers_and_samples_pushed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_sd = types.ModuleType("sounddevice")
        fake_sd.OutputStream = _SimCallbackOutputStream  # type: ignore[attr-defined]
        fake_sd.CallbackStop = _FakeCallbackStop  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

        pb = AudioPlayback()
        turn = pb.begin_turn_stream(sample_rate=24000)
        assert turn is not None

        reached: list[tuple[str, int, str]] = []
        c1 = np.full(2400, 0.2, dtype=np.float32)
        c2 = np.full(2400, 0.2, dtype=np.float32)

        assert turn.feed_clause(
            [(c1, 24000)],
            on_playback_reach=lambda: reached.append(("beat_0", turn.samples_emitted, threading.current_thread().name)),
            marker_pre_shift_ms=0.0,
            trim_silence=False,
            normalize=False,
            edge_fade_ms=0.0,
        )
        assert turn.samples_pushed >= 2400

        assert turn.feed_clause(
            [(c2, 24000)],
            pause_ms=100,
            on_playback_reach=lambda: reached.append(("beat_1", turn.samples_emitted, threading.current_thread().name)),
            marker_pre_shift_ms=20.0,
            trim_silence=False,
            normalize=False,
            edge_fade_ms=0.0,
        )
        assert turn.finish() is True

        assert [r[0] for r in reached] == ["beat_0", "beat_1"]
        assert reached[1][1] > reached[0][1]
        assert all(name == "perla-playback-markers" for _, _, name in reached)
        assert turn.dac_latency_samples >= 0


# ---------------------------------------------------------------------------
# 2. MentorStore "visual_tour" Channel & Lesson Checkpoints CRUD
# ---------------------------------------------------------------------------


class TestMentorStoreV3Extensions:
    def test_visual_tour_channel_and_lesson_checkpoints_crud(self, tmp_path: Path) -> None:
        assert "visual_tour" in VALID_REVIEW_CHANNELS
        store = MentorStore(db_path=tmp_path / "mentor.db", auto_seed=True)

        # Record a review on visual_tour channel
        cards = store.list_cards()
        assert cards
        res = store.record_review(cards[0]["id"], 3, channel="visual_tour", hints_used=1)
        assert res["rating"] == 3

        # Save two checkpoints (one incomplete, one complete)
        cp1 = store.save_lesson_checkpoint(
            "screener_roe_101",
            topic="ROE vs ROCE",
            app_name="Google Chrome",
            url="https://www.screener.in/company/TCS/",
            steps_json='[{"id":"s1"}]',
            step_index=2,
            beat_index=1,
            explain_depth=1,
            cognitive_load_score=0.42,
            completed=False,
        )
        assert cp1["lesson_id"] == "screener_roe_101"
        assert cp1["step_index"] == 2
        assert cp1["beat_index"] == 1
        assert cp1["completed"] is False

        time.sleep(0.01)
        cp2 = store.save_lesson_checkpoint(
            "async_cancel_201",
            topic="Async Cancellation",
            app_name="Cursor",
            url="",
            steps_json='[{"id":"a1"}]',
            step_index=4,
            beat_index=0,
            explain_depth=0,
            cognitive_load_score=0.10,
            completed=True,
        )
        assert cp2["completed"] is True

        # get_lesson_checkpoint
        fetched = store.get_lesson_checkpoint("screener_roe_101")
        assert fetched is not None
        assert fetched["topic"] == "ROE vs ROCE"
        assert fetched["cognitive_load_score"] == pytest.approx(0.42, abs=1e-4)

        # get_latest_lesson_checkpoint
        latest_inc = store.get_latest_lesson_checkpoint(incomplete_only=True)
        assert latest_inc is not None
        assert latest_inc["lesson_id"] == "screener_roe_101"

        latest_any = store.get_latest_lesson_checkpoint(incomplete_only=False)
        assert latest_any is not None
        assert latest_any["lesson_id"] == "async_cancel_201"

        # list_lesson_checkpoints ordered by updated_at DESC
        listed = store.list_lesson_checkpoints(limit=5)
        assert [c["lesson_id"] for c in listed] == ["async_cancel_201", "screener_roe_101"]

        # Upsert updates existing checkpoint in place
        updated = store.save_lesson_checkpoint(
            "screener_roe_101",
            topic="ROE vs ROCE",
            step_index=3,
            beat_index=2,
            explain_depth=2,
            cognitive_load_score=0.72,
            completed=False,
        )
        assert updated["step_index"] == 3
        assert updated["beat_index"] == 2
        assert len(store.list_lesson_checkpoints()) == 2

        # clear_lesson_checkpoint
        assert store.clear_lesson_checkpoint("screener_roe_101") is True
        assert store.clear_lesson_checkpoint("screener_roe_101") is False
        assert store.get_lesson_checkpoint("screener_roe_101") is None


# ---------------------------------------------------------------------------
# 3. Dual-Coding Anti-Redundancy & V3 Schema
# ---------------------------------------------------------------------------


class TestDualCodingAndV3Schema:
    def test_format_concise_visual_cue(self) -> None:
        # Concise label stays untouched
        assert format_concise_visual_cue("ROCE 63% · Capital Efficiency", "Long spoken text...") == (
            "ROCE 63% · Capital Efficiency"
        )
        # Omitted label extracts tight visual cue <= max_chars
        long_speech = (
            "ROCE ka matlab hota hai Return on Capital Employed jo batata hai company "
            "equity aur debt dono milake kitna efficient profit generate kar rahi hai."
        )
        cue = format_concise_visual_cue("", long_speech, max_chars=70)
        assert 10 < len(cue) <= 70
        # Overly verbose label (>110 chars copying speech) gets condensed
        verbose_label = long_speech[:130]
        cue2 = format_concise_visual_cue(verbose_label, long_speech, max_chars=80)
        assert len(cue2) <= 80

    def test_v3_step_and_beat_normalization(self) -> None:
        steps = normalize_guided_steps(
            [
                {
                    "x": 300,
                    "y": 200,
                    "label": "ROCE & ROE",
                    "concept_id": "fin.roce_vs_roe",
                    "pillar": "Finance",
                    "memory_trick": "ROCE = Equity + Debt; ROE = Only Equity",
                    "challenge_mode": "predict",
                    "box": [220, 80],
                    "beats": [
                        {"speech": "Dekho ROCE 63% hai", "x": 310, "y": 210, "label": "ROCE 63%", "glide": 0.3},
                        {"speech": "Aur ROE 51.8% hai", "x": 450, "y": 210, "label": "ROE 51.8%", "pause_after_ms": 80},
                    ],
                    "feynman_check": {
                        "prompt": "ROCE aur ROE ka farq batao",
                        "duration_s": 25,
                        "expected_points": ["Debt included in ROCE", "Leverage effect"],
                    },
                }
            ]
        )
        assert len(steps) == 1
        s = steps[0]
        assert len(s.beats) == 2
        assert isinstance(s.beats[0], GuidedBeat)
        assert s.beats[0].label == "ROCE 63%"
        assert s.beats[1].pause_after_ms == 80
        assert s.concept_id == "fin.roce_vs_roe"
        assert s.challenge_mode == "predict"
        assert s.feynman_check is not None
        assert s.feynman_check["duration_s"] == 25.0


# ---------------------------------------------------------------------------
# 4. MLX-Safe Post-Synthesis Idle-Window Speculative Prefetch
# ---------------------------------------------------------------------------


class TestAudioPrefetchCacheMLXSafety:
    def test_prefetch_triggers_only_after_foreground_serves_0ms_hits_and_cancels_on_miss(self) -> None:
        pointer = _V3MockPointer()
        tts = _StrictLockTTS(chunk_delay_s=0.008, chunks_per_call=2, chunk_samples=256)

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                # Give idle-window prefetcher ~120ms while Step 0 audio "plays" so Explain[0] & Step 1 cache!
                threading.Timer(0.14, lambda: pointer.emit({"action": "explain", "step_index": 0})).start()
            elif play_idx == 1:
                # After Explain plays from cache, click Next to Step 1 (also served from cache!)
                threading.Timer(0.05, lambda: pointer.emit({"action": "next", "step_index": 0})).start()
            elif play_idx == 2:
                # Step 1 finished from cache -> finish tour
                threading.Timer(0.03, lambda: pointer.emit({"action": "next", "step_index": 1})).start()

        pb = _SimpleStreamPlayback(play_delay_s=0.18, on_play_start=on_play_start)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="manual",
            enable_prefetch=True,
            prefetch_idle_delay_s=0.0,
        )
        try:
            res = runner.run_steps(
                [
                    GuidedStep(
                        x=100,
                        y=100,
                        id="s0",
                        label="Step 0",
                        speech="Step zero intro",
                        explain_layers=["Step zero deep layer one"],
                        glide=0.05,
                        pause_after=0.05,
                    ),
                    GuidedStep(
                        x=200,
                        y=200,
                        id="s1",
                        label="Step 1",
                        speech="Step one intro",
                        glide=0.05,
                        pause_after=0.05,
                    ),
                ]
            )
        finally:
            runner.close()

        assert res.completed is True
        # CRITICAL MLX INVARIANT: zero concurrent synthesis overlap!
        assert tts.overlap_detected is False
        assert runner._prefetch_cache is not None
        # Both Explain[0] and Step 1 were prefetched in idle window and served with 0ms synthesis hits!
        assert runner._prefetch_cache.hits >= 2
        # Each text synthesized AT MOST once (never re-synthesized on cache hit!)
        assert tts.calls.count("Step zero deep layer one") == 1
        assert tts.calls.count("Step one intro") == 1

    def test_prefetch_cancels_promptly_on_cache_miss_and_respects_lru_4_slots(self) -> None:
        started_bg = threading.Event()
        tts = _StrictLockTTS(chunk_delay_s=0.04, chunks_per_call=8, chunk_samples=256)
        tts.on_call_started = lambda _t: started_bg.set()
        cache = AudioPrefetchCache(tts, max_slots=4, idle_delay_s=0.0)
        try:
            # Verify 4-slot LRU eviction
            for i in range(5):
                cache.put((f"s{i}", "speech", 0), np.ones(64, dtype=np.float32), 24000)
            assert len(cache) == 4
            assert cache.get(("s0", "speech", 0)) is None  # evicted
            assert cache.get(("s1", "speech", 0)) is not None  # hit

            # Start slow background prefetch and immediately preempt on foreground miss
            cache.mark_foreground_synthesis_done([(("slow", "explain", 1), "Long slow explanation")])
            assert started_bg.wait(timeout=1.0)
            t0 = time.monotonic()
            cache.mark_foreground_start(timeout=1.0)
            elapsed = time.monotonic() - t0
            assert cache.prefetch_cancel.is_set()
            assert not cache.is_synthesizing
            assert elapsed < 0.5
            assert "Long slow explanation" in tts.cancelled_calls
            assert tts.overlap_detected is False
        finally:
            cache.close()

    def test_prefetch_disabled_automatically_without_tts(self) -> None:
        runner = GuidedTeachingRunner(pointer=_V3MockPointer(), tts_engine=None, playback=None, enable_prefetch=True)
        assert runner._prefetch_cache is None


# ---------------------------------------------------------------------------
# 5. GuidedBeat Sub-Step Choreography (Hardware Marker Path + Fallback Path)
# ---------------------------------------------------------------------------


class TestGuidedBeatChoreography:
    def test_beat_choreography_fallback_fires_per_beat_glides_annotations_and_highlights(self) -> None:
        pointer = _V3MockPointer()
        tts = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        pb = _SimpleStreamPlayback(play_delay_s=0.0)

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            enable_prefetch=False,
        )
        res = runner.run_steps(
            [
                GuidedStep(
                    x=100,
                    y=100,
                    id="ratios",
                    label="Profitability",
                    glide=0.05,
                    pause_after=0.02,
                    beats=[
                        GuidedBeat(
                            speech="ROCE 63 percent hai",
                            x=120,
                            y=220,
                            box=(140, 50),
                            label="ROCE 63%",
                            annotations=[{"type": "badge_pin", "num": 1, "x": 120, "y": 220}],
                            glide=0.05,
                            pause_after_ms=10,
                        ),
                        GuidedBeat(
                            speech="Aur ROE 51.8 percent hai",
                            x=320,
                            y=220,
                            box=(140, 50),
                            label="ROE 51.8%",
                            annotations=[{"type": "connector", "from": [120, 220], "to": [320, 220]}],
                            glide=0.05,
                            pause_after_ms=10,
                        ),
                    ],
                )
            ]
        )
        assert res.completed is True
        assert tts.calls == ["ROCE 63 percent hai", "Aur ROE 51.8 percent hai"]
        # Both beat coordinates glided to
        coords = [(p["x"], p["y"]) for p in pointer.point_calls]
        assert (120.0, 220.0) in coords
        assert (320.0, 220.0) in coords
        # Per-beat annotations emitted
        ann_types = [[a["type"] for a in call] for call in pointer.annotation_calls]
        assert ["badge_pin"] in ann_types
        assert ["connector"] in ann_types
        # Per-beat pill highlight_phrase updated
        phrases = [u.get("highlight_phrase") for u in pointer.update_calls if "highlight_phrase" in u]
        assert "ROCE 63%" in phrases and "ROE 51.8%" in phrases

    def test_beat_choreography_hardware_turn_stream_markers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_sd = types.ModuleType("sounddevice")
        fake_sd.OutputStream = _SimCallbackOutputStream  # type: ignore[attr-defined]
        fake_sd.CallbackStop = _FakeCallbackStop  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

        pointer = _V3MockPointer()
        tts = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=2, chunk_samples=1024)
        pb = AudioPlayback()

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            enable_prefetch=False,
        )
        res = runner.run_steps(
            [
                GuidedStep(
                    x=100,
                    y=100,
                    id="hw_beats",
                    label="Hardware Synced",
                    glide=0.05,
                    pause_after=0.02,
                    beats=[
                        GuidedBeat(speech="Beat zero hardware", x=110, y=150, label="Beat 0", glide=0.1, pause_after_ms=40),
                        GuidedBeat(speech="Beat one hardware", x=410, y=150, label="Beat 1", glide=0.1, pause_after_ms=40),
                    ],
                )
            ]
        )
        assert res.completed is True
        coords = [(p["x"], p["y"]) for p in pointer.point_calls]
        assert (110.0, 150.0) in coords
        assert (410.0, 150.0) in coords


# ---------------------------------------------------------------------------
# 6. Unified MentorStore Telemetry, VaultSync & Handoff Recap
# ---------------------------------------------------------------------------


class TestUnifiedMentorTelemetryAndHandoff:
    def test_quiz_explain_depth_checkpoint_vault_sync_and_handoff_recap(self, tmp_path: Path) -> None:
        store = MentorStore(db_path=tmp_path / "mentor.db", auto_seed=True)
        handoff_path = tmp_path / "mentor_session_handoff.md"
        vault_sync_calls: list[bool] = []

        class _MockVaultSync:
            def sync_all(self) -> None:
                vault_sync_calls.append(True)

        pointer = _V3MockPointer()
        tts = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                # Step 0: Explain depth 1 -> Explain depth 2 (logs weak point!) -> wrong quiz answer (logs weak point + FSRS review!)
                def _step0_actions() -> None:
                    pointer.emit({"action": "explain", "step_index": 0})
                    time.sleep(0.03)
                    pointer.emit({"action": "explain", "step_index": 0})
                    time.sleep(0.03)
                    pointer.emit({"action": "quiz_answer", "step_index": 0, "choice_index": 0})

                threading.Timer(0.01, _step0_actions).start()
            elif play_idx == 4:
                # Step 1: Correct quiz answer
                threading.Timer(
                    0.01,
                    lambda: pointer.emit({"action": "quiz_answer", "step_index": 1, "choice_index": 1}),
                ).start()

        pb = _SimpleStreamPlayback(play_delay_s=0.0, on_play_start=on_play_start)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            lesson_id="mvcc_visual_01",
            lesson_topic="Postgres MVCC & Isolation",
            lesson_url="https://postgres.example/mvcc",
            lesson_app_name="Chrome",
            mentor_store=store,
            mentor_vault_sync=_MockVaultSync(),
            handoff_file=handoff_path,
            enable_prefetch=False,
        )

        res = runner.run_steps(
            [
                GuidedStep(
                    x=100,
                    y=100,
                    id="mvcc_step",
                    label="MVCC Snapshots",
                    speech="MVCC keeps row versions",
                    concept_id="db.mvcc_isolation",
                    memory_trick="Readers never block writers in MVCC",
                    explain_layers=["Layer 1 tuple xmin/xmax", "Layer 2 vacuum freeze wraparound"],
                    glide=0.05,
                    pause_after=0.03,
                    check_question={
                        "question": "Do readers block writers in Postgres MVCC?",
                        "options": ["Yes always", "No, snapshot isolation"],
                        "correct_index": 1,
                        "feedback_correct": "Correct!",
                        "feedback_wrong": "Readers read snapshots without blocking writers.",
                    },
                ),
                GuidedStep(
                    x=200,
                    y=200,
                    id="new_concept_step",
                    label="Custom Ratio",
                    speech="Brand new concept test",
                    concept_id="fin.custom_new_metric",
                    memory_trick="Always check cash conversion",
                    glide=0.05,
                    pause_after=0.03,
                    check_question={
                        "question": "Is cash flow important?",
                        "options": ["No", "Yes"],
                        "correct_index": 1,
                        "feedback_correct": "Spot on!",
                        "feedback_wrong": "Cash is king.",
                    },
                ),
            ]
        )
        assert res.completed is True
        # Vault sync invoked once on completion
        assert vault_sync_calls == [True]

        # Lesson checkpoint persisted and marked completed
        ckpt = store.get_lesson_checkpoint("mvcc_visual_01")
        assert ckpt is not None
        assert ckpt["completed"] is True
        assert ckpt["topic"] == "Postgres MVCC & Isolation"
        assert ckpt["url"] == "https://postgres.example/mvcc"

        # Weak points logged for BOTH explain_depth >= 2 AND wrong quiz answer!
        wps = store.list_weak_points(limit=20)
        patterns = [w["pattern"] for w in wps]
        assert any("deep explanation" in p.lower() for p in patterns)
        assert any("quiz miss" in p.lower() for p in patterns)

        # Auto-created concept/card for brand-new concept_id without crashing
        assert store.get_concept("fin.custom_new_metric") is not None

        # Handoff 5-line markdown recap written with Yaad Rakhne Ka Trick + Weak Points
        text = handoff_path.read_text(encoding="utf-8")
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        assert len(lines) == 5
        assert "Postgres MVCC & Isolation" in text
        assert "Yaad Rakhne Ka Trick" in text
        assert "Readers never block writers in MVCC" in text
        assert "Weak Points" in text


# ---------------------------------------------------------------------------
# 7. Adaptive Pacing & Cognitive Friction Index (CFI) + Prereq Elo Detour
# ---------------------------------------------------------------------------


class TestAdaptiveCFIPacing:
    def test_cfi_formula_high_cfi_slow_analogy_prereq_detour_and_senior_flow(self, tmp_path: Path) -> None:
        store = MentorStore(db_path=tmp_path / "mentor.db", auto_seed=True)
        # Find a concept with a prerequisite edge and drop that prereq's Elo below 950
        concepts = store.list_concepts()
        child_cid = ""
        prereq_cid = ""
        for c in concepts:
            prereqs = store.get_prerequisites(c["id"])
            if prereqs:
                child_cid = c["id"]
                prereq_cid = prereqs[0]["id"]
                break
        assert child_cid and prereq_cid

        # Drop prereq Elo to 820 (< 950)
        with store._connect() as conn:
            conn.execute("UPDATE concepts SET elo_mastery = 820.0 WHERE id = ?", (prereq_cid,))
            conn.commit()

        runner = GuidedTeachingRunner(
            pointer=_V3MockPointer(),
            mentor_store=store,
            interactive=True,
            enable_prefetch=False,
        )
        # Exact weighted formula check
        runner.steps_seen = 2
        runner.explain_clicks = 2   # rate 1.0 -> 0.35
        runner.prev_rewinds = 1     # rate 0.5 -> 0.125
        runner.quiz_wrong_or_doubts = 2  # rate 1.0 -> 0.25
        runner.manual_pauses = 1    # rate 0.5 -> 0.075
        cfi = runner.compute_cognitive_friction_index()
        assert cfi == pytest.approx(0.35 + 0.125 + 0.25 + 0.075, abs=1e-4)  # 0.80

        step = GuidedStep(x=100, y=100, concept_id=child_cid, pause_after=1.0)
        eff_high = runner.get_effective_pause_after(1.0, step)
        assert eff_high == pytest.approx(2.5, abs=1e-3)
        assert runner.adaptive_mode == "slow_analogy"
        assert runner.prereq_detour_hint is not None
        assert runner.prereq_detour_hint["concept_id"] == prereq_cid
        assert runner.prereq_detour_hint["elo_mastery"] < 950.0

        # Senior flow state (CFI <= 0.15 after >= 2 steps with 0 wrong)
        runner2 = GuidedTeachingRunner(pointer=_V3MockPointer(), interactive=True, enable_prefetch=False)
        runner2.steps_seen = 3
        runner2.explain_clicks = 0
        runner2.prev_rewinds = 0
        runner2.quiz_wrong_or_doubts = 0
        runner2.manual_pauses = 0
        assert runner2.compute_cognitive_friction_index() == 0.0
        assert runner2.get_effective_pause_after(1.2) == pytest.approx(0.8, abs=1e-3)
        assert runner2.get_effective_pause_after(0.7) == pytest.approx(0.5, abs=1e-3)
        assert runner2.adaptive_mode == "senior_flow"


# ---------------------------------------------------------------------------
# 8. Doubt Mode, Predict-Mode Occlusion, Feynman Check-In & Anchor Auto-Pause
# ---------------------------------------------------------------------------


class TestDoubtOcclusionFeynmanAndAnchorTracker:
    def test_doubt_pause_and_doubt_resume_mid_beat(self, tmp_path: Path) -> None:
        pointer = _V3MockPointer()
        ctx_file = tmp_path / "active_tour_context.json"
        tts = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        doubt_snapshot: dict[str, Any] = {}
        ctx_during_doubt: dict[str, Any] = {}

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                def _trigger_doubt_and_resume() -> None:
                    snap = runner.doubt_pause()
                    doubt_snapshot.update(snap)
                    ctx_during_doubt.update(json.loads(ctx_file.read_text(encoding="utf-8")))
                    time.sleep(0.05)
                    runner.doubt_resume(repeat_last_beat=True)

                threading.Timer(0.02, _trigger_doubt_and_resume).start()

        pb = _SimpleStreamPlayback(play_delay_s=0.12, on_play_start=on_play_start)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            lesson_topic="Debt & ROE",
            context_file=ctx_file,
            enable_prefetch=False,
        )

        res = runner.run_steps(
            [
                GuidedStep(
                    x=150,
                    y=250,
                    id="debt_step",
                    label="Debt Trap",
                    concept_id="fin.debt_trap",
                    glide=0.05,
                    pause_after=0.03,
                    beats=[
                        GuidedBeat(speech="Beat zero intro", x=150, y=250, label="Beat 0", glide=0.05, pause_after_ms=10),
                        GuidedBeat(speech="Beat one conclusion", x=300, y=250, label="Beat 1", glide=0.05, pause_after_ms=10),
                    ],
                )
            ]
        )
        assert res.completed is True
        assert doubt_snapshot["doubt_mode"] is True
        assert doubt_snapshot["beat_index"] == 0
        assert doubt_snapshot["concept_id"] == "fin.debt_trap"
        assert ctx_during_doubt["doubt_mode"] is True
        assert ctx_during_doubt["beat_index"] == 0
        assert ctx_during_doubt["beat_speech"] == "Beat zero intro"
        assert ctx_during_doubt["lesson_topic"] == "Debt & ROE"
        # Pointer switched to "doubt" style and then restored to "teach"
        styles_sent = [u.get("style") for u in pointer.update_calls if "style" in u]
        assert "doubt" in styles_sent
        assert "teach" in styles_sent
        # Beat 0 was repeated and Beat 1 completed after resume
        assert tts.calls.count("Beat zero intro") == 2
        assert "Beat one conclusion" in tts.calls

    def test_predict_challenge_occlusion_reveal_and_feynman_checkin(self, tmp_path: Path) -> None:
        store = MentorStore(db_path=tmp_path / "mentor.db", auto_seed=True)
        pointer = _V3MockPointer()
        tts = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        feynman_captured: list[dict[str, Any]] = []

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                # Answer predict quiz correctly (choice 1)
                threading.Timer(
                    0.02,
                    lambda: pointer.emit({"action": "quiz_answer", "step_index": 0, "choice_index": 1}),
                ).start()

        def on_feynman(idx: int, step: GuidedStep, cfg: dict[str, Any]) -> dict[str, Any]:
            feynman_captured.append({"idx": idx, "step_id": step.id, "prompt": cfg["prompt"]})
            return {
                "rating": 4,
                "transcript": "Higher debt inflates ROE while ROCE stays lower.",
                "feedback_speech": "Zabardast Feynman explanation!",
            }

        pb = _SimpleStreamPlayback(play_delay_s=0.0, on_play_start=on_play_start)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            mentor_store=store,
            on_feynman_capture=on_feynman,
            enable_prefetch=False,
        )

        res = runner.run_steps(
            [
                GuidedStep(
                    x=240,
                    y=180,
                    id="predict_step",
                    label="Predict ROE",
                    speech="Guess karo ROE kitna hoga!",
                    box=(180, 70),
                    concept_id="fin.predict_roe",
                    challenge_mode="predict",
                    glide=0.05,
                    pause_after=0.03,
                    check_question={
                        "question": "Is ROE > ROCE when debt is high?",
                        "options": ["No", "Yes"],
                        "correct_index": 1,
                        "feedback_correct": "Bilkul sahi!",
                        "feedback_wrong": "High leverage boosts ROE over ROCE.",
                    },
                    feynman_check={
                        "prompt": "25s mein samjhao leverage ka impact",
                        "duration_s": 25.0,
                        "expected_points": ["Leverage", "ROE vs ROCE"],
                    },
                )
            ]
        )
        assert res.completed is True

        # 1. Occlusion shown unrevealed first, then revealed + green_flag stamp after correct answer
        occ_before = [
            a
            for call in pointer.annotation_calls
            for a in call
            if a.get("type") == "occlusion" and a.get("revealed") is False
        ]
        occ_after = [
            a
            for call in pointer.annotation_calls
            for a in call
            if a.get("type") == "occlusion" and a.get("revealed") is True
        ]
        stamps = [
            a
            for call in pointer.annotation_calls
            for a in call
            if a.get("type") == "stamp" and a.get("kind") == "green_flag"
        ]
        assert len(occ_before) >= 1
        assert len(occ_after) >= 1
        assert len(stamps) >= 1

        # 2. Feynman check-in activated pill mode, invoked callback, spoke feedback, and restored pill
        assert len(feynman_captured) == 1
        feyn_on = [u for u in pointer.update_calls if u.get("feynman_mode") is True]
        feyn_off = [u for u in pointer.update_calls if u.get("feynman_mode") is False]
        assert len(feyn_on) >= 1
        assert feyn_on[0]["feynman_remaining_s"] == 25.0
        assert len(feyn_off) >= 1
        assert "Zabardast Feynman explanation!" in tts.calls

    def test_anchor_tracker_tab_switched_auto_pauses_cleanly(self) -> None:
        @dataclass
        class _AnchorResult:
            x: float
            y: float
            box: Optional[tuple[float, float]]
            status: str
            tab_mismatch_app: str = ""
            tab_mismatch_url: str = ""

        class _SwitchingTracker:
            def resolve(
                self,
                anchor: Any,
                fallback_x: float,
                fallback_y: float,
                fallback_box: Any,
            ) -> _AnchorResult:
                _ = anchor
                return _AnchorResult(
                    x=fallback_x,
                    y=fallback_y,
                    box=fallback_box,
                    status="tab_switched",
                    tab_mismatch_app="WhatsApp",
                    tab_mismatch_url="https://web.whatsapp.com",
                )

        # 1. Interactive mode auto-pauses cleanly on tab_switched, then resumes when user clicks Resume!
        pointer = _V3MockPointer()
        tts = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        pb = _SimpleStreamPlayback(play_delay_s=0.0)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            anchor_tracker=_SwitchingTracker(),
            enable_prefetch=False,
        )
        threading.Timer(0.06, lambda: pointer.emit({"action": "resume", "step_index": 0})).start()
        res = runner.run_steps(
            [GuidedStep(x=100, y=100, id="s0", label="Screener", speech="Resumed narration", glide=0.05, pause_after=0.02)]
        )
        assert res.completed is True
        assert pointer.point_calls[0]["paused"] is True
        assert "tab_switched" in pointer.point_calls[0]["label"]
        assert "Resumed narration" in tts.calls

        # 2. Non-interactive mode halts cleanly with reason="tab_switched"
        runner_ni = GuidedTeachingRunner(
            pointer=_V3MockPointer(),
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=False,
            anchor_tracker=_SwitchingTracker(),
            enable_prefetch=False,
        )
        res_ni = runner_ni.run_steps([GuidedStep(x=100, y=100, label="Screener", speech="Should pause")])
        assert res_ni.completed is False
        assert res_ni.reason == "tab_switched"
        assert res_ni.interrupted_at == 0


# ---------------------------------------------------------------------------
# 9. Cross-Layer Non-Mocked Integration Tests (Skeptic QA Regressions)
# ---------------------------------------------------------------------------


class TestCrossLayerV3Integration:
    def test_real_self_healing_anchor_tracker_dom_and_tab_switch_integration(self) -> None:
        # 1. StepAnchor instance & V3 dict (NO wid/rel_x/rel_y) survive GuidedStep normalization
        anchor_obj = StepAnchor(
            app="Google Chrome",
            tab_url="https://www.screener.in/company/TCS/",
            dom_selector="#top-ratios .roe",
            scroll_y_at_capture=120.0,
            anchor_text="ROE 51.8%",
        )
        step_from_obj = GuidedStep(x=100, y=100, box=(120, 40), anchor=anchor_obj)  # type: ignore[arg-type]
        assert step_from_obj.anchor is not None
        assert step_from_obj.anchor["dom_selector"] == "#top-ratios .roe"
        assert step_from_obj.anchor["tab_url"] == "https://www.screener.in/company/TCS/"
        assert step_from_obj.anchor["scroll_y_at_capture"] == 120.0
        # resolve_step_coordinates must NOT crash when wid/rel_x/rel_y are absent
        assert resolve_step_coordinates(step_from_obj, lambda _wid: (0.0, 0.0, 1440.0, 900.0)) == (
            100,
            100,
            (120.0, 40.0),
        )

        # 2. Wire REAL SelfHealingAnchorTracker (no mocking resolve!) into GuidedTeachingRunner
        active_url = {"url": "https://www.screener.in/company/TCS/"}
        dom_queries: list[tuple[str, str]] = []

        def fake_dom_query(app: str, selector: str, auto_scroll: bool) -> dict[str, Any]:
            _ = auto_scroll
            dom_queries.append((app, selector))
            return {
                "found": True,
                "left": 200.0,
                "top": 300.0,
                "width": 160.0,
                "height": 44.0,
                "innerWidth": 1200.0,
                "innerHeight": 800.0,
                "outerWidth": 1200.0,
                "outerHeight": 880.0,
                "screenX": 50.0,
                "screenY": 40.0,
                "scrolledIntoView": False,
            }

        real_tracker = SelfHealingAnchorTracker(
            active_app_fn=lambda: "Google Chrome",
            browser_tab_fn=lambda _app: ("Google Chrome", "TCS", active_url["url"]),
            dom_query_fn=fake_dom_query,
        )

        pointer = _V3MockPointer()
        tts = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        pb = _SimpleStreamPlayback(play_delay_s=0.0)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            anchor_tracker=real_tracker,
            enable_prefetch=False,
        )

        res = runner.run_steps(
            [
                GuidedStep(
                    x=10,
                    y=10,
                    id="dom_step",
                    label="ROE Metric",
                    speech="DOM anchored ROE",
                    anchor=anchor_obj.to_dict(),
                    glide=0.05,
                    pause_after=0.02,
                )
            ]
        )
        assert res.completed is True
        assert dom_queries == [("Google Chrome", "#top-ratios .roe")]
        # Verify pointer glided to the DOM-resolved screen coords (NOT static fallback 10, 10!)
        # screenX(50) + left(200) + width/2(80) = 330; screenY(40) + chrome_bar(80) + top(300) + height/2(22) = 442
        assert pointer.point_calls[0]["x"] == pytest.approx(330.0, abs=1.0)
        assert pointer.point_calls[0]["y"] == pytest.approx(442.0, abs=1.0)
        assert pointer.point_calls[0]["box"] == [160.0, 44.0]

        # 3. Real tab_switched guard via real SelfHealingAnchorTracker
        active_url["url"] = "https://web.whatsapp.com/"
        runner_sw = GuidedTeachingRunner(
            pointer=_V3MockPointer(),
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=False,
            anchor_tracker=real_tracker,
            enable_prefetch=False,
        )
        res_sw = runner_sw.run_steps(
            [GuidedStep(x=10, y=10, speech="Should pause", anchor=anchor_obj.to_dict())]
        )
        assert res_sw.completed is False
        assert res_sw.reason == "tab_switched"

    def test_mlx_single_thread_safety_when_cache_key_is_none(self) -> None:
        bg_started = threading.Event()
        tts = _StrictLockTTS(chunk_delay_s=0.03, chunks_per_call=8, chunk_samples=256)
        tts.on_call_started = lambda txt: bg_started.set() if txt == "BG prefetch" else None
        pb = _SimpleStreamPlayback(play_delay_s=0.0)
        runner = GuidedTeachingRunner(
            pointer=_V3MockPointer(),
            tts_engine=tts,
            playback=pb,
            interactive=True,
            enable_prefetch=True,
            prefetch_idle_delay_s=0.0,
        )
        try:
            assert runner._prefetch_cache is not None
            runner._prefetch_cache.mark_foreground_synthesis_done([(("bg", "explain", 1), "BG prefetch")])
            assert bg_started.wait(timeout=1.0)

            # Call _dispatch_tts_playback with cache_key=None (like Feynman feedback or doubt_resume)
            ok = runner._dispatch_tts_playback(
                "Unkeyed foreground speech",
                step_cancel=threading.Event(),
                cache_key=None,
            )
            assert ok is True
            assert tts.overlap_detected is False
            assert "BG prefetch" in tts.cancelled_calls
            assert not runner._prefetch_cache._foreground_active.is_set()
        finally:
            runner.close()

    def test_prefetch_worker_stops_without_close_and_respawns_cleanly(self) -> None:
        tts = _StrictLockTTS(chunk_delay_s=0.005, chunks_per_call=2, chunk_samples=128)
        pb = _SimpleStreamPlayback(play_delay_s=0.05)
        runner = GuidedTeachingRunner(
            pointer=_V3MockPointer(),
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            enable_prefetch=True,
            prefetch_idle_delay_s=0.0,
        )
        steps = [
            GuidedStep(
                x=100,
                y=100,
                id="s0",
                speech="Run step zero",
                explain_layers=["Deep zero"],
                glide=0.05,
                pause_after=0.03,
            ),
            GuidedStep(x=200, y=200, id="s1", speech="Run step one", glide=0.05, pause_after=0.02),
        ]

        # Run 1 (intentionally do NOT call runner.close())
        res1 = runner.run_steps(steps)
        assert res1.completed is True
        assert runner._prefetch_cache is not None
        assert runner._prefetch_cache._worker is None
        leaked_1 = [t for t in threading.enumerate() if t.name == "perla-audio-prefetch" and t.is_alive()]
        assert leaked_1 == []

        # Run 2 on same runner: worker must respawn cleanly and stop cleanly again!
        runner._prefetch_cache.clear()
        res2 = runner.run_steps(steps)
        assert res2.completed is True
        assert runner._prefetch_cache._worker is None
        leaked_2 = [t for t in threading.enumerate() if t.name == "perla-audio-prefetch" and t.is_alive()]
        assert leaked_2 == []

    def test_predict_annotations_pass_pointer_sanitizer_and_doubt_preserves_annotations(self) -> None:
        pointer = _V3MockPointer()
        tts = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        doubt_flag_during: list[bool] = []

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                def _doubt_then_answer() -> None:
                    runner.doubt_pause()
                    doubt_flag_during.append(runner.is_in_doubt)
                    time.sleep(0.03)
                    runner.doubt_resume(repeat_last_beat=False)
                    time.sleep(0.03)
                    pointer.emit({"action": "quiz_answer", "step_index": 0, "choice_index": 1})

                threading.Timer(0.015, _doubt_then_answer).start()

        pb = _SimpleStreamPlayback(play_delay_s=0.08, on_play_start=on_play_start)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            enable_prefetch=False,
        )
        assert runner.is_in_doubt is False

        res = runner.run_steps(
            [
                GuidedStep(
                    x=240,
                    y=180,
                    id="pred_san",
                    label="Predict ROE",
                    speech="Predict ROE now",
                    box=(180, 70),
                    challenge_mode="predict",
                    glide=0.05,
                    pause_after=0.03,
                    beats=[
                        GuidedBeat(
                            speech="Beat with pin",
                            x=240,
                            y=180,
                            box=(180, 70),
                            label="ROE Pin",
                            annotations=[{"type": "badge_pin", "x": 240, "y": 180, "number": 1, "text": "ROE"}],
                            glide=0.05,
                            pause_after_ms=10,
                        )
                    ],
                    check_question={
                        "question": "Is ROE > 20%?",
                        "options": ["No", "Yes"],
                        "correct_index": 1,
                        "feedback_correct": "Correct!",
                        "feedback_wrong": "Try again.",
                    },
                )
            ]
        )
        assert res.completed is True
        assert doubt_flag_during == [True]
        assert runner.is_in_doubt is False

        # Verify emitted occlusion + stamp annotations survive real `pointer._sanitize_annotations`!
        all_emitted = [ann for call in pointer.annotation_calls for ann in call]
        sanitized = _sanitize_annotations(all_emitted)
        occ_san = [a for a in sanitized if a["type"] == "occlusion"]
        stamp_san = [a for a in sanitized if a["type"] == "stamp"]
        assert any(a["prompt"] == "Predict?" and a["revealed"] is False for a in occ_san)
        assert any(a["prompt"] == "Predict?" and a["revealed"] is True for a in occ_san)
        assert any(a["kind"] == "green_flag" and a["text"] == "GREEN FLAG" for a in stamp_san)

        # Verify active annotations were preserved through `point()` during beat, doubt_pause & doubt_resume
        doubt_points = [p for p in pointer.point_calls if p.get("style") == "doubt"]
        assert doubt_points and doubt_points[0].get("annotations")
        beat_points = [p for p in pointer.point_calls if p.get("label") == "ROE Pin"]
        assert beat_points and beat_points[0].get("annotations")


# ---------------------------------------------------------------------------
# 10. Hands-On Co-Pilot Step Loop & Stale Annotation Carry-Over Fix
# ---------------------------------------------------------------------------


class TestHandsOnCoPilotAndStaleAnnotations:
    def test_stale_annotations_cleared_explicitly_between_steps(self) -> None:
        pointer = _V3MockPointer()
        tts = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        pb = _SimpleStreamPlayback(play_delay_s=0.0)

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            enable_prefetch=False,
        )

        step0_anns = [
            {"type": "connector", "from": [180, 220], "to": [360, 220], "label": "Compare"},
            {"type": "stamp", "kind": "green_flag", "x": 360, "y": 220, "text": "ROCE 40%"},
        ]
        res = runner.run_steps(
            [
                GuidedStep(
                    x=200,
                    y=220,
                    id="step_with_anns",
                    label="ROCE Highlight",
                    speech="Dekho ROCE 40 percent hai.",
                    annotations=step0_anns,
                    glide=0.05,
                    pause_after=0.02,
                ),
                GuidedStep(
                    x=480,
                    y=340,
                    id="step_clean",
                    label="Next Clean Step",
                    speech="Ab agla section dekhte hain.",
                    annotations=[],
                    glide=0.05,
                    pause_after=0.02,
                ),
            ]
        )
        assert res.completed is True
        assert len(pointer.point_calls) == 2

        # Step 0 received its connector + stamp annotations
        assert len(pointer.point_calls[0]["annotations"]) == 2
        assert [a["type"] for a in pointer.point_calls[0]["annotations"]] == ["connector", "stamp"]

        # Step 1 MUST explicitly send annotations=[] on point() AND clear via update_annotations([])
        assert "annotations" in pointer.point_calls[1]
        assert pointer.point_calls[1]["annotations"] == []
        assert pointer.annotation_calls[-1] == []

    def test_wait_for_screen_change_auto_advances_on_url_change_and_pixel_delta(self) -> None:
        # Part A: URL change + expected_url_contains guard on Step 1
        pointer_a = _V3MockPointer()
        tts_a = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        pb_a = _SimpleStreamPlayback(play_delay_s=0.0)

        frame_base = np.zeros((90, 160, 3), dtype=np.uint8)
        screen_state_a: dict[str, Any] = {
            "url": "https://www.screener.in/screens/59/magic-formula/",
            "thumb": frame_base,
        }
        step1_started_at: list[float] = []

        def trigger_url_change_later() -> None:
            time.sleep(0.08)
            screen_state_a["url"] = "https://www.screener.in/company/NATIONALUM/"

        runner_a = GuidedTeachingRunner(
            pointer=pointer_a,
            tts_engine=tts_a,
            playback=pb_a,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            enable_prefetch=False,
            screen_state_fn=lambda: dict(screen_state_a),
            screen_change_poll_s=0.015,
            screen_change_settle_s=0.04,
            screen_change_timeout_s=5.0,
            on_step_start=lambda idx, _s: step1_started_at.append(time.monotonic()) if idx == 1 else None,
        )

        t0 = time.monotonic()
        t_change = threading.Thread(target=trigger_url_change_later, daemon=True)
        t_change.start()

        res_a = runner_a.run_steps(
            [
                GuidedStep(
                    x=220,
                    y=310,
                    id="click_stock",
                    label="Click NATIONALUM",
                    speech="NATIONALUM row pe click karo!",
                    wait_for_screen_change=True,
                    glide=0.05,
                    pause_after=0.01,
                ),
                GuidedStep(
                    x=400,
                    y=260,
                    id="company_overview",
                    label="Company Overview",
                    speech="Badhiya! Ab company page khul gaya.",
                    expected_url_contains="/company/",
                    glide=0.05,
                    pause_after=0.02,
                ),
            ]
        )
        t_change.join(timeout=1.0)

        assert res_a.completed is True
        assert res_a.completed_steps == 2
        assert len(step1_started_at) == 1
        # Must wait for both URL change (~0.08s) + settle (~0.04s) before advancing to Step 1
        assert (step1_started_at[0] - t0) >= 0.10
        assert any(
            "Tum yahan click karo!" in str(u.get("label") or "")
            and u.get("auto_advance_s") == 0.0
            and u.get("paused") is False
            for u in pointer_a.update_calls
        )

        # Part B: Same URL (in-page click like Profit & Loss tab), pixel delta >= 0.04
        pointer_b = _V3MockPointer()
        tts_b = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        pb_b = _SimpleStreamPlayback(play_delay_s=0.0)

        frame_changed = np.zeros((90, 160, 3), dtype=np.uint8)
        frame_changed[10:70, 20:140, :] = 240  # large visible UI change (>> 0.04 delta)
        screen_state_b: dict[str, Any] = {
            "url": "https://www.screener.in/company/NATIONALUM/",
            "thumb": frame_base,
        }

        def trigger_pixel_change_later() -> None:
            time.sleep(0.06)
            screen_state_b["thumb"] = frame_changed

        runner_b = GuidedTeachingRunner(
            pointer=pointer_b,
            tts_engine=tts_b,
            playback=pb_b,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            enable_prefetch=False,
            screen_state_fn=lambda: dict(screen_state_b),
            screen_change_poll_s=0.015,
            screen_change_settle_s=0.03,
            screen_change_threshold=0.04,
            screen_change_timeout_s=5.0,
        )

        t_px = threading.Thread(target=trigger_pixel_change_later, daemon=True)
        t_px.start()

        res_b = runner_b.run_steps(
            [
                GuidedStep(
                    x=300,
                    y=180,
                    id="click_pl",
                    label="Profit & Loss Tab",
                    speech="Profit and Loss tab click karo.",
                    wait_for_screen_change=True,
                    glide=0.05,
                    pause_after=0.01,
                ),
                GuidedStep(
                    x=350,
                    y=420,
                    id="pl_table",
                    label="Sales Growth",
                    speech="Ab Sales row dekho.",
                    glide=0.05,
                    pause_after=0.02,
                ),
            ]
        )
        t_px.join(timeout=1.0)

        assert res_b.completed is True
        assert res_b.completed_steps == 2
        assert tts_b.calls == ["Profit and Loss tab click karo.", "Ab Sales row dekho."]

    def test_wait_for_screen_change_allows_explain_next_and_stop_immediately(self) -> None:
        # Subcase A: Clicking Explain while waiting speaks deep layer, then Next advances immediately
        pointer = _V3MockPointer()
        tts = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        static_state = {"url": "https://www.screener.in/screens/59/magic-formula/", "thumb": None}

        def on_play_start(play_idx: int) -> None:
            if play_idx == 0:
                # While waiting for screen change, user clicks Explain!
                threading.Timer(
                    0.04,
                    lambda: pointer.emit({"action": "explain", "step_index": 0}),
                ).start()
            elif play_idx == 1:
                # After Explain finishes, user manually clicks Next ->!
                threading.Timer(
                    0.04,
                    lambda: pointer.emit({"action": "next", "step_index": 0}),
                ).start()

        pb = _SimpleStreamPlayback(play_delay_s=0.0, on_play_start=on_play_start)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            enable_prefetch=False,
            screen_state_fn=lambda: dict(static_state),
            screen_change_poll_s=0.25,
            screen_change_settle_s=0.2,
            screen_change_timeout_s=10.0,
        )

        t0 = time.monotonic()
        res = runner.run_steps(
            [
                GuidedStep(
                    x=200,
                    y=300,
                    id="s0",
                    label="Click Row",
                    speech="Row click karo.",
                    explain_layers=["Deep explain: Magic Formula ranks ROCE + Earnings Yield."],
                    wait_for_screen_change=True,
                    glide=0.05,
                    pause_after=0.02,
                ),
                GuidedStep(
                    x=300,
                    y=300,
                    id="s1",
                    label="Step 1",
                    speech="Step one reached via Next.",
                    glide=0.05,
                    pause_after=0.02,
                ),
            ]
        )
        elapsed = time.monotonic() - t0
        assert res.completed is True
        assert elapsed < 2.0
        assert tts.calls == [
            "Row click karo.",
            "Deep explain: Magic Formula ranks ROCE + Earnings Yield.",
            "Step one reached via Next.",
        ]

        # Subcase B: Clicking Stop while waiting exits immediately with reason="user_stopped"
        pointer_stop = _V3MockPointer()
        tts_stop = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        pb_stop = _SimpleStreamPlayback(
            play_delay_s=0.0,
            on_play_start=lambda idx: (
                threading.Timer(
                    0.04,
                    lambda: pointer_stop.emit({"action": "stop", "step_index": 0}),
                ).start()
                if idx == 0
                else None
            ),
        )
        runner_stop = GuidedTeachingRunner(
            pointer=pointer_stop,
            tts_engine=tts_stop,
            playback=pb_stop,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            enable_prefetch=False,
            screen_state_fn=lambda: dict(static_state),
            screen_change_poll_s=0.5,
            screen_change_timeout_s=10.0,
        )

        t1 = time.monotonic()
        res_stop = runner_stop.run_steps(
            [
                GuidedStep(
                    x=200,
                    y=300,
                    id="s0",
                    label="Click Row",
                    speech="Waiting then stop.",
                    wait_for_screen_change=True,
                    glide=0.05,
                    pause_after=0.02,
                ),
                GuidedStep(x=300, y=300, id="s1", label="Never", speech="Never", glide=0.05, pause_after=0.02),
            ]
        )
        assert res_stop.completed is False
        assert res_stop.reason == "user_stopped"
        assert res_stop.interrupted_at == 0
        assert (time.monotonic() - t1) < 1.5

    def test_require_anchor_match_retries_once_and_prompts_if_still_missing(self) -> None:
        @dataclass
        class _AnchorRes:
            x: float
            y: float
            box: Optional[tuple[float, float]]
            status: str

        # Subcase A: Attempt 1 returns "fallback" (page still loading), Attempt 2 returns live "ok"!
        attempts_a: list[int] = []

        class _FlakyThenFoundTracker:
            def resolve(
                self,
                anchor: Any,
                fallback_x: float,
                fallback_y: float,
                fallback_box: Any,
            ) -> _AnchorRes:
                _ = anchor
                attempts_a.append(1)
                if len(attempts_a) == 1:
                    return _AnchorRes(x=fallback_x, y=fallback_y, box=fallback_box, status="fallback")
                return _AnchorRes(x=420.0, y=510.0, box=(180.0, 36.0), status="ok")

        pointer_a = _V3MockPointer()
        tts_a = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        pb_a = _SimpleStreamPlayback(play_delay_s=0.0)

        runner_a = GuidedTeachingRunner(
            pointer=pointer_a,
            tts_engine=tts_a,
            playback=pb_a,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            anchor_tracker=_FlakyThenFoundTracker(),
            anchor_retry_delay_s=0.04,
            enable_prefetch=False,
        )

        res_a = runner_a.run_steps(
            [
                GuidedStep(
                    x=10,
                    y=10,
                    id="sales_row",
                    label="Sales + Row",
                    speech="Dekho Sales har saal grow hui hai.",
                    anchor={"anchor_text": "Sales +"},
                    require_anchor_match=True,
                    glide=0.05,
                    pause_after=0.02,
                )
            ]
        )
        assert res_a.completed is True
        assert len(attempts_a) == 2
        # Snapped cleanly onto live OCR coords (420, 510), NEVER pointed at stale fallback (10, 10)!
        assert len(pointer_a.point_calls) == 1
        assert pointer_a.point_calls[0]["x"] == 420.0
        assert pointer_a.point_calls[0]["y"] == 510.0
        assert pointer_a.point_calls[0]["box"] == [180.0, 36.0]

        # Subcase B: Both attempts return "fallback" -> prompts user on pill instead of bogus highlight!
        attempts_b: list[int] = []

        class _AlwaysFallbackTracker:
            def resolve(
                self,
                anchor: Any,
                fallback_x: float,
                fallback_y: float,
                fallback_box: Any,
            ) -> _AnchorRes:
                _ = anchor
                attempts_b.append(1)
                return _AnchorRes(x=fallback_x, y=fallback_y, box=fallback_box, status="fallback")

        pointer_b = _V3MockPointer()
        tts_b = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        pb_b = _SimpleStreamPlayback(play_delay_s=0.0)

        runner_b = GuidedTeachingRunner(
            pointer=pointer_b,
            tts_engine=tts_b,
            playback=pb_b,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            anchor_tracker=_AlwaysFallbackTracker(),
            anchor_retry_delay_s=0.03,
            enable_prefetch=False,
        )
        threading.Timer(0.10, lambda: pointer_b.emit({"action": "next", "step_index": 0})).start()

        res_b = runner_b.run_steps(
            [
                GuidedStep(
                    x=15,
                    y=15,
                    id="cfo_row",
                    label="Cash Flow Row",
                    speech="Should not narrate bogus fallback coords.",
                    box=(240, 80),
                    challenge_mode="predict",
                    annotations=[{"type": "stamp", "kind": "green_flag", "x": 15, "y": 15, "text": "BOGUS"}],
                    anchor={"anchor_text": "Cash from Operating Activity"},
                    require_anchor_match=True,
                    glide=0.05,
                    pause_after=0.02,
                )
            ]
        )
        assert res_b.completed is True
        assert len(attempts_b) == 2
        expected_prompt = "Scroll down / open tab to see Cash from Operating Activity, then click Next →"
        assert pointer_b.point_calls[0]["label"] == expected_prompt
        assert pointer_b.point_calls[0]["paused"] is True
        assert pointer_b.point_calls[0]["box"] is None
        assert pointer_b.point_calls[0]["annotations"] == []
        # Never draw bogus fallback occlusion/stamp annotations; explicitly clear Window A
        assert pointer_b.annotation_calls == [[]]
        assert tts_b.calls == []

    def test_expected_url_guard_step0_point_no_thumb_holds_non_nav_actions_and_clears_prev_anns(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. `_default_read_screen_state(need_thumb=False)` NEVER invokes screencapture/sips
        monkeypatch.setattr("perla.ui.guided_tour.sys.platform", "darwin")
        monkeypatch.setattr("perla.utils.context.get_frontmost_app", lambda: "Google Chrome")
        monkeypatch.setattr("perla.utils.context.get_frontmost_window_title", lambda: "Screener")
        monkeypatch.setattr(
            "perla.utils.context.get_active_browser_tab",
            lambda **_kw: ("Google Chrome", "Screener", "https://www.screener.in/company/TCS/"),
        )

        def _forbid_subprocess(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("screencapture/sips must NOT be spawned when need_thumb=False")

        monkeypatch.setattr("perla.ui.guided_tour.subprocess.run", _forbid_subprocess)
        probe_runner = GuidedTeachingRunner(pointer=_V3MockPointer(), interactive=True, enable_prefetch=False)
        st = probe_runner._default_read_screen_state(need_thumb=False)
        assert st == {"url": "https://www.screener.in/company/TCS/", "thumb": None}

        # 2. Step 0 expected_url_contains calls point() (live_box=None, annotations=[]), passes need_thumb=False,
        #    and holds through non-navigation actions (pause/explain) without bypassing onto the wrong page!
        pointer = _V3MockPointer()
        tts = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        pb = _SimpleStreamPlayback(play_delay_s=0.0)
        url_state = {"url": "https://www.screener.in/screens/59/magic-formula/"}
        need_thumb_flags: list[bool] = []

        def fake_screen_state(*, need_thumb: bool = True) -> dict[str, Any]:
            need_thumb_flags.append(need_thumb)
            return {"url": url_state["url"], "thumb": None}

        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=tts,
            playback=pb,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            enable_prefetch=False,
            screen_state_fn=fake_screen_state,
            screen_change_poll_s=0.015,
            screen_change_settle_s=0.03,
            screen_change_timeout_s=5.0,
        )

        def _poke_non_nav_then_navigate() -> None:
            time.sleep(0.03)
            # Non-navigation actions must NOT bypass the URL guard!
            pointer.emit({"action": "pause", "step_index": 0})
            pointer.emit({"action": "explain", "step_index": 0})
            time.sleep(0.05)
            # Still on wrong URL -> narration MUST NOT have started yet
            assert tts.calls == []
            url_state["url"] = "https://www.screener.in/company/TCS/"

        t = threading.Thread(target=_poke_non_nav_then_navigate, daemon=True)
        t.start()

        res = runner.run_steps(
            [
                GuidedStep(
                    x=250,
                    y=220,
                    id="company_s0",
                    label="Company Header",
                    speech="Company page loaded cleanly!",
                    box=(200, 60),
                    expected_url_contains="/company/",
                    glide=0.05,
                    pause_after=0.02,
                )
            ]
        )
        t.join(timeout=1.0)

        assert res.completed is True
        assert need_thumb_flags and all(flag is False for flag in need_thumb_flags)
        # First point() call on Step 0 showed the URL prompt with live_box=None & annotations=[]
        assert "Open page (/company/)" in pointer.point_calls[0]["label"]
        assert pointer.point_calls[0]["box"] is None
        assert pointer.point_calls[0]["annotations"] == []
        assert pointer.point_calls[0]["paused"] is False
        # Second point() call highlighted actual Step 0 after URL matched!
        assert pointer.point_calls[1]["label"] == "Company Header"
        assert pointer.point_calls[1]["box"] == [200.0, 60.0]
        assert tts.calls == ["Company page loaded cleanly!"]

        # 3. Stale annotations from Step 0 (even with beats!) are cleared BEFORE Step 1 enters `_wait_for_expected_url`
        pointer2 = _V3MockPointer()
        tts2 = _StrictLockTTS(chunk_delay_s=0.0, chunks_per_call=1, chunk_samples=128)
        pb2 = _SimpleStreamPlayback(play_delay_s=0.0)
        url_state2 = {"url": "https://www.screener.in/screens/59/magic-formula/"}
        anns_cleared_before_url_wait: list[bool] = []

        def fake_screen_state2(*, need_thumb: bool = True) -> dict[str, Any]:
            _ = need_thumb
            if not anns_cleared_before_url_wait:
                anns_cleared_before_url_wait.append(bool(pointer2.annotation_calls and pointer2.annotation_calls[-1] == []))
            return {"url": url_state2["url"], "thumb": None}

        runner2 = GuidedTeachingRunner(
            pointer=pointer2,
            tts_engine=tts2,
            playback=pb2,
            click_fn=lambda _x, _y: True,
            interactive=True,
            pace="auto",
            enable_prefetch=False,
            screen_state_fn=fake_screen_state2,
            screen_change_poll_s=0.015,
            screen_change_settle_s=0.02,
            screen_change_timeout_s=5.0,
        )
        threading.Timer(
            0.09,
            lambda: url_state2.__setitem__("url", "https://www.screener.in/company/INFY/"),
        ).start()

        res2 = runner2.run_steps(
            [
                GuidedStep(
                    x=150,
                    y=150,
                    id="s0_beats_ann",
                    label="Step 0",
                    annotations=[{"type": "stamp", "kind": "green_flag", "x": 150, "y": 150, "text": "ROCE 40%"}],
                    beats=[GuidedBeat(speech="Beat zero on step zero", x=150, y=150, label="B0", glide=0.05, pause_after_ms=10)],
                    glide=0.05,
                    pause_after=0.02,
                ),
                GuidedStep(
                    x=300,
                    y=300,
                    id="s1_url_guard",
                    label="Step 1",
                    speech="Company loaded",
                    expected_url_contains="/company/",
                    annotations=[],
                    glide=0.05,
                    pause_after=0.02,
                ),
            ]
        )
        assert res2.completed is True
        assert anns_cleared_before_url_wait == [True]
