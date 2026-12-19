"""Consent-first local Meeting Copilot with chunked STT, Markdown transcripts, and action-item sync.

Strict Consent Rule:
    Perla NEVER auto-records silently. Recording starts ONLY on an explicit user command
    (e.g. ``"meeting record karo"`` / ``"start meeting recording"``).
"""

from __future__ import annotations

import collections
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from perla.audio.capture import get_windows_loopback_device, is_windows_wasapi_available
from perla.utils.logging_manager import log_event

logger = logging.getLogger(__name__)

DEFAULT_MEETINGS_DIR = Path.home() / ".perla" / "meetings"
_DEFAULT_MAC_MEETING_BIN = Path(__file__).resolve().parent.parent.parent / "ui" / "perla-meeting-audio"

_MEETING_APP_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Zoom", ("zoom.us", "zoom workplace", "zoom meeting", "zoom")),
    ("Google Meet", ("google meet", "meet.google.com", "meet - ")),
    ("Microsoft Teams", ("microsoft teams", "teams meeting", "ms teams")),
    ("FaceTime", ("facetime",)),
    ("Webex", ("webex", "cisco webex")),
    ("Slack Huddle", ("slack huddle", "huddle")),
    ("Discord", ("discord | voice", "discord")),
)

_START_RECORDING_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"meeting\s+(?:record|start)\s+(?:karo|kar\s+do|karna\s+hai)"
    r"|(?:start|begin)\s+(?:a\s+|the\s+)?meeting\s+recording(?:\s+(?:for|about)\s+(?P<title1>.+))?"
    r"|record\s+(?:this\s+|the\s+)?meeting(?:\s+(?:for|about)\s+(?P<title2>.+))?"
    r")$",
    re.IGNORECASE,
)

_STOP_RECORDING_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"meeting\s+(?:stop|band|summarize|summarise|end)\s+(?:karo|kar\s+do)"
    r"|(?:stop|end|finish)\s+(?:the\s+)?(?:meeting\s+recording|recording\s+meeting|meeting)"
    r"|summarize\s+(?:the\s+|this\s+)?meeting"
    r")$",
    re.IGNORECASE,
)

_ADD_ACTION_ITEMS_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"(?:meeting\s+)?action\s+items?\s+(?:todo\s+me(?:in)?\s+)?add\s+(?:karo|kar\s+do)"
    r"|add\s+(?:the\s+)?(?:meeting\s+)?action\s+items?(?:\s+to\s+(?:my\s+)?(?:todos?|tasks?))?"
    r")$",
    re.IGNORECASE,
)

_DECISION_CUE_RE = re.compile(
    r"\b(?:decided|decision|agreed|finalize[sd]?|finalised|approved|confirmed|let'?s\s+go\s+with|"
    r"we\s+will\s+use|going\s+with|faisla|decide\s+kiya|final\s+hai|lock\s+kar)\b",
    re.IGNORECASE,
)

_ACTION_ITEM_CUE_RE = re.compile(
    r"\b(?:action\s+item|todo|to-do|follow\s+up|will\s+(?:send|share|update|fix|review|create|deploy|prepare|schedule|check)|"
    r"needs?\s+to|please\s+(?:send|share|update|fix|review|prepare|check)|assign(?:ed)?\s+to|"
    r"by\s+(?:tomorrow|monday|tuesday|wednesday|thursday|friday|eod|end\s+of\s+day)|"
    r"karna\s+hai|bhej\s+d(?:unga|ungi|ena)|kar\s+d(?:unga|ungi|ena)|check\s+karna)\b",
    re.IGNORECASE,
)

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")


@dataclass
class MeetingSummary:
    summary: str
    decisions: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    transcript_path: Optional[Path] = None
    source: str = "local"  # "brain" | "local"


@dataclass
class MeetingVoiceResult:
    matched: bool
    action: str = ""
    title: str = ""
    message: str = ""
    speak: bool = True
    transcript_path: Optional[Path] = None


def detect_meeting_app(app_name: str, window_title: str = "") -> Optional[str]:
    """Detect if a meeting app/tab is active so Perla can offer a non-intrusive HUD prompt.

    NEVER starts recording automatically — caller may only display a suggestion.
    """
    combined = f"{app_name or ''} {window_title or ''}".strip().lower()
    if not combined:
        return None
    for label, keywords in _MEETING_APP_PATTERNS:
        if any(kw in combined for kw in keywords):
            return label
    return None


def _slugify(text: str, default: str = "meeting") -> str:
    slug = _SLUG_CLEAN_RE.sub("-", (text or "").strip().lower()).strip("-")
    return slug[:48] if slug else default


def _strip_timestamp_prefix(line: str) -> str:
    return re.sub(r"^[-*]?\s*\[\d{2}:\d{2}:\d{2}\]\s*", "", (line or "").strip()).strip()


def extract_meeting_summary_local(
    transcript_lines: list[str],
) -> tuple[str, list[str], list[str]]:
    """Fast, zero-LLM deterministic extractor for Summary, Decisions, and Action Items."""
    cleaned = [_strip_timestamp_prefix(ln) for ln in transcript_lines]
    cleaned = [ln for ln in cleaned if ln]
    if not cleaned:
        return ("No speech was captured during this meeting.", [], [])

    decisions: list[str] = []
    action_items: list[str] = []
    seen_dec: set[str] = set()
    seen_act: set[str] = set()

    for line in cleaned:
        # Split compound sentences cleanly while keeping Hinglish/English intact
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
        for sent in sentences:
            low = sent.lower()
            if _ACTION_ITEM_CUE_RE.search(sent) and low not in seen_act:
                seen_act.add(low)
                item = re.sub(r"^(?:action\s+item|todo|to-do)\s*[:,-]?\s*", "", sent, flags=re.IGNORECASE).strip()
                if item:
                    action_items.append(item)
            if _DECISION_CUE_RE.search(sent) and low not in seen_dec:
                seen_dec.add(low)
                decisions.append(sent)

    # Compact summary: first + up to 2 key highlights
    summary_parts: list[str] = []
    for cand in cleaned[:3]:
        if cand not in summary_parts:
            summary_parts.append(cand)
    summary = " ".join(summary_parts)
    if len(summary) > 360:
        summary = summary[:357].rstrip(" ,;:-") + "..."

    return (summary, decisions[:6], action_items[:8])


def _parse_llm_summary_json(raw_text: str) -> Optional[tuple[str, list[str], list[str]]]:
    txt = (raw_text or "").strip()
    if not txt:
        return None
    # Strip optional markdown json fences
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    summary = str(obj.get("summary") or "").strip()
    decisions = [str(x).strip() for x in (obj.get("decisions") or []) if str(x).strip()]
    action_items = [str(x).strip() for x in (obj.get("action_items") or []) if str(x).strip()]
    if not summary and not decisions and not action_items:
        return None
    return (summary or "Meeting summarized.", decisions[:8], action_items[:10])


def summarize_meeting_transcript(
    transcript_lines: list[str],
    *,
    brain: Any = None,
) -> tuple[str, list[str], list[str], str]:
    """Generate structured (summary, decisions, action_items, source) via Standalone Brain or local fallback."""
    if brain is not None and transcript_lines:
        try:
            chain = brain.get_provider_chain() if hasattr(brain, "get_provider_chain") else []
            if chain:
                joined = "\n".join(transcript_lines)[-6000:]
                prompt = (
                    "Summarize this meeting transcript strictly as valid JSON with keys: "
                    '"summary" (string, 2-3 sentences), "decisions" (list of strings), '
                    'and "action_items" (list of concise actionable todo strings).\n\n'
                    f"Transcript:\n{joined}"
                )
                try:
                    res = brain.respond(prompt, auto_persona=False, save_to_session=False)
                except TypeError:
                    res = brain.respond(prompt, auto_persona=False)
                parsed = _parse_llm_summary_json(getattr(res, "text", ""))
                if parsed is not None:
                    return (parsed[0], parsed[1], parsed[2], "brain")
        except Exception as exc:
            logger.debug("Brain meeting summarization failed, using local extractor: %s", exc)

    summary, decisions, action_items = extract_meeting_summary_local(transcript_lines)
    return (summary, decisions, action_items, "local")


class _SystemAudioCapture:
    """Driverless system audio capture helper (macOS ScreenCaptureKit / Windows WASAPI) with mic fallback."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        mac_binary: Optional[Path] = None,
        max_buffer_seconds: float = 120.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.mac_binary = Path(mac_binary) if mac_binary is not None else _DEFAULT_MAC_MEETING_BIN
        self.max_buffer_samples = max(self.sample_rate, int(round(max(1.0, float(max_buffer_seconds)) * self.sample_rate)))
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._sd_stream: Any = None
        self._pa: Any = None
        self._pa_stream: Any = None
        self._lock = threading.Lock()
        self._buf: collections.deque[np.ndarray] = collections.deque()
        self._buf_samples: int = 0
        self._stop_event = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None
        self.mode: str = "inactive"

    def _append_samples(self, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        with self._lock:
            if arr.size >= self.max_buffer_samples:
                self._buf.clear()
                trimmed = arr[-self.max_buffer_samples :].copy()
                self._buf.append(trimmed)
                self._buf_samples = trimmed.size
                return
            self._buf.append(arr)
            self._buf_samples += arr.size
            while self._buf_samples > self.max_buffer_samples and self._buf:
                dropped = self._buf.popleft()
                self._buf_samples = max(0, self._buf_samples - dropped.size)

    def check_system_audio_ready(self) -> tuple[bool, str]:
        if sys.platform == "darwin":
            if not (self.mac_binary.is_file() and os.access(self.mac_binary, os.X_OK)):
                return (False, "mic-fallback (ui/perla-meeting-audio not compiled)")
            try:
                res = subprocess.run(
                    [str(self.mac_binary), "--check"],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                    check=False,
                )
                if res.returncode == 0:
                    return (True, "macos-screencapturekit")
                return (False, "mic-fallback (Screen & System Audio permission needed)")
            except Exception:
                return (False, "mic-fallback (helper check failed)")
        if sys.platform == "win32":
            if is_windows_wasapi_available() and get_windows_loopback_device() is not None:
                return (True, "windows-wasapi-loopback")
            return (False, "mic-fallback (pyaudiowpatch loopback unavailable)")
        return (False, "mic-fallback")

    def start(self) -> str:
        """Start capturing audio into internal buffer; returns active capture mode label."""
        self._stop_event.clear()
        ready, mode_label = self.check_system_audio_ready()
        if ready and sys.platform == "darwin":
            try:
                proc = subprocess.Popen(
                    [str(self.mac_binary)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=0,
                )
                time.sleep(0.08)
                if proc.poll() is None:
                    self._proc = proc
                    self.mode = mode_label
                    self._reader_thread = threading.Thread(
                        target=self._proc_reader_loop,
                        args=(proc,),
                        name="perla-meeting-audio-reader",
                        daemon=True,
                    )
                    self._reader_thread.start()
                    return self.mode
                # Helper exited immediately — reap and close pipes cleanly
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
                for pipe in (proc.stdin, proc.stdout):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
            except Exception as exc:
                logger.debug("ScreenCaptureKit helper failed, falling back to mic: %s", exc)

        if ready and sys.platform == "win32":
            if self._start_windows_wasapi_loopback():
                self.mode = mode_label
                return self.mode

        # Graceful mic-only fallback via sounddevice (cross-platform)
        try:
            import sounddevice as sd

            def _cb(indata, frames, time_info, status):
                mono = indata[:, 0] if indata.ndim > 1 else indata
                self._append_samples(np.asarray(mono, dtype=np.float32).copy())

            self._sd_stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                callback=_cb,
            )
            self._sd_stream.start()
            self.mode = "mic-fallback"
            return self.mode
        except Exception as exc:
            logger.debug("Mic fallback stream unavailable: %s", exc)
            self.mode = "manual-chunks"
            return self.mode

    def _start_windows_wasapi_loopback(self) -> bool:
        """Open a Windows WASAPI loopback stream via optional `pyaudiowpatch` with clean mono resampling."""
        pa = None
        stream = None
        try:
            import pyaudiowpatch as pyaudio  # type: ignore[import-not-found]

            loopback = get_windows_loopback_device()
            pa = pyaudio.PyAudio()
            if loopback is None and hasattr(pa, "get_default_wasapi_loopback"):
                raw = pa.get_default_wasapi_loopback()
                loopback = dict(raw) if isinstance(raw, dict) else None
            if not loopback or "index" not in loopback:
                pa.terminate()
                return False

            dev_index = int(loopback["index"])
            channels = max(1, int(loopback.get("maxInputChannels", 2)))
            dev_rate = max(8000, int(round(float(loopback.get("defaultSampleRate", self.sample_rate)))))
            frames_per_buf = max(256, int(round(dev_rate * 0.1)))  # 100ms chunks

            stream = pa.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=dev_rate,
                input=True,
                input_device_index=dev_index,
                frames_per_buffer=frames_per_buf,
            )
            self._pa = pa
            self._pa_stream = stream
            self._reader_thread = threading.Thread(
                target=self._wasapi_reader_loop,
                args=(stream, channels, dev_rate, frames_per_buf),
                name="perla-meeting-wasapi-reader",
                daemon=True,
            )
            self._reader_thread.start()
            return True
        except Exception as exc:
            logger.debug("Windows WASAPI loopback start failed, falling back to mic: %s", exc)
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            if pa is not None:
                try:
                    pa.terminate()
                except Exception:
                    pass
            self._pa_stream = None
            self._pa = None
            return False

    def _wasapi_reader_loop(
        self,
        stream: Any,
        channels: int,
        dev_rate: int,
        frames_per_buf: int,
    ) -> None:
        try:
            while not self._stop_event.is_set():
                data = stream.read(frames_per_buf, exception_on_overflow=False)
                if not data:
                    break
                even = len(data) - (len(data) % (2 * channels))
                if even <= 0:
                    continue
                samples = np.frombuffer(data[:even], dtype=np.int16).astype(np.float32) / 32768.0
                if channels > 1:
                    samples = samples.reshape(-1, channels).mean(axis=1)
                if dev_rate != self.sample_rate and samples.size > 1:
                    target_len = max(1, int(round(samples.size * float(self.sample_rate) / float(dev_rate))))
                    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
                    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
                    samples = np.interp(x_new, x_old, samples).astype(np.float32)
                self._append_samples(samples)
        except Exception as exc:
            logger.debug("Windows WASAPI loopback reader stopped: %s", exc)

    def _proc_reader_loop(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stdout is not None
        frame_bytes = 3200  # 100ms at 16 kHz int16
        carry = bytearray()
        try:
            while not self._stop_event.is_set():
                data = proc.stdout.read(frame_bytes)
                if not data:
                    break
                carry.extend(data)
                even = len(carry) - (len(carry) % 2)
                if even <= 0:
                    continue
                samples = np.frombuffer(bytes(carry[:even]), dtype=np.int16).astype(np.float32) / 32768.0
                del carry[:even]
                self._append_samples(samples)
        except Exception:
            pass
        finally:
            try:
                proc.stdout.close()
            except OSError:
                pass

    def drain_audio(self) -> np.ndarray:
        with self._lock:
            if not self._buf:
                return np.empty(0, dtype=np.float32)
            out = np.concatenate(list(self._buf))
            self._buf.clear()
            self._buf_samples = 0
            return out

    def stop(self) -> None:
        self._stop_event.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
        pa_stream = self._pa_stream
        self._pa_stream = None
        if pa_stream is not None:
            try:
                pa_stream.stop_stream()
            except Exception:
                pass
        reader = self._reader_thread
        self._reader_thread = None
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            try:
                reader.join(timeout=0.6)
            except Exception:
                pass
        if pa_stream is not None:
            try:
                pa_stream.close()
            except Exception:
                pass
        pa = self._pa
        self._pa = None
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass
        stream = self._sd_stream
        self._sd_stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        self.mode = "inactive"


class MeetingCopilot:
    """Consent-first local meeting recorder, chunked STT transcriber, and action-item sync."""

    def __init__(
        self,
        *,
        meetings_dir: Optional[str | Path] = None,
        chunk_seconds: float = 30.0,
        transcriber: Optional[Callable[[np.ndarray], str]] = None,
        brain: Any = None,
        notes_timers: Any = None,
        mac_audio_binary: Optional[Path] = None,
        enabled: bool = True,
    ) -> None:
        self.meetings_dir = (
            Path(meetings_dir).expanduser() if meetings_dir is not None else DEFAULT_MEETINGS_DIR
        )
        self.chunk_seconds = max(2.0, float(chunk_seconds))
        self.transcriber = transcriber
        self.brain = brain
        self.notes_timers = notes_timers
        self.enabled = bool(enabled)
        self._audio = _SystemAudioCapture(mac_binary=mac_audio_binary)

        self._lock = threading.RLock()
        self._recording = False
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._current_path: Optional[Path] = None
        self._current_title: str = ""
        self._transcript_lines: list[str] = []
        self._latest_summary: Optional[MeetingSummary] = None
        self._latest_action_items: list[str] = []
        self._suggested_apps: set[str] = set()

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def current_transcript_path(self) -> Optional[Path]:
        with self._lock:
            return self._current_path

    @property
    def latest_action_items(self) -> list[str]:
        with self._lock:
            return list(self._latest_action_items)

    @property
    def latest_summary(self) -> Optional[MeetingSummary]:
        with self._lock:
            return self._latest_summary

    def suggest_recording_if_meeting(self, app_name: str, window_title: str = "") -> Optional[str]:
        """Return a one-time non-intrusive HUD prompt when a meeting app is detected (NEVER auto-records)."""
        if self.is_recording:
            return None
        detected = detect_meeting_app(app_name, window_title)
        if not detected:
            return None
        with self._lock:
            if detected in self._suggested_apps:
                return None
            self._suggested_apps.add(detected)
        return f"{detected} active hai — record karne ke liye bolo 'meeting record karo'."

    def start_recording(
        self,
        title: str = "",
        *,
        start_audio_capture: bool = True,
        now: Optional[datetime] = None,
    ) -> MeetingVoiceResult:
        """Start meeting recording ONLY after explicit user consent/command."""
        with self._lock:
            if self._recording:
                return MeetingVoiceResult(
                    matched=True,
                    action="start_meeting",
                    title="Perla · Meeting Copilot",
                    message="Meeting recording pehle se chal rahi hai. Stop karne ke liye bolo: meeting stop karo.",
                    transcript_path=self._current_path,
                )

            ref_now = now or datetime.now()
            slug = _slugify(title or f"session-{ref_now.strftime('%H%M%S')}")
            date_prefix = ref_now.strftime("%Y-%m-%d")
            self.meetings_dir.mkdir(parents=True, exist_ok=True)
            path = self.meetings_dir / f"{date_prefix}-{slug}.md"
            idx = 2
            while path.exists():
                path = self.meetings_dir / f"{date_prefix}-{slug}-{idx}.md"
                idx += 1

            audio_mode = self._audio.start() if start_audio_capture else "manual-chunks"
            header = (
                f"# Meeting Transcript — {title or slug}\n\n"
                f"- **Started**: {ref_now.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"- **Audio Source**: {audio_mode}\n"
                f"- **Consent**: Explicit user command\n\n"
                f"## Transcript\n\n"
            )
            path.write_text(header, encoding="utf-8")

            self._current_path = path
            self._current_title = title or slug
            self._transcript_lines = []
            self._recording = True
            self._stop_event.clear()

            if start_audio_capture:
                self._worker = threading.Thread(
                    target=self._chunk_loop,
                    name="perla-meeting-transcriber",
                    daemon=True,
                )
                self._worker.start()

            log_event("meeting_recording_started", audio_mode=audio_mode, file=path.name)
            return MeetingVoiceResult(
                matched=True,
                action="start_meeting",
                title="Perla · Meeting Recording",
                message=f"Meeting recording start kar di hai ({audio_mode}). Stop karne ke liye bolo: meeting stop karo.",
                transcript_path=path,
            )

    def append_transcript_line(self, text: str, *, timestamp: Optional[datetime] = None) -> bool:
        """Append one timestamped transcript line to the active Markdown file."""
        clean = re.sub(r"\s+", " ", (text or "")).strip()
        if not clean:
            return False
        ts = (timestamp or datetime.now()).strftime("%H:%M:%S")
        line = f"- [{ts}] {clean}"
        with self._lock:
            if not self._recording or self._current_path is None:
                return False
            self._transcript_lines.append(line)
            try:
                with open(self._current_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError as exc:
                logger.warning("Failed writing meeting transcript line: %s", exc)
                return False
        return True

    def ingest_audio_chunk(
        self,
        audio: np.ndarray,
        *,
        timestamp: Optional[datetime] = None,
    ) -> str:
        """Transcribe one audio chunk and append it to the active meeting Markdown file."""
        if audio is None or getattr(audio, "size", 0) == 0:
            return ""
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        # Skip near-silent chunks to avoid Whisper hallucinations
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        if rms < 0.001:
            return ""
        if self.transcriber is None:
            return ""
        try:
            text = (self.transcriber(arr) or "").strip()
        except Exception as exc:
            logger.debug("Meeting chunk STT failed: %s", exc)
            return ""
        if text:
            self.append_transcript_line(text, timestamp=timestamp)
        return text

    def _chunk_loop(self) -> None:
        while not self._stop_event.wait(timeout=self.chunk_seconds):
            audio = self._audio.drain_audio()
            if audio.size > 0:
                self.ingest_audio_chunk(audio)

    def stop_and_summarize(self) -> tuple[MeetingVoiceResult, Optional[MeetingSummary]]:
        """Stop recording, flush audio, generate structured Summary/Decisions/Action Items, and save Markdown."""
        with self._lock:
            if not self._recording:
                return (
                    MeetingVoiceResult(
                        matched=True,
                        action="stop_meeting",
                        title="Perla · Meeting Copilot",
                        message="Abhi koi meeting recording chal nahi rahi hai.",
                    ),
                    None,
                )
            self._stop_event.set()
            worker = self._worker
            self._worker = None

        if worker is not None and worker.is_alive():
            worker.join(timeout=3.0)

        # Flush final buffered audio before closing capture
        tail_audio = self._audio.drain_audio()
        if tail_audio.size > 0:
            self.ingest_audio_chunk(tail_audio)
        self._audio.stop()

        with self._lock:
            lines = list(self._transcript_lines)
            path = self._current_path
            self._recording = False

        summary_text, decisions, action_items, source = summarize_meeting_transcript(
            lines,
            brain=self.brain,
        )
        summary_obj = MeetingSummary(
            summary=summary_text,
            decisions=decisions,
            action_items=action_items,
            transcript_path=path,
            source=source,
        )

        if path is not None and path.is_file():
            md_parts = ["\n## Summary\n", f"{summary_text}\n", "\n## Decisions\n"]
            if decisions:
                md_parts.extend(f"- {d}\n" for d in decisions)
            else:
                md_parts.append("- None explicitly captured.\n")
            md_parts.append("\n## Action Items\n")
            if action_items:
                md_parts.extend(f"- [ ] {a}\n" for a in action_items)
            else:
                md_parts.append("- None explicitly captured.\n")
            try:
                with open(path, "a", encoding="utf-8") as f:
                    f.writelines(md_parts)
            except OSError as exc:
                logger.warning("Failed writing meeting summary to %s: %s", path, exc)

        with self._lock:
            self._latest_summary = summary_obj
            self._latest_action_items = list(action_items)

        log_event(
            "meeting_recording_stopped",
            lines=len(lines),
            decisions=len(decisions),
            action_items=len(action_items),
            source=source,
        )

        spoken_parts = [f"Meeting save ho gayi. Summary: {summary_text}"]
        if action_items:
            spoken_parts.append(
                f"{len(action_items)} action item(s) mile hain. "
                "Todos mein add karne ke liye bolo: action items add karo."
            )
        res = MeetingVoiceResult(
            matched=True,
            action="stop_meeting",
            title="Perla · Meeting Summary",
            message=" ".join(spoken_parts),
            transcript_path=path,
        )
        return (res, summary_obj)

    def add_latest_action_items_to_todos(self, notes_timers: Any = None) -> MeetingVoiceResult:
        """Add the latest extracted meeting action items to `NotesAndTimersManager` todos."""
        target = notes_timers or self.notes_timers
        with self._lock:
            items = list(self._latest_action_items)

        if not items:
            return MeetingVoiceResult(
                matched=True,
                action="add_action_items",
                title="Perla · Meeting Todos",
                message="Abhi koi recent meeting action items available nahi hain.",
            )

        if target is None or not hasattr(target, "add_todo"):
            return MeetingVoiceResult(
                matched=True,
                action="add_action_items",
                title="Perla · Meeting Todos",
                message="Todo manager ready nahi hai.",
            )

        existing = set()
        if hasattr(target, "get_pending_todos"):
            existing = {t.strip(" .,!?").lower() for t in target.get_pending_todos(limit=100)}

        added = 0
        for item in items:
            norm = item.strip(" .,!?").lower()
            if not norm or norm in existing:
                continue
            target.add_todo(item)
            existing.add(norm)
            added += 1

        if added == 0:
            msg = "Saare meeting action items pehle se tumhari todo list mein hain."
        else:
            msg = f"{added} meeting action item(s) tumhari todo list mein add kar diye hain."
        return MeetingVoiceResult(
            matched=True,
            action="add_action_items",
            title="Perla · Action Items Synced",
            message=msg,
        )

    def handle_voice_command(self, text: str) -> MeetingVoiceResult:
        """Route explicit meeting copilot voice commands."""
        cleaned = (text or "").strip().strip(" .,!?-—")
        if not cleaned or not self.enabled:
            return MeetingVoiceResult(matched=False)

        m_start = _START_RECORDING_RE.match(cleaned)
        if m_start:
            title = (m_start.group("title1") or m_start.group("title2") or "").strip()
            return self.start_recording(title=title)

        if _STOP_RECORDING_RE.match(cleaned):
            res, _ = self.stop_and_summarize()
            return res

        if _ADD_ACTION_ITEMS_RE.match(cleaned):
            return self.add_latest_action_items_to_todos()

        return MeetingVoiceResult(matched=False)

    def shutdown(self) -> None:
        """Stop any active recording cleanly on app exit."""
        if self.is_recording:
            try:
                self.stop_and_summarize()
            except Exception:
                self._audio.stop()
        else:
            self._audio.stop()
