"""`perla-doctor` — One-command readiness & latency diagnostic for Perla (macOS & Windows)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from perla.actions.commands import has_accessibility_permission
from perla.actions.routines import RoutineManager
from perla.audio.capture import AudioCapture
from perla.audio.vad import find_silero_vad_model
from perla.audio.voiceprint import (
    VoiceprintRegistry,
    normalize_speaker_name,
    resolve_voiceprints_dir,
)
from perla.brain.apple_fm import AppleFoundationModelsClient, format_apple_fm_hint
from perla.bridge import resolve_telegram_credentials
from perla.config import (
    PerlaConfig,
    load_config,
    resolve_base_dir,
    resolve_default_config_path,
)
from perla.live_pty import is_using_builtin_speakers
from perla.mcp import DEFAULT_MCP_CONFIG_PATH, load_mcp_server_configs, setup_mcp_config
from perla.memory import PersonalMemoryManager
from perla.plugins.skill_importer import SkillRegistry
from perla.rag import SecondBrainIndex
from perla.rag.connectors import LocalConnectorManager, effective_rag_folders
from perla.stt.apple_speech import AppleSpeechSTTEngine
from perla.stt.faster_whisper_engine import (
    map_mlx_model_to_faster_whisper,
    select_device_and_compute_type,
)
from perla.stt.smart_turn import SmartTurnDetector
from perla.tts.personas import (
    DEFAULT_VOICES_DIR,
    VoicePersonaManager,
    normalize_persona_name,
)
from perla.tts.sherpa_tts import discover_offline_tts_layout
from perla.utils.autostart import install_autostart, uninstall_autostart
from perla.utils.global_cli import (
    install_global_commands,
    is_global_command_available,
    uninstall_global_commands,
)
from perla.utils.latency import LatencyProfiler
from perla.utils.logging_manager import get_log_health
from perla.utils.model_provisioner import (
    discover_kws_model_dir,
    discover_voiceprint_model_path,
    get_models_dir,
    is_valid_kws_model_dir,
    provision_models,
)
from perla.utils.notes_timers import NotesAndTimersManager
from perla.utils.screen import capture_screen
from perla.vision.documents import is_sensitive_document_path


def _check_sherpa_offline_tts(cfg: PerlaConfig) -> dict[str, Any]:
    """Readiness check for `tts.engine: sherpa-offline` (Piper Hindi / Kokoro-82M via sherpa-onnx)."""
    sherpa_ok = importlib.util.find_spec("sherpa_onnx") is not None
    layout = discover_offline_tts_layout(cfg.tts.offline_model_dir)
    if sherpa_ok and layout is not None:
        return {
            "name": "TTS Engine",
            "ok": True,
            "detail": f"Sherpa Offline Neural ({layout.kind}, {layout.model_dir.name})",
            "fix": "",
        }
    if not sherpa_ok:
        return {
            "name": "TTS Engine",
            "ok": False,
            "detail": "sherpa-onnx missing for sherpa-offline TTS",
            "fix": "uv pip install sherpa-onnx",
        }
    return {
        "name": "TTS Engine",
        "ok": False,
        "detail": "Offline neural TTS model not provisioned",
        "fix": "perla-doctor --setup-models --models offline-tts",
    }


def _check_apple_foundation_models(base_dir: Path) -> dict[str, Any]:
    """Metadata readiness check for macOS 26 on-device Apple FoundationModels (`--backend apple-fm`)."""
    fm_bin = base_dir / "ui" / "perla-apple-llm"
    client = AppleFoundationModelsClient(binary_path=fm_bin)
    available, reason = client.check_availability()
    if available:
        detail = f"Ready (macOS 26 on-device, {client.context_window_tokens}-token context, `--backend apple-fm`)"
    elif reason == "appleIntelligenceNotEnabled":
        detail = (
            "Optional (Apple Intelligence off — enable in System Settings > Apple Intelligence & Siri "
            "to use `--backend apple-fm`)"
        )
    elif sys.platform != "darwin":
        detail = "Optional (Requires macOS 26+ Apple Silicon)"
    elif not fm_bin.is_file():
        detail = (
            "Optional (ui/perla-apple-llm not compiled; run "
            "`swiftc -parse-as-library -O ui/PerlaAppleLLM.swift -o ui/perla-apple-llm "
            "-framework FoundationModels -framework Foundation`)"
        )
    else:
        detail = f"Optional ({format_apple_fm_hint(reason)})"
    return {
        "name": "Apple FoundationModels",
        "ok": True,
        "detail": detail,
        "fix": "",
    }


def _check_kws_and_voiceprint(cfg: PerlaConfig) -> dict[str, Any]:
    sherpa_installed = importlib.util.find_spec("sherpa_onnx") is not None
    kws_dir = (
        Path(cfg.wake.sherpa_kws_model_dir).expanduser()
        if cfg.wake.sherpa_kws_model_dir
        else discover_kws_model_dir()
    )
    kws_model_ready = bool(kws_dir is not None and is_valid_kws_model_dir(kws_dir))
    vp_model_path = (
        Path(cfg.wake.voiceprint_model_path).expanduser()
        if cfg.wake.voiceprint_model_path
        else discover_voiceprint_model_path()
    )
    vp_model_ready = bool(vp_model_path is not None and vp_model_path.is_file())
    vp = _voiceprint_registry(cfg)
    status = vp.status_summary()
    people = ", ".join(sp["name"] for sp in status["speakers"])
    if status["active"]:
        vp_str = f"active ({status['engine']}, speakers: {people}, thresh={status['threshold']:.2f})"
    elif status["enrolled"]:
        vp_str = f"enrolled ({status['engine']}, set wake.voiceprint_enabled=true to enforce)"
    else:
        vp_str = "not enrolled (run `perla-doctor --enroll-voice`)"

    kws_model_lbl = kws_dir.name if kws_model_ready and kws_dir is not None else "missing (run `perla-doctor --setup-models`)"
    vp_model_lbl = "ready" if vp_model_ready else "optional"
    kws_str = (
        f"engine={cfg.wake.kws_engine}, sherpa-onnx={'installed' if sherpa_installed else 'optional'}, "
        f"kws_model={kws_model_lbl}, cam++={vp_model_lbl}, keywords={cfg.wake.keywords_file}"
    )
    return {
        "name": "Custom KWS & Voiceprint",
        "ok": True,
        "detail": f"{kws_str} | voiceprint: {vp_str}",
        "fix": "",
    }


def _setup_models_cli(
    keys: list[str] | None,
    *,
    models_dir: Path | None = None,
    force: bool = False,
    allow_http_localhost: bool = False,
    specs: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Download and SHA-256 verify Perla's neural voice models into `~/.perla/models/`."""
    target_dir = get_models_dir(models_dir)
    last_stage: dict[str, str] = {}

    def _progress(ev: dict[str, Any]) -> None:
        key = str(ev.get("key") or "")
        stage = str(ev.get("stage") or "")
        if stage == "downloading":
            pct = int(ev.get("percent") or 0)
            bucket = f"dl-{pct // 25}"
            if last_stage.get(key) == bucket:
                return
            last_stage[key] = bucket
            print(f"  [{key}] {ev.get('message', '')} ({pct}%)")
        elif stage in ("extracting", "verifying"):
            if last_stage.get(key) != stage:
                last_stage[key] = stage
                print(f"  [{key}] {ev.get('message', '')}")

    try:
        results = provision_models(
            keys or None,
            models_dir=target_dir,
            force=force,
            on_progress=_progress,
            specs=specs,
            allow_http_localhost=allow_http_localhost,
        )
    except ValueError as exc:
        return False, str(exc)

    lines = [f"Perla Neural Model Provisioner -> {target_dir}"]
    all_ok = True
    for r in results:
        tag = "OK  " if r.ok else "FAIL"
        if not r.ok:
            all_ok = False
        lines.append(f"[{tag}] {r.key} ({r.status}): {r.message}")

    sherpa_installed = importlib.util.find_spec("sherpa_onnx") is not None
    if all_ok and not sherpa_installed:
        lines.append(
            "Tip: Install optional neural runtime for KWS & CAM++ voiceprint: "
            'uv pip install -e ".[neural]" (Smart Turn ONNX already works out-of-the-box on onnxruntime)'
        )
    return all_ok, "\n".join(lines)


def _voiceprint_registry(cfg: PerlaConfig) -> VoiceprintRegistry:
    return VoiceprintRegistry(
        resolve_voiceprints_dir(cfg.wake.voiceprints_dir, cfg.wake.voiceprint_path),
        legacy_path=cfg.wake.voiceprint_path,
        legacy_name=cfg.wake.voiceprint_owner_name,
        enabled=cfg.wake.voiceprint_enabled,
        threshold=cfg.wake.voiceprint_threshold,
        sherpa_model_path=cfg.wake.voiceprint_model_path,
        sample_rate=cfg.audio.sample_rate,
    )


def _enroll_voice_cli(
    cfg: PerlaConfig,
    *,
    name: Optional[str] = None,
    num_samples: int = 6,
    sample_seconds: float = 5.0,
    base_dir: Optional[Path] = None,
) -> tuple[bool, str]:
    """Record short mic samples and enroll one named person's local voiceprint."""
    import time

    import numpy as np

    try:
        speaker = normalize_speaker_name(name or cfg.wake.voiceprint_owner_name or "owner")
    except ValueError as exc:
        return False, str(exc)
    vp = _voiceprint_registry(cfg)
    print(f"Enrolling voiceprint for: {speaker}")
    prompts = [
        "Hey Perla, check my code and summarize the status.",
        "Hey Perla, aaj ka schedule aur battery check kar do.",
        "Hey Perla, go to sleep and stay quiet until I call you.",
        "Hey Perla, mera last commit kya tha aur kaunse tests fail hue?",
        "Hey Perla, open the dashboard and read my notes for today.",
        "Hey Perla, thoda music laga do aur ek timer set karo.",
    ]
    sr = cfg.audio.sample_rate
    cap = AudioCapture(
        sample_rate=sr,
        channels=cfg.audio.channels,
        chunk_size=cfg.audio.chunk_size,
        device=cfg.audio.device,
        prefer_builtin_mic=cfg.audio.prefer_builtin_mic,
        # Enroll through the same capture path as live Perla (VoiceProcessingIO AEC alters the
        # voice timbre), otherwise the stored voiceprint never matches live audio.
        hardware_aec=cfg.audio.hardware_aec,
        aec_binary=(base_dir or resolve_base_dir(resolve_default_config_path())) / "ui" / "perla-aec",
    )
    samples: list[np.ndarray] = []
    try:
        cap.start()
        count = max(1, int(num_samples))
        for idx in range(count):
            prompt = prompts[idx % len(prompts)]
            print(f"[{idx + 1}/{count}] Speak clearly (~{sample_seconds:.1f}s): \"{prompt}\"")
            cap.drain()
            chunks: list[np.ndarray] = []
            deadline = time.monotonic() + sample_seconds
            while time.monotonic() < deadline:
                chunk = cap.read_chunk()
                if chunk is not None:
                    chunks.append(chunk)
                else:
                    time.sleep(0.01)
            if chunks:
                samples.append(np.concatenate(chunks))
    except Exception as exc:
        return False, f"Microphone enrollment failed: {exc}"
    finally:
        try:
            cap.stop()
        except Exception:
            pass

    if not samples:
        return False, "No audio captured from microphone during enrollment."

    try:
        meta = vp.enroll(speaker, samples, sr=sr)
    except ValueError as exc:
        return False, f"Voiceprint enrollment failed: {exc}"

    return (
        True,
        (
            f"Voiceprint enrolled for '{speaker}' ({meta['engine']}, {meta['sample_count']} sample(s)) -> "
            f"{vp.voiceprints_dir}\n"
            f"Enrolled people: {', '.join(vp.speakers())}\n"
            "Set `wake.voiceprint_enabled: true` in config.yaml to activate voiceprint gating."
        ),
    )


def _record_voice_ref_cli(
    cfg: PerlaConfig,
    *,
    persona: str = "perla",
    seconds: float = 10.0,
    voices_dir: Optional[Path] = None,
    base_dir: Optional[Path] = None,
    capture_factory: Optional[Callable[..., Any]] = None,
) -> tuple[bool, str]:
    """Record a 3-20s clean voice-cloning reference WAV for a Voice Studio persona."""
    import math
    import time
    import wave

    import numpy as np

    try:
        norm_persona = normalize_persona_name(persona)
    except ValueError as exc:
        return False, str(exc)

    try:
        dur = float(seconds)
    except (TypeError, ValueError):
        dur = 10.0
    if not math.isfinite(dur):
        dur = 10.0
    dur = max(3.0, min(20.0, dur))

    target_dir = Path(voices_dir).expanduser() if voices_dir is not None else DEFAULT_VOICES_DIR
    sr = int(cfg.audio.sample_rate)
    factory = capture_factory if capture_factory is not None else AudioCapture
    cap = factory(
        sample_rate=sr,
        channels=cfg.audio.channels,
        chunk_size=cfg.audio.chunk_size,
        device=cfg.audio.device,
        prefer_builtin_mic=cfg.audio.prefer_builtin_mic,
        hardware_aec=cfg.audio.hardware_aec,
        aec_binary=(base_dir or resolve_base_dir(resolve_default_config_path())) / "ui" / "perla-aec",
    )

    chunks: list[np.ndarray] = []
    captured_samples = 0
    target_samples = max(sr, int(round(dur * sr)))
    print(f"Recording {dur:.1f}s voice reference for persona '{norm_persona}' — speak naturally...")
    try:
        cap.start()
        if hasattr(cap, "drain"):
            cap.drain()
        deadline = time.monotonic() + dur
        while captured_samples < target_samples and time.monotonic() < deadline:
            chunk = cap.read_chunk()
            if chunk is not None:
                arr = np.asarray(chunk)
                if arr.ndim > 1:
                    arr = arr[:, 0]
                arr = arr.reshape(-1)
                if arr.size > 0:
                    chunks.append(arr)
                    captured_samples += int(arr.size)
            else:
                time.sleep(0.01)
    except Exception as exc:
        return False, f"Voice reference recording failed: {exc}"
    finally:
        try:
            cap.stop()
        except Exception:
            pass

    if not chunks:
        return False, "No audio captured from microphone for voice reference."

    raw = np.concatenate(chunks)
    if raw.size > target_samples:
        raw = raw[:target_samples]

    if raw.dtype == np.int16:
        sig = raw.astype(np.float32) / 32768.0
    else:
        sig = raw.astype(np.float32, copy=False)
        max_abs = float(np.max(np.abs(sig))) if sig.size else 0.0
        if max_abs > 1.5:
            sig = sig / 32768.0
    sig = np.clip(sig, -1.0, 1.0)
    sig = sig - float(np.mean(sig))

    overall_rms = float(np.sqrt(np.mean(sig * sig)))
    if overall_rms < 1e-4:
        return False, "Captured voice reference audio is too quiet or silent."

    # Trim leading & trailing silence via 20 ms frame RMS with 60 ms onset/offset padding
    frame_len = max(1, int(sr * 0.02))
    n_frames = sig.size // frame_len
    if n_frames > 0:
        framed = sig[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(framed * framed, axis=1))
        peak_frame_rms = float(np.max(frame_rms))
        thresh = max(0.005, peak_frame_rms * 0.08)
        active = np.flatnonzero(frame_rms >= thresh)
        if active.size > 0:
            start_idx = max(0, (int(active[0]) - 3) * frame_len)
            end_idx = min(sig.size, (int(active[-1]) + 4) * frame_len)
            trimmed = sig[start_idx:end_idx]
        else:
            trimmed = sig
    else:
        trimmed = sig

    if trimmed.size == 0:
        trimmed = sig

    # RMS-normalize cleanly to target broadcast level (~ -18.4 dBFS) without clipping
    trimmed_rms = float(np.sqrt(np.mean(trimmed * trimmed)))
    if trimmed_rms > 1e-6:
        gain = 0.12 / trimmed_rms
        peak = float(np.max(np.abs(trimmed)))
        if peak > 0.0 and peak * gain > 0.92:
            gain = 0.92 / peak
        trimmed = np.clip(trimmed * gain, -1.0, 1.0)

    pcm16 = np.clip(np.round(trimmed * 32767.0), -32768, 32767).astype(np.int16)

    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{norm_persona}.wav"
    tmp_path = target_dir / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        if os.name == "posix":
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                fp = os.fdopen(fd, "wb")
            except Exception:
                os.close(fd)
                raise
            with fp:
                with wave.open(fp, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(pcm16.tobytes())
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
        else:
            with wave.open(str(tmp_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm16.tobytes())
        os.replace(tmp_path, out_path)
    except Exception as exc:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False, f"Failed writing voice reference WAV: {exc}"

    final_sec = pcm16.size / float(sr)
    return (
        True,
        f"Saved voice reference for persona '{norm_persona}' ({final_sec:.1f}s, {sr}Hz mono 16-bit WAV) -> {out_path}",
    )


def _check_smart_turn(cfg: PerlaConfig, base_dir: Path) -> dict[str, Any]:
    detector = SmartTurnDetector(
        enabled=cfg.stt.smart_turn_enabled,
        model_path=cfg.stt.smart_turn_model_path,
        base_dir=base_dir,
        threshold=cfg.stt.smart_turn_threshold,
        sample_rate=cfg.audio.sample_rate,
    )
    return {
        "name": "Semantic End-of-Turn",
        "ok": True,
        "detail": detector.status_detail,
        "fix": "",
    }


def _check_personal_memory(cfg: PerlaConfig) -> dict[str, Any]:
    if not cfg.memory.enabled:
        return {
            "name": "Personal Memory",
            "ok": True,
            "detail": "Disabled in config (memory.enabled=false)",
            "fix": "",
        }
    mem = PersonalMemoryManager()
    fact_count = mem.count_facts()
    return {
        "name": "Personal Memory",
        "ok": True,
        "detail": f"Ready (~/.perla/memory, {fact_count} facts)",
        "fix": "",
    }


def _check_second_brain_rag(cfg: PerlaConfig) -> dict[str, Any]:
    if not cfg.rag.enabled:
        return {
            "name": "Second-Brain Folder RAG",
            "ok": True,
            "detail": "Disabled in config (rag.enabled=false)",
            "fix": "",
        }
    idx = SecondBrainIndex(
        db_path=cfg.rag.db_path,
        max_file_mb=cfg.rag.max_file_mb,
        max_chunks_per_file=cfg.rag.max_chunks_per_file,
        max_files=cfg.rag.max_files,
    )
    stats = idx.get_stats()
    configured_cnt = len(cfg.rag.folders)
    file_cnt = int(stats.get("file_count", 0))
    chunk_cnt = int(stats.get("chunk_count", 0))
    db_mb = stats.get("db_size_mb", 0.0)
    if configured_cnt == 0 and file_cnt == 0:
        detail = (
            "Optional (0 folders configured; run `perla-doctor --index-folder ~/Documents/Notes` "
            "to enable local Second Brain search)"
        )
    else:
        detail = (
            f"Ready ({configured_cnt} folder(s), {file_cnt} file(s), {chunk_cnt} chunk(s), "
            f"{db_mb} MB @ {stats['db_path']})"
        )
    return {
        "name": "Second-Brain Folder RAG",
        "ok": True,
        "detail": detail,
        "fix": "",
    }


def _consume_yaml_flow_list(lines: list[str], start_idx: int, first_rest: str) -> int:
    """Scan a YAML flow list `[...]` across lines using quote-aware bracket depth.

    Returns the line index containing the matching closing `]`, or the last line index
    if unclosed. Tracks single quotes (`''` escapes), double quotes (`\\` escapes), and
    ignores `#` comments only outside quotes.
    """
    depth = 0
    in_single = False
    in_double = False
    idx = start_idx

    while idx < len(lines):
        segment = first_rest if idx == start_idx else lines[idx]
        escaped = False
        pos = 0
        seg_len = len(segment)
        while pos < seg_len:
            ch = segment[pos]
            if in_double:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_double = False
                pos += 1
                continue
            if in_single:
                if ch == "'":
                    if pos + 1 < seg_len and segment[pos + 1] == "'":
                        pos += 2
                        continue
                    in_single = False
                pos += 1
                continue
            # Outside quotes: ignore `#` comments only when starting a comment token
            if ch == "#" and (pos == 0 or segment[pos - 1].isspace() or segment[pos - 1] in "[,]"):
                break
            if ch == '"' and (pos == 0 or segment[pos - 1].isspace() or segment[pos - 1] in "[,"):
                in_double = True
                escaped = False
            elif ch == "'" and (pos == 0 or segment[pos - 1].isspace() or segment[pos - 1] in "[,"):
                in_single = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth <= 0:
                    return idx
            pos += 1
        if idx + 1 >= len(lines):
            return idx
        idx += 1
    return idx


def _add_rag_folder_to_config(config_path: Path, folder_path: Path) -> bool:
    """Safely add a folder path to `rag.folders` in config.yaml while preserving comments."""
    folder_resolved = str(folder_path.expanduser().resolve(strict=False))
    existing_text = config_path.read_text(encoding="utf-8") if config_path.is_file() else ""
    parsed = yaml.safe_load(existing_text) if existing_text.strip() else {}
    if not isinstance(parsed, dict):
        parsed = {}
    rag_sec = parsed.get("rag")
    existing_folders = (
        list(rag_sec.get("folders", []))
        if isinstance(rag_sec, dict) and isinstance(rag_sec.get("folders"), list)
        else []
    )
    existing_resolved = {
        str(Path(str(f)).expanduser().resolve(strict=False)) for f in existing_folders if str(f).strip()
    }
    if folder_resolved in existing_resolved:
        return False

    yaml_item = f"    - {json.dumps(folder_resolved)}"
    lines = existing_text.splitlines()
    updated_lines: list[str] = []

    if re.search(r"^rag\s*:", existing_text, re.MULTILINE):
        in_rag = False
        inserted = False
        i = 0
        while i < len(lines):
            line = lines[i]
            m_empty_rag = re.match(r"^rag\s*:\s*(?:\{\s*\}|null|~)\s*(#.*)?$", line)
            if m_empty_rag:
                in_rag = True
                comment = (m_empty_rag.group(1) or "").strip()
                updated_lines.append(f"rag: {comment}" if comment else "rag:")
                i += 1
                continue
            m_flow_rag = re.match(r"^rag\s*:\s*\{.+\}\s*(#.*)?$", line)
            if m_flow_rag and isinstance(rag_sec, dict):
                merged_rag = dict(rag_sec)
                merged_rag["folders"] = [str(f) for f in existing_folders] + [folder_resolved]
                dumped = yaml.safe_dump({"rag": merged_rag}, sort_keys=False).rstrip("\n")
                updated_lines.extend(dumped.splitlines())
                inserted = True
                in_rag = False
                i += 1
                continue
            if re.match(r"^rag\s*:", line):
                in_rag = True
                updated_lines.append(line)
                i += 1
                continue
            if in_rag and line and not line[0].isspace() and not line.lstrip().startswith("#"):
                if not inserted:
                    updated_lines.append("  folders:")
                    updated_lines.append(yaml_item)
                    inserted = True
                in_rag = False
            if in_rag and not inserted:
                # Inline list: folders: [] or folders: ["~/Notes"] or multi-line flow list
                m_inline = re.match(r"^(\s+)folders\s*:\s*(\[.*)$", line)
                if m_inline:
                    indent = m_inline.group(1)
                    rest = m_inline.group(2)
                    # Consume continuation lines using quote-aware bracket-depth scanning
                    i = _consume_yaml_flow_list(lines, i, rest)
                    updated_lines.append(f"{indent}folders:")
                    for prev_f in existing_folders:
                        updated_lines.append(f"{indent}  - {json.dumps(str(prev_f))}")
                    updated_lines.append(f"{indent}  - {json.dumps(folder_resolved)}")
                    inserted = True
                    i += 1
                    continue

                # Explicit null folders: null / folders: ~
                m_null = re.match(r"^(\s+)folders\s*:\s*(?:null|~)\s*(#.*)?$", line)
                if m_null:
                    indent = m_null.group(1)
                    updated_lines.append(f"{indent}folders:")
                    updated_lines.append(f"{indent}  - {json.dumps(folder_resolved)}")
                    inserted = True
                    i += 1
                    continue

                # Block sequence: folders:\n  - ... (same indent) or folders:\n    - ... (nested indent)
                m_block = re.match(r"^(\s+)folders\s*:\s*(#.*)?$", line)
                if m_block:
                    indent = m_block.group(1)
                    key_indent = len(indent)
                    updated_lines.append(line)
                    i += 1
                    item_indent: str | None = None
                    pending_trivia: list[str] = []
                    while i < len(lines):
                        cur = lines[i]
                        stripped = cur.strip()
                        if not stripped or stripped.startswith("#"):
                            pending_trivia.append(cur)
                            i += 1
                            continue
                        cur_indent = len(cur) - len(cur.lstrip())
                        m_item = re.match(r"^(\s*)-\s+", cur)
                        if m_item and cur_indent >= key_indent:
                            updated_lines.extend(pending_trivia)
                            pending_trivia.clear()
                            if item_indent is None:
                                item_indent = m_item.group(1)
                            updated_lines.append(cur)
                            i += 1
                            continue
                        break
                    eff_indent = item_indent if item_indent is not None else f"{indent}  "
                    updated_lines.append(f"{eff_indent}- {json.dumps(folder_resolved)}")
                    updated_lines.extend(pending_trivia)
                    inserted = True
                    continue
            updated_lines.append(line)
            i += 1
        if in_rag and not inserted:
            updated_lines.append("  folders:")
            updated_lines.append(yaml_item)
        new_text = "\n".join(updated_lines) + "\n"
    else:
        sep = "\n\n" if existing_text.strip() else ""
        new_text = (
            existing_text.rstrip()
            + sep
            + "rag:\n"
            + "  enabled: true\n"
            + "  folders:\n"
            + f"{yaml_item}\n"
        )

    # Strictly validate rendered YAML, folder count, and full-config preservation BEFORE atomic os.replace()
    loaded = yaml.safe_load(new_text)
    if not isinstance(loaded, dict) or not isinstance(loaded.get("rag"), dict):
        raise ValueError("Refused to save config.yaml: rendered YAML missing valid 'rag' section")
    loaded_rag = loaded["rag"]
    loaded_folders = loaded_rag.get("folders")
    if not isinstance(loaded_folders, list) or len(loaded_folders) != len(existing_folders) + 1:
        raise ValueError(
            f"Refused to save config.yaml: expected {len(existing_folders) + 1} rag.folders "
            f"entries after update, got {loaded_folders!r}"
        )
    loaded_resolved = {
        str(Path(str(f)).expanduser().resolve(strict=False)) for f in loaded_folders if str(f).strip()
    }
    if folder_resolved not in loaded_resolved:
        raise ValueError(f"Refused to save config.yaml: {folder_resolved} missing from rag.folders")

    expected_top = {k: v for k, v in parsed.items() if k != "rag"}
    actual_top = {k: v for k, v in loaded.items() if k != "rag"}
    if actual_top != expected_top:
        raise ValueError(
            "Refused to save config.yaml: non-rag top-level keys/values were altered during update"
        )
    if isinstance(rag_sec, dict):
        expected_rag_siblings = {k: v for k, v in rag_sec.items() if k != "folders"}
        actual_rag_siblings = {k: v for k, v in loaded_rag.items() if k != "folders"}
        if actual_rag_siblings != expected_rag_siblings:
            raise ValueError(
                "Refused to save config.yaml: non-folders sibling keys under 'rag' were altered"
            )

    config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = config_path.with_name(f".{config_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(new_text, encoding="utf-8")
        os.replace(tmp, config_path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return True


def _index_folder_cli(config_path: Path, folder_raw: str) -> tuple[bool, str]:
    """Validate, persist, and immediately index a local folder for Second Brain RAG."""
    raw_path = Path(folder_raw).expanduser()
    if is_sensitive_document_path(raw_path):
        return False, f"Refused for privacy: '{raw_path}' is a sensitive directory or file."
    resolved = raw_path.resolve(strict=False)
    if is_sensitive_document_path(resolved):
        return False, f"Refused for privacy: '{resolved}' resolves to a sensitive path."
    if not resolved.is_dir():
        return False, f"Folder not found (or not a directory): {resolved}"

    added = _add_rag_folder_to_config(config_path, resolved)
    cfg = load_config(str(config_path))
    folders = list(cfg.rag.folders)
    if str(resolved) not in {str(Path(f).expanduser().resolve(strict=False)) for f in folders}:
        folders.append(str(resolved))

    idx = SecondBrainIndex(
        db_path=cfg.rag.db_path,
        max_file_mb=cfg.rag.max_file_mb,
        max_chunks_per_file=cfg.rag.max_chunks_per_file,
        max_files=cfg.rag.max_files,
    )
    eff_folders = effective_rag_folders(folders, rag_index=idx)
    stats = idx.index_folders(eff_folders)
    action_lbl = "Added & indexed" if added else "Re-indexed"
    return (
        True,
        (
            f"{action_lbl} Second Brain folder: {resolved}\n"
            f"Summary: {stats.total_files} file(s), {stats.total_chunks} chunk(s) "
            f"({stats.indexed_files} updated, {stats.skipped_unchanged} unchanged, "
            f"{stats.pruned_files} pruned) in {stats.elapsed_ms:.1f} ms -> {idx.db_path}"
        ),
    )


def _import_skill_cli(cfg: PerlaConfig, skill_path: str) -> tuple[bool, str]:
    """Validate, scan, and import an Open SKILL.md into `cfg.connectors.skills_dir`."""
    registry = SkillRegistry(skills_dir=cfg.connectors.skills_dir)
    ok, msg, spec = registry.import_skill_file(skill_path)
    if ok and spec is not None:
        return True, f"{msg} (safe={spec.safe}, tier={spec.trust_tier})"
    return False, msg


def _list_skills_cli(cfg: PerlaConfig) -> str:
    """Return a formatted report of safe and quarantined skills in `cfg.connectors.skills_dir`."""
    registry = SkillRegistry(skills_dir=cfg.connectors.skills_dir)
    summary = registry.status_summary()
    lines = [
        f"Skills dir: {summary['skills_dir']} "
        f"(total={summary['total_count']}, safe={summary['safe_count']}, "
        f"quarantined={summary['quarantined_count']})"
    ]
    if not summary["skills"]:
        lines.append("No skills installed. Import one via `perla-doctor --import-skill <path/to/SKILL.md>`.")
    else:
        for s in summary["skills"]:
            tag = "SAFE       " if s["safe"] else "QUARANTINED"
            desc = f" — {s['description']}" if s.get("description") else ""
            lines.append(f"  [{tag}] {s['name']}{desc} ({s['path']})")
            if s.get("findings"):
                lines.append(f"               findings: {'; '.join(s['findings'])}")
    return "\n".join(lines)


def _sync_connectors_cli(cfg: PerlaConfig) -> tuple[bool, str]:
    """Sync enabled zero-OAuth local connectors (Apple Notes / Obsidian) into SecondBrainIndex."""
    mgr = LocalConnectorManager(
        apple_notes_enabled=cfg.connectors.apple_notes_enabled,
        obsidian_vaults=cfg.connectors.obsidian_vaults,
    )
    rag_index = SecondBrainIndex(
        db_path=cfg.rag.db_path,
        max_file_mb=cfg.rag.max_file_mb,
        max_chunks_per_file=cfg.rag.max_chunks_per_file,
        max_files=cfg.rag.max_files,
    )
    res = mgr.sync_into_second_brain(rag_index)
    by_conn = res.get("by_connector") or {}
    parts = [
        f"Synced local connectors into Second Brain ({rag_index.db_path}): "
        f"{res.get('synced_docs', 0)} updated doc(s), {res.get('indexed_chunks', 0)} chunk(s) written "
        f"(total indexed: {res.get('total_indexed_files', 0)} file(s), "
        f"{res.get('total_indexed_chunks', 0)} chunk(s))"
    ]
    for kind, info in by_conn.items():
        parts.append(
            f"  - {kind}: enabled={info.get('enabled')}, available={info.get('available')}, "
            f"synced={info.get('synced', 0)}, cached={info.get('cached_docs', 0)}"
        )
    return bool(res.get("ok", True)), "\n".join(parts)


def _check_tasks_and_routines(cfg: PerlaConfig) -> dict[str, Any]:
    nt = NotesAndTimersManager()
    pending_todos = nt.pending_todo_count()
    future_alarms = nt.saved_future_timer_count()
    rm = RoutineManager()
    routines = rm.list_routines()
    custom_cnt = sum(1 for r in routines if r.custom)
    return {
        "name": "Tasks, Alarms & Routines",
        "ok": True,
        "detail": (
            f"Ready ({pending_todos} pending todo(s), {future_alarms} saved alarm(s), "
            f"{len(routines)} routines [{custom_cnt} custom], weather={cfg.weather.default_city})"
        ),
        "fix": "",
    }


def _check_mcp_servers() -> dict[str, Any]:
    servers = load_mcp_server_configs(DEFAULT_MCP_CONFIG_PATH)
    enabled = [s for s in servers.values() if not s.disabled]
    if not servers:
        detail = (
            f"Optional (0 configured at {DEFAULT_MCP_CONFIG_PATH}; "
            "run `perla-doctor --setup-mcp` to add templates)"
        )
    else:
        detail = (
            f"Ready ({len(enabled)}/{len(servers)} enabled in {DEFAULT_MCP_CONFIG_PATH}, "
            "write-lock active)"
        )
    return {
        "name": "MCP Tool Servers",
        "ok": True,
        "detail": detail,
        "fix": "",
    }


def _check_telegram_bridge(cfg: PerlaConfig) -> dict[str, Any]:
    token, chat_id = resolve_telegram_credentials(secrets_path=cfg.brain.secrets_file)
    has_creds = bool(token and chat_id)
    enabled = bool(cfg.bridge.telegram.enabled)
    if not enabled and not has_creds:
        detail = (
            "Optional (disabled; set TELEGRAM_BOT_TOKEN & TELEGRAM_ALLOWED_CHAT_ID in "
            "~/.perla/secrets.env to use `perla-bridge` or `perla-live --telegram-bridge`)"
        )
    elif has_creds:
        state_lbl = "enabled" if enabled else "credentials ready (opt-in via --telegram-bridge)"
        detail = f"Ready ({state_lbl}, zero-port long-poll, single-user whitelist)"
    else:
        detail = "Enabled in config, waiting for TELEGRAM_BOT_TOKEN & TELEGRAM_ALLOWED_CHAT_ID in ~/.perla/secrets.env"
    return {
        "name": "Telegram Phone Bridge",
        "ok": True,
        "detail": detail,
        "fix": "",
    }


def _check_global_cli() -> dict[str, Any]:
    available = is_global_command_available("perla-live")
    if available:
        detail = f"Ready (`perla-live` available on PATH -> {shutil.which('perla-live')})"
    else:
        detail = (
            "Optional (`perla-live` not yet on PATH; run `perla-doctor --install-global` "
            "or `perla-setup --install-global` to run from any folder)"
        )
    return {
        "name": "Global CLI Commands",
        "ok": True,
        "detail": detail,
        "fix": "",
    }


def _check_logging_and_cleanup(cfg: PerlaConfig) -> dict[str, Any]:
    if not cfg.logging.enabled:
        return {
            "name": "Logging & Auto-Cleanup",
            "ok": True,
            "detail": "Disabled in config (logging.enabled=false)",
            "fix": "",
        }
    log_dir = Path(cfg.logging.dir).expanduser()
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        writable = log_dir.is_dir()
    except OSError:
        writable = False

    health = get_log_health(log_dir=log_dir)
    detail = (
        f"Ready (async write-only: {log_dir}, {health['file_count']} file(s), {health['total_mb']} MB | "
        f"retention={cfg.logging.retention_days}d, max={cfg.logging.max_total_mb}MB, "
        f"every={cfg.logging.cleanup_interval_minutes}m)"
    )
    return {
        "name": "Logging & Auto-Cleanup",
        "ok": writable,
        "detail": detail if writable else f"Cannot write log directory: {log_dir}",
        "fix": "" if writable else f"Check directory permissions for {log_dir}",
    }


def run_doctor(config_path: Path, check_screen: bool = True) -> dict[str, Any]:
    """Run all readiness checks and return structured diagnostic results."""
    base_dir = resolve_base_dir(config_path)
    cfg = load_config(str(config_path))
    checks: list[dict[str, Any]] = []

    # 1. Microphone & resolved input device
    mic_ok, mic_detail = AudioCapture.check_microphone()
    cap = AudioCapture(
        sample_rate=cfg.audio.sample_rate,
        device=cfg.audio.device,
        prefer_builtin_mic=cfg.audio.prefer_builtin_mic,
    )
    resolved_dev = cap._resolve_input_device()
    mic_fix = (
        "Windows Settings > Privacy & security > Microphone -> enable desktop apps"
        if sys.platform == "win32"
        else "System Settings > Privacy & Security > Microphone -> enable your terminal/VS Code"
    )
    checks.append(
        {
            "name": "Microphone",
            "ok": mic_ok,
            "detail": f"{mic_detail} (active_dev={resolved_dev}, prefer_builtin_mic={cfg.audio.prefer_builtin_mic})",
            "fix": mic_fix if not mic_ok else "",
        }
    )

    # 2. Output speakers vs headphones (barge-in auto mode)
    on_speakers = is_using_builtin_speakers()
    speaker_label = "Built-in Speakers" if sys.platform == "win32" else "MacBook Speakers"
    if not cfg.conversation.barge_in:
        barge_mode = "disabled"
    elif on_speakers:
        if cfg.conversation.barge_in_headphones_only or cfg.conversation.barge_in_speaker_mode == "off":
            barge_mode = f"paused on {speaker_label} (headphones only)"
        elif cfg.conversation.barge_in_speaker_mode == "adaptive":
            barge_mode = "adaptive speaker-safe (pause-gap + echo-spike)"
        else:
            barge_mode = "always active"
    else:
        barge_mode = "active (headphones/external)"
    checks.append(
        {
            "name": "Audio Output & Barge-in",
            "ok": True,
            "detail": f"{speaker_label if on_speakers else 'Headphones/External'} | barge-in: {barge_mode}",
            "fix": "",
        }
    )

    if sys.platform == "win32":
        # 3. Screen Capture (Pillow)
        if check_screen:
            img, err = capture_screen(keep_last=5)
            if img is not None:
                try:
                    img.unlink()
                except OSError:
                    pass
                checks.append(
                    {
                        "name": "Screen Capture",
                        "ok": True,
                        "detail": "Ready (PIL.ImageGrab works silently)",
                        "fix": "",
                    }
                )
            else:
                checks.append(
                    {
                        "name": "Screen Capture",
                        "ok": False,
                        "detail": err or "Screen capture failed",
                        "fix": "uv pip install pillow",
                    }
                )

        # 4. Faster-Whisper STT
        fw_ok = importlib.util.find_spec("faster_whisper") is not None
        fw_dev, fw_ctype = select_device_and_compute_type()
        fw_model = map_mlx_model_to_faster_whisper(cfg.stt.model)
        checks.append(
            {
                "name": "Faster-Whisper STT",
                "ok": fw_ok,
                "detail": (
                    f"Ready (model={fw_model}, device={fw_dev}, compute_type={fw_ctype})"
                    if fw_ok
                    else "faster-whisper not installed"
                ),
                "fix": "" if fw_ok else "uv pip install faster-whisper",
            }
        )

        # 5. Silero ONNX VAD
        vad_path = find_silero_vad_model(base_dir)
        checks.append(
            {
                "name": "Silero ONNX VAD",
                "ok": vad_path is not None,
                "detail": f"Ready ({vad_path.name})" if vad_path else "silero_vad.onnx not found",
                "fix": "Place silero_vad.onnx in models/" if not vad_path else "",
            }
        )

        # 6. TTS engine (Edge TTS / Kokoro / Sherpa Offline)
        tts_engine = cfg.tts.engine.lower()
        if tts_engine == "kokoro":
            m_ok = (base_dir / "models" / "kokoro-v1.0.onnx").is_file()
            checks.append(
                {
                    "name": "TTS Engine",
                    "ok": m_ok,
                    "detail": (
                        f"Kokoro Offline ({cfg.tts.voice}, lang={cfg.tts.lang})"
                        if m_ok
                        else "Kokoro model missing in models/"
                    ),
                    "fix": "" if m_ok else "Models auto-download on first start",
                }
            )
        elif tts_engine in ("sherpa", "sherpa-offline", "sherpa_offline"):
            checks.append(_check_sherpa_offline_tts(cfg))
        else:
            edge_mod_ok = importlib.util.find_spec("edge_tts") is not None
            ff_ok = bool(shutil.which("ffmpeg"))
            tts_ok = edge_mod_ok and ff_ok
            detail = (
                f"Edge Neural ({cfg.tts.edge_voice}, rate={cfg.tts.edge_rate})"
                if tts_ok
                else ("edge-tts missing" if not edge_mod_ok else "ffmpeg missing for Edge TTS")
            )
            fix = "" if tts_ok else ("uv pip install edge-tts" if not edge_mod_ok else "winget install Gyan.FFmpeg")
            checks.append(
                {
                    "name": "TTS Engine",
                    "ok": tts_ok,
                    "detail": detail,
                    "fix": fix,
                }
            )

        # 7. Windows HUD (Tkinter)
        tk_ok = importlib.util.find_spec("tkinter") is not None
        checks.append(
            {
                "name": "Windows HUD",
                "ok": tk_ok,
                "detail": "Ready (perla.ui.windows_hud Tkinter Floating Pearl Orb)"
                if tk_ok
                else "tkinter not available in this Python build",
                "fix": "" if tk_ok else "Install Python from python.org with Tcl/Tk enabled",
            }
        )

        # 8. Windows ConPTY (pywinpty)
        winpty_ok = importlib.util.find_spec("winpty") is not None
        checks.append(
            {
                "name": "Windows ConPTY (pywinpty)",
                "ok": winpty_ok,
                "detail": "Ready (pywinpty installed for live TUI wrapper)"
                if winpty_ok
                else "pywinpty not installed",
                "fix": "" if winpty_ok else "uv pip install pywinpty",
            }
        )

        # 9. CLI Backends
        agy_path = shutil.which("agy")
        claude_path = shutil.which("claude")
        checks.append(
            {
                "name": "CLI Backends",
                "ok": bool(agy_path or claude_path),
                "detail": f"agy={'OK' if agy_path else 'missing'}, claude={'OK' if claude_path else 'missing'}",
                "fix": "" if (agy_path or claude_path) else "Install agy or claude CLI and add it to PATH",
            }
        )

        # 10. Apple FoundationModels, Custom KWS & Voiceprint, Smart Turn, Personal Memory, Second-Brain RAG, Tasks/Routines, MCP & Logging Auto-Cleanup
        checks.append(_check_apple_foundation_models(base_dir))
        checks.append(_check_kws_and_voiceprint(cfg))
        checks.append(_check_smart_turn(cfg, base_dir))
        checks.append(_check_personal_memory(cfg))
        checks.append(_check_second_brain_rag(cfg))
        checks.append(_check_tasks_and_routines(cfg))
        checks.append(_check_mcp_servers())
        checks.append(_check_telegram_bridge(cfg))
        checks.append(_check_global_cli())
        checks.append(_check_logging_and_cleanup(cfg))

        profiler = LatencyProfiler()
        latency = profiler.summarize(limit=20)
        return {
            "ok": all(c["ok"] for c in checks),
            "checks": checks,
            "latency": latency,
        }

    # 3. macOS Screen Recording permission
    if check_screen:
        img, err = capture_screen(keep_last=5)
        if img is not None:
            try:
                img.unlink()
            except OSError:
                pass
            checks.append(
                {
                    "name": "Screen Recording Permission",
                    "ok": True,
                    "detail": "Granted (screencapture -x works silently)",
                    "fix": "",
                }
            )
        else:
            checks.append(
                {
                    "name": "Screen Recording Permission",
                    "ok": False,
                    "detail": err or "Not granted",
                    "fix": "System Settings > Privacy & Security > Screen & System Audio Recording -> enable terminal/VS Code",
                }
            )

    # 4. macOS Accessibility permission (for scroll, click, shortcut instant commands)
    ax_ok = has_accessibility_permission()
    checks.append(
        {
            "name": "Accessibility Permission",
            "ok": ax_ok,
            "detail": "Granted (scroll, click, shortcuts enabled)"
            if ax_ok
            else "Not granted (app launch works; scroll/click/shortcuts need Accessibility)",
            "fix": "System Settings > Privacy & Security > Accessibility -> enable terminal/VS Code"
            if not ax_ok
            else "",
        }
    )

    # 5. Silero ONNX VAD
    vad_path = find_silero_vad_model(base_dir)
    checks.append(
        {
            "name": "Silero ONNX VAD",
            "ok": vad_path is not None,
            "detail": f"Ready ({vad_path.name})" if vad_path else "silero_vad.onnx not found",
            "fix": "Install openwakeword or place silero_vad.onnx in models/" if not vad_path else "",
        }
    )

    # 6. TTS engine
    tts_engine = cfg.tts.engine.lower()
    if tts_engine == "edge":
        ff_ok = bool(shutil.which("ffmpeg"))
        checks.append(
            {
                "name": "TTS Engine",
                "ok": ff_ok,
                "detail": f"Edge Neural ({cfg.tts.edge_voice}, rate={cfg.tts.edge_rate})"
                if ff_ok
                else "ffmpeg missing for Edge TTS",
                "fix": "brew install ffmpeg" if not ff_ok else "",
            }
        )
    elif tts_engine == "qwen3":
        try:
            import mlx_audio  # noqa: F401

            q_ok = True
        except ImportError:
            q_ok = False
        checks.append(
            {
                "name": "TTS Engine",
                "ok": q_ok,
                "detail": f"Qwen3-TTS MLX ({cfg.tts.qwen3_model})"
                if q_ok
                else "mlx-audio not installed for Qwen3-TTS",
                "fix": "" if q_ok else "uv pip install mlx-audio",
            }
        )
    elif tts_engine == "kokoro":
        m_ok = (base_dir / "models" / "kokoro-v1.0.onnx").is_file()
        checks.append(
            {
                "name": "TTS Engine",
                "ok": m_ok,
                "detail": f"Kokoro Offline ({cfg.tts.voice}, lang={cfg.tts.lang})"
                if m_ok
                else "Kokoro model missing in models/",
                "fix": "" if m_ok else "Models auto-download on first start",
            }
        )
    elif tts_engine in ("sherpa", "sherpa-offline", "sherpa_offline"):
        checks.append(_check_sherpa_offline_tts(cfg))
    else:
        checks.append(
            {
                "name": "TTS Engine",
                "ok": True,
                "detail": f"macOS say ({cfg.tts.macos_voice})",
                "fix": "",
            }
        )

    # 7. Native Floating HUD + Hotkeys & Hardware AEC
    hud_bin = base_dir / "ui" / "perla-hud"
    checks.append(
        {
            "name": "Floating HUD & Hotkeys",
            "ok": hud_bin.is_file(),
            "detail": "Compiled (⌥Space PTT, ⌥⇧M mute, ⌥⇧S stop)"
            if hud_bin.is_file()
            else "ui/perla-hud binary missing",
            "fix": "swiftc ui/PerlaHUD.swift -o ui/perla-hud -framework Cocoa -framework Carbon -framework QuartzCore"
            if not hud_bin.is_file()
            else "",
        }
    )

    aec_bin = base_dir / "ui" / "perla-aec"
    aec_ok = aec_bin.is_file() or not cfg.audio.hardware_aec
    checks.append(
        {
            "name": "Hardware AEC (VoiceProcessingIO)",
            "ok": aec_ok,
            "detail": (
                "Compiled (ui/perla-aec, Gemini-Live style speaker echo cancellation)"
                if aec_bin.is_file()
                else "Disabled in config (PortAudio fallback)"
            ),
            "fix": ""
            if aec_ok
            else "swiftc ui/PerlaAEC.swift -o ui/perla-aec -framework AudioToolbox -framework CoreAudio -framework Foundation",
        }
    )

    stt_engine_mode = (cfg.stt.engine or "hybrid").strip().lower()
    stt_bin = base_dir / "ui" / "perla-stt"
    if stt_engine_mode == "whisper":
        checks.append(
            {
                "name": "Streaming STT (macOS SpeechAnalyzer)",
                "ok": True,
                "detail": "Disabled in config (stt.engine=whisper; using MLX Whisper only)",
                "fix": "",
            }
        )
    else:
        apple_probe = AppleSpeechSTTEngine(
            binary_path=stt_bin,
            locale=cfg.stt.apple_locale,
            engine_mode=stt_engine_mode,
            streaming_partials=cfg.stt.streaming_partials,
        )
        stt_ok, stt_detail, _ = apple_probe.check_available()
        checks.append(
            {
                "name": "Streaming STT (macOS SpeechAnalyzer)",
                "ok": stt_ok,
                "detail": (
                    f"{stt_detail} | engine={stt_engine_mode}, partials={'on' if cfg.stt.streaming_partials else 'off'}"
                    if stt_ok
                    else f"{stt_detail} (automatic Whisper MLX fallback active)"
                ),
                "fix": ""
                if stt_ok
                else "swiftc -parse-as-library -O ui/PerlaSTT.swift -o ui/perla-stt -framework Speech -framework AVFAudio -framework Foundation",
            }
        )

    # 8. CLI Backends
    agy_path = shutil.which("agy") or (
        str(Path.home() / ".local/bin/agy") if (Path.home() / ".local/bin/agy").is_file() else None
    )
    claude_path = shutil.which("claude") or (
        str(Path.home() / ".local/bin/claude")
        if (Path.home() / ".local/bin/claude").is_file()
        else None
    )
    checks.append(
        {
            "name": "CLI Backends",
            "ok": bool(agy_path or claude_path),
            "detail": f"agy={'OK' if agy_path else 'missing'}, claude={'OK' if claude_path else 'missing'}",
            "fix": "" if (agy_path or claude_path) else "Install agy or claude CLI",
        }
    )

    # 9. Apple FoundationModels, Custom KWS & Voiceprint, Smart Turn, Personal Memory, Second-Brain RAG, Everyday Tasks/Routines, MCP & Logging Auto-Cleanup
    checks.append(_check_apple_foundation_models(base_dir))
    checks.append(_check_kws_and_voiceprint(cfg))
    checks.append(_check_smart_turn(cfg, base_dir))
    checks.append(_check_personal_memory(cfg))
    checks.append(_check_second_brain_rag(cfg))
    checks.append(_check_tasks_and_routines(cfg))
    checks.append(_check_mcp_servers())
    checks.append(_check_telegram_bridge(cfg))
    checks.append(_check_global_cli())
    checks.append(_check_logging_and_cleanup(cfg))

    profiler = LatencyProfiler()
    latency = profiler.summarize(limit=20)
    return {
        "ok": all(c["ok"] for c in checks if c["name"] != "Accessibility Permission"),
        "checks": checks,
        "latency": latency,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="perla-doctor — Check Perla permissions, audio, STT, VAD, TTS, HUD, and latency",
        prog="perla-doctor",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (auto-resolved if omitted)",
    )
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    parser.add_argument(
        "--install-global",
        action="store_true",
        help="Install global Perla CLI commands (perla-live, perla-setup, perla-doctor, etc.) on PATH",
    )
    parser.add_argument(
        "--uninstall-global",
        action="store_true",
        help="Remove global Perla CLI symlinks/shims and PATH marker block",
    )
    parser.add_argument(
        "--no-screen-check",
        action="store_true",
        help="Skip live screencapture permission probe",
    )
    parser.add_argument(
        "--install-autostart",
        action="store_true",
        help="Install opt-in login autostart (macOS LaunchAgent / Windows Startup headless launcher)",
    )
    parser.add_argument(
        "--uninstall-autostart",
        action="store_true",
        help="Remove opt-in login autostart launcher",
    )
    parser.add_argument(
        "--setup-mcp",
        nargs="*",
        metavar="PRESET",
        default=None,
        help="Add opt-in starter MCP server templates to ~/.perla/mcp_servers.json (preserves existing servers)",
    )
    parser.add_argument(
        "--mcp-config",
        default=str(DEFAULT_MCP_CONFIG_PATH),
        help="Custom path to mcp_servers.json (used with --setup-mcp)",
    )
    parser.add_argument(
        "--enroll-voice",
        action="store_true",
        help="Record 6 short voice samples locally and save a voiceprint (~/.perla/voiceprints/<name>.npy)",
    )
    parser.add_argument(
        "--clear-voiceprint",
        action="store_true",
        help="Delete one person's voiceprint (with --name) or ALL stored voiceprints",
    )
    parser.add_argument(
        "--name",
        metavar="NAME",
        default=None,
        help="Person for --enroll-voice / --clear-voiceprint (default: wake.voiceprint_owner_name)",
    )
    parser.add_argument(
        "--list-voiceprints",
        action="store_true",
        help="List everyone enrolled in the multi-user voiceprint lock",
    )
    parser.add_argument(
        "--record-voice-ref",
        action="store_true",
        help="Record a 3-20s voice-cloning reference WAV for a Voice Studio persona (~/.perla/voices/<persona>.wav)",
    )
    parser.add_argument(
        "--persona",
        metavar="NAME",
        default="perla",
        help="Persona name for --record-voice-ref (default: perla)",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=10.0,
        help="Recording duration in seconds for --record-voice-ref (clamped 3-20s, default: 10.0)",
    )
    parser.add_argument(
        "--list-personas",
        action="store_true",
        help="List built-in and custom Voice Studio personas with ref-audio status",
    )
    parser.add_argument(
        "--index-folder",
        metavar="PATH",
        default=None,
        help="Add a local folder to rag.folders in config.yaml and incrementally index it for Second Brain RAG",
    )
    parser.add_argument(
        "--import-skill",
        metavar="PATH",
        default=None,
        help="Security-scan and import an Open SKILL.md into connectors.skills_dir (rejects malicious/quarantined skills)",
    )
    parser.add_argument(
        "--list-skills",
        action="store_true",
        help="List safe and quarantined skills in connectors.skills_dir",
    )
    parser.add_argument(
        "--sync-connectors",
        action="store_true",
        help="Sync enabled zero-OAuth local connectors (Apple Notes, Obsidian vaults) into Second Brain RAG",
    )
    parser.add_argument(
        "--setup-models",
        nargs="*",
        metavar="MODEL",
        default=None,
        help="Download & SHA-256 verify neural voice models into ~/.perla/models/ (kws, voiceprint, smart-turn, offline-tts; default: core pack)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite already installed models (used with --setup-models)",
    )
    parser.add_argument(
        "--wizard",
        action="store_true",
        help="Run the 60-second interactive setup wizard (API keys, wake phrase, default voice mode)",
    )
    parser.add_argument(
        "--install-shell-hook",
        action="store_true",
        help="Install opt-in Universal Terminal shell hook (zsh/bash/powershell)",
    )
    parser.add_argument(
        "--uninstall-shell-hook",
        action="store_true",
        help="Remove opt-in Universal Terminal shell hook from your shell RC file",
    )
    parser.add_argument(
        "--shell",
        choices=("zsh", "bash", "powershell"),
        default=None,
        help="Target shell for --install-shell-hook / --uninstall-shell-hook (auto-detected if omitted)",
    )
    args = parser.parse_args()

    if args.install_global:
        res = install_global_commands()
        print(res.get("message", ""))
        sys.exit(0 if res.get("ok") else 1)
    if args.uninstall_global:
        res = uninstall_global_commands()
        print(res.get("message", ""))
        sys.exit(0 if res.get("ok") else 1)

    cfg_path = Path(args.config).expanduser() if args.config else resolve_default_config_path()
    if args.install_shell_hook or args.uninstall_shell_hook:
        from perla.actions.shell_hook import install_shell_hook

        events_path = None
        if cfg_path.is_file():
            try:
                cfg_for_hook = load_config(str(cfg_path))
                events_path = cfg_for_hook.shell_hook.events_path
            except Exception:
                events_path = None

        res = install_shell_hook(
            shell=args.shell,
            events_path=events_path,
            uninstall=bool(args.uninstall_shell_hook),
        )
        print(res.get("message", ""))
        sys.exit(0 if res.get("ok") else 1)
    if args.wizard:
        from perla.setup_wizard import run_setup_wizard

        res = run_setup_wizard(config_path=cfg_path, doctor_fn=run_doctor)
        sys.exit(0 if res.get("ok") else 1)
    if args.setup_models is not None:
        ok, msg = _setup_models_cli(args.setup_models, force=args.force)
        print(msg)
        sys.exit(0 if ok else 1)
    if args.index_folder:
        ok, msg = _index_folder_cli(cfg_path, args.index_folder)
        print(msg)
        sys.exit(0 if ok else 1)
    if args.import_skill:
        cfg = load_config(str(cfg_path))
        ok, msg = _import_skill_cli(cfg, args.import_skill)
        print(msg)
        sys.exit(0 if ok else 1)
    if args.list_skills:
        cfg = load_config(str(cfg_path))
        print(_list_skills_cli(cfg))
        sys.exit(0)
    if args.sync_connectors:
        cfg = load_config(str(cfg_path))
        ok, msg = _sync_connectors_cli(cfg)
        print(msg)
        sys.exit(0 if ok else 1)
    if args.enroll_voice:
        cfg = load_config(str(cfg_path))
        ok, msg = _enroll_voice_cli(cfg, name=args.name, base_dir=resolve_base_dir(cfg_path))
        print(msg)
        sys.exit(0 if ok else 1)
    if args.clear_voiceprint:
        cfg = load_config(str(cfg_path))
        vp = _voiceprint_registry(cfg)
        try:
            removed = vp.clear(args.name)
        except ValueError as exc:
            print(exc)
            sys.exit(1)
        print(
            f"Cleared voiceprint(s): {', '.join(removed)}"
            if removed
            else f"No matching voiceprint found in {vp.voiceprints_dir}"
        )
        sys.exit(0)
    if args.list_voiceprints:
        cfg = load_config(str(cfg_path))
        st = _voiceprint_registry(cfg).status_summary()
        if not st["speakers"]:
            print("No voiceprints enrolled. Run `perla-doctor --enroll-voice --name <name>`.")
        for sp in st["speakers"]:
            print(
                f"- {sp['name']}: {sp['sample_count']} samples, auto-learned {sp['adapted_count']}x, "
                f"enrolled {sp['enrolled_at']} ({sp['engine']})"
            )
        sys.exit(0)
    if args.record_voice_ref:
        cfg = load_config(str(cfg_path))
        ok, msg = _record_voice_ref_cli(
            cfg,
            persona=args.persona,
            seconds=args.seconds,
            voices_dir=Path(cfg.tts.voices_dir).expanduser(),
            base_dir=resolve_base_dir(cfg_path),
        )
        print(msg)
        sys.exit(0 if ok else 1)
    if args.list_personas:
        cfg = load_config(str(cfg_path))
        personas_path = Path(cfg.tts.personas_path).expanduser()
        state_path = personas_path.parent / "persona_state.json"
        voices_dir = Path(cfg.tts.voices_dir).expanduser()
        mgr = VoicePersonaManager(
            personas_path=personas_path,
            state_path=state_path,
            voices_dir=voices_dir,
            default_persona=cfg.tts.default_persona,
        )
        st = mgr.status_summary()
        print(f"Active persona: {st['active']} | Voices dir: {st['voices_dir']}")
        for p in st["personas"]:
            marker = "*" if p["active"] else " "
            kind = "custom" if p["custom"] else "builtin"
            ref_lbl = f"ref={p['ref_audio_path']}" if p["has_ref_audio"] else "ref=none"
            print(
                f"{marker} {p['name']} ({p['display_name']}, {kind}): "
                f"{p['edge_voice']} rate={p['rate']} pitch={p['pitch']} "
                f"exag={p['chatterbox_exaggeration']:.2f} | {ref_lbl}"
            )
        sys.exit(0)
    if args.setup_mcp is not None:
        ok, target, msg = setup_mcp_config(args.setup_mcp, config_path=Path(args.mcp_config))
        print(msg)
        sys.exit(0 if ok else 1)
    if args.install_autostart:
        ok, target, msg = install_autostart(config_path=cfg_path)
        print(msg)
        sys.exit(0 if ok else 1)
    if args.uninstall_autostart:
        ok, target, msg = uninstall_autostart()
        print(msg)
        sys.exit(0 if ok else 1)

    report = run_doctor(cfg_path, check_screen=not args.no_screen_check)
    if args.json:
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["ok"] else 1)

    print("Perla Doctor Report")
    print("=" * 60)
    for c in report["checks"]:
        mark = "OK  " if c["ok"] else "WARN"
        print(f"[{mark}] {c['name']}: {c['detail']}")
        if c["fix"]:
            print(f"       Fix: {c['fix']}")

    lat = report["latency"]
    if lat.get("count", 0) > 0:
        print("\nLatency Summary (last", lat["count"], "turns):")
        for metric in ("stt_ms", "llm_ms", "tts_first_ms", "total_ms"):
            if metric in lat:
                m = lat[metric]
                print(f"  {metric:12s} median={m['median']}ms  avg={m['avg']}ms  max={m['max']}ms")
    else:
        print("\nLatency Summary: No turns recorded yet (~/.cache/perla/latency.jsonl)")

    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
