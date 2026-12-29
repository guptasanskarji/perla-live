"""Dataclass configuration schema and YAML + environment loader for Perla."""

from __future__ import annotations

import errno
import math
import os
import tempfile
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional, TypeVar

import yaml

T = TypeVar("T")


def resolve_base_dir(
    config_path: Path,
    *,
    repo_root: Optional[Path] = None,
    bundled_dir: Optional[Path] = None,
) -> Path:
    """Resolve Perla's asset/helper base directory (`ui/`, `assets/`, `models/`).

    Resolution order:
      1. `config_path.parent` if `(config_path.parent / "ui").is_dir()` or
         `(config_path.parent / "assets").is_dir()`.
      2. Editable repository root (`Path(__file__).resolve().parent.parent`) if it
         contains `ui/` or `assets/`.
      3. Wheel-bundled `perla/_bundled` directory if it exists.
      4. Fallback: `config_path.parent` if `config_path.exists()` else `Path.cwd()`.
    """
    cfg_path = Path(config_path).expanduser()
    cfg_parent = cfg_path.parent
    if (cfg_parent / "ui").is_dir() or (cfg_parent / "assets").is_dir():
        return cfg_parent

    effective_repo = (
        Path(repo_root).expanduser()
        if repo_root is not None
        else Path(__file__).resolve().parent.parent
    )
    if (effective_repo / "ui").is_dir() or (effective_repo / "assets").is_dir():
        return effective_repo

    effective_bundled = (
        Path(bundled_dir).expanduser()
        if bundled_dir is not None
        else (Path(__file__).resolve().parent / "_bundled")
    )
    if effective_bundled.exists():
        return effective_bundled

    return cfg_parent if cfg_path.exists() else Path.cwd()


def resolve_default_config_path(
    *,
    repo_root: Optional[Path] = None,
    user_config_path: Optional[Path] = None,
    bundled_config_path: Optional[Path] = None,
) -> Path:
    """Resolve the default `config.yaml` path independently of the current working directory.

    Resolution order:
      1. Editable repo-root `<repo>/config.yaml` if present (preserves editable-install behavior).
      2. Per-user `~/.perla/config.yaml` if already present (including symlinks).
      3. Wheel-bundled `perla/_bundled/config.yaml` -> atomically & non-clobberingly copied
         (`0600` on POSIX) to `~/.perla/config.yaml` and returned.
      4. Fallback: `<repo>/config.yaml`.
    """
    repo_cfg = (
        Path(repo_root).expanduser()
        if repo_root is not None
        else Path(__file__).resolve().parent.parent
    ) / "config.yaml"
    if repo_cfg.is_file():
        return repo_cfg

    user_cfg = (
        Path(user_config_path).expanduser()
        if user_config_path is not None
        else (Path.home() / ".perla" / "config.yaml")
    )
    if user_cfg.is_file() or user_cfg.is_symlink():
        return user_cfg

    bundled_cfg = (
        Path(bundled_config_path).expanduser()
        if bundled_config_path is not None
        else (Path(__file__).resolve().parent / "_bundled" / "config.yaml")
    )
    if bundled_cfg.is_file():
        content = bundled_cfg.read_text(encoding="utf-8")
        user_cfg.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            try:
                os.chmod(user_cfg.parent, 0o700)
            except OSError:
                pass
            fd, tmp_name = tempfile.mkstemp(
                dir=str(user_cfg.parent),
                prefix=f".{user_cfg.name}.",
            )
            tmp_path = Path(tmp_name)
            try:
                try:
                    os.fchmod(fd, 0o600)
                except OSError:
                    pass
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(content)
                try:
                    os.link(str(tmp_path), str(user_cfg))
                except FileExistsError:
                    pass
                except OSError as exc:
                    if exc.errno not in (
                        errno.EPERM,
                        errno.ENOTSUP,
                        errno.EOPNOTSUPP,
                        errno.EXDEV,
                    ):
                        raise
                    try:
                        excl_fd = os.open(
                            str(user_cfg),
                            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                            0o600,
                        )
                    except FileExistsError:
                        pass
                    else:
                        try:
                            os.fchmod(excl_fd, 0o600)
                        except OSError:
                            pass
                        with os.fdopen(excl_fd, "w", encoding="utf-8") as fh:
                            fh.write(content)
            finally:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        else:
            try:
                fd = os.open(
                    str(user_cfg),
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                )
            except FileExistsError:
                pass
            else:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(content)
        return user_cfg

    return repo_cfg


@dataclass
class WakeConfig:
    mode: str = "phrase"
    phrase: str = "hey perla"
    aliases: list[str] = field(
        default_factory=lambda: [
            "hey pearla",
            "hey parla",
            "hey purla",
            "hey paula",
            "hey perler",
            "a perla",
            "perla",
        ]
    )
    speech_threshold: float = 0.004
    min_speech_seconds: float = 0.25
    end_silence_seconds: float = 0.75
    model: str = "hey_perla"
    threshold: float = 0.5
    inference_framework: str = "onnx"
    kws_engine: str = "auto"
    keywords_file: str = "~/.perla/keywords.txt"
    sherpa_kws_model_dir: Optional[str] = None
    kws_model_path: Optional[str] = None
    kws_threshold: float = 0.5
    kws_cooldown_seconds: float = 1.5
    skip_wake_model_when_kws_ready: bool = True
    voiceprint_enabled: bool = False
    voiceprint_path: str = "~/.perla/voiceprint.npy"
    # Multi-user lock: one `<name>.npy` per person; the legacy voiceprint_path is imported as owner_name
    voiceprints_dir: str = ""  # empty = "<voiceprint_path folder>/voiceprints"
    voiceprint_owner_name: str = "owner"
    voiceprint_threshold: float = 0.72
    voiceprint_model_path: Optional[str] = None
    # Owner auto-learn: refine the voiceprint from clips that pass the gate AND lead to a real command
    voiceprint_auto_learn: bool = False
    voiceprint_learn_min_score: float = 0.45

    def __post_init__(self) -> None:
        raw = str(self.voiceprint_owner_name or "").strip().lower().replace(" ", "_")
        if (
            not raw
            or not all((c.isascii() and c.isalnum()) or c in "_-" for c in raw)
            or not (raw[0].isascii() and raw[0].isalnum())
        ):
            raw = "owner"
        self.voiceprint_owner_name = raw[:32]
        self.voiceprint_learn_min_score = (
            0.45 if self.voiceprint_learn_min_score is None else float(self.voiceprint_learn_min_score)
        )


@dataclass
class STTConfig:
    engine: str = "hybrid"
    smart_hybrid: bool = True
    streaming_partials: bool = True
    smart_turn_enabled: bool = True
    smart_turn_model_path: Optional[str] = None
    smart_turn_threshold: float = 0.55
    apple_locale: str = "en_IN"
    model: str = "mlx-community/whisper-large-v3-turbo"
    wake_model: Optional[str] = "mlx-community/whisper-small-mlx"
    idle_unload_seconds: float = 300.0
    mlx_cache_limit_mb: int = 64
    batch_size: int = 12
    language: Optional[str] = None
    task: str = "transcribe"
    romanize_devanagari: bool = True
    initial_prompt: Optional[str] = (
        "Hey Perla, ye code check kar do aur batao kya error hai. "
        "Switch to Claude, switch to AGY, brief mode on, study mode on, focus mode on, go to sleep."
    )


@dataclass
class TTSConfig:
    engine: str = "edge"
    edge_voice: str = "en-IN-NeerjaExpressiveNeural"
    edge_rate: str = "+2%"
    dynamic_prosody: bool = True
    sarvam_model: str = "bulbul:v2"
    sarvam_speaker: str = "anushka"
    sarvam_language: str = "hi-IN"
    chatterbox_model: str = "mlx-community/chatterbox-multilingual-4bit"
    chatterbox_ref_audio: Optional[str] = None
    chatterbox_lang_code: str = "hi"
    chatterbox_exaggeration: float = 0.5
    chatterbox_idle_unload_seconds: float = 120.0
    qwen3_model: str = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit"
    qwen3_voice: Optional[str] = None
    qwen3_instruct: str = (
        "A warm, friendly young Indian woman speaking naturally and cheerfully "
        "in a clear, relaxed conversational tone."
    )
    qwen3_lang: str = "auto"
    qwen3_idle_unload_seconds: float = 0.0
    qwen3_streaming_interval: float = 0.5
    qwen3_dual_script_hinglish: bool = False
    qwen3_temperature: Optional[float] = 0.6
    qwen3_top_p: Optional[float] = 0.85
    qwen3_repetition_penalty: Optional[float] = 1.08
    voice: str = "af_heart"
    speed: float = 1.05
    lang: str = "en-us"
    macos_voice: str = "Lekha"
    macos_rate: int = 200
    fallback_to_macos_say: bool = True
    offline_model_dir: Optional[str] = None
    offline_tts_speaker: Optional[str] = None
    pty_backchannels: bool = False
    default_persona: str = "perla"
    personas_path: str = "~/.perla/personas.yaml"
    voices_dir: str = "~/.perla/voices"

    def __post_init__(self) -> None:
        raw_persona = str(self.default_persona or "").strip().lower()
        if (
            not raw_persona
            or len(raw_persona) > 32
            or not (raw_persona[0].isascii() and raw_persona[0].isalnum())
            or not all((c.isascii() and c.isalnum()) or c in "_-" for c in raw_persona)
        ):
            raw_persona = "perla"
        self.default_persona = raw_persona
        raw_personas = str(self.personas_path).strip() if self.personas_path else ""
        self.personas_path = raw_personas if raw_personas else "~/.perla/personas.yaml"
        raw_voices = str(self.voices_dir).strip() if self.voices_dir else ""
        self.voices_dir = raw_voices if raw_voices else "~/.perla/voices"
        try:
            if self.qwen3_streaming_interval is None or isinstance(
                self.qwen3_streaming_interval, bool
            ):
                self.qwen3_streaming_interval = 0.5
            else:
                val = float(self.qwen3_streaming_interval)
                self.qwen3_streaming_interval = (
                    max(0.1, min(10.0, val)) if math.isfinite(val) else 0.5
                )
        except (TypeError, ValueError):
            self.qwen3_streaming_interval = 0.5
        self.qwen3_dual_script_hinglish = (
            False
            if self.qwen3_dual_script_hinglish is None
            else bool(self.qwen3_dual_script_hinglish)
        )
        if self.qwen3_temperature is not None:
            try:
                if isinstance(self.qwen3_temperature, bool):
                    self.qwen3_temperature = 0.6
                else:
                    val = float(self.qwen3_temperature)
                    self.qwen3_temperature = (
                        max(0.0, min(2.0, val)) if math.isfinite(val) else 0.6
                    )
            except (TypeError, ValueError):
                self.qwen3_temperature = 0.6
        if self.qwen3_top_p is not None:
            try:
                if isinstance(self.qwen3_top_p, bool):
                    self.qwen3_top_p = 0.85
                else:
                    val = float(self.qwen3_top_p)
                    self.qwen3_top_p = (
                        max(0.05, min(1.0, val)) if math.isfinite(val) else 0.85
                    )
            except (TypeError, ValueError):
                self.qwen3_top_p = 0.85
        if self.qwen3_repetition_penalty is not None:
            try:
                if isinstance(self.qwen3_repetition_penalty, bool):
                    self.qwen3_repetition_penalty = 1.08
                else:
                    val = float(self.qwen3_repetition_penalty)
                    self.qwen3_repetition_penalty = (
                        max(1.0, min(2.0, val)) if math.isfinite(val) else 1.08
                    )
            except (TypeError, ValueError):
                self.qwen3_repetition_penalty = 1.08


@dataclass
class ConversationConfig:
    mode: str = "vad"
    silence_threshold: float = 0.004
    silence_duration: float = 1.25
    initial_timeout: float = 8.0
    follow_up_timeout: float = 15.0
    max_listen_seconds: float = 35.0
    continuous_mode: bool = True
    vad_enabled: bool = True
    vad_threshold: float = 0.40
    barge_in: bool = True
    barge_in_headphones_only: bool = False
    barge_in_speaker_mode: str = "adaptive"
    barge_in_rms_threshold: float = 0.030
    barge_in_vad_threshold: float = 0.65
    barge_in_speaker_min_rms: float = 0.045
    barge_in_speaker_vad_threshold: float = 0.72
    barge_in_speaker_spike_ratio: float = 1.9
    barge_in_frames: int = 3
    barge_in_grace_seconds: float = 0.45
    hot_reload: bool = True
    auto_persona: bool = True
    default_mode: str = "normal"
    # Speak every reply in full (like Study mode) instead of a crisp 1-4 sentence takeaway
    full_speech: bool = False

    def __post_init__(self) -> None:
        raw = str(self.default_mode or "normal").strip().lower()
        self.default_mode = raw if raw in ("normal", "brief", "study", "drill", "focus") else "normal"


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    chunk_size: int = 1280
    device: Optional[int | str] = None
    prefer_builtin_mic: bool = True
    hardware_aec: bool = True


@dataclass
class GatewayConfig:
    active_backend: str = "agy"
    voice_style_prompt: bool = True
    timeout: int = 180
    backends: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {
            "agy": {"kind": "agy", "binary": "agy", "extra_args": [], "aliases": ["antigravity", "gemini"]},
            "claude": {"kind": "claude", "binary": "claude", "extra_args": [], "aliases": ["claude code"]},
        }
    )


@dataclass
class UIConfig:
    enabled: bool = True
    position: str = "top-right"


@dataclass
class CuesConfig:
    enabled: bool = True
    wake_detected: str = "assets/ding.wav"
    sending: str = "assets/send.wav"
    error: str = "assets/error.wav"


@dataclass
class LoggingConfig:
    enabled: bool = True
    dir: str = "~/.perla/logs"
    level: str = "INFO"
    retention_days: int = 7
    max_file_mb: float = 5.0
    backup_count: int = 3
    max_total_mb: float = 25.0
    cleanup_interval_minutes: int = 60
    max_events_lines: int = 2000


@dataclass
class BrainConfig:
    provider: str = "auto"
    fallback_order: list[str] = field(default_factory=lambda: ["groq", "gemini", "nvidia", "ollama"])
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.6
    max_tokens: int = 512
    timeout_seconds: float = 30.0
    max_history_turns: int = 12
    max_tool_rounds: int = 3
    backchannels_enabled: bool = False
    backchannel_delay_ms: int = 750
    secrets_file: str = "~/.perla/secrets.env"
    sessions_dir: str = "~/.perla/sessions"
    complexity_routing: bool = True
    local_first_simple: bool = True
    hedged_failover: bool = False
    hedged_patience_ms: int = 1500
    taint_tracking: bool = True
    loop_guard: bool = True
    tool_output_compression: bool = True
    savings_stats_path: str = "~/.perla/savings_stats.json"

    def __post_init__(self) -> None:
        self.complexity_routing = True if self.complexity_routing is None else bool(self.complexity_routing)
        self.local_first_simple = True if self.local_first_simple is None else bool(self.local_first_simple)
        self.hedged_failover = False if self.hedged_failover is None else bool(self.hedged_failover)
        try:
            if self.hedged_patience_ms is None or isinstance(self.hedged_patience_ms, bool):
                self.hedged_patience_ms = 1500
            else:
                val = float(self.hedged_patience_ms)
                if not math.isfinite(val):
                    self.hedged_patience_ms = 1500
                else:
                    self.hedged_patience_ms = max(100, min(15000, int(val)))
        except (TypeError, ValueError, OverflowError):
            self.hedged_patience_ms = 1500
        self.taint_tracking = True if self.taint_tracking is None else bool(self.taint_tracking)
        self.loop_guard = True if self.loop_guard is None else bool(self.loop_guard)
        self.tool_output_compression = (
            True if self.tool_output_compression is None else bool(self.tool_output_compression)
        )
        raw_savings = str(self.savings_stats_path).strip() if self.savings_stats_path else ""
        self.savings_stats_path = raw_savings if raw_savings else "~/.perla/savings_stats.json"


@dataclass
class MemoryConfig:
    enabled: bool = True
    auto_inject: bool = True
    max_context_items: int = 3
    max_context_chars: int = 320
    vault_dir: str = "~/.perla/vault"

    def __post_init__(self) -> None:
        raw_vault = str(self.vault_dir).strip() if self.vault_dir else ""
        self.vault_dir = raw_vault if raw_vault else "~/.perla/vault"


@dataclass
class WeatherConfig:
    default_city: str = "New Delhi"


@dataclass
class ProactiveConfig:
    enabled: bool = True
    morning_briefing: bool = True
    morning_start_hour: int = 7
    pre_meeting_minutes: int = 5
    break_interval_minutes: int = 90
    tick_seconds: int = 30


@dataclass
class FocusGuardianConfig:
    enabled: bool = False
    distracting_sites: list[str] = field(default_factory=list)
    nudge_after_seconds: int = 60
    nudge_cooldown_seconds: int = 300
    stats_path: str = "~/.perla/focus_stats.json"

    def __post_init__(self) -> None:
        if isinstance(self.distracting_sites, str):
            self.distracting_sites = [s.strip() for s in self.distracting_sites.split(",") if s.strip()]
        elif not isinstance(self.distracting_sites, list):
            self.distracting_sites = []
        self.nudge_after_seconds = (
            60 if self.nudge_after_seconds is None else max(0, int(self.nudge_after_seconds))
        )
        self.nudge_cooldown_seconds = (
            300
            if self.nudge_cooldown_seconds is None
            else max(0, int(self.nudge_cooldown_seconds))
        )
        if not self.stats_path:
            self.stats_path = "~/.perla/focus_stats.json"


@dataclass
class MeetingsConfig:
    enabled: bool = True
    dir: str = "~/.perla/meetings"
    chunk_seconds: int = 30


@dataclass
class TelegramBridgeConfig:
    enabled: bool = False
    voice_replies: bool = True
    poll_timeout: int = 25
    route_to_agy: bool = True
    agy_timeout_seconds: float = 90.0
    inline_controls: bool = True
    approval_timeout_seconds: int = 120
    send_file_allowed_dirs: list[str] = field(
        default_factory=lambda: ["~/Documents", "~/Desktop", "~/Downloads"]
    )
    max_outbound_file_mb: int = 45
    laptop_control: bool = False
    travel_min_battery: int = 20
    travel_quit_apps: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.inline_controls = True if self.inline_controls is None else bool(self.inline_controls)
        try:
            self.approval_timeout_seconds = (
                120
                if self.approval_timeout_seconds is None
                else max(5, min(600, int(self.approval_timeout_seconds)))
            )
        except (TypeError, ValueError):
            self.approval_timeout_seconds = 120
        if isinstance(self.send_file_allowed_dirs, list):
            cleaned = [str(d).strip() for d in self.send_file_allowed_dirs if d is not None and str(d).strip()]
            self.send_file_allowed_dirs = cleaned if cleaned else ["~/Documents", "~/Desktop", "~/Downloads"]
        else:
            self.send_file_allowed_dirs = ["~/Documents", "~/Desktop", "~/Downloads"]
        try:
            self.max_outbound_file_mb = (
                45
                if self.max_outbound_file_mb is None
                else max(1, min(45, int(self.max_outbound_file_mb)))
            )
        except (TypeError, ValueError):
            self.max_outbound_file_mb = 45


@dataclass
class BridgeConfig:
    telegram: TelegramBridgeConfig = field(default_factory=TelegramBridgeConfig)


@dataclass
class DashboardConfig:
    enabled: bool = True
    port: int = 7788


@dataclass
class RagConfig:
    enabled: bool = True
    folders: list[str] = field(default_factory=list)
    db_path: str = "~/.perla/second_brain.db"
    poll_interval_seconds: float = 30.0
    max_file_mb: float = 5.0
    max_chunks_per_file: int = 40
    max_files: int = 5000

    def __post_init__(self) -> None:
        self.enabled = True if self.enabled is None else bool(self.enabled)
        if isinstance(self.folders, list):
            self.folders = [str(f) for f in self.folders if f is not None and str(f).strip()]
        else:
            self.folders = []
        raw_db = str(self.db_path).strip() if self.db_path else ""
        self.db_path = raw_db if raw_db else "~/.perla/second_brain.db"
        try:
            self.poll_interval_seconds = (
                30.0 if self.poll_interval_seconds is None else max(0.1, float(self.poll_interval_seconds))
            )
        except (TypeError, ValueError):
            self.poll_interval_seconds = 30.0
        try:
            self.max_file_mb = 5.0 if self.max_file_mb is None else max(0.1, float(self.max_file_mb))
        except (TypeError, ValueError):
            self.max_file_mb = 5.0
        try:
            self.max_chunks_per_file = (
                40 if self.max_chunks_per_file is None else max(1, int(self.max_chunks_per_file))
            )
        except (TypeError, ValueError):
            self.max_chunks_per_file = 40
        try:
            self.max_files = 5000 if self.max_files is None else max(1, int(self.max_files))
        except (TypeError, ValueError):
            self.max_files = 5000


@dataclass
class GitHubWatchdogConfig:
    enabled: bool = True
    repos: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.enabled = True if self.enabled is None else bool(self.enabled)
        if isinstance(self.repos, list):
            self.repos = [str(r).strip() for r in self.repos if r is not None and str(r).strip()]
        else:
            self.repos = []


@dataclass
class DictationConfig:
    enabled: bool = True
    hotkey_macos: str = "option+d"
    hotkey_windows: str = "alt+shift+d"
    use_llm_cleanup: bool = True
    llm_timeout_s: float = 2.5
    dictionary_path: str = "~/.perla/dictionary.yaml"
    preserve_clipboard: bool = True
    restore_clipboard_delay_ms: int = 180

    def __post_init__(self) -> None:
        self.enabled = True if self.enabled is None else bool(self.enabled)
        self.hotkey_macos = str(self.hotkey_macos or "option+d").strip() or "option+d"
        self.hotkey_windows = str(self.hotkey_windows or "alt+shift+d").strip() or "alt+shift+d"
        self.use_llm_cleanup = True if self.use_llm_cleanup is None else bool(self.use_llm_cleanup)
        try:
            self.llm_timeout_s = (
                2.5 if self.llm_timeout_s is None else max(0.1, min(15.0, float(self.llm_timeout_s)))
            )
        except (TypeError, ValueError):
            self.llm_timeout_s = 2.5
        raw_dict = str(self.dictionary_path).strip() if self.dictionary_path else ""
        self.dictionary_path = raw_dict if raw_dict else "~/.perla/dictionary.yaml"
        self.preserve_clipboard = True if self.preserve_clipboard is None else bool(self.preserve_clipboard)
        try:
            self.restore_clipboard_delay_ms = (
                180
                if self.restore_clipboard_delay_ms is None
                else max(20, min(2000, int(self.restore_clipboard_delay_ms)))
            )
        except (TypeError, ValueError):
            self.restore_clipboard_delay_ms = 180


@dataclass
class ShellHookConfig:
    enabled: bool = True
    events_path: str = "~/.perla/shell_events.jsonl"
    long_cmd_threshold_s: float = 20.0
    min_fail_duration_s: float = 1.0
    low_battery_percent: int = 20
    eod_git_check_hour: int = 19
    max_events: int = 200

    def __post_init__(self) -> None:
        self.enabled = True if self.enabled is None else bool(self.enabled)
        raw_path = str(self.events_path).strip() if self.events_path else ""
        self.events_path = raw_path if raw_path else "~/.perla/shell_events.jsonl"
        try:
            self.long_cmd_threshold_s = (
                20.0
                if self.long_cmd_threshold_s is None
                else max(1.0, float(self.long_cmd_threshold_s))
            )
        except (TypeError, ValueError):
            self.long_cmd_threshold_s = 20.0
        try:
            self.min_fail_duration_s = (
                1.0
                if self.min_fail_duration_s is None
                else max(0.0, float(self.min_fail_duration_s))
            )
        except (TypeError, ValueError):
            self.min_fail_duration_s = 1.0
        try:
            self.low_battery_percent = (
                20
                if self.low_battery_percent is None
                else max(5, min(50, int(self.low_battery_percent)))
            )
        except (TypeError, ValueError):
            self.low_battery_percent = 20
        try:
            self.eod_git_check_hour = (
                19
                if self.eod_git_check_hour is None
                else max(0, min(23, int(self.eod_git_check_hour)))
            )
        except (TypeError, ValueError):
            self.eod_git_check_hour = 19
        try:
            self.max_events = (
                200 if self.max_events is None else max(10, min(5000, int(self.max_events)))
            )
        except (TypeError, ValueError):
            self.max_events = 200


@dataclass
class MentorConfig:
    enabled: bool = True
    db_path: str = "~/.perla/mentor.db"
    desired_retention: float = 0.90
    experience_years: int = 5
    daily_quiz_time: str = "09:30"
    weekly_report_day: str = "sun"
    passive_friction_enabled: bool = True

    def __post_init__(self) -> None:
        self.enabled = True if self.enabled is None else bool(self.enabled)
        raw_db = str(self.db_path).strip() if self.db_path else ""
        self.db_path = raw_db if raw_db else "~/.perla/mentor.db"
        try:
            r = 0.90 if self.desired_retention is None else float(self.desired_retention)
            self.desired_retention = max(0.55, min(0.98, r))
        except (TypeError, ValueError):
            self.desired_retention = 0.90
        try:
            self.experience_years = (
                5 if self.experience_years is None else max(1, min(30, int(self.experience_years)))
            )
        except (TypeError, ValueError):
            self.experience_years = 5
        raw_time = str(self.daily_quiz_time or "09:30").strip()
        self.daily_quiz_time = raw_time if raw_time else "09:30"
        raw_day = str(self.weekly_report_day or "sun").strip().lower()
        valid_days = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
        self.weekly_report_day = raw_day if raw_day in valid_days else "sun"
        self.passive_friction_enabled = (
            True if self.passive_friction_enabled is None else bool(self.passive_friction_enabled)
        )


@dataclass
class OrchestratorConfig:
    enabled: bool = True
    max_concurrent: int = 4
    auto_delegate: bool = True
    speak_completions: bool = True
    telegram_notifications: bool = True
    worker_timeout_seconds: float = 300.0

    def __post_init__(self) -> None:
        self.enabled = True if self.enabled is None else bool(self.enabled)
        self.auto_delegate = True if self.auto_delegate is None else bool(self.auto_delegate)
        self.speak_completions = (
            True if self.speak_completions is None else bool(self.speak_completions)
        )
        self.telegram_notifications = (
            True if self.telegram_notifications is None else bool(self.telegram_notifications)
        )
        try:
            if self.max_concurrent is None or isinstance(self.max_concurrent, bool):
                self.max_concurrent = 4
            else:
                self.max_concurrent = max(1, min(8, int(self.max_concurrent)))
        except (TypeError, ValueError, OverflowError):
            self.max_concurrent = 4
        try:
            if self.worker_timeout_seconds is None or isinstance(self.worker_timeout_seconds, bool):
                self.worker_timeout_seconds = 300.0
            else:
                val = float(self.worker_timeout_seconds)
                if not math.isfinite(val):
                    self.worker_timeout_seconds = 300.0
                else:
                    self.worker_timeout_seconds = max(10.0, min(3600.0, val))
        except (TypeError, ValueError):
            self.worker_timeout_seconds = 300.0


@dataclass
class ConnectorsConfig:
    apple_notes_enabled: bool = True
    obsidian_vaults: list[str] = field(default_factory=list)
    skills_dir: str = "~/.perla/skills"

    def __post_init__(self) -> None:
        self.apple_notes_enabled = (
            True if self.apple_notes_enabled is None else bool(self.apple_notes_enabled)
        )
        if isinstance(self.obsidian_vaults, str):
            self.obsidian_vaults = [
                v.strip() for v in self.obsidian_vaults.split(",") if v.strip()
            ]
        elif isinstance(self.obsidian_vaults, list):
            self.obsidian_vaults = [
                str(v).strip() for v in self.obsidian_vaults if v is not None and str(v).strip()
            ]
        else:
            self.obsidian_vaults = []
        raw_skills = str(self.skills_dir).strip() if self.skills_dir else ""
        self.skills_dir = raw_skills if raw_skills else "~/.perla/skills"


@dataclass
class PerlaConfig:
    wake: WakeConfig = field(default_factory=WakeConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    gateway: GatewayConfig = field(default_factory=GatewayConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    cues: CuesConfig = field(default_factory=CuesConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    brain: BrainConfig = field(default_factory=BrainConfig)
    proactive: ProactiveConfig = field(default_factory=ProactiveConfig)
    focus_guardian: FocusGuardianConfig = field(default_factory=FocusGuardianConfig)
    meetings: MeetingsConfig = field(default_factory=MeetingsConfig)
    bridge: BridgeConfig = field(default_factory=BridgeConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    rag: RagConfig = field(default_factory=RagConfig)
    github_watchdog: GitHubWatchdogConfig = field(default_factory=GitHubWatchdogConfig)
    dictation: DictationConfig = field(default_factory=DictationConfig)
    shell_hook: ShellHookConfig = field(default_factory=ShellHookConfig)
    mentor: MentorConfig = field(default_factory=MentorConfig)
    orchestrator: OrchestratorConfig = field(default_factory=OrchestratorConfig)
    connectors: ConnectorsConfig = field(default_factory=ConnectorsConfig)


def _build_section(cls: type[T], raw: Any) -> T:
    if not isinstance(raw, dict):
        return cls()
    valid_keys = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    return cls(**filtered)


def _apply_env_overrides(cfg: PerlaConfig) -> PerlaConfig:
    if val := os.environ.get("PERLA_BACKEND"):
        cfg.gateway.active_backend = val
    if val := os.environ.get("PERLA_STT_ENGINE"):
        cfg.stt.engine = val
    if val := os.environ.get("PERLA_STT_MODEL"):
        cfg.stt.model = val
    if val := os.environ.get("PERLA_TTS_ENGINE"):
        cfg.tts.engine = val
    if val := os.environ.get("PERLA_TTS_OFFLINE_MODEL_DIR"):
        cfg.tts.offline_model_dir = val
    if val := os.environ.get("PERLA_TTS_VOICE"):
        cfg.tts.edge_voice = val
        cfg.tts.voice = val
    if val := os.environ.get("PERLA_QWEN3_MODEL"):
        cfg.tts.qwen3_model = val
    if val := os.environ.get("PERLA_QWEN3_VOICE"):
        cfg.tts.qwen3_voice = val
    if (raw_ds := os.environ.get("PERLA_QWEN3_DUAL_SCRIPT_HINGLISH")) is not None:
        low_ds = raw_ds.strip().lower()
        if low_ds in ("1", "true", "yes", "on"):
            cfg.tts.qwen3_dual_script_hinglish = True
        elif low_ds in ("0", "false", "no", "off"):
            cfg.tts.qwen3_dual_script_hinglish = False
    if (raw_si := os.environ.get("PERLA_QWEN3_STREAMING_INTERVAL")) is not None:
        try:
            si_val = float(raw_si.strip())
            if math.isfinite(si_val):
                cfg.tts.qwen3_streaming_interval = max(0.1, min(10.0, si_val))
        except ValueError:
            pass
    if val := os.environ.get("PERLA_WAKE_PHRASE"):
        cfg.wake.phrase = val
    if (raw_vp := os.environ.get("PERLA_VOICEPRINT_ENABLED")) is not None:
        low_vp = raw_vp.strip().lower()
        if low_vp in ("1", "true", "yes", "on"):
            cfg.wake.voiceprint_enabled = True
        elif low_vp in ("0", "false", "no", "off"):
            cfg.wake.voiceprint_enabled = False
    if (raw_vpt := os.environ.get("PERLA_VOICEPRINT_THRESHOLD")) is not None:
        try:
            vpt_val = float(raw_vpt.strip())
            if math.isfinite(vpt_val):
                cfg.wake.voiceprint_threshold = max(0.0, min(1.0, vpt_val))
        except ValueError:
            pass
    if val := os.environ.get("PERLA_LOG_LEVEL"):
        cfg.logging.level = val
    if val := os.environ.get("PERLA_LOG_DIR"):
        cfg.logging.dir = val
    if val := os.environ.get("PERLA_BRAIN_PROVIDER"):
        cfg.brain.provider = val
    if val := os.environ.get("PERLA_BRAIN_MODEL"):
        cfg.brain.model = val
    return cfg


def load_config(path: Optional[str | Path] = None) -> PerlaConfig:
    """Load Perla configuration from YAML file (if present) and apply env overrides."""
    raw_data: dict[str, Any] = {}
    if path is not None:
        cfg_path = Path(path)
        if cfg_path.is_file():
            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if loaded is None:
                raw_data = {}
            elif isinstance(loaded, dict):
                raw_data = loaded
            else:
                raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(loaded).__name__}")

    raw_bridge = raw_data.get("bridge")
    bridge_cfg = BridgeConfig(
        telegram=_build_section(
            TelegramBridgeConfig,
            raw_bridge.get("telegram") if isinstance(raw_bridge, dict) else None,
        )
    )

    cfg = PerlaConfig(
        wake=_build_section(WakeConfig, raw_data.get("wake")),
        stt=_build_section(STTConfig, raw_data.get("stt")),
        tts=_build_section(TTSConfig, raw_data.get("tts")),
        conversation=_build_section(ConversationConfig, raw_data.get("conversation")),
        audio=_build_section(AudioConfig, raw_data.get("audio")),
        gateway=_build_section(GatewayConfig, raw_data.get("gateway")),
        ui=_build_section(UIConfig, raw_data.get("ui")),
        cues=_build_section(CuesConfig, raw_data.get("cues")),
        logging=_build_section(LoggingConfig, raw_data.get("logging")),
        memory=_build_section(MemoryConfig, raw_data.get("memory")),
        weather=_build_section(WeatherConfig, raw_data.get("weather")),
        brain=_build_section(BrainConfig, raw_data.get("brain")),
        proactive=_build_section(ProactiveConfig, raw_data.get("proactive")),
        focus_guardian=_build_section(FocusGuardianConfig, raw_data.get("focus_guardian")),
        meetings=_build_section(MeetingsConfig, raw_data.get("meetings")),
        bridge=bridge_cfg,
        dashboard=_build_section(DashboardConfig, raw_data.get("dashboard")),
        rag=_build_section(RagConfig, raw_data.get("rag")),
        github_watchdog=_build_section(GitHubWatchdogConfig, raw_data.get("github_watchdog")),
        dictation=_build_section(DictationConfig, raw_data.get("dictation")),
        shell_hook=_build_section(ShellHookConfig, raw_data.get("shell_hook")),
        mentor=_build_section(MentorConfig, raw_data.get("mentor")),
        orchestrator=_build_section(OrchestratorConfig, raw_data.get("orchestrator")),
        connectors=_build_section(ConnectorsConfig, raw_data.get("connectors")),
    )
    return _apply_env_overrides(cfg)
