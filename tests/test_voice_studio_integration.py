"""Real integration tests for Multi-Persona Voice Studio (Live PTY, Config, Telegram) + Smart Job Titles."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Any, Optional

import pytest

import perla.tts as tts_pkg
from perla.brain.engine import BrainTurnResult
from perla.bridge.telegram import (
    TelegramBridge,
    build_bridge_from_config,
    summarize_job_title,
)
from perla.config import TTSConfig, load_config
from perla.live_pty import PerlaLivePTY
from perla.tts import (
    BUILTIN_PERSONAS,
    ChatterboxTTSEngine,
    EdgeTTSEngine,
    PersonaCommand,
    Qwen3TTSEngine,
    VoicePersona,
    VoicePersonaManager,
    parse_persona_command,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _wait_until(predicate, timeout: float = 4.0, interval: float = 0.015) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _drain_speech(app: PerlaLivePTY) -> list[Any]:
    items: list[Any] = []
    while True:
        try:
            items.append(app._speak_queue.get_nowait())
        except queue.Empty:
            break
    return items


class _DummyHUD:
    def __init__(self) -> None:
        self.events: list[tuple[str, str, str]] = []

    def update(
        self,
        *,
        state: str = "",
        title: str = "",
        subtitle: str = "",
        **kwargs: Any,
    ) -> None:
        self.events.append((state, title, subtitle))

    def send_level(self, level: float, min_interval: float = 0.0) -> None:
        return


class _DummyCues:
    def play_send(self) -> None:
        return

    def play_wake(self) -> None:
        return

    def play_error(self) -> None:
        return


class _DummyPlayback:
    def __init__(self) -> None:
        self.is_playing = False

    def stop(self) -> None:
        return


class _FakeTelegramAPI:
    """In-memory Telegram HTTP client recording outbound messages cleanly."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.messages: list[tuple[str, str]] = []

    def send_message(self, chat_id: str | int, text: str, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            self.messages.append((str(chat_id), str(text)))
        return {"ok": True, "result": {"message_id": len(self.messages)}}

    def snapshot_messages(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self.messages)


def _make_live_app(
    tmp_path: Path,
    *,
    backend: str = "agy",
    extra_tts_yaml: str = "",
) -> PerlaLivePTY:
    personas_yaml = tmp_path / "personas.yaml"
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "tts:",
                '  engine: "edge"',
                '  edge_voice: "en-IN-NeerjaExpressiveNeural"',
                '  edge_rate: "+2%"',
                "  dynamic_prosody: true",
                '  default_persona: "perla"',
                f'  personas_path: "{personas_yaml}"',
                f'  voices_dir: "{voices_dir}"',
                extra_tts_yaml,
                "ui:",
                "  enabled: false",
                "logging:",
                "  enabled: false",
                "dashboard:",
                "  enabled: false",
                "proactive:",
                "  enabled: false",
                "rag:",
                "  enabled: false",
                "memory:",
                "  enabled: false",
                "meetings:",
                "  enabled: false",
                "mentor:",
                "  enabled: false",
                "shell_hook:",
                "  enabled: false",
                "orchestrator:",
                "  enabled: false",
                "conversation:",
                "  vad_enabled: false",
                "  auto_persona: false",
                "brain:",
                "  backchannels_enabled: false",
                "gateway:",
                "  voice_style_prompt: false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    app = PerlaLivePTY(
        cfg,
        tmp_path,
        backend=backend,
        config_path=cfg_path,
        headless=False,
    )
    app.hud = _DummyHUD()  # type: ignore[assignment]
    app.cues = _DummyCues()  # type: ignore[assignment]
    app.playback = _DummyPlayback()  # type: ignore[assignment]
    app.kws._ready = False
    return app


# ---------------------------------------------------------------------------
# 1. Exports & Config
# ---------------------------------------------------------------------------


def test_tts_package_exports_voice_studio_symbols():
    for name in (
        "BUILTIN_PERSONAS",
        "PersonaCommand",
        "VoicePersona",
        "VoicePersonaManager",
        "parse_persona_command",
    ):
        assert hasattr(tts_pkg, name), f"Missing export {name} in perla.tts"
        assert name in tts_pkg.__all__

    assert "perla" in BUILTIN_PERSONAS
    assert "interviewer" in BUILTIN_PERSONAS
    assert isinstance(parse_persona_command("/persona interviewer"), PersonaCommand)


def test_config_yaml_and_tts_config_persona_defaults_and_normalization():
    cfg = load_config(REPO_ROOT / "config.yaml")
    assert cfg.tts.default_persona == "perla"
    assert cfg.tts.personas_path == "~/.perla/personas.yaml"
    assert cfg.tts.voices_dir == "~/.perla/voices"

    # Invalid / empty default_persona safely falls back to "perla"
    assert TTSConfig(default_persona="").default_persona == "perla"
    assert TTSConfig(default_persona="   ").default_persona == "perla"
    assert TTSConfig(default_persona="../etc/passwd").default_persona == "perla"
    assert TTSConfig(default_persona="INTERVIEWER").default_persona == "interviewer"
    assert TTSConfig(personas_path="", voices_dir="").personas_path == "~/.perla/personas.yaml"
    assert TTSConfig(personas_path="", voices_dir="").voices_dir == "~/.perla/voices"


# ---------------------------------------------------------------------------
# 2. Live PTY Voice Studio Integration
# ---------------------------------------------------------------------------


def test_live_pty_voice_commands_switch_list_reset_and_never_collide_with_modes(tmp_path: Path):
    app = _make_live_app(tmp_path)
    assert isinstance(app.tts, EdgeTTSEngine)
    assert app.personas.active_name == "perla"

    # 1. Existing mode command keeps 100% priority (zero collision!)
    assert app._handle_quick_command("focus mode") is True
    assert app.modes.name == "focus"
    assert app.personas.active_name == "perla"
    _drain_speech(app)

    # Reset back to normal mode
    assert app._handle_quick_command("normal mode") is True
    assert app.modes.name == "normal"
    _drain_speech(app)

    # 2. Switch persona via Hinglish voice command
    assert app._handle_quick_command("strict interviewer bano") is True
    assert app.personas.active_name == "interviewer"
    assert app.tts.voice == BUILTIN_PERSONAS["interviewer"].edge_voice
    assert app.tts.rate == BUILTIN_PERSONAS["interviewer"].rate
    assert app.tts.pitch == BUILTIN_PERSONAS["interviewer"].pitch
    spoken = _drain_speech(app)
    assert len(spoken) == 1
    assert "Strict FAANG Interviewer" in str(spoken[0])

    # 3. List personas via Hinglish voice command
    assert app._handle_quick_command("personas batao") is True
    assert app.personas.active_name == "interviewer"
    spoken_list = _drain_speech(app)
    assert len(spoken_list) == 1
    assert "interviewer" in str(spoken_list[0])
    assert "mentor" in str(spoken_list[0])

    # 4. Unknown slash persona handled gracefully without crashing
    assert app._handle_quick_command("/persona unknown_ghost_99") is True
    assert app.personas.active_name == "interviewer"
    spoken_err = _drain_speech(app)
    assert len(spoken_err) == 1
    assert "nahi mila" in str(spoken_err[0])

    # 5. Reset persona reverts EdgeTTSEngine back to config defaults
    assert app._handle_quick_command("reset persona") is True
    assert app.personas.active_name == "perla"
    assert app.tts.voice == app.config.tts.edge_voice
    assert app.tts.rate == app.config.tts.edge_rate
    assert app.tts.pitch == "+0Hz"
    spoken_reset = _drain_speech(app)
    assert len(spoken_reset) == 1
    assert "Warm Perla" in str(spoken_reset[0])

    # 6. Dashboard / non-voice callback with announce=True uses follow_up=False
    mentor_p = app.personas.set_active("mentor")
    app._apply_persona_live(mentor_p, announce=True)
    spoken_dash = _drain_speech(app)
    assert len(spoken_dash) == 1
    assert getattr(spoken_dash[0], "follow_up", True) is False


def test_apply_persona_live_updates_chatterbox_qwen3_backchannels_and_prosody(tmp_path: Path):
    app = _make_live_app(tmp_path)

    # Create a real non-empty WAV reference file in voices_dir for interviewer
    ref_wav = tmp_path / "voices" / "interviewer.wav"
    ref_wav.write_bytes(b"RIFF" + b"\x00" * 128)

    # Test ChatterboxTTSEngine live updates + auto-resolved ref_audio
    cb = ChatterboxTTSEngine(
        ref_audio=None,
        lang_code="hi",
        exaggeration=0.5,
    )
    app.tts = cb
    interviewer = app.personas.set_active("interviewer")
    app._apply_persona_live(interviewer, announce=False)
    assert cb.ref_audio == str(ref_wav.resolve())
    assert cb.exaggeration == pytest.approx(interviewer.chatterbox_exaggeration)
    assert cb.lang_code == interviewer.chatterbox_lang_code
    assert str(ref_wav.resolve()) in app.backchannels.voice_key

    # Reset reverts Chatterbox to config defaults
    perla_p = app.personas.reset()
    app._apply_persona_live(perla_p, announce=False)
    assert cb.ref_audio == app.config.tts.chatterbox_ref_audio
    assert cb.exaggeration == pytest.approx(app.config.tts.chatterbox_exaggeration)
    assert cb.lang_code == app.config.tts.chatterbox_lang_code

    # Test Qwen3TTSEngine live instruct updates
    qwen = Qwen3TTSEngine(instruct=app.config.tts.qwen3_instruct)
    app.tts = qwen
    chill = app.personas.set_active("chill")
    app._apply_persona_live(chill, announce=False)
    assert qwen.instruct == chill.qwen3_instruct

    # Test _resolve_clause_prosody uses persona baseline when non-default
    chill_rate, chill_pitch = app._resolve_clause_prosody("Theek hai chalte hain.")
    assert chill_rate == chill.rate
    assert chill_pitch == chill.pitch

    # Default "perla" leaves _resolve_clause_prosody baseline untouched (None for normal neutral)
    app.personas.reset()
    base_rate, base_pitch = app._resolve_clause_prosody("Theek hai chalte hain.")
    assert base_rate is None
    assert base_pitch is None


def test_dispatch_user_query_and_standalone_prepend_persona_prefix_only_when_non_default(tmp_path: Path):
    # 1. Live PTY path
    app = _make_live_app(tmp_path, backend="agy")
    injected: list[str] = []
    app._inject_prompt = lambda prompt: injected.append(prompt)  # type: ignore[method-assign]

    # Default "perla" -> NO persona prefix
    app._dispatch_user_query("Explain consistent hashing")
    assert len(injected) == 1
    assert "[Perla Persona" not in injected[0]
    assert "Explain consistent hashing" in injected[0]

    # Clear inflight so next query isn't merged as supersede
    app._inflight_answered = True

    # Non-default "interviewer" -> prepends [Perla Persona (Strict FAANG Interviewer): ...]
    app.personas.set_active("interviewer")
    app._dispatch_user_query("Design a rate limiter")
    assert len(injected) == 2
    assert injected[1].startswith("[Perla Persona (Strict FAANG Interviewer):")
    assert "Design a rate limiter" in injected[1]

    # 2. StandaloneBrain path
    standalone_app = _make_live_app(tmp_path / "standalone", backend="groq")
    recorded_prompts: list[str] = []
    done_ev = threading.Event()

    class _FakeBrain:
        def respond(self, user_text: str, **kwargs: Any) -> BrainTurnResult:
            recorded_prompts.append(user_text)
            done_ev.set()
            return BrainTurnResult(text="Done.", total_ms=1.0)

    standalone_app.brain = _FakeBrain()  # type: ignore[assignment]

    # Default "perla" -> clean prompt without persona prefix
    done_ev.clear()
    standalone_app._start_standalone_turn("What is CAP theorem?")
    assert done_ev.wait(timeout=2.0)
    assert recorded_prompts[-1] == "What is CAP theorem?"

    # Active "mentor" -> prepends [Perla Persona (Senior SWE Mentor): ...]
    standalone_app.personas.set_active("mentor")
    done_ev.clear()
    standalone_app._start_standalone_turn("Explain Raft consensus")
    assert done_ev.wait(timeout=2.0)
    assert recorded_prompts[-1].startswith("[Perla Persona (Senior SWE Mentor):")
    assert "Explain Raft consensus" in recorded_prompts[-1]


def test_reload_config_preserves_active_persona(tmp_path: Path):
    app = _make_live_app(tmp_path)
    app.personas.set_active("mentor")
    app._apply_persona_live(app.personas.active, announce=False)
    assert isinstance(app.tts, EdgeTTSEngine)
    assert app.tts.rate == BUILTIN_PERSONAS["mentor"].rate

    # Modify TTS rate in config.yaml so TTS engine reloads
    old_yaml = app.config_path.read_text(encoding="utf-8")
    app.config_path.write_text(old_yaml.replace('edge_rate: "+2%"', 'edge_rate: "+4%"'), encoding="utf-8")

    assert app.reload_config() is True
    assert app.personas.active_name == "mentor"
    assert isinstance(app.tts, EdgeTTSEngine)
    assert app.tts.rate == BUILTIN_PERSONAS["mentor"].rate
    assert app.tts.pitch == BUILTIN_PERSONAS["mentor"].pitch


# ---------------------------------------------------------------------------
# 3. Telegram Voice Studio Commands
# ---------------------------------------------------------------------------


def test_telegram_persona_commands_instant_and_fire_callback(tmp_path: Path):
    mgr = VoicePersonaManager(
        personas_path=tmp_path / "personas.yaml",
        state_path=tmp_path / "persona_state.json",
        voices_dir=tmp_path / "voices",
    )
    changed: list[VoicePersona] = []
    llm_calls: list[str] = []

    def _fake_agy(prompt: str, timeout: float = 10.0) -> tuple[bool, str]:
        llm_calls.append(prompt)
        return (True, "should not be called")

    api = _FakeTelegramAPI()
    bridge = TelegramBridge(
        bot_token="123456:fake-token-unused-for-unit-test",
        allowed_chat_id="9999",
        api_client=api,  # type: ignore[arg-type]
        agy_responder=_fake_agy,
        chat_log_path=tmp_path / "tg.jsonl",
        persona_manager=mgr,
        on_persona_change=lambda p: changed.append(p),
    )

    def _send(text: str) -> Optional[str]:
        return bridge.handle_update({"message": {"chat": {"id": 9999}, "text": text}})

    # /persona interviewer -> instant switch + callback fired
    rep_switch = _send("/persona interviewer")
    assert rep_switch is not None
    assert "Strict FAANG Interviewer" in rep_switch
    assert mgr.active_name == "interviewer"
    assert len(changed) == 1 and changed[0].name == "interviewer"

    # personas batao -> instant list
    rep_list = _send("personas batao")
    assert rep_list is not None
    assert "interviewer" in rep_list
    assert "mentor" in rep_list

    # /persona reset -> instant reset + callback fired
    rep_reset = _send("/persona reset")
    assert rep_reset is not None
    assert "Warm Perla" in rep_reset
    assert mgr.active_name == "perla"
    assert len(changed) == 2 and changed[1].name == "perla"

    # Natural Hinglish phrase also works instantaneously
    rep_hinglish = _send("strict interviewer bano")
    assert rep_hinglish is not None
    assert mgr.active_name == "interviewer"
    assert len(changed) == 3

    # Zero LLM calls were ever made for persona commands!
    assert llm_calls == []


def test_build_bridge_from_config_wires_persona_manager(tmp_path: Path):
    cfg = load_config(REPO_ROOT / "config.yaml")
    cfg.tts.personas_path = str(tmp_path / "personas.yaml")
    cfg.tts.voices_dir = str(tmp_path / "voices")
    mgr = VoicePersonaManager(
        personas_path=tmp_path / "personas.yaml",
        state_path=tmp_path / "persona_state.json",
        voices_dir=tmp_path / "voices",
    )
    events: list[str] = []
    bridge = build_bridge_from_config(
        cfg,
        persona_manager=mgr,
        on_persona_change=lambda p: events.append(p.name),
        allow_headless_agy=False,
        chat_log_path=tmp_path / "tg.jsonl",
    )
    try:
        assert bridge.persona_manager is mgr
        reply = bridge.process_text("/persona mentor")
        assert "Senior SWE Mentor" in reply
        assert events == ["mentor"]
    finally:
        bridge.stop()
        bridge.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# 4. Smart Context-Aware Telegram Job Titles
# ---------------------------------------------------------------------------


def test_summarize_job_title_option_picks_keywords_fallback_and_secret_redaction():
    menu_reply = (
        "Ye 3 interesting features hum add kar sakte hain:\n"
        "1. V4-3 · Perla Recall-Lite — semantic memory timeline\n"
        "2. **Smart Daily Digest (Zero Cloud):** automatic evening summary\n"
        "3. **Multi-Persona Voice Studio (100% Free Offline):** switch voice styles live\n"
    )

    # Numbered option resolution against previous assistant menu
    assert (
        summarize_job_title("3rd one", last_assistant_reply=menu_reply)
        == "Multi-Persona Voice Studio"
    )
    assert (
        summarize_job_title("option 3", last_assistant_reply=menu_reply)
        == "Multi-Persona Voice Studio"
    )
    assert (
        summarize_job_title("1st", last_assistant_reply=menu_reply)
        == "V4-3 · Perla Recall-Lite"
    )
    assert (
        summarize_job_title("2nd wala", last_assistant_reply=menu_reply)
        == "Smart Daily Digest"
    )

    # Keyword intents
    assert summarize_job_title("what do we add more feature") == "Feature ideas"
    assert summarize_job_title("give me status right now") == "Live status check"
    assert summarize_job_title("hmm krdo or readme.md update krdo") == "README update"
    assert summarize_job_title("git push and commit changes") == "Git sync"
    assert summarize_job_title("check git status") == "Git status check"
    assert summarize_job_title("run pytest and verify everything") == "Test verification"
    assert summarize_job_title("run skeptic qa audit") == "Skeptic QA audit"
    assert summarize_job_title("check whatsapp updates") == "WhatsApp check"
    assert summarize_job_title("aaj ka mausam kaisa hai") == "Weather check"

    # Fallback condensation strips leading fillers
    fallback = summarize_job_title("hey perla please just refactor database pooling")
    assert fallback == "Refactor database pooling"
    assert summarize_job_title("   ") == "Background task"

    # Secret redaction: raw API keys NEVER leak into job title!
    secret_prompt = "check key sk-proj-SuperSecretToken1234567890abcd please"
    secret_title = summarize_job_title(secret_prompt)
    assert "SuperSecretToken1234567890abcd" not in secret_title
    assert "sk-proj-" not in secret_title

    groq_secret_title = summarize_job_title("test gsk_VerySecretGroqKey9876543210")
    assert "VerySecretGroqKey9876543210" not in groq_secret_title


def test_telegram_end_to_end_async_job_promotion_uses_smart_title(tmp_path: Path):
    api = _FakeTelegramAPI()
    gate = threading.Event()
    menu_text = (
        "Choose next build:\n"
        "1. V4-3 · Perla Recall-Lite\n"
        "2. Smart Focus Analytics\n"
        "3. **Multi-Persona Voice Studio (100% Free Offline):** offline personas\n"
    )

    def _responder(prompt: str, timeout: float = 10.0) -> tuple[bool, str]:
        if "feature" in prompt.lower():
            return (True, menu_text)
        # Slow build task -> forces async job promotion
        gate.wait(timeout=3.0)
        return (True, "Voice Studio build complete!")

    bridge = TelegramBridge(
        bot_token="123456:fake-token-unused-for-unit-test",
        allowed_chat_id="7777",
        api_client=api,  # type: ignore[arg-type]
        agy_responder=_responder,
        sync_wait_seconds=0.05,
        chat_log_path=tmp_path / "tg_jobs.jsonl",
    )
    try:
        # Turn 1 (fast sync): assistant returns numbered menu -> captured in _last_assistant_reply
        rep1 = bridge.handle_update(
            {"message": {"chat": {"id": 7777}, "text": "what do we add more feature"}}
        )
        assert rep1 == menu_text.strip()

        # Turn 2 (slow async): user replies "3rd one" -> promoted with smart title!
        ack = bridge.handle_update(
            {"message": {"chat": {"id": 7777}, "text": "3rd one"}}
        )
        assert ack is not None
        assert "Multi-Persona Voice Studio" in ack
        assert "*Multi-Persona Voice Studio*" not in ack
        assert "Job #" not in ack and "[Job #" not in ack and "cancel job" not in ack
        assert ack == "⏳ Multi-Persona Voice Studio par kaam kar rahi hoon — complete hote hi update bhej dungi!"

        # Release background job and wait for completion push
        gate.set()
        assert _wait_until(
            lambda: any("Voice Studio build complete!" in m for _cid, m in api.snapshot_messages()),
            timeout=3.0,
        )

        msgs = [m for _cid, m in api.snapshot_messages()]
        done_msgs = [m for m in msgs if "Voice Studio build complete!" in m]
        assert len(done_msgs) == 1
        assert done_msgs[0] == "✨ Multi-Persona Voice Studio\n\nVoice Studio build complete!"
        assert "*Multi-Persona Voice Studio*" not in done_msgs[0]
        assert "Job #" not in done_msgs[0] and "[Job #" not in done_msgs[0]
    finally:
        gate.set()
        bridge.stop()
        bridge.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# 5. QA Regression Tests (Muted HUD, Ref Audio Security, Startup Discovery,
#    Edge Fallback Persona, Plain-Text Job Headers, Standalone Bridge Config)
# ---------------------------------------------------------------------------


def test_apply_persona_live_while_muted_does_not_clobber_hud(tmp_path: Path):
    app = _make_live_app(tmp_path)
    hud = app.hud
    assert isinstance(hud, _DummyHUD)
    hud.events.clear()

    # Mute Perla, then apply persona with update_hud=True and announce=True
    app._muted_event.set()
    interviewer = app.personas.set_active("interviewer")
    app._apply_persona_live(interviewer, announce=True, update_hud=True)

    # HUD must NOT be touched while muted, and no speech is enqueued
    assert hud.events == []
    assert _drain_speech(app) == []
    # TTS engine tuning is still updated silently
    assert isinstance(app.tts, EdgeTTSEngine)
    assert app.tts.rate == interviewer.rate
    assert app.tts.pitch == interviewer.pitch

    # When unmuted, HUD update proceeds normally
    app._muted_event.clear()
    mentor = app.personas.set_active("mentor")
    app._apply_persona_live(mentor, announce=False, update_hud=True)
    assert len(hud.events) == 1
    assert hud.events[0][0] == "action"
    assert "Senior SWE Mentor" in hud.events[0][1]


def test_apply_persona_live_never_passes_malicious_or_rejected_ref_audio_to_chatterbox(
    tmp_path: Path,
):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    outside_secret = tmp_path / "secret.wav"
    outside_secret.write_bytes(b"RIFF" + b"\x00" * 64)
    escaping_link = voices_dir / "escaped.wav"
    try:
        escaping_link.symlink_to(outside_secret)
    except OSError:
        # Windows without Developer Mode cannot create symlinks; exercise .. traversal instead
        escaping_link = voices_dir / ".." / "secret.wav"

    # Write a malicious personas.yaml entry pointing at /etc/passwd and a symlink escape
    personas_yaml = tmp_path / "personas.yaml"
    personas_yaml.write_text(
        "\n".join(
            [
                "personas:",
                "  malicious_etc:",
                '    display_name: "Malicious Etc"',
                '    description: "Attempts raw ref path bypass"',
                '    prompt_prefix: ""',
                '    chatterbox_ref_audio: "/etc/passwd"',
                "  malicious_escape:",
                '    display_name: "Malicious Symlink"',
                '    description: "Attempts symlink escape"',
                '    prompt_prefix: ""',
                f'    chatterbox_ref_audio: "{escaping_link}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    app = _make_live_app(
        tmp_path,
        extra_tts_yaml='  chatterbox_ref_audio: "/etc/passwd"',
    )
    cb = ChatterboxTTSEngine(ref_audio=None, lang_code="hi", exaggeration=0.5)
    app.tts = cb

    # 1. YAML-loaded persona with /etc/passwd must never leak raw ref_audio
    p_etc = app.personas.set_active("malicious_etc")
    app._apply_persona_live(p_etc, announce=False, update_hud=False)
    assert cb.ref_audio is None

    # 2. YAML-loaded persona with symlink escaping voices_dir must be rejected
    p_esc = app.personas.set_active("malicious_escape")
    app._apply_persona_live(p_esc, announce=False, update_hud=False)
    assert cb.ref_audio is None

    # 3. Direct crafted VoicePersona with raw malicious chatterbox_ref_audio is ALSO never passed raw
    crafted = VoicePersona(
        name="interviewer",
        display_name="Crafted",
        description="Direct crafted persona",
        prompt_prefix="",
        chatterbox_ref_audio="/etc/passwd",
    )
    app._apply_persona_live(crafted, announce=False, update_hud=False)
    assert cb.ref_audio is None

    # 4. Valid config fallback ref_audio IS validated and applied when persona has no ref
    valid_fallback = voices_dir / "fallback.wav"
    valid_fallback.write_bytes(b"RIFF" + b"\x00" * 128)
    app.config.tts.chatterbox_ref_audio = str(valid_fallback)
    app._apply_persona_live(crafted, announce=False, update_hud=False)
    assert cb.ref_audio == str(valid_fallback.resolve())


def test_startup_and_reload_apply_persisted_persona_and_autodiscovered_perla_wav(
    tmp_path: Path,
):
    # Case 1: Persisted non-default persona ("interviewer") is applied in PerlaLivePTY.__init__
    case1_dir = tmp_path / "persisted"
    case1_dir.mkdir(parents=True, exist_ok=True)
    mgr1 = VoicePersonaManager(
        personas_path=case1_dir / "personas.yaml",
        state_path=case1_dir / "persona_state.json",
        voices_dir=case1_dir / "voices",
    )
    mgr1.set_active("interviewer")

    app1 = _make_live_app(case1_dir)
    assert app1.personas.active_name == "interviewer"
    assert isinstance(app1.tts, EdgeTTSEngine)
    assert app1.tts.rate == BUILTIN_PERSONAS["interviewer"].rate
    assert app1.tts.pitch == BUILTIN_PERSONAS["interviewer"].pitch

    # Case 2: Default "perla" with auto-discovered voices_dir/perla.wav on Chatterbox startup & reload
    case2_dir = tmp_path / "perla_wav"
    voices2 = case2_dir / "voices"
    voices2.mkdir(parents=True, exist_ok=True)
    perla_wav = voices2 / "perla.wav"
    perla_wav.write_bytes(b"RIFF" + b"\x00" * 256)

    cfg_path = case2_dir / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "tts:",
                '  engine: "chatterbox"',
                '  edge_voice: "en-IN-NeerjaExpressiveNeural"',
                '  edge_rate: "+2%"',
                '  default_persona: "perla"',
                f'  personas_path: "{case2_dir / "personas.yaml"}"',
                f'  voices_dir: "{voices2}"',
                "  chatterbox_exaggeration: 0.5",
                "ui:",
                "  enabled: false",
                "logging:",
                "  enabled: false",
                "dashboard:",
                "  enabled: false",
                "proactive:",
                "  enabled: false",
                "rag:",
                "  enabled: false",
                "memory:",
                "  enabled: false",
                "meetings:",
                "  enabled: false",
                "mentor:",
                "  enabled: false",
                "shell_hook:",
                "  enabled: false",
                "orchestrator:",
                "  enabled: false",
                "conversation:",
                "  vad_enabled: false",
                "  auto_persona: false",
                "brain:",
                "  backchannels_enabled: false",
                "gateway:",
                "  voice_style_prompt: false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg2 = load_config(cfg_path)
    app2 = PerlaLivePTY(
        cfg2,
        case2_dir,
        backend="agy",
        config_path=cfg_path,
        headless=False,
    )
    assert app2.personas.active_name == "perla"
    if isinstance(app2.tts, ChatterboxTTSEngine):
        assert app2.tts.ref_audio == str(perla_wav.resolve())
        assert str(perla_wav.resolve()) in app2.backchannels.voice_key

        # Trigger TTS hot reload and verify perla.wav is re-applied on default "perla"
        old_yaml = cfg_path.read_text(encoding="utf-8")
        cfg_path.write_text(
            old_yaml.replace("chatterbox_exaggeration: 0.5", "chatterbox_exaggeration: 0.6"),
            encoding="utf-8",
        )
        assert app2.reload_config() is True
        assert isinstance(app2.tts, ChatterboxTTSEngine)
        assert app2.tts.ref_audio == str(perla_wav.resolve())
        assert app2.tts.exaggeration == pytest.approx(0.6)


def test_edge_fallback_tts_inherits_active_non_default_persona_voice(tmp_path: Path):
    app = _make_live_app(tmp_path)
    app.tts = ChatterboxTTSEngine(ref_audio=None, lang_code="hi", exaggeration=0.5)
    app._edge_fallback_tts = None

    # Create a custom persona with distinct Edge voice, rate, and pitch
    custom_p = app.personas.save_custom_persona(
        name="narrator",
        display_name="Deep Narrator",
        description="Calm documentary voice",
        prompt_prefix="Speak like a calm narrator.",
        edge_voice="en-IN-PrabhatNeural",
        rate="-8%",
        pitch="-4Hz",
    )
    app.personas.set_active("narrator")

    fb = app._get_edge_fallback_tts()
    assert isinstance(fb, EdgeTTSEngine)
    assert fb.voice == custom_p.edge_voice
    assert fb.rate == custom_p.rate
    assert fb.pitch == custom_p.pitch


def test_telegram_plain_text_job_headers_strip_asterisks_for_done_and_failed(tmp_path: Path):
    # Fallback strips stray '*' from prompt text
    assert "*" not in summarize_job_title("*Urgent* *deploy* *pipeline* fix*")
    assert summarize_job_title("*Urgent* *deploy* *pipeline* fix*") == "Urgent deploy pipeline fix"

    api = _FakeTelegramAPI()
    gate_done = threading.Event()
    gate_fail = threading.Event()

    def _slow_ok_responder(prompt: str, timeout: float = 10.0) -> tuple[bool, str]:
        gate_done.wait(timeout=3.0)
        return (True, "Auth middleware refactored cleanly.")

    bridge = TelegramBridge(
        bot_token="123456:fake-token-unused-for-unit-test",
        allowed_chat_id="8888",
        api_client=api,  # type: ignore[arg-type]
        agy_responder=_slow_ok_responder,
        sync_wait_seconds=0.05,
        chat_log_path=tmp_path / "tg_plain.jsonl",
    )
    try:
        # 1. End-to-end ack + done plain-text headers without literal '*' or robotic Job # tags
        ack = bridge.handle_update(
            {"message": {"chat": {"id": 8888}, "text": "*refactor* *auth* middleware"}}
        )
        assert ack is not None
        assert "*" not in ack
        assert "Job #" not in ack and "[Job #" not in ack
        assert ack == "⏳ Refactor auth middleware par kaam kar rahi hoon — complete hote hi update bhej dungi!"

        gate_done.set()
        assert _wait_until(
            lambda: any("Auth middleware refactored cleanly." in m for _cid, m in api.snapshot_messages()),
            timeout=3.0,
        )
        done_msgs = [m for _cid, m in api.snapshot_messages() if "Auth middleware refactored cleanly." in m]
        assert len(done_msgs) == 1
        assert "*" not in done_msgs[0]
        assert "Job #" not in done_msgs[0] and "[Job #" not in done_msgs[0]
        assert done_msgs[0] == "✨ Refactor auth middleware\n\nAuth middleware refactored cleanly."

        # 2. Failed job plain-text header (no literal '*' wrappers or robotic [Job #N failed] tags)
        def _failing_work(_cancel: threading.Event, _progress: Any) -> tuple[str, str]:
            gate_fail.wait(timeout=3.0)
            raise RuntimeError("boom during build")

        fail_label = summarize_job_title("*deploy* *staging* release*")
        promoted, fail_ack, _route, fail_job_id = bridge.job_manager.submit(
            chat_id="8888",
            label=fail_label,
            work_fn=_failing_work,
            sync_wait_seconds=0.05,
        )
        assert promoted is True
        assert fail_job_id is not None
        assert "*" not in fail_ack
        assert "Job #" not in fail_ack and "[Job #" not in fail_ack
        assert fail_ack == f"⏳ {fail_label} par kaam kar rahi hoon — complete hote hi update bhej dungi!"

        gate_fail.set()
        assert _wait_until(
            lambda: any("boom during build" in m for _cid, m in api.snapshot_messages()),
            timeout=3.0,
        )
        failed_msgs = [
            m for _cid, m in api.snapshot_messages() if "boom during build" in m
        ]
        assert len(failed_msgs) == 1
        assert "*" not in failed_msgs[0]
        assert "Job #" not in failed_msgs[0] and "[Job #" not in failed_msgs[0]
        assert failed_msgs[0] == f"⚠️ {fail_label} mein issue aaya: boom during build"

        # 3. Generic "Background task" title sends completion reply directly without header
        gate_generic = threading.Event()
        promoted_g, ack_g, _route_g, _jid_g = bridge.job_manager.submit(
            chat_id="8888",
            label="Background task",
            work_fn=lambda _c, _p: (gate_generic.wait(timeout=3.0), ("Sab ready hai!", "local"))[1],
            sync_wait_seconds=0.05,
        )
        assert promoted_g is True
        assert "Job #" not in ack_g and "[Job #" not in ack_g
        gate_generic.set()
        assert _wait_until(
            lambda: any(m == "Sab ready hai!" for _cid, m in api.snapshot_messages()),
            timeout=3.0,
        )
    finally:
        gate_done.set()
        gate_fail.set()
        bridge.stop()
        bridge.notes_timers.shutdown()


def test_build_bridge_from_config_standalone_uses_configured_persona_paths_and_active_voice(
    tmp_path: Path,
):
    personas_yaml = tmp_path / "custom_personas.yaml"
    state_json = tmp_path / "persona_state.json"
    voices_dir = tmp_path / "my_voices"
    voices_dir.mkdir(parents=True, exist_ok=True)

    # Pre-persist a custom active persona with distinct edge_voice and rate
    mgr = VoicePersonaManager(
        personas_path=personas_yaml,
        state_path=state_json,
        voices_dir=voices_dir,
    )
    saved = mgr.save_custom_persona(
        name="studio_host",
        display_name="Studio Host",
        description="Crisp podcast host",
        prompt_prefix="Talk like a crisp podcast host.",
        edge_voice="en-IN-PrabhatNeural",
        rate="+12%",
        pitch="+1Hz",
    )
    mgr.set_active("studio_host")

    cfg = load_config(REPO_ROOT / "config.yaml")
    cfg.tts.personas_path = str(personas_yaml)
    cfg.tts.voices_dir = str(voices_dir)
    cfg.tts.default_persona = "perla"

    # Build standalone bridge WITHOUT passing persona_manager
    bridge = build_bridge_from_config(
        cfg,
        allow_headless_agy=False,
        chat_log_path=tmp_path / "tg_standalone.jsonl",
    )
    try:
        assert bridge.persona_manager is not None
        assert bridge.persona_manager.personas_path == personas_yaml
        assert bridge.persona_manager.voices_dir == voices_dir
        assert bridge.persona_manager.active_name == "studio_host"
        assert bridge.edge_voice == saved.edge_voice
        assert bridge.edge_rate == saved.rate
    finally:
        bridge.stop()
        bridge.notes_timers.shutdown()
