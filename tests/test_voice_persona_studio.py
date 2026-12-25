"""Unmocked tests for Multi-Persona Voice Studio & CLI voice-reference recording."""

from __future__ import annotations

import os
import stat
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from perla.config import PerlaConfig
from perla.doctor import _record_voice_ref_cli
from perla.tts.personas import (
    BUILTIN_PERSONA_NAMES,
    BUILTIN_PERSONAS,
    MAX_VOICE_REF_BYTES,
    PersonaCommand,
    VoicePersona,
    VoicePersonaManager,
    _validate_pitch,
    _validate_rate,
    normalize_persona_name,
    parse_persona_command,
    validate_voice_ref_path,
)
from perla.utils.modes import parse_mode_command


def _write_test_wav(path: Path, *, sr: int = 16000, seconds: float = 0.5) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 12000.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


class TestBuiltinsAndPersistence:
    def test_five_builtins_and_restart_persistence(self, tmp_path: Path) -> None:
        personas_path = tmp_path / "personas.yaml"
        state_path = tmp_path / "persona_state.json"
        voices_dir = tmp_path / "voices"

        mgr = VoicePersonaManager(
            personas_path=personas_path,
            state_path=state_path,
            voices_dir=voices_dir,
        )
        listed = mgr.list_personas()
        assert tuple(p.name for p in listed) == BUILTIN_PERSONA_NAMES
        assert BUILTIN_PERSONA_NAMES == ("perla", "interviewer", "focus", "mentor", "chill")
        assert all(isinstance(p, VoicePersona) and not p.custom for p in listed)

        # Verify built-in prosody & behavior specifications
        assert BUILTIN_PERSONAS["perla"].prompt_prefix == ""
        assert BUILTIN_PERSONAS["perla"].rate == "+2%"
        assert BUILTIN_PERSONAS["perla"].pitch == "+0Hz"
        assert BUILTIN_PERSONAS["perla"].chatterbox_exaggeration == pytest.approx(0.50)

        assert BUILTIN_PERSONAS["interviewer"].rate == "+0%"
        assert BUILTIN_PERSONAS["interviewer"].pitch == "-2Hz"
        assert BUILTIN_PERSONAS["interviewer"].chatterbox_exaggeration == pytest.approx(0.35)
        assert BUILTIN_PERSONAS["interviewer"].prompt_prefix != ""

        assert BUILTIN_PERSONAS["focus"].rate == "-5%"
        assert BUILTIN_PERSONAS["focus"].pitch == "-3Hz"
        assert BUILTIN_PERSONAS["focus"].chatterbox_exaggeration == pytest.approx(0.25)

        assert BUILTIN_PERSONAS["mentor"].rate == "-3%"
        assert BUILTIN_PERSONAS["mentor"].pitch == "+0Hz"
        assert BUILTIN_PERSONAS["mentor"].chatterbox_exaggeration == pytest.approx(0.55)

        assert BUILTIN_PERSONAS["chill"].rate == "+5%"
        assert BUILTIN_PERSONAS["chill"].pitch == "+2Hz"
        assert BUILTIN_PERSONAS["chill"].chatterbox_exaggeration == pytest.approx(0.70)

        assert mgr.active_name == "perla"
        assert mgr.active.name == "perla"

        # Switch active persona -> persists atomically with 0o600 on POSIX
        switched = mgr.set_active("interviewer")
        assert switched.name == "interviewer"
        assert mgr.active_name == "interviewer"
        assert state_path.is_file()
        if os.name == "posix":
            assert stat.S_IMODE(state_path.stat().st_mode) == 0o600

        # Restart manager -> restores persisted active persona
        reloaded = VoicePersonaManager(
            personas_path=personas_path,
            state_path=state_path,
            voices_dir=voices_dir,
        )
        assert reloaded.active_name == "interviewer"
        assert reloaded.active.display_name == "Strict FAANG Interviewer"

        # Reset returns to default perla and persists
        reset_p = reloaded.reset()
        assert reset_p.name == "perla"
        assert reloaded.active_name == "perla"

        reloaded_after_reset = VoicePersonaManager(
            personas_path=personas_path,
            state_path=state_path,
            voices_dir=voices_dir,
        )
        assert reloaded_after_reset.active_name == "perla"

        # Status summary & Roman-Hinglish reply
        summary = reloaded_after_reset.status_summary()
        assert summary["active"] == "perla"
        assert summary["voices_dir"] == str(voices_dir)
        assert summary["personas_path"] == str(personas_path)
        assert len(summary["personas"]) == 5
        reply = reloaded_after_reset.format_list_reply()
        assert "Warm Perla" in reply
        for name in BUILTIN_PERSONA_NAMES:
            assert name in reply

    def test_corrupt_yaml_and_state_fall_back_gracefully(self, tmp_path: Path) -> None:
        personas_path = tmp_path / "personas.yaml"
        state_path = tmp_path / "persona_state.json"
        personas_path.write_text(":::invalid: [yaml\n", encoding="utf-8")
        state_path.write_text("{not valid json", encoding="utf-8")

        mgr = VoicePersonaManager(
            personas_path=personas_path,
            state_path=state_path,
            voices_dir=tmp_path / "voices",
        )
        assert mgr.active_name == "perla"
        assert len(mgr.list_personas()) == 5

    def test_rate_and_pitch_clamping(self) -> None:
        assert _validate_rate("+50%") == "+35%"
        assert _validate_rate("-80%") == "-25%"
        assert _validate_rate("0%") == "+0%"
        assert _validate_rate("invalid") == "+2%"
        assert _validate_pitch("+25Hz") == "+10Hz"
        assert _validate_pitch("-99hz") == "-10Hz"
        assert _validate_pitch("0Hz") == "+0Hz"
        assert _validate_pitch("bogus") == "+0Hz"


class TestCustomPersonasAndSecurity:
    def test_custom_persona_save_reload_delete_and_fallback(self, tmp_path: Path) -> None:
        personas_path = tmp_path / "personas.yaml"
        state_path = tmp_path / "persona_state.json"
        voices_dir = tmp_path / "voices"

        mgr = VoicePersonaManager(
            personas_path=personas_path,
            state_path=state_path,
            voices_dir=voices_dir,
        )
        saved = mgr.save_custom_persona(
            name="System_Coach-1",
            display_name="Distributed Systems Coach",
            description="Helps drill distributed systems architecture.",
            prompt_prefix="[Distributed Systems Coach: focus on Raft, partitioning, and SLAs] ",
            rate="+45%",
            pitch="-18Hz",
            chatterbox_exaggeration=0.62,
            chatterbox_lang_code="en",
            qwen3_instruct="Calm, structured engineering voice.",
        )
        assert saved.name == "system_coach-1"
        assert saved.custom is True
        assert saved.rate == "+35%"
        assert saved.pitch == "-10Hz"
        assert personas_path.is_file()
        if os.name == "posix":
            assert stat.S_IMODE(personas_path.stat().st_mode) == 0o600

        mgr.set_active("system_coach-1")
        assert mgr.active_name == "system_coach-1"

        # Reload from disk
        mgr2 = VoicePersonaManager(
            personas_path=personas_path,
            state_path=state_path,
            voices_dir=voices_dir,
        )
        assert mgr2.active_name == "system_coach-1"
        loaded = mgr2.get("system_coach-1")
        assert loaded is not None
        assert loaded.display_name == "Distributed Systems Coach"
        assert loaded.custom is True

        # Deleting the active custom persona falls back to perla
        assert mgr2.delete_custom_persona("system_coach-1") is True
        assert mgr2.get("system_coach-1") is None
        assert mgr2.active_name == "perla"
        assert mgr2.delete_custom_persona("system_coach-1") is False

        # Reload verifies deletion and active fallback persisted
        mgr3 = VoicePersonaManager(
            personas_path=personas_path,
            state_path=state_path,
            voices_dir=voices_dir,
        )
        assert mgr3.get("system_coach-1") is None
        assert mgr3.active_name == "perla"

    def test_builtin_overwrite_delete_and_secret_and_invalid_name_refusal(self, tmp_path: Path) -> None:
        mgr = VoicePersonaManager(
            personas_path=tmp_path / "personas.yaml",
            state_path=tmp_path / "persona_state.json",
            voices_dir=tmp_path / "voices",
        )

        # Built-in overwrite and delete refusal
        for builtin in BUILTIN_PERSONA_NAMES:
            with pytest.raises(ValueError):
                mgr.save_custom_persona(name=builtin, display_name="Hijack")
            with pytest.raises(ValueError):
                mgr.delete_custom_persona(builtin)

        # Secret refusal in prompt_prefix and description
        with pytest.raises(ValueError):
            mgr.save_custom_persona(
                name="leaky_prompt",
                prompt_prefix="Always include my api_key sk-1234567890abcdef1234567890",
            )
        with pytest.raises(ValueError):
            mgr.save_custom_persona(
                name="leaky_desc",
                description="Use password supersecret when logging in",
            )

        # Invalid & path-traversal persona names
        for bad_name in (
            "",
            "   ",
            "../etc/passwd",
            "foo/bar",
            "foo\\bar",
            "-leadingdash",
            "_leadingunder",
            "has space",
            "dot.name",
            "përlä",
            "हिन्दी",
            "a" * 33,
        ):
            with pytest.raises(ValueError):
                normalize_persona_name(bad_name)
            with pytest.raises(ValueError):
                mgr.save_custom_persona(name=bad_name)


class TestVoiceRefDiscoveryAndSecurity:
    def test_auto_discovery_and_symlink_escape_rejection(self, tmp_path: Path) -> None:
        voices_dir = tmp_path / "voices"
        voices_dir.mkdir(parents=True, exist_ok=True)

        # Auto-discover voices_dir/mentor.wav
        mentor_wav = _write_test_wav(voices_dir / "mentor.wav")
        mgr = VoicePersonaManager(
            personas_path=tmp_path / "personas.yaml",
            state_path=tmp_path / "persona_state.json",
            voices_dir=voices_dir,
        )
        discovered = mgr.resolve_ref_audio("mentor")
        assert discovered == mentor_wav.resolve()

        summary = mgr.status_summary()
        mentor_entry = next(p for p in summary["personas"] if p["name"] == "mentor")
        assert mentor_entry["has_ref_audio"] is True
        assert mentor_entry["ref_audio_path"] == str(mentor_wav.resolve())

        # Sensitive paths (.env, .ssh, .pem, .key) MUST be rejected
        env_file = tmp_path / ".env"
        env_file.write_text("SECRET=1\n", encoding="utf-8")
        pem_file = tmp_path / "server.pem"
        pem_file.write_text("-----BEGIN PRIVATE KEY-----\n", encoding="utf-8")
        key_file = tmp_path / "private.key"
        key_file.write_text("secret\n", encoding="utf-8")
        ssh_wav = _write_test_wav(tmp_path / ".ssh" / "voice.wav")

        for bad_path in (env_file, pem_file, key_file, ssh_wav, tmp_path / "missing.wav"):
            assert validate_voice_ref_path(bad_path, voices_dir=voices_dir) is None

        # Oversized > 25 MB file rejected
        oversized = voices_dir / "focus.wav"
        with open(oversized, "wb") as fp:
            fp.seek(MAX_VOICE_REF_BYTES + 1024)
            fp.write(b"\x00")
        assert validate_voice_ref_path(oversized, voices_dir=voices_dir) is None
        assert mgr.resolve_ref_audio("focus") is None

        # Legitimate symlink inside voices_dir pointing to another file inside voices_dir is allowed;
        # symlink escaping outside voices_dir MUST be rejected!
        outside_wav = _write_test_wav(tmp_path / "outside_secret.wav")
        internal_link = voices_dir / "chill.wav"
        escaping_link = voices_dir / "interviewer.wav"
        try:
            internal_link.symlink_to(mentor_wav)
            escaping_link.symlink_to(outside_wav)
        except OSError:
            pytest.skip("Symlink creation requires elevated privileges / Developer Mode on Windows")

        assert mgr.resolve_ref_audio("chill") == mentor_wav.resolve()
        assert validate_voice_ref_path(escaping_link, voices_dir=voices_dir) is None
        assert mgr.resolve_ref_audio("interviewer") is None
        with pytest.raises(ValueError):
            mgr.save_custom_persona(
                name="evil_clone",
                chatterbox_ref_audio=str(escaping_link),
            )

    def test_dotdot_traversal_and_yaml_rejected_ref_audio(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        voices_dir = tmp_path / "voices"
        sub_dir = voices_dir / "sub"
        sub_dir.mkdir(parents=True, exist_ok=True)
        outside_wav = _write_test_wav(tmp_path / "escape.wav")
        valid_wav = _write_test_wav(voices_dir / "legit.wav")

        # Parent-directory traversal paths MUST be rejected up front before abspath()/resolve()
        traversal_1 = voices_dir / ".." / "escape.wav"
        traversal_2 = voices_dir / "sub" / ".." / ".." / "escape.wav"
        assert traversal_1.resolve() == outside_wav.resolve()
        assert traversal_2.resolve() == outside_wav.resolve()
        assert validate_voice_ref_path(traversal_1, voices_dir=voices_dir) is None
        assert validate_voice_ref_path(traversal_2, voices_dir=voices_dir) is None
        assert validate_voice_ref_path(valid_wav, voices_dir=voices_dir) == valid_wav.resolve()

        # Hand-edited YAML with rejected chatterbox_ref_audio MUST drop it to None on load and log a warning
        personas_path = tmp_path / "personas.yaml"
        personas_path.write_text(
            "personas:\n"
            "  traverser:\n"
            "    display_name: Traverser\n"
            f"    chatterbox_ref_audio: '{traversal_1}'\n"
            "  good_ref:\n"
            "    display_name: Good Ref\n"
            f"    chatterbox_ref_audio: '{valid_wav}'\n",
            encoding="utf-8",
        )
        with caplog.at_level("WARNING", logger="perla.tts.personas"):
            mgr = VoicePersonaManager(
                personas_path=personas_path,
                state_path=tmp_path / "persona_state.json",
                voices_dir=voices_dir,
            )

        bad_loaded = mgr.get("traverser")
        assert bad_loaded is not None
        assert bad_loaded.chatterbox_ref_audio is None
        assert any("traverser" in rec.message for rec in caplog.records)

        good_loaded = mgr.get("good_ref")
        assert good_loaded is not None
        assert good_loaded.chatterbox_ref_audio == str(valid_wav.resolve())

    def test_in_memory_rollback_on_save_oserror(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mgr = VoicePersonaManager(
            personas_path=tmp_path / "personas.yaml",
            state_path=tmp_path / "persona_state.json",
            voices_dir=tmp_path / "voices",
        )
        mgr.save_custom_persona(name="coach_v1", display_name="Coach V1", rate="+0%")
        mgr.set_active("coach_v1")

        # 1. set_active rolls back _active_name on OSError
        def _fail_state() -> None:
            raise OSError("disk full")

        monkeypatch.setattr(mgr, "_save_active_state_locked", _fail_state)
        with pytest.raises(OSError, match="disk full"):
            mgr.set_active("interviewer")
        assert mgr.active_name == "coach_v1"

        # 2. save_custom_persona rolls back both new insert and update on OSError
        def _fail_custom() -> None:
            raise OSError("read-only filesystem")

        monkeypatch.setattr(mgr, "_save_custom_personas_locked", _fail_custom)
        with pytest.raises(OSError, match="read-only"):
            mgr.save_custom_persona(name="brand_new", display_name="Brand New")
        assert mgr.get("brand_new") is None

        with pytest.raises(OSError, match="read-only"):
            mgr.save_custom_persona(name="coach_v1", display_name="Mutated", rate="+15%")
        restored = mgr.get("coach_v1")
        assert restored is not None
        assert restored.display_name == "Coach V1"
        assert restored.rate == "+0%"

        # 3. delete_custom_persona rolls back _custom on personas save OSError
        with pytest.raises(OSError, match="read-only"):
            mgr.delete_custom_persona("coach_v1")
        assert mgr.get("coach_v1") is not None
        assert mgr.active_name == "coach_v1"

        # 4. delete_custom_persona rolls back both _active_name and _custom if state save fails
        monkeypatch.undo()
        monkeypatch.setattr(mgr, "_save_active_state_locked", _fail_state)
        with pytest.raises(OSError, match="disk full"):
            mgr.delete_custom_persona("coach_v1")
        assert mgr.active_name == "coach_v1"
        assert mgr.get("coach_v1") is not None


class TestParsePersonaCommand:
    @pytest.mark.parametrize(
        "phrase",
        [
            "personas batao",
            "list personas",
            "voice studio",
            "voice personas",
            "/persona",
            "/personas",
            "kaunse personas hain",
            "Hey Perla, personas batao",
        ],
    )
    def test_list_commands(self, phrase: str) -> None:
        cmd = parse_persona_command(phrase)
        assert cmd == PersonaCommand(action="list", persona_name="")

    @pytest.mark.parametrize(
        "phrase",
        [
            "reset persona",
            "default persona",
            "normal perla wapas aao",
            "perla persona on",
            "/persona reset",
            "/persona perla",
            "Hey Perla, normal perla wapas aao",
        ],
    )
    def test_reset_commands(self, phrase: str) -> None:
        cmd = parse_persona_command(phrase)
        assert cmd == PersonaCommand(action="reset", persona_name="perla")

    @pytest.mark.parametrize(
        ("phrase", "expected"),
        [
            ("/persona interviewer", "interviewer"),
            ("/persona mentor", "mentor"),
            ("interviewer persona on", "interviewer"),
            ("interviewer persona", "interviewer"),
            ("focus persona on", "focus"),
            ("focus persona", "focus"),
            ("switch persona to chill", "chill"),
            ("persona mentor karo", "mentor"),
            ("strict interviewer bano", "interviewer"),
            ("interviewer bano", "interviewer"),
            ("focus coach bano", "focus"),
            ("chill friend bano", "chill"),
            ("mentor bano", "mentor"),
            ("senior mentor bano", "mentor"),
            ("Hey Perla, strict interviewer bano", "interviewer"),
        ],
    )
    def test_switch_commands(self, phrase: str, expected: str) -> None:
        cmd = parse_persona_command(phrase)
        assert cmd == PersonaCommand(action="switch", persona_name=expected)

    def test_custom_persona_switch_with_available_names(self) -> None:
        names = [*BUILTIN_PERSONA_NAMES, "jarvis_coach"]
        assert parse_persona_command("jarvis_coach persona on", available_names=names) == PersonaCommand(
            action="switch", persona_name="jarvis_coach"
        )
        assert parse_persona_command("jarvis_coach bano", available_names=names) == PersonaCommand(
            action="switch", persona_name="jarvis_coach"
        )
        assert parse_persona_command("/persona jarvis_coach", available_names=names) == PersonaCommand(
            action="switch", persona_name="jarvis_coach"
        )

    @pytest.mark.parametrize(
        "mode_phrase",
        [
            "focus mode",
            "focus mode on",
            "focus mode off",
            "study mode",
            "study mode on",
            "study focus mode",
            "brief mode",
            "brief mode on",
            "drill mode",
            "drill mode on",
            "normal mode",
            "normal mode on",
            "default mode",
            "deep work mode",
            "interview mode",
        ],
    )
    def test_never_collides_with_voice_mode_commands(self, mode_phrase: str) -> None:
        assert parse_persona_command(mode_phrase) is None
        mode, _is_query = parse_mode_command(mode_phrase)
        assert mode is not None

    @pytest.mark.parametrize(
        "non_cmd",
        [
            "",
            "   ",
            "focus karo",
            "hero bano",
            "delete persona",
            "what is a persona in product design?",
            "please explain how interviewer persona differs from mentor persona in long detail today",
        ],
    )
    def test_non_persona_phrases_return_none(self, non_cmd: str) -> None:
        assert parse_persona_command(non_cmd) is None


class TestRecordVoiceRefCLI:
    def test_record_voice_ref_cli_writes_trimmed_normalized_wav(self, tmp_path: Path) -> None:
        sr = 16000
        # Build 4.0s synthetic signal: 0.5s silence + 2.5s clean 440Hz tone (low amplitude) + 1.0s silence
        silence_lead = np.zeros(int(sr * 0.5), dtype=np.int16)
        t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
        tone = (np.sin(2.0 * np.pi * 440.0 * t) * 1500.0).astype(np.int16)
        silence_tail = np.zeros(int(sr * 1.0), dtype=np.int16)
        full_signal = np.concatenate([silence_lead, tone, silence_tail])

        captured_kwargs: dict[str, Any] = {}

        class _SyntheticCapture:
            def __init__(self, **kwargs: Any) -> None:
                captured_kwargs.update(kwargs)
                self._pos = 0
                self._chunk = int(kwargs.get("chunk_size", 1280))
                self.started = False
                self.stopped = False

            def start(self) -> None:
                self.started = True

            def drain(self) -> None:
                pass

            def read_chunk(self) -> np.ndarray | None:
                if self._pos >= full_signal.size:
                    return None
                nxt = full_signal[self._pos : self._pos + self._chunk]
                self._pos += self._chunk
                return nxt

            def stop(self) -> None:
                self.stopped = True

        cfg = PerlaConfig()
        cfg.audio.sample_rate = sr
        cfg.audio.hardware_aec = True
        voices_dir = tmp_path / "voices"

        ok, msg = _record_voice_ref_cli(
            cfg,
            persona="interviewer",
            seconds=4.0,
            voices_dir=voices_dir,
            base_dir=tmp_path,
            capture_factory=_SyntheticCapture,
        )
        assert ok is True, msg
        assert "interviewer" in msg

        # Verify hardware AEC & binary path forwarded cleanly
        assert captured_kwargs["hardware_aec"] is True
        assert Path(captured_kwargs["aec_binary"]) == tmp_path / "ui" / "perla-aec"

        out_wav = voices_dir / "interviewer.wav"
        assert out_wav.is_file()
        if os.name == "posix":
            assert stat.S_IMODE(out_wav.stat().st_mode) == 0o600

        # Read back and verify valid 16-bit mono WAV, trimmed silence, normalized RMS
        with wave.open(str(out_wav), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == sr
            n_frames = wf.getnframes()
            pcm_bytes = wf.readframes(n_frames)

        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        duration = audio.size / float(sr)
        # Trimmed from 4.0s down to ~2.5s (+ ~0.12s padding)
        assert 2.3 <= duration <= 2.9
        rms = float(np.sqrt(np.mean(audio * audio)))
        assert 0.08 <= rms <= 0.16
        assert float(np.max(np.abs(audio))) <= 0.95

        # Auto-discovered by VoicePersonaManager
        mgr = VoicePersonaManager(
            personas_path=tmp_path / "personas.yaml",
            state_path=tmp_path / "persona_state.json",
            voices_dir=voices_dir,
        )
        assert mgr.resolve_ref_audio("interviewer") == out_wav.resolve()

    def test_record_voice_ref_cli_rejects_invalid_persona_and_silence(self, tmp_path: Path) -> None:
        cfg = PerlaConfig()
        ok_bad, msg_bad = _record_voice_ref_cli(
            cfg,
            persona="../escape",
            seconds=3.0,
            voices_dir=tmp_path / "voices",
        )
        assert ok_bad is False
        assert "Invalid persona name" in msg_bad

        class _SilentCapture:
            def __init__(self, **_kwargs: Any) -> None:
                self._left = 40

            def start(self) -> None:
                pass

            def drain(self) -> None:
                pass

            def read_chunk(self) -> np.ndarray | None:
                if self._left <= 0:
                    return None
                self._left -= 1
                return np.zeros(1280, dtype=np.int16)

            def stop(self) -> None:
                pass

        ok_silent, msg_silent = _record_voice_ref_cli(
            cfg,
            persona="focus",
            seconds=1.0,  # clamped to 3.0s
            voices_dir=tmp_path / "voices",
            capture_factory=_SilentCapture,
        )
        assert ok_silent is False
        assert "quiet" in msg_silent.lower() or "silent" in msg_silent.lower()
