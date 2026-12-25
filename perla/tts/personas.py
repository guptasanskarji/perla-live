"""Multi-Persona Voice Studio — built-in & custom voice personas, validation, persistence, and Hinglish command parser."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

import yaml

from perla.memory.store import contains_sensitive_secret
from perla.vision.documents import is_sensitive_document_path

logger = logging.getLogger(__name__)

DEFAULT_PERSONAS_PATH = Path.home() / ".perla" / "personas.yaml"
DEFAULT_PERSONA_STATE_PATH = Path.home() / ".perla" / "persona_state.json"
DEFAULT_VOICES_DIR = Path.home() / ".perla" / "voices"
BUILTIN_PERSONA_NAMES: tuple[str, ...] = (
    "perla",
    "interviewer",
    "focus",
    "mentor",
    "chill",
)

SUPPORTED_VOICE_REF_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3", ".flac", ".m4a")
MAX_VOICE_REF_BYTES: int = 25 * 1024 * 1024  # 25 MB
DEFAULT_EDGE_VOICE = "en-IN-NeerjaExpressiveNeural"

_PERSONA_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$", re.ASCII)
_EDGE_VOICE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,79}$", re.ASCII)
_RATE_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*%?\s*$")
_PITCH_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(?:hz)?\s*$", re.IGNORECASE)
_SENSITIVE_REF_EXTS: frozenset[str] = frozenset({".pem", ".key", ".p12", ".pfx", ".kdbx"})
_SENSITIVE_REF_DIRS: frozenset[str] = frozenset({".ssh", ".aws", ".gnupg", ".kube"})


@dataclass(frozen=True)
class VoicePersona:
    """Immutable definition of one Voice Studio persona."""

    name: str
    display_name: str
    description: str
    prompt_prefix: str
    edge_voice: str = DEFAULT_EDGE_VOICE
    rate: str = "+2%"
    pitch: str = "+0Hz"
    chatterbox_ref_audio: Optional[str] = None
    chatterbox_exaggeration: float = 0.5
    chatterbox_lang_code: str = "hi"
    qwen3_instruct: str = ""
    custom: bool = False


BUILTIN_PERSONAS: dict[str, VoicePersona] = {
    "perla": VoicePersona(
        name="perla",
        display_name="Warm Perla",
        description="Default warm Hinglish personal assistant — friendly, clear, and naturally helpful.",
        prompt_prefix="",
        edge_voice=DEFAULT_EDGE_VOICE,
        rate="+2%",
        pitch="+0Hz",
        chatterbox_ref_audio=None,
        chatterbox_exaggeration=0.50,
        chatterbox_lang_code="hi",
        qwen3_instruct=(
            "A warm, friendly young Indian woman speaking naturally and cheerfully "
            "in a clear, relaxed Hinglish conversational tone."
        ),
        custom=False,
    ),
    "interviewer": VoicePersona(
        name="interviewer",
        display_name="Strict FAANG Interviewer",
        description=(
            "Probing 5-YoE technical interviewer — crisp, analytical, challenges assumptions and edge cases."
        ),
        prompt_prefix=(
            "[Voice Persona: Strict FAANG Interviewer — respond like a sharp, analytical 5-YoE FAANG "
            "technical interviewer; probe assumptions, edge cases, complexity, failure modes, and "
            "system trade-offs crisply without hand-holding.] "
        ),
        edge_voice=DEFAULT_EDGE_VOICE,
        rate="+0%",
        pitch="-2Hz",
        chatterbox_ref_audio=None,
        chatterbox_exaggeration=0.35,
        chatterbox_lang_code="hi",
        qwen3_instruct=(
            "A crisp, composed, analytical Indian woman speaking with calm authority "
            "and measured pacing like a senior technical interviewer."
        ),
        custom=False,
    ),
    "focus": VoicePersona(
        name="focus",
        display_name="Calm Focus Coach",
        description="Soothing, ultra-concise deep-work companion with calm, distraction-free delivery.",
        prompt_prefix=(
            "[Voice Persona: Calm Focus Coach — be soothing, grounded, and ultra-concise; "
            "deliver direct distraction-free guidance that keeps the user in deep work flow.] "
        ),
        edge_voice=DEFAULT_EDGE_VOICE,
        rate="-5%",
        pitch="-3Hz",
        chatterbox_ref_audio=None,
        chatterbox_exaggeration=0.25,
        chatterbox_lang_code="hi",
        qwen3_instruct=(
            "A soothing, unhurried, softly grounded Indian woman speaking slowly "
            "and calmly to support deep focus."
        ),
        custom=False,
    ),
    "mentor": VoicePersona(
        name="mentor",
        display_name="Senior SWE Mentor",
        description=(
            "Patient intern-simple Roman Hinglish teacher with memorable mental models, tricks, and trade-offs."
        ),
        prompt_prefix=(
            "[Voice Persona: Senior SWE Mentor — teach patiently in intern-simple Roman Hinglish "
            "like a supportive 5-YoE Senior SWE mentor; use crisp analogies, memory tricks, and "
            "practical trade-offs.] "
        ),
        edge_voice=DEFAULT_EDGE_VOICE,
        rate="-3%",
        pitch="+0Hz",
        chatterbox_ref_audio=None,
        chatterbox_exaggeration=0.55,
        chatterbox_lang_code="hi",
        qwen3_instruct=(
            "A patient, encouraging Indian woman speaking clearly at a gentle teaching "
            "pace with warm expressive emphasis."
        ),
        custom=False,
    ),
    "chill": VoicePersona(
        name="chill",
        display_name="Chill Friend",
        description="Relaxed, witty, upbeat evening Hinglish chat companion.",
        prompt_prefix=(
            "[Voice Persona: Chill Friend — keep the vibe relaxed, witty, upbeat, and warm "
            "in natural casual Hinglish like a close friend chatting in the evening.] "
        ),
        edge_voice=DEFAULT_EDGE_VOICE,
        rate="+5%",
        pitch="+2Hz",
        chatterbox_ref_audio=None,
        chatterbox_exaggeration=0.70,
        chatterbox_lang_code="hi",
        qwen3_instruct=(
            "A lively, relaxed, cheerful young Indian woman speaking with upbeat energy, "
            "light humor, and friendly warmth."
        ),
        custom=False,
    ),
}


def normalize_persona_name(name: str) -> str:
    """Normalize and strictly validate a persona identifier (`^[a-z0-9][a-z0-9_-]{0,31}$`)."""
    if not isinstance(name, str):
        raise ValueError("Persona name must be a string.")
    cleaned = name.strip().lower()
    if not cleaned or not _PERSONA_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid persona name {name!r}: use 1-32 lowercase ASCII letters, digits, '_' or '-', "
            "starting with a letter or digit."
        )
    return cleaned


def _validate_rate(rate: str, *, default: str = "+2%") -> str:
    """Validate and clamp an Edge-TTS speaking rate string to `[-25%, +35%]`."""
    raw = str(rate or "").strip()
    m = _RATE_RE.match(raw)
    if not m:
        return default
    try:
        val = int(round(float(m.group(1))))
    except ValueError:
        return default
    clamped = max(-25, min(35, val))
    return f"{clamped:+d}%"


def _validate_pitch(pitch: str, *, default: str = "+0Hz") -> str:
    """Validate and clamp an Edge-TTS pitch offset string to `[-10Hz, +10Hz]`."""
    raw = str(pitch or "").strip()
    m = _PITCH_RE.match(raw)
    if not m:
        return default
    try:
        val = int(round(float(m.group(1))))
    except ValueError:
        return default
    clamped = max(-10, min(10, val))
    return f"{clamped:+d}Hz"


def _validate_edge_voice(voice: str) -> str:
    cleaned = str(voice or "").strip()
    if cleaned and _EDGE_VOICE_RE.match(cleaned):
        return cleaned
    return DEFAULT_EDGE_VOICE


def _validate_exaggeration(value: Any, *, default: float = 0.5) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return round(max(0.0, min(1.5, num)), 3)


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


def _is_sensitive_voice_path(path: Path) -> bool:
    if is_sensitive_document_path(path):
        return True
    name = path.name.lower()
    if name == ".env" or name.startswith(".env.") or name.endswith(".env"):
        return True
    if path.suffix.lower() in _SENSITIVE_REF_EXTS:
        return True
    parts_low = {part.lower() for part in path.parts}
    if parts_low & _SENSITIVE_REF_DIRS:
        return True
    return False


def validate_voice_ref_path(
    path: Optional[str | Path],
    *,
    voices_dir: Path = DEFAULT_VOICES_DIR,
) -> Optional[Path]:
    """Validate a local voice-cloning reference audio path.

    Enforces:
    - No `".."` parent-directory traversal components in the input path
    - Supported extension (`.wav`, `.mp3`, `.flac`, `.m4a`)
    - Non-sensitive path (rejects `.env`, `.ssh`, `.pem`, `.key`, etc. pre- and post-resolve)
    - No symlink escape outside `voices_dir` when the input path resides inside `voices_dir`
    - Target exists, is a regular file, and is `<= 25 MB` (and non-empty)

    Returns the resolved `Path` when valid, or `None` otherwise.
    """
    if path is None:
        return None
    raw_str = str(path).strip()
    if not raw_str:
        return None

    raw = Path(raw_str).expanduser()
    voices_exp = Path(voices_dir).expanduser()

    # Reject any parent-directory traversal component up front before abspath()/resolve()
    if ".." in raw.parts:
        logger.warning("Refused voice reference path containing '..': %s", raw)
        return None

    # Reject sensitive raw paths immediately (even before resolving symlinks)
    if _is_sensitive_voice_path(raw):
        return None

    if raw.suffix.lower() not in SUPPORTED_VOICE_REF_EXTENSIONS:
        return None

    try:
        voices_root = voices_exp.resolve(strict=False)
        raw_abs = Path(os.path.abspath(str(raw)))
        voices_abs = Path(os.path.abspath(str(voices_exp)))
        voices_root_abs = Path(os.path.abspath(str(voices_root)))
        raw_parent_res = raw.parent.resolve(strict=False)
    except OSError:
        return None

    inside_voices = (
        _is_relative_to(raw_abs, voices_abs)
        or _is_relative_to(raw_abs, voices_root_abs)
        or _is_relative_to(raw_parent_res, voices_root)
    )

    try:
        target = raw.resolve(strict=True)
    except OSError:
        return None

    if inside_voices and not _is_relative_to(target, voices_root):
        logger.warning("Refused voice reference symlink escaping voices_dir: %s -> %s", raw, target)
        return None

    if _is_sensitive_voice_path(target):
        return None

    if target.suffix.lower() not in SUPPORTED_VOICE_REF_EXTENSIONS:
        return None

    try:
        if not target.is_file():
            return None
        size = target.stat().st_size
    except OSError:
        return None

    if size <= 0 or size > MAX_VOICE_REF_BYTES:
        return None

    return target


def _atomic_write_text(path: Path, content: str) -> None:
    """Write UTF-8 text atomically with `0o600` permissions on POSIX."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        if os.name == "posix":
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                fp = os.fdopen(fd, "w", encoding="utf-8")
            except Exception:
                os.close(fd)
                raise
            with fp:
                fp.write(content)
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
        else:
            tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _persona_to_yaml_entry(persona: VoicePersona) -> dict[str, Any]:
    return {
        "display_name": persona.display_name,
        "description": persona.description,
        "prompt_prefix": persona.prompt_prefix,
        "edge_voice": persona.edge_voice,
        "rate": persona.rate,
        "pitch": persona.pitch,
        "chatterbox_ref_audio": persona.chatterbox_ref_audio,
        "chatterbox_exaggeration": persona.chatterbox_exaggeration,
        "chatterbox_lang_code": persona.chatterbox_lang_code,
        "qwen3_instruct": persona.qwen3_instruct,
    }


class VoicePersonaManager:
    """Thread-safe registry for built-in + custom Voice Studio personas and active persona state."""

    def __init__(
        self,
        *,
        personas_path: Path | str = DEFAULT_PERSONAS_PATH,
        state_path: Path | str = DEFAULT_PERSONA_STATE_PATH,
        voices_dir: Path | str = DEFAULT_VOICES_DIR,
        default_persona: str = "perla",
    ) -> None:
        self.personas_path = Path(personas_path).expanduser()
        self.state_path = Path(state_path).expanduser()
        self.voices_dir = Path(voices_dir).expanduser()
        self._lock = threading.RLock()
        self._custom: dict[str, VoicePersona] = {}

        self._load_custom_personas()

        try:
            norm_default = normalize_persona_name(default_persona)
        except ValueError:
            norm_default = "perla"
        if norm_default not in BUILTIN_PERSONAS and norm_default not in self._custom:
            norm_default = "perla"
        self._default_persona = norm_default

        self._active_name = self._load_active_state()

    def _load_custom_personas(self) -> None:
        if not self.personas_path.is_file():
            return
        try:
            raw_text = self.personas_path.read_text(encoding="utf-8")
            data = yaml.safe_load(raw_text) if raw_text.strip() else {}
        except Exception as exc:
            logger.warning("Ignoring unreadable personas YAML %s: %s", self.personas_path, exc)
            return
        if not isinstance(data, dict):
            logger.warning("Ignoring malformed personas YAML (expected mapping): %s", self.personas_path)
            return

        entries = data.get("personas") if isinstance(data.get("personas"), dict) else data
        if not isinstance(entries, dict):
            return

        loaded: dict[str, VoicePersona] = {}
        for raw_name, spec in entries.items():
            if not isinstance(spec, dict):
                continue
            try:
                norm = normalize_persona_name(str(raw_name))
            except ValueError:
                logger.warning("Skipping invalid custom persona name in YAML: %r", raw_name)
                continue
            if norm in BUILTIN_PERSONAS:
                logger.warning("Skipping custom persona %r: cannot override built-in persona", norm)
                continue

            display_name = str(spec.get("display_name") or "").strip() or norm.replace("_", " ").replace("-", " ").title()
            description = str(spec.get("description") or "").strip()
            prompt_prefix = str(spec.get("prompt_prefix") or "").strip()
            qwen3_instruct = str(spec.get("qwen3_instruct") or "").strip()

            if (
                contains_sensitive_secret(prompt_prefix)
                or contains_sensitive_secret(description)
                or contains_sensitive_secret(display_name)
                or contains_sensitive_secret(qwen3_instruct)
            ):
                logger.warning("Skipping custom persona %r: contains sensitive secret text", norm)
                continue

            ref_raw = spec.get("chatterbox_ref_audio")
            ref_str: Optional[str] = None
            if ref_raw is not None and str(ref_raw).strip():
                raw_ref_text = str(ref_raw).strip()
                validated_ref = validate_voice_ref_path(raw_ref_text, voices_dir=self.voices_dir)
                if validated_ref is None:
                    logger.warning(
                        "Ignoring invalid or disallowed chatterbox_ref_audio for custom persona %r: %r",
                        norm,
                        raw_ref_text,
                    )
                else:
                    ref_str = str(validated_ref)
            lang_code = str(spec.get("chatterbox_lang_code") or "hi").strip().lower() or "hi"

            loaded[norm] = VoicePersona(
                name=norm,
                display_name=display_name,
                description=description,
                prompt_prefix=prompt_prefix,
                edge_voice=_validate_edge_voice(str(spec.get("edge_voice") or DEFAULT_EDGE_VOICE)),
                rate=_validate_rate(str(spec.get("rate") or "+2%")),
                pitch=_validate_pitch(str(spec.get("pitch") or "+0Hz")),
                chatterbox_ref_audio=ref_str,
                chatterbox_exaggeration=_validate_exaggeration(spec.get("chatterbox_exaggeration", 0.5)),
                chatterbox_lang_code=lang_code,
                qwen3_instruct=qwen3_instruct,
                custom=True,
            )

        self._custom = loaded

    def _load_active_state(self) -> str:
        if not self.state_path.is_file():
            return self._default_persona
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Ignoring unreadable persona state %s: %s", self.state_path, exc)
            return self._default_persona
        if not isinstance(data, dict):
            return self._default_persona
        raw_active = data.get("active")
        if not isinstance(raw_active, str):
            return self._default_persona
        try:
            norm = normalize_persona_name(raw_active)
        except ValueError:
            return self._default_persona
        if norm in BUILTIN_PERSONAS or norm in self._custom:
            return norm
        return self._default_persona

    def _save_active_state_locked(self) -> None:
        payload = json.dumps({"active": self._active_name}, indent=2) + "\n"
        _atomic_write_text(self.state_path, payload)

    def _save_custom_personas_locked(self) -> None:
        payload = {
            "personas": {
                name: _persona_to_yaml_entry(persona)
                for name, persona in sorted(self._custom.items())
            }
        }
        rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        _atomic_write_text(self.personas_path, rendered)

    @property
    def active(self) -> VoicePersona:
        with self._lock:
            persona = BUILTIN_PERSONAS.get(self._active_name) or self._custom.get(self._active_name)
            return persona if persona is not None else BUILTIN_PERSONAS["perla"]

    @property
    def active_name(self) -> str:
        with self._lock:
            return self._active_name

    def list_personas(self) -> list[VoicePersona]:
        with self._lock:
            builtins = [BUILTIN_PERSONAS[name] for name in BUILTIN_PERSONA_NAMES]
            customs = [self._custom[name] for name in sorted(self._custom)]
            return builtins + customs

    def get(self, name: str) -> Optional[VoicePersona]:
        try:
            norm = normalize_persona_name(name)
        except ValueError:
            return None
        with self._lock:
            return BUILTIN_PERSONAS.get(norm) or self._custom.get(norm)

    def resolve_ref_audio(self, name: str) -> Optional[Path]:
        """Resolve validated voice-reference audio for `name` (explicit path or auto-discovered in `voices_dir`)."""
        try:
            norm = normalize_persona_name(name)
        except ValueError:
            return None
        with self._lock:
            persona = BUILTIN_PERSONAS.get(norm) or self._custom.get(norm)

        if persona is not None and persona.chatterbox_ref_audio:
            resolved = validate_voice_ref_path(persona.chatterbox_ref_audio, voices_dir=self.voices_dir)
            if resolved is not None:
                return resolved

        for ext in SUPPORTED_VOICE_REF_EXTENSIONS:
            candidate = self.voices_dir / f"{norm}{ext}"
            if candidate.exists() or candidate.is_symlink():
                validated = validate_voice_ref_path(candidate, voices_dir=self.voices_dir)
                if validated is not None:
                    return validated
        return None

    def set_active(self, name: str) -> VoicePersona:
        norm = normalize_persona_name(name)
        with self._lock:
            persona = BUILTIN_PERSONAS.get(norm) or self._custom.get(norm)
            if persona is None:
                raise ValueError(f"Unknown voice persona: {norm!r}")
            prev_active = self._active_name
            self._active_name = norm
            try:
                self._save_active_state_locked()
            except OSError:
                self._active_name = prev_active
                raise
            return persona

    def reset(self) -> VoicePersona:
        return self.set_active("perla")

    def save_custom_persona(
        self,
        *,
        name: str,
        display_name: str = "",
        description: str = "",
        prompt_prefix: str = "",
        edge_voice: str = DEFAULT_EDGE_VOICE,
        rate: str = "+2%",
        pitch: str = "+0Hz",
        chatterbox_ref_audio: Optional[str] = None,
        chatterbox_exaggeration: float = 0.5,
        chatterbox_lang_code: str = "hi",
        qwen3_instruct: str = "",
    ) -> VoicePersona:
        norm = normalize_persona_name(name)
        if norm in BUILTIN_PERSONAS:
            raise ValueError(f"Cannot overwrite built-in voice persona: {norm!r}")

        clean_display = (display_name or "").strip() or norm.replace("_", " ").replace("-", " ").title()
        clean_desc = (description or "").strip()
        clean_prefix = (prompt_prefix or "").strip()
        clean_instruct = (qwen3_instruct or "").strip()

        for field_label, field_val in (
            ("prompt_prefix", clean_prefix),
            ("description", clean_desc),
            ("display_name", clean_display),
            ("qwen3_instruct", clean_instruct),
        ):
            if contains_sensitive_secret(field_val):
                raise ValueError(
                    f"Refused to save persona {norm!r}: {field_label} appears to contain a sensitive secret."
                )

        validated_ref_str: Optional[str] = None
        if chatterbox_ref_audio is not None and str(chatterbox_ref_audio).strip():
            validated_ref = validate_voice_ref_path(chatterbox_ref_audio, voices_dir=self.voices_dir)
            if validated_ref is None:
                raise ValueError(
                    f"Invalid or disallowed voice reference audio path: {chatterbox_ref_audio!r}"
                )
            validated_ref_str = str(validated_ref)

        persona = VoicePersona(
            name=norm,
            display_name=clean_display,
            description=clean_desc,
            prompt_prefix=clean_prefix,
            edge_voice=_validate_edge_voice(edge_voice),
            rate=_validate_rate(rate),
            pitch=_validate_pitch(pitch),
            chatterbox_ref_audio=validated_ref_str,
            chatterbox_exaggeration=_validate_exaggeration(chatterbox_exaggeration),
            chatterbox_lang_code=(str(chatterbox_lang_code or "hi").strip().lower() or "hi"),
            qwen3_instruct=clean_instruct,
            custom=True,
        )

        with self._lock:
            had_prev = norm in self._custom
            prev_persona = self._custom.get(norm)
            self._custom[norm] = persona
            try:
                self._save_custom_personas_locked()
            except OSError:
                if had_prev and prev_persona is not None:
                    self._custom[norm] = prev_persona
                else:
                    self._custom.pop(norm, None)
                raise
        return persona

    def delete_custom_persona(self, name: str) -> bool:
        norm = normalize_persona_name(name)
        if norm in BUILTIN_PERSONAS:
            raise ValueError(f"Cannot delete built-in voice persona: {norm!r}")
        with self._lock:
            if norm not in self._custom:
                return False
            prev_persona = self._custom[norm]
            prev_active = self._active_name
            del self._custom[norm]
            try:
                self._save_custom_personas_locked()
            except OSError:
                self._custom[norm] = prev_persona
                raise
            if self._active_name == norm:
                self._active_name = "perla"
                try:
                    self._save_active_state_locked()
                except OSError:
                    self._active_name = prev_active
                    self._custom[norm] = prev_persona
                    try:
                        self._save_custom_personas_locked()
                    except OSError:
                        pass
                    raise
            return True

    def status_summary(self) -> dict[str, Any]:
        with self._lock:
            active_name = self._active_name
            personas = self.list_personas()
        items: list[dict[str, Any]] = []
        for p in personas:
            ref_path = self.resolve_ref_audio(p.name)
            items.append(
                {
                    "name": p.name,
                    "display_name": p.display_name,
                    "description": p.description,
                    "prompt_prefix": p.prompt_prefix,
                    "edge_voice": p.edge_voice,
                    "rate": p.rate,
                    "pitch": p.pitch,
                    "chatterbox_ref_audio": p.chatterbox_ref_audio or "",
                    "chatterbox_exaggeration": p.chatterbox_exaggeration,
                    "chatterbox_lang_code": p.chatterbox_lang_code,
                    "qwen3_instruct": p.qwen3_instruct,
                    "custom": p.custom,
                    "active": p.name == active_name,
                    "has_ref_audio": ref_path is not None,
                    "ref_audio_path": str(ref_path) if ref_path is not None else "",
                }
            )
        return {
            "active": active_name,
            "voices_dir": str(self.voices_dir),
            "personas_path": str(self.personas_path),
            "personas": items,
        }

    def format_list_reply(self) -> str:
        """Return a crisp Roman-Hinglish summary of available personas and the active persona."""
        with self._lock:
            active = self.active
            all_personas = self.list_personas()
        names = ", ".join(p.name for p in all_personas)
        return (
            f"Abhi active persona {active.display_name} ({active.name}) hai. "
            f"Available personas: {names}. "
            'Switch karne ke liye bolo "interviewer bano" ya "/persona mentor".'
        )


@dataclass(frozen=True)
class PersonaCommand:
    """Parsed Voice Studio persona command."""

    action: Literal["list", "switch", "reset"]
    persona_name: str = ""


_BUILTIN_ALIASES: dict[str, str] = {
    "perla": "perla",
    "warm perla": "perla",
    "normal perla": "perla",
    "default perla": "perla",
    "interviewer": "interviewer",
    "strict interviewer": "interviewer",
    "faang interviewer": "interviewer",
    "strict faang interviewer": "interviewer",
    "tech interviewer": "interviewer",
    "focus": "focus",
    "focus coach": "focus",
    "calm focus coach": "focus",
    "mentor": "mentor",
    "senior mentor": "mentor",
    "swe mentor": "mentor",
    "senior swe mentor": "mentor",
    "chill": "chill",
    "chill friend": "chill",
    "chill buddy": "chill",
}

_MODE_WORD_RE = re.compile(r"\bmode\b", re.IGNORECASE)
_PERSONA_WORD_RE = re.compile(r"\bpersonas?\b", re.IGNORECASE)
_LEADING_FILLER_RE = re.compile(r"^(?:(?:hey|hi)\s+perla[\s,]+|perla,\s+|(?:please|plz)\s+)", re.IGNORECASE)
_TRAILING_FILLER_RE = re.compile(r"\s+(?:please|plz|yaar|bhai)$", re.IGNORECASE)

_SLASH_PERSONA_RE = re.compile(r"^/personas?(?:@[A-Za-z0-9_]+)?(?:\s+(?P<arg>.+))?$", re.IGNORECASE)

_LIST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:voice\s+)?personas?\s+(?:batao|bata\s+do|dikhao|dikha\s+do|list|status)$", re.IGNORECASE),
    re.compile(r"^(?:list|show|get|all)\s+(?:voice\s+)?personas?$", re.IGNORECASE),
    re.compile(r"^voice\s+(?:studio|personas?)$", re.IGNORECASE),
    re.compile(
        r"^(?:kaun\s*se|kaun\s*sa|which|what)\s+(?:voice\s+)?personas?(?:\s+(?:hain|hai|are\s+available|available))?$",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:current|active)\s+(?:voice\s+)?persona(?:\s+(?:kya\s+hai|kaun\s*sa\s+hai|batao))?$", re.IGNORECASE),
)

_RESET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^reset\s+(?:voice\s+)?persona$", re.IGNORECASE),
    re.compile(r"^(?:voice\s+)?persona\s+reset(?:\s+(?:karo|kar\s+do))?$", re.IGNORECASE),
    re.compile(r"^default\s+(?:voice\s+)?persona(?:\s+(?:on|karo|kar\s+do|lagao|laga\s+do|chalu(?:\s+karo)?))?$", re.IGNORECASE),
    re.compile(r"^(?:(?:normal|warm|default)\s+)?perla\s+wapas\s+aao$", re.IGNORECASE),
    re.compile(r"^(?:normal|warm|default)\s+perla\s+persona(?:\s+(?:on|karo|kar\s+do))?$", re.IGNORECASE),
    re.compile(r"^perla\s+persona(?:\s+(?:on|karo|kar\s+do|lagao|laga\s+do|chalu(?:\s+karo)?))?$", re.IGNORECASE),
)

_EXPLICIT_SWITCH_PATTERNS: tuple[tuple[re.Pattern[str], bool], ...] = (
    (re.compile(r"^(?:switch|change|set|use)\s+(?:voice\s+)?persona(?:\s+to)?\s+(?P<target>.+)$", re.IGNORECASE), True),
    (
        re.compile(
            r"^(?:voice\s+)?persona\s+(?P<target>.+?)\s+(?:karo|kar\s+do|on|lagao|laga\s+do|chalu(?:\s+karo)?|set\s+karo)$",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        re.compile(
            r"^(?P<target>.+?)\s+(?:voice\s+)?persona\s+(?:on|karo|kar\s+do|lagao|laga\s+do|chalu(?:\s+karo)?)$",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        re.compile(
            r"^(?P<target>.+?)\s+(?:voice\s+)?persona$",
            re.IGNORECASE,
        ),
        False,
    ),
)

_NON_PERSONA_TARGET_WORDS: frozenset[str] = frozenset(
    {
        "list",
        "show",
        "get",
        "all",
        "voice",
        "reset",
        "default",
        "which",
        "what",
        "current",
        "active",
        "kaunse",
        "kaunsa",
        "kaun sa",
        "kya",
        "a",
        "an",
        "my",
        "the",
        "this",
        "that",
        "your",
        "create",
        "new",
        "add",
        "save",
        "edit",
        "update",
        "delete",
        "remove",
        "about",
        "explain",
        "define",
    }
)

_BANO_SWITCH_RE = re.compile(
    r"^(?P<target>.+?)\s+(?:bano|ban\s+jao)$",
    re.IGNORECASE,
)


def _resolve_target_name(
    raw_target: str,
    *,
    known_names: set[str],
    allow_unknown_slug: bool,
) -> Optional[str]:
    cleaned = re.sub(r"\s+", " ", (raw_target or "").strip(" .,!?:;-'\"")).lower()
    if not cleaned:
        return None
    if cleaned in _BUILTIN_ALIASES:
        return _BUILTIN_ALIASES[cleaned]
    if cleaned in known_names:
        return cleaned
    slug_candidate = cleaned.replace(" ", "_")
    if slug_candidate in known_names:
        return slug_candidate
    hyphen_candidate = cleaned.replace(" ", "-")
    if hyphen_candidate in known_names:
        return hyphen_candidate
    if allow_unknown_slug and " " not in cleaned and cleaned not in _NON_PERSONA_TARGET_WORDS:
        try:
            return normalize_persona_name(cleaned)
        except ValueError:
            return None
    return None


def _parse_natural_persona_phrase(
    cleaned: str,
    *,
    known_names: set[str],
    has_explicit_available: bool,
) -> Optional[PersonaCommand]:
    if not cleaned:
        return None

    # Guard against hijacking long conversational sentences
    if len(cleaned.split()) > 10:
        return None

    # CRITICAL NON-COLLISION GUARD: never claim `<x> mode` commands (owned by parse_mode_command)
    if _MODE_WORD_RE.search(cleaned) and not _PERSONA_WORD_RE.search(cleaned):
        return None

    # List commands
    for pat in _LIST_PATTERNS:
        if pat.match(cleaned):
            return PersonaCommand(action="list")

    # Reset commands
    for pat in _RESET_PATTERNS:
        if pat.match(cleaned):
            return PersonaCommand(action="reset", persona_name="perla")

    # Explicit persona switch commands
    for pat, allow_slug_when_unlisted in _EXPLICIT_SWITCH_PATTERNS:
        m = pat.match(cleaned)
        if m:
            target_raw = m.group("target")
            if target_raw.strip().lower() in _NON_PERSONA_TARGET_WORDS:
                continue
            resolved = _resolve_target_name(
                target_raw,
                known_names=known_names,
                allow_unknown_slug=(allow_slug_when_unlisted and not has_explicit_available),
            )
            if resolved is None:
                continue
            if resolved == "perla":
                return PersonaCommand(action="reset", persona_name="perla")
            return PersonaCommand(action="switch", persona_name=resolved)

    # Hinglish roleplay switch ("strict interviewer bano", "focus coach bano", "mentor bano", etc.)
    m_bano = _BANO_SWITCH_RE.match(cleaned)
    if m_bano:
        resolved = _resolve_target_name(
            m_bano.group("target"),
            known_names=known_names,
            allow_unknown_slug=False,
        )
        if resolved is not None:
            if resolved == "perla":
                return PersonaCommand(action="reset", persona_name="perla")
            return PersonaCommand(action="switch", persona_name=resolved)

    return None


def parse_persona_command(
    text: str,
    *,
    available_names: Optional[Iterable[str]] = None,
) -> Optional[PersonaCommand]:
    """Parse natural Hinglish, English, or `/persona` commands into a `PersonaCommand`.

    Strictly avoids colliding with `parse_mode_command` phrases such as `"focus mode"`,
    `"study mode"`, `"brief mode"`, `"drill mode"`, and `"normal mode"`.
    """
    raw = (text or "").strip()
    if not raw:
        return None

    known_names: set[str] = set(BUILTIN_PERSONA_NAMES)
    has_explicit_available = available_names is not None
    if available_names is not None:
        for item in available_names:
            try:
                known_names.add(normalize_persona_name(str(item)))
            except ValueError:
                continue

    # 1. Explicit slash commands (/persona, /personas, /persona <name|reset|list>)
    m_slash = _SLASH_PERSONA_RE.match(raw)
    if m_slash:
        arg = (m_slash.group("arg") or "").strip()
        if not arg or arg.lower() in ("list", "status", "help", "all"):
            return PersonaCommand(action="list")
        if arg.lower() in ("reset", "default", "perla"):
            return PersonaCommand(action="reset", persona_name="perla")
        resolved = _resolve_target_name(arg, known_names=known_names, allow_unknown_slug=True)
        if resolved is None:
            return None
        if resolved == "perla":
            return PersonaCommand(action="reset", persona_name="perla")
        return PersonaCommand(action="switch", persona_name=resolved)

    # 2. Strip punctuation and greeting/polite fillers while preserving "perla persona on" / "perla wapas aao"
    cleaned = raw.strip(" .,!?:;")
    cleaned = _LEADING_FILLER_RE.sub("", cleaned).strip(" .,!?:;")
    cleaned = _TRAILING_FILLER_RE.sub("", cleaned).strip(" .,!?:;")
    if not cleaned:
        return None

    parsed = _parse_natural_persona_phrase(
        cleaned,
        known_names=known_names,
        has_explicit_available=has_explicit_available,
    )
    if parsed is not None:
        return parsed

    # 3. Also tolerate bare leading "perla <command>" (e.g. "perla interviewer bano", "perla personas batao")
    if cleaned.lower().startswith("perla "):
        rest = cleaned[6:].strip(" .,!?:;")
        if rest:
            return _parse_natural_persona_phrase(
                rest,
                known_names=known_names,
                has_explicit_available=has_explicit_available,
            )

    return None


__all__ = [
    "BUILTIN_PERSONAS",
    "BUILTIN_PERSONA_NAMES",
    "DEFAULT_EDGE_VOICE",
    "DEFAULT_PERSONAS_PATH",
    "DEFAULT_PERSONA_STATE_PATH",
    "DEFAULT_VOICES_DIR",
    "MAX_VOICE_REF_BYTES",
    "PersonaCommand",
    "SUPPORTED_VOICE_REF_EXTENSIONS",
    "VoicePersona",
    "VoicePersonaManager",
    "normalize_persona_name",
    "parse_persona_command",
    "validate_voice_ref_path",
]
