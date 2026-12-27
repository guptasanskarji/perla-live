"""Text-to-speech engines and speech text preprocessing."""

from typing import TYPE_CHECKING, Any

from perla.tts.backchannels import (
    BackchannelBank,
    BackchannelTimer,
    classify_backchannel_intent,
)
from perla.tts.chatterbox_tts import ChatterboxTTSEngine
from perla.tts.edge_tts_engine import EdgeTTSEngine
from perla.tts.kokoro_tts import KokoroTTSEngine
from perla.tts.macos_fallback import MacOSFallbackTTS
from perla.tts.qwen3_tts import Qwen3TTSEngine, roman_hinglish_to_dual_script
from perla.tts.sarvam_tts import (
    SarvamFallbackError,
    SarvamTTSEngine,
    resolve_sarvam_api_key,
)
from perla.tts.sherpa_tts import SherpaOfflineTTSEngine
from perla.tts.text_cleaner import (
    classify_speech_prosody,
    clean_for_speech,
    condense_for_speech,
    normalize_speech_entities,
    split_sentences,
)

if TYPE_CHECKING:
    from perla.tts.personas import (
        BUILTIN_PERSONAS,
        PersonaCommand,
        VoicePersona,
        VoicePersonaManager,
        parse_persona_command,
    )

_PERSONA_EXPORTS = frozenset(
    {
        "BUILTIN_PERSONAS",
        "PersonaCommand",
        "VoicePersona",
        "VoicePersonaManager",
        "parse_persona_command",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily re-export Voice Studio persona symbols to avoid brain->tts->memory->vision import cycles."""
    if name in _PERSONA_EXPORTS:
        from perla.tts import personas as _personas

        value = getattr(_personas, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "BUILTIN_PERSONAS",
    "BackchannelBank",
    "BackchannelTimer",
    "ChatterboxTTSEngine",
    "EdgeTTSEngine",
    "KokoroTTSEngine",
    "MacOSFallbackTTS",
    "PersonaCommand",
    "Qwen3TTSEngine",
    "roman_hinglish_to_dual_script",
    "SarvamFallbackError",
    "SarvamTTSEngine",
    "SherpaOfflineTTSEngine",
    "VoicePersona",
    "VoicePersonaManager",
    "classify_backchannel_intent",
    "classify_speech_prosody",
    "clean_for_speech",
    "condense_for_speech",
    "normalize_speech_entities",
    "parse_persona_command",
    "resolve_sarvam_api_key",
    "split_sentences",
]
