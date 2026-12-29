"""Standalone Streaming Brain engine for Perla (no external CLI PTY required)."""

from perla.brain.apple_fm import (
    APPLE_FM_CONTEXT_TOKENS,
    APPLE_FM_SOFT_TOKEN_CAP,
    AppleFoundationModelsClient,
    compact_messages_to_summary,
    estimate_tokens,
    format_apple_fm_hint,
)
from perla.brain.clause_splitter import ClauseSplitter
from perla.brain.engine import BrainTurnResult, StandaloneBrain
from perla.brain.fast_agy_voice import (
    FastAgyVoiceBrain,
    FastVoiceResult,
    classify_voice_turn_route,
)
from perla.brain.providers import (
    DEFAULT_FALLBACK_ORDER,
    PROVIDERS,
    STANDALONE_BACKENDS,
    ProviderSpec,
    ResolvedProvider,
    detect_available_providers,
    is_apple_fm_available,
    is_ollama_reachable,
    is_standalone_backend,
    load_secrets_env,
    resolve_api_key,
    resolve_provider_chain,
)
from perla.brain.session import BrainSession, build_system_prompt, read_user_profile_summary
from perla.brain.streaming_client import (
    AuthError,
    BrainClientError,
    OpenAICompatStreamingClient,
    ProviderUnavailableError,
    RateLimitError,
    StreamResult,
    parse_sse_stream,
)
from perla.brain.tools import BrainToolRegistry

__all__ = [
    "APPLE_FM_CONTEXT_TOKENS",
    "APPLE_FM_SOFT_TOKEN_CAP",
    "AppleFoundationModelsClient",
    "AuthError",
    "BrainClientError",
    "BrainSession",
    "BrainToolRegistry",
    "BrainTurnResult",
    "ClauseSplitter",
    "DEFAULT_FALLBACK_ORDER",
    "FastAgyVoiceBrain",
    "FastVoiceResult",
    "OpenAICompatStreamingClient",
    "PROVIDERS",
    "ProviderSpec",
    "ProviderUnavailableError",
    "RateLimitError",
    "ResolvedProvider",
    "STANDALONE_BACKENDS",
    "StandaloneBrain",
    "StreamResult",
    "build_system_prompt",
    "classify_voice_turn_route",
    "compact_messages_to_summary",
    "detect_available_providers",
    "estimate_tokens",
    "format_apple_fm_hint",
    "is_apple_fm_available",
    "is_ollama_reachable",
    "is_standalone_backend",
    "load_secrets_env",
    "parse_sse_stream",
    "read_user_profile_summary",
    "resolve_api_key",
    "resolve_provider_chain",
]
