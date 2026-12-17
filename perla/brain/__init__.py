"""Standalone Streaming Brain engine for Perla (no external CLI PTY required)."""

from perla.brain.clause_splitter import ClauseSplitter
from perla.brain.engine import BrainTurnResult, StandaloneBrain
from perla.brain.providers import (
    DEFAULT_FALLBACK_ORDER,
    PROVIDERS,
    STANDALONE_BACKENDS,
    ProviderSpec,
    ResolvedProvider,
    detect_available_providers,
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
    "AuthError",
    "BrainClientError",
    "BrainSession",
    "BrainToolRegistry",
    "BrainTurnResult",
    "ClauseSplitter",
    "DEFAULT_FALLBACK_ORDER",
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
    "detect_available_providers",
    "is_ollama_reachable",
    "is_standalone_backend",
    "load_secrets_env",
    "parse_sse_stream",
    "read_user_profile_summary",
    "resolve_api_key",
    "resolve_provider_chain",
]
