"""Provider-agnostic LLM adapters for OpenAI, Anthropic, and Gemini compatible servers."""

from em_harness.llm.anthropic_compat import AnthropicCompatibleProvider
from em_harness.llm.base import (
    DiscoveredModel,
    InlineThinkTagStreamParser,
    LLMProvider,
    LLMResponse,
    Message,
    ProviderAPIError,
    StreamChunk,
    ToolCall,
    ToolDefinition,
    extract_api_error_detail,
    format_api_error,
)
from em_harness.llm.context import (
    KNOWN_MODEL_CONTEXT_WINDOWS,
    CompactionResult,
    ContextCompactor,
    compute_chat_context_tokens,
    estimate_conversation_tokens,
    estimate_tokens,
    format_chat_context_usage,
    resolve_context_window,
)
from em_harness.llm.factory import create_provider
from em_harness.llm.gemini_compat import GeminiCompatibleProvider
from em_harness.llm.models_api import (
    fetch_provider_models,
    format_discovered_model_details,
    format_discovered_model_option,
    parse_models_response,
)
from em_harness.llm.openai_compat import OpenAICompatibleProvider
from em_harness.llm.titling import (
    clean_generated_title,
    derive_fallback_title,
    generate_chat_title,
)

__all__ = [
    "AnthropicCompatibleProvider",
    "CompactionResult",
    "ContextCompactor",
    "DiscoveredModel",
    "GeminiCompatibleProvider",
    "InlineThinkTagStreamParser",
    "KNOWN_MODEL_CONTEXT_WINDOWS",
    "LLMProvider",
    "LLMResponse",
    "Message",
    "OpenAICompatibleProvider",
    "ProviderAPIError",
    "StreamChunk",
    "ToolCall",
    "ToolDefinition",
    "clean_generated_title",
    "compute_chat_context_tokens",
    "create_provider",
    "derive_fallback_title",
    "estimate_conversation_tokens",
    "estimate_tokens",
    "extract_api_error_detail",
    "fetch_provider_models",
    "format_api_error",
    "format_chat_context_usage",
    "format_discovered_model_details",
    "format_discovered_model_option",
    "generate_chat_title",
    "parse_models_response",
    "resolve_context_window",
]
