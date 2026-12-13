"""Provider factory resolving vaulted secrets in memory only."""

from __future__ import annotations

from em_harness.config import ProviderSettings
from em_harness.llm.anthropic_compat import AnthropicCompatibleProvider
from em_harness.llm.base import (
    APIMessagePacer,
    DEFAULT_API_DELAY_MAX_SECONDS,
    DEFAULT_API_DELAY_MIN_SECONDS,
    LLMProvider,
)
from em_harness.llm.gemini_compat import GeminiCompatibleProvider
from em_harness.llm.openai_compat import OpenAICompatibleProvider
from em_harness.security.secrets import SecretVault


def create_provider(
    settings: ProviderSettings,
    vault: SecretVault,
    *,
    api_delay_min_seconds: float = DEFAULT_API_DELAY_MIN_SECONDS,
    api_delay_max_seconds: float = DEFAULT_API_DELAY_MAX_SECONDS,
    api_pacer: APIMessagePacer | None = None,
) -> LLMProvider:
    """Instantiate an OpenAI, Anthropic, or Gemini compatible provider.

    Resolves ${secret:KEY_NAME} strictly in memory at construction time;
    raw keys are never persisted to config or exposed to LLM prompt context.
    """
    api_key = vault.resolve_text(settings.api_key_ref) if settings.api_key_ref else ""

    if settings.provider == "openai":
        return OpenAICompatibleProvider(
            base_url=settings.base_url,
            model=settings.model,
            api_key=api_key,
            timeout_seconds=settings.timeout_seconds,
            max_tokens=settings.max_tokens,
            thinking_enabled=settings.thinking_enabled,
            reasoning_effort=settings.reasoning_effort,
            thinking_budget_tokens=settings.thinking_budget_tokens,
            api_pacer=api_pacer,
            api_delay_min_seconds=api_delay_min_seconds,
            api_delay_max_seconds=api_delay_max_seconds,
        )
    if settings.provider == "anthropic":
        return AnthropicCompatibleProvider(
            base_url=settings.base_url,
            model=settings.model,
            api_key=api_key,
            timeout_seconds=settings.timeout_seconds,
            max_tokens=settings.max_tokens,
            thinking_enabled=settings.thinking_enabled,
            reasoning_effort=settings.reasoning_effort,
            thinking_budget_tokens=settings.thinking_budget_tokens,
            api_pacer=api_pacer,
            api_delay_min_seconds=api_delay_min_seconds,
            api_delay_max_seconds=api_delay_max_seconds,
        )
    if settings.provider == "gemini":
        return GeminiCompatibleProvider(
            base_url=settings.base_url,
            model=settings.model,
            api_key=api_key,
            timeout_seconds=settings.timeout_seconds,
            max_tokens=settings.max_tokens,
            thinking_enabled=settings.thinking_enabled,
            reasoning_effort=settings.reasoning_effort,
            thinking_budget_tokens=settings.thinking_budget_tokens,
            api_pacer=api_pacer,
            api_delay_min_seconds=api_delay_min_seconds,
            api_delay_max_seconds=api_delay_max_seconds,
        )
    raise ValueError(f"Unsupported provider protocol: {settings.provider!r}")
