"""Abstract LLM provider contract shared across OpenAI, Anthropic, and Gemini adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant", "tool"]


@dataclass(slots=True)
class ToolDefinition:
    """Provider-neutral JSON Schema tool definition."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(slots=True)
class ToolCall:
    """Normalized tool invocation emitted by an LLM server."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class Message:
    """Normalized conversation turn."""

    role: Role
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None


@dataclass(slots=True)
class LLMResponse:
    """Normalized response returned by any compatible server."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    stop_reason: str | None = None


class LLMProvider(ABC):
    """Base class for OpenAI, Anthropic, and Gemini compatible HTTP adapters."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        timeout_seconds: float = 60.0,
        max_tokens: int = 4096,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens

    @abstractmethod
    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Return (url, headers, json_payload) for the target server protocol."""

    @abstractmethod
    def parse_response(self, data: dict[str, Any]) -> LLMResponse:
        """Parse provider-specific JSON into a normalized LLMResponse."""

    @abstractmethod
    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        """Send an async completion request to the configured server."""
