"""Abstract LLM provider contract shared across OpenAI, Anthropic, and Gemini adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import re
from typing import Any, Literal

Role = Literal["user", "assistant", "tool"]

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def extract_inline_think_tags(content: str) -> tuple[str, str]:
    """Extract <think>...</think> blocks emitted by local reasoning models (DeepSeek-R1/QwQ/etc.)."""
    if not content or "<think>" not in content.lower():
        return "", content
    thoughts = [m.group(1).strip() for m in _THINK_TAG_RE.finditer(content) if m.group(1).strip()]
    cleaned = _THINK_TAG_RE.sub("", content).strip()
    return "\n\n".join(thoughts), cleaned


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
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None


@dataclass(slots=True)
class LLMResponse:
    """Normalized response returned by any compatible server."""

    content: str
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    stop_reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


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
        thinking_enabled: bool = True,
        reasoning_effort: str = "medium",
        thinking_budget_tokens: int = 2048,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.thinking_enabled = thinking_enabled
        self.reasoning_effort = reasoning_effort
        self.thinking_budget_tokens = thinking_budget_tokens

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
