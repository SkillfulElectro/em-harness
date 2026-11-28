"""OpenAI-compatible server adapter (/chat/completions)."""

from __future__ import annotations

import json
from typing import Any

import httpx

from em_harness.llm.base import (
    LLMProvider,
    LLMResponse,
    Message,
    ToolCall,
    ToolDefinition,
    extract_inline_think_tags,
)


def _supports_openai_reasoning_effort(model: str) -> bool:
    norm = model.strip().lower()
    prefixes = ("o1", "o3", "o4", "gpt-5", "deepseek-r1", "deepseek-reasoner", "qwq")
    return norm.startswith(prefixes) or "reasoner" in norm or "thinking" in norm


class OpenAICompatibleProvider(LLMProvider):
    """Works with OpenAI, Ollama, vLLM, LM Studio, OpenRouter, and LiteLLM proxies."""

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        url = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        wire_messages: list[dict[str, Any]] = []
        if system_prompt:
            wire_messages.append({"role": "system", "content": system_prompt})

        for msg in messages:
            if msg.role == "tool":
                wire_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "call_0",
                        "content": msg.content,
                    }
                )
            elif msg.role == "assistant" and msg.tool_calls:
                wire_messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments),
                                },
                            }
                            for tc in msg.tool_calls
                        ],
                    }
                )
            else:
                wire_messages.append({"role": msg.role, "content": msg.content})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": wire_messages,
            "max_tokens": self.max_tokens,
        }
        if (
            self.thinking_enabled
            and self.reasoning_effort in ("low", "medium", "high")
            and _supports_openai_reasoning_effort(self.model)
        ):
            payload["reasoning_effort"] = self.reasoning_effort
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in tools
            ]
        return url, headers, payload

    def parse_response(self, data: dict[str, Any]) -> LLMResponse:
        choices = data.get("choices") or []
        if not choices:
            return LLMResponse(content="", model=str(data.get("model", self.model)))
        choice = choices[0]
        msg = choice.get("message") or {}
        raw_content = str(msg.get("content") or "")

        # Extract native reasoning_content/reasoning fields + inline <think>...</think> tags
        thinking_parts: list[str] = []
        for key in ("reasoning_content", "reasoning"):
            val = msg.get(key)
            if isinstance(val, str) and val.strip():
                thinking_parts.append(val.strip())
        inline_thought, clean_content = extract_inline_think_tags(raw_content)
        if inline_thought:
            thinking_parts.append(inline_thought)

        parsed_calls: list[ToolCall] = []
        for idx, raw_call in enumerate(msg.get("tool_calls") or []):
            fn = raw_call.get("function") or {}
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {"_raw": str(raw_args)}
            parsed_calls.append(
                ToolCall(
                    id=str(raw_call.get("id") or f"call_{idx}"),
                    name=str(fn.get("name", "")),
                    arguments=args,
                )
            )

        raw_usage = data.get("usage") or {}
        usage: dict[str, int] = {}
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if isinstance(raw_usage.get(k), int):
                usage[k] = raw_usage[k]
        details = raw_usage.get("completion_tokens_details") or {}
        if isinstance(details.get("reasoning_tokens"), int):
            usage["reasoning_tokens"] = details["reasoning_tokens"]

        return LLMResponse(
            content=clean_content,
            thinking="\n\n".join(thinking_parts),
            tool_calls=parsed_calls,
            model=str(data.get("model", self.model)),
            stop_reason=choice.get("finish_reason"),
            usage=usage,
        )

    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        url, headers, payload = self.build_request(
            system_prompt=system_prompt, messages=messages, tools=tools
        )
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            return self.parse_response(response.json())
