"""Anthropic-compatible server adapter (/messages)."""

from __future__ import annotations

from typing import Any

import httpx

from em_harness.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition

ANTHROPIC_VERSION = "2023-06-01"


class AnthropicCompatibleProvider(LLMProvider):
    """Works with Anthropic Messages API and Anthropic-compatible gateways."""

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        url = f"{self.base_url}/messages"
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "anthropic-version": ANTHROPIC_VERSION,
        }
        if self._api_key:
            headers["x-api-key"] = self._api_key

        wire_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                tool_block = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "toolu_0",
                    "content": msg.content,
                }
                # Group consecutive tool_result blocks into one user turn (required by Anthropic)
                if (
                    wire_messages
                    and wire_messages[-1]["role"] == "user"
                    and isinstance(wire_messages[-1]["content"], list)
                    and wire_messages[-1]["content"]
                    and wire_messages[-1]["content"][0].get("type") == "tool_result"
                ):
                    wire_messages[-1]["content"].append(tool_block)
                else:
                    wire_messages.append({"role": "user", "content": [tool_block]})
            elif msg.role == "assistant" and msg.tool_calls:
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                wire_messages.append({"role": "assistant", "content": blocks})
            else:
                wire_messages.append({"role": msg.role, "content": msg.content})

        effective_max_tokens = self.max_tokens
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": effective_max_tokens,
            "messages": wire_messages,
        }
        if self.thinking_enabled and self.thinking_budget_tokens >= 1024:
            if effective_max_tokens <= self.thinking_budget_tokens:
                payload["max_tokens"] = self.thinking_budget_tokens + 1024
            payload["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.thinking_budget_tokens,
            }
        if system_prompt:
            payload["system"] = system_prompt
        if tools:
            payload["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                for tool in tools
            ]
        return url, headers, payload

    def parse_response(self, data: dict[str, Any]) -> LLMResponse:
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        parsed_calls: list[ToolCall] = []
        for idx, block in enumerate(data.get("content") or []):
            block_type = block.get("type")
            if block_type == "thinking":
                thought = str(block.get("thinking", "")).strip()
                if thought:
                    thinking_parts.append(thought)
            elif block_type == "redacted_thinking":
                thinking_parts.append("[redacted thinking block]")
            elif block_type == "text":
                text_parts.append(str(block.get("text", "")))
            elif block_type == "tool_use":
                raw_input = block.get("input")
                parsed_calls.append(
                    ToolCall(
                        id=str(block.get("id") or f"toolu_{idx}"),
                        name=str(block.get("name", "")),
                        arguments=raw_input if isinstance(raw_input, dict) else {},
                    )
                )
        raw_usage = data.get("usage") or {}
        usage: dict[str, int] = {}
        if isinstance(raw_usage.get("input_tokens"), int):
            usage["prompt_tokens"] = raw_usage["input_tokens"]
        if isinstance(raw_usage.get("output_tokens"), int):
            usage["completion_tokens"] = raw_usage["output_tokens"]
        return LLMResponse(
            content="\n".join(part for part in text_parts if part),
            thinking="\n\n".join(thinking_parts),
            tool_calls=parsed_calls,
            model=str(data.get("model", self.model)),
            stop_reason=data.get("stop_reason"),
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
