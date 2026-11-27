"""Gemini-compatible server adapter (/models/{model}:generateContent)."""

from __future__ import annotations

from typing import Any

import httpx

from em_harness.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition


class GeminiCompatibleProvider(LLMProvider):
    """Works with Google Gemini REST API and Gemini-compatible proxy servers.

    Always transmits the API key via the `x-goog-api-key` HTTP header instead of
    URL query parameters so keys are never leaked in access logs or tracebacks.
    """

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        model_path = self.model if self.model.startswith("models/") else f"models/{self.model}"
        url = f"{self.base_url}/{model_path}:generateContent"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["x-goog-api-key"] = self._api_key

        contents: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": msg.tool_name or "tool",
                                    "response": {"output": msg.content},
                                }
                            }
                        ],
                    }
                )
            elif msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    parts.append({"functionCall": {"name": tc.name, "args": tc.arguments}})
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            else:
                contents.append({"role": "user", "parts": [{"text": msg.content}]})

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"maxOutputTokens": self.max_tokens},
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.input_schema,
                        }
                        for tool in tools
                    ]
                }
            ]
        return url, headers, payload

    def parse_response(self, data: dict[str, Any]) -> LLMResponse:
        candidates = data.get("candidates") or []
        if not candidates:
            return LLMResponse(content="", model=self.model)
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text_parts: list[str] = []
        parsed_calls: list[ToolCall] = []
        for idx, part in enumerate(parts):
            if "text" in part:
                text_parts.append(str(part["text"]))
            elif "functionCall" in part:
                fc = part["functionCall"] or {}
                raw_args = fc.get("args")
                parsed_calls.append(
                    ToolCall(
                        id=f"gemini_call_{idx}",
                        name=str(fc.get("name", "")),
                        arguments=raw_args if isinstance(raw_args, dict) else {},
                    )
                )
        return LLMResponse(
            content="\n".join(p for p in text_parts if p),
            tool_calls=parsed_calls,
            model=str(data.get("modelVersion", self.model)),
            stop_reason=candidate.get("finishReason"),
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
