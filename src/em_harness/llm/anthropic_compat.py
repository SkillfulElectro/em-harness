"""Anthropic-compatible server adapter (/messages)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import json
from typing import Any

import httpx

from em_harness.llm.base import (
    LLMProvider,
    LLMResponse,
    Message,
    ProviderAPIError,
    StreamChunk,
    ToolCall,
    ToolDefinition,
    create_http_client,
    emit_response_chunks,
    enrich_protocol_error,
    extract_api_error_detail,
    parse_json_object_response,
    raise_for_status_with_detail,
)

ANTHROPIC_VERSION = "2023-06-01"


class _AnthropicStreamAccumulator:
    """Stateful SSE line parser for Anthropic Messages streaming responses."""

    def __init__(
        self,
        default_model: str,
        on_chunk: Callable[[StreamChunk], None] | None = None,
    ) -> None:
        self._model = default_model
        self._on_chunk = on_chunk
        self._text_parts: list[str] = []
        self._thinking_parts: list[str] = []
        self._blocks: dict[int, dict[str, Any]] = {}
        self._stop_reason: str | None = None
        self._usage: dict[str, int] = {}

    def feed_line(self, raw_line: str) -> None:
        line = raw_line.strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            return
        payload_str = line[5:].strip()
        if not payload_str:
            return
        try:
            event = json.loads(payload_str)
        except json.JSONDecodeError:
            return
        if not isinstance(event, dict):
            return

        event_type = event.get("type")
        if event_type == "error" or ("error" in event and event["error"]):
            detail = extract_api_error_detail(json.dumps(event))
            raise ProviderAPIError(
                f"API stream error: {detail or str(event.get('error'))}",
                raw_detail=detail,
            )
        if event_type == "message_start":
            msg = event.get("message") or {}
            if isinstance(msg, dict):
                if msg.get("model"):
                    self._model = str(msg["model"])
                raw_usage = msg.get("usage") or {}
                if isinstance(raw_usage, dict) and isinstance(raw_usage.get("input_tokens"), int):
                    self._usage["prompt_tokens"] = raw_usage["input_tokens"]

        elif event_type == "content_block_start":
            idx = int(event.get("index", len(self._blocks)))
            block = event.get("content_block") or {}
            if not isinstance(block, dict):
                return
            btype = str(block.get("type", ""))
            entry: dict[str, Any] = {
                "type": btype,
                "id": str(block.get("id") or f"toolu_{idx}"),
                "name": str(block.get("name", "")),
                "input_json": "",
                "input_dict": block.get("input") if isinstance(block.get("input"), dict) else None,
            }
            self._blocks[idx] = entry
            if btype == "thinking":
                initial = str(block.get("thinking") or "")
                if initial:
                    self._thinking_parts.append(initial)
                    if self._on_chunk:
                        self._on_chunk(StreamChunk(kind="thinking", text=initial))
            elif btype == "redacted_thinking":
                marker = "[redacted thinking block]"
                self._thinking_parts.append(marker)
                if self._on_chunk:
                    self._on_chunk(StreamChunk(kind="thinking", text=marker))
            elif btype == "text":
                initial = str(block.get("text") or "")
                if initial:
                    self._text_parts.append(initial)
                    if self._on_chunk:
                        self._on_chunk(StreamChunk(kind="content", text=initial))
            elif btype == "tool_use":
                if self._on_chunk:
                    self._on_chunk(
                        StreamChunk(
                            kind="tool_call",
                            text="",
                            tool_name=entry["name"],
                            tool_call_id=entry["id"],
                        )
                    )

        elif event_type == "content_block_delta":
            idx = int(event.get("index", 0))
            delta = event.get("delta") or {}
            if not isinstance(delta, dict):
                return
            dtype = delta.get("type")
            if dtype == "thinking_delta":
                text = str(delta.get("thinking") or "")
                if text:
                    self._thinking_parts.append(text)
                    if self._on_chunk:
                        self._on_chunk(StreamChunk(kind="thinking", text=text))
            elif dtype == "text_delta":
                text = str(delta.get("text") or "")
                if text:
                    self._text_parts.append(text)
                    if self._on_chunk:
                        self._on_chunk(StreamChunk(kind="content", text=text))
            elif dtype == "input_json_delta":
                partial = str(delta.get("partial_json") or "")
                if partial:
                    block = self._blocks.setdefault(
                        idx,
                        {"type": "tool_use", "id": f"toolu_{idx}", "name": "", "input_json": "", "input_dict": None},
                    )
                    block["input_json"] += partial
                    if self._on_chunk:
                        self._on_chunk(
                            StreamChunk(
                                kind="tool_call",
                                text=partial,
                                tool_name=str(block.get("name", "")),
                                tool_call_id=str(block.get("id", f"toolu_{idx}")),
                            )
                        )

        elif event_type == "message_delta":
            delta = event.get("delta") or {}
            if isinstance(delta, dict) and delta.get("stop_reason") is not None:
                self._stop_reason = str(delta["stop_reason"])
            raw_usage = event.get("usage") or {}
            if isinstance(raw_usage, dict) and isinstance(raw_usage.get("output_tokens"), int):
                self._usage["completion_tokens"] = raw_usage["output_tokens"]

    def finalize(self) -> LLMResponse:
        parsed_calls: list[ToolCall] = []
        for idx in sorted(self._blocks):
            block = self._blocks[idx]
            if block.get("type") != "tool_use":
                continue
            raw_json = str(block.get("input_json") or "").strip()
            if raw_json:
                try:
                    args = json.loads(raw_json)
                    if not isinstance(args, dict):
                        args = {"_raw": raw_json}
                except json.JSONDecodeError:
                    args = {"_raw": raw_json}
            elif isinstance(block.get("input_dict"), dict):
                args = dict(block["input_dict"])
            else:
                args = {}
            parsed_calls.append(
                ToolCall(
                    id=str(block.get("id") or f"toolu_{idx}"),
                    name=str(block.get("name") or ""),
                    arguments=args,
                )
            )

        return LLMResponse(
            content="".join(self._text_parts),
            thinking="".join(self._thinking_parts).strip(),
            tool_calls=parsed_calls,
            model=self._model,
            stop_reason=self._stop_reason,
            usage=self._usage,
        )


class AnthropicCompatibleProvider(LLMProvider):
    """Works with Anthropic Messages API and Anthropic-compatible gateways."""

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        stream: bool = False,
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
            elif (
                not wire_messages
                and msg.role == "assistant"
                and not msg.tool_calls
                and msg.content.startswith("[COMPACTED CONTEXT SUMMARY")
            ):
                # Anthropic requires conversations to begin with a user turn; emit a leading
                # compacted context summary as a user preamble so post-compaction calls succeed.
                wire_messages.append({"role": "user", "content": msg.content})
            else:
                wire_messages.append({"role": msg.role, "content": msg.content})

        # Merge consecutive same-role turns (Anthropic requires alternating user/assistant turns).
        normalized_messages: list[dict[str, Any]] = []
        for entry in wire_messages:
            if normalized_messages and normalized_messages[-1]["role"] == entry["role"]:
                prev_content = normalized_messages[-1]["content"]
                curr_content = entry["content"]
                if isinstance(prev_content, str) and isinstance(curr_content, str):
                    normalized_messages[-1]["content"] = (
                        f"{prev_content}\n\n{curr_content}" if prev_content else curr_content
                    )
                else:
                    prev_blocks = (
                        [{"type": "text", "text": prev_content}]
                        if isinstance(prev_content, str)
                        else list(prev_content)
                    )
                    curr_blocks = (
                        [{"type": "text", "text": curr_content}]
                        if isinstance(curr_content, str)
                        else list(curr_content)
                    )
                    normalized_messages[-1]["content"] = prev_blocks + curr_blocks
            else:
                normalized_messages.append(entry)
        wire_messages = normalized_messages

        effective_max_tokens = self.max_tokens
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": effective_max_tokens,
            "messages": wire_messages,
        }
        if stream:
            payload["stream"] = True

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
        if data.get("type") == "error" or ("error" in data and data["error"]):
            detail = extract_api_error_detail(json.dumps(data))
            raise ProviderAPIError(
                f"API error: {detail or str(data.get('error'))}",
                raw_detail=detail,
            )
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

    def parse_sse_lines(
        self,
        lines: Iterable[str],
        *,
        on_chunk: Callable[[StreamChunk], None] | None = None,
    ) -> LLMResponse:
        """Parse an Anthropic-compatible SSE stream into a normalized LLMResponse."""
        acc = _AnthropicStreamAccumulator(self.model, on_chunk=on_chunk)
        for line in lines:
            acc.feed_line(line)
        return acc.finalize()

    def _fallback_payloads(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        candidates = [payload]
        current_max = int(payload.get("max_tokens", 0) or 0)
        min_allowed = (
            self.thinking_budget_tokens + 1024
            if (self.thinking_enabled and self.thinking_budget_tokens >= 1024)
            else 1024
        )
        seen_limits = {current_max}
        for cap in (64_000, 8_192):
            clamped = max(cap, min_allowed)
            if clamped < current_max and clamped not in seen_limits:
                seen_limits.add(clamped)
                alt = dict(payload)
                alt["max_tokens"] = clamped
                candidates.append(alt)
        if "thinking" in payload:
            no_think = dict(payload)
            no_think.pop("thinking", None)
            no_think["max_tokens"] = min(current_max, 8_192) if current_max > 8_192 else current_max
            candidates.append(no_think)
        return candidates

    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        url, headers, payload = self.build_request(
            system_prompt=system_prompt, messages=messages, tools=tools, stream=False
        )
        candidates = self._fallback_payloads(payload)
        for idx, candidate in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            try:
                async with create_http_client(
                    url, self.timeout_seconds, transport=self._http_transport
                ) as client:
                    response = await client.post(url, headers=headers, json=candidate)
                    if response.status_code in (400, 422) and has_next:
                        continue
                    raise_for_status_with_detail(response)
                    return self.parse_response(parse_json_object_response(response))
            except httpx.RemoteProtocolError as exc:
                if has_next:
                    continue
                raise enrich_protocol_error(exc, url) from exc
        raise RuntimeError("No request candidates available.")  # pragma: no cover

    async def stream_complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_chunk: Callable[[StreamChunk], None] | None = None,
    ) -> LLMResponse:
        url, headers, payload = self.build_request(
            system_prompt=system_prompt, messages=messages, tools=tools, stream=True
        )
        candidates = self._fallback_payloads(payload)
        last_protocol_error: httpx.RemoteProtocolError | None = None

        for idx, candidate in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            emitted_any = False

            def _wrapped_on_chunk(chunk: StreamChunk) -> None:
                nonlocal emitted_any
                emitted_any = True
                if on_chunk is not None:
                    on_chunk(chunk)

            acc = _AnthropicStreamAccumulator(self.model, on_chunk=_wrapped_on_chunk)
            retry_next = False
            try:
                async with create_http_client(
                    url, self.timeout_seconds, transport=self._http_transport
                ) as client:
                    async with client.stream("POST", url, headers=headers, json=candidate) as response:
                        if response.status_code in (400, 422) and has_next:
                            await response.aread()
                            retry_next = True
                        elif response.status_code >= 400:
                            body = (await response.aread()).decode("utf-8", errors="replace")
                            raise_for_status_with_detail(response, body_text=body)
                        else:
                            async for line in response.aiter_lines():
                                acc.feed_line(line)
                            return acc.finalize()
            except httpx.RemoteProtocolError as exc:
                if emitted_any:
                    raise enrich_protocol_error(exc, url) from exc
                last_protocol_error = exc
                retry_next = True

            if retry_next and has_next:
                continue
            if last_protocol_error is not None:
                break

        if last_protocol_error is not None:
            fallback_resp = await self.complete(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
            )
            emit_response_chunks(fallback_resp, on_chunk)
            return fallback_resp

        raise RuntimeError("Streaming completion exhausted without response.")  # pragma: no cover

    async def generate_title(self, *, system_prompt: str, user_prompt: str) -> str:
        return await self._request_title_via_complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
