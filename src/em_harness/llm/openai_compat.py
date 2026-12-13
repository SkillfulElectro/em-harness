"""OpenAI-compatible server adapter (/chat/completions)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import json
from typing import Any

import httpx

from em_harness.attachments import format_attachment_text_block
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
    extract_inline_think_tags,
    InlineThinkTagStreamParser,
    parse_json_object_response,
    raise_for_status_with_detail,
)
from em_harness.llm.caching import (
    canonicalize_tool_definitions,
    normalize_system_prompt,
    serialize_tool_arguments,
)


def _supports_openai_reasoning_effort(model: str) -> bool:
    norm = model.strip().lower()
    prefixes = ("o1", "o3", "o4", "gpt-5", "deepseek-r1", "deepseek-reasoner", "qwq")
    return norm.startswith(prefixes) or "reasoner" in norm or "thinking" in norm


def _parse_openai_usage(raw_usage: dict[str, Any]) -> dict[str, int]:
    """Parse OpenAI / OpenAI-compatible usage including real cache telemetry if exposed."""
    usage: dict[str, int] = {}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if isinstance(raw_usage.get(k), int):
            usage[k] = raw_usage[k]

    comp_details = raw_usage.get("completion_tokens_details") or {}
    if isinstance(comp_details, dict) and isinstance(comp_details.get("reasoning_tokens"), int):
        usage["reasoning_tokens"] = comp_details["reasoning_tokens"]

    # OpenAI native prompt caching: usage.prompt_tokens_details.cached_tokens
    prompt_details = raw_usage.get("prompt_tokens_details") or {}
    cached_tokens: int | None = None
    if isinstance(prompt_details, dict) and isinstance(prompt_details.get("cached_tokens"), int):
        cached_tokens = prompt_details["cached_tokens"]
    elif isinstance(raw_usage.get("prompt_cache_hit_tokens"), int):
        # DeepSeek / compatible servers exposing explicit hit/miss counts
        cached_tokens = raw_usage["prompt_cache_hit_tokens"]

    if cached_tokens is not None:
        usage["cache_read_tokens"] = max(0, cached_tokens)
        if isinstance(raw_usage.get("prompt_cache_miss_tokens"), int):
            usage["uncached_input_tokens"] = max(0, raw_usage["prompt_cache_miss_tokens"])
        elif "prompt_tokens" in usage:
            usage["uncached_input_tokens"] = max(0, usage["prompt_tokens"] - usage["cache_read_tokens"])

    if isinstance(raw_usage.get("cache_creation_input_tokens"), int):
        usage["cache_creation_tokens"] = max(0, raw_usage["cache_creation_input_tokens"])

    return usage


def _serialize_openai_user_content(msg: Message) -> str | list[dict[str, Any]]:
    """Serialize a user message with optional multimodal image & document attachments."""
    if not msg.attachments:
        return msg.content

    text_blocks: list[str] = []
    if msg.content:
        text_blocks.append(msg.content)

    image_parts: list[dict[str, Any]] = []
    for att in msg.attachments:
        if att.category == "image" and att.inline_b64:
            image_parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{att.media_type};base64,{att.inline_b64}",
                    },
                }
            )
        else:
            text_blocks.append(format_attachment_text_block(att))

    combined_text = "\n\n".join(part for part in text_blocks if part)
    if not image_parts:
        return combined_text

    parts: list[dict[str, Any]] = []
    if combined_text:
        parts.append({"type": "text", "text": combined_text})
    parts.extend(image_parts)
    return parts


class _OpenAIStreamAccumulator:
    """Stateful SSE line parser for OpenAI-compatible streaming responses."""

    def __init__(
        self,
        default_model: str,
        on_chunk: Callable[[StreamChunk], None] | None = None,
    ) -> None:
        self._model = default_model
        self._on_chunk = on_chunk
        self._think_parser = InlineThinkTagStreamParser()
        self._native_thinking: list[str] = []
        self._inline_thinking: list[str] = []
        self._content_parts: list[str] = []
        self._tool_calls: dict[int, dict[str, str]] = {}
        self._stop_reason: str | None = None
        self._usage: dict[str, int] = {}

    def _emit(self, chunk: StreamChunk) -> None:
        if not chunk.text:
            return
        if chunk.kind == "thinking":
            self._inline_thinking.append(chunk.text)
        else:
            self._content_parts.append(chunk.text)
        if self._on_chunk:
            self._on_chunk(chunk)

    def feed_line(self, raw_line: str) -> None:
        line = raw_line.strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            return
        payload_str = line[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            return
        try:
            data = json.loads(payload_str)
        except json.JSONDecodeError:
            return
        if not isinstance(data, dict):
            return
        if "error" in data and data["error"]:
            detail = extract_api_error_detail(json.dumps(data))
            raise ProviderAPIError(
                f"API stream error: {detail or str(data['error'])}",
                raw_detail=detail,
            )
        if data.get("model"):
            self._model = str(data["model"])
        raw_usage = data.get("usage")
        if isinstance(raw_usage, dict):
            self._usage.update(_parse_openai_usage(raw_usage))

        choices = data.get("choices") or []
        if not choices:
            return
        choice = choices[0]
        if choice.get("finish_reason") is not None:
            self._stop_reason = str(choice["finish_reason"])
        delta = choice.get("delta") or {}
        if not isinstance(delta, dict):
            return

        for key in ("reasoning_content", "reasoning"):
            val = delta.get(key)
            if isinstance(val, str) and val:
                self._native_thinking.append(val)
                if self._on_chunk:
                    self._on_chunk(StreamChunk(kind="thinking", text=val))
                break

        content_delta = delta.get("content")
        if isinstance(content_delta, str) and content_delta:
            for chunk in self._think_parser.feed(content_delta):
                self._emit(chunk)

        for raw_tc in delta.get("tool_calls") or []:
            if not isinstance(raw_tc, dict):
                continue
            idx = int(raw_tc.get("index", len(self._tool_calls)))
            is_new = idx not in self._tool_calls
            slot = self._tool_calls.setdefault(
                idx,
                {"id": f"call_{idx}", "name": "", "arguments": ""},
            )
            if raw_tc.get("id"):
                slot["id"] = str(raw_tc["id"])
            fn = raw_tc.get("function") or {}
            arg_delta = ""
            name_updated = False
            if isinstance(fn, dict):
                if fn.get("name"):
                    slot["name"] += str(fn["name"])
                    name_updated = True
                if fn.get("arguments"):
                    arg_delta = str(fn["arguments"])
                    slot["arguments"] += arg_delta
            if self._on_chunk and (is_new or name_updated or arg_delta):
                self._on_chunk(
                    StreamChunk(
                        kind="tool_call",
                        text=arg_delta,
                        tool_name=slot["name"],
                        tool_call_id=slot["id"],
                    )
                )

    def finalize(self) -> LLMResponse:
        for chunk in self._think_parser.flush():
            self._emit(chunk)
        thinking_sections: list[str] = []
        native_thought = "".join(self._native_thinking).strip()
        inline_thought = "".join(self._inline_thinking).strip()
        if native_thought:
            thinking_sections.append(native_thought)
        if inline_thought:
            thinking_sections.append(inline_thought)

        parsed_calls: list[ToolCall] = []
        for idx in sorted(self._tool_calls):
            slot = self._tool_calls[idx]
            raw_args = slot["arguments"] or "{}"
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    args = {"_raw": raw_args}
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
            parsed_calls.append(
                ToolCall(
                    id=slot["id"],
                    name=slot["name"],
                    arguments=args,
                )
            )
        return LLMResponse(
            content="".join(self._content_parts).strip(),
            thinking="\n\n".join(thinking_sections),
            tool_calls=parsed_calls,
            model=self._model,
            stop_reason=self._stop_reason,
            usage=self._usage,
        )


class OpenAICompatibleProvider(LLMProvider):
    """Works with OpenAI, Ollama, vLLM, LM Studio, OpenRouter, and LiteLLM proxies."""

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        stream: bool = False,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        url = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        norm_system = normalize_system_prompt(system_prompt)
        canon_tools = canonicalize_tool_definitions(tools)

        wire_messages: list[dict[str, Any]] = []
        if norm_system:
            wire_messages.append({"role": "system", "content": norm_system})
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
                                    "arguments": serialize_tool_arguments(tc.arguments),
                                },
                            }
                            for tc in msg.tool_calls
                        ],
                    }
                )
            elif msg.role == "user" and msg.attachments:
                wire_messages.append(
                    {
                        "role": "user",
                        "content": _serialize_openai_user_content(msg),
                    }
                )
            else:
                wire_messages.append({"role": msg.role, "content": msg.content})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": wire_messages,
            "max_tokens": self.max_tokens,
        }
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        if (
            self.thinking_enabled
            and self.reasoning_effort in ("low", "medium", "high")
            and _supports_openai_reasoning_effort(self.model)
        ):
            payload["reasoning_effort"] = self.reasoning_effort

        if canon_tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in canon_tools
            ]
        return url, headers, payload

    def parse_response(self, data: dict[str, Any]) -> LLMResponse:
        if "error" in data and data["error"]:
            detail = extract_api_error_detail(json.dumps(data))
            raise ProviderAPIError(
                f"API error: {detail or str(data['error'])}",
                raw_detail=detail,
            )
        choices = data.get("choices") or []
        if not choices:
            return LLMResponse(content="", model=str(data.get("model", self.model)))
        choice = choices[0]
        msg = choice.get("message") or {}
        raw_content = str(msg.get("content") or "")

        thinking_parts: list[str] = []
        for key in ("reasoning_content", "reasoning"):
            val = msg.get(key)
            if isinstance(val, str) and val.strip():
                thinking_parts.append(val.strip())
                break
        inline_thought, clean_content = extract_inline_think_tags(raw_content)
        if inline_thought:
            thinking_parts.append(inline_thought)

        parsed_calls: list[ToolCall] = []
        for idx, raw_call in enumerate(msg.get("tool_calls") or []):
            if not isinstance(raw_call, dict):
                continue
            fn = raw_call.get("function") or {}
            if not isinstance(fn, dict):
                fn = {}
            raw_args = fn.get("arguments")
            if raw_args is None or raw_args == "":
                args: dict[str, Any] = {}
            elif isinstance(raw_args, str):
                try:
                    parsed_raw = json.loads(raw_args)
                    args = parsed_raw if isinstance(parsed_raw, dict) else {"_raw": raw_args}
                except json.JSONDecodeError:
                    args = {"_raw": raw_args}
            elif isinstance(raw_args, dict):
                args = dict(raw_args)
            else:
                args = {"_raw": str(raw_args)}
            parsed_calls.append(
                ToolCall(
                    id=str(raw_call.get("id") or f"call_{idx}"),
                    name=str(fn.get("name", "")),
                    arguments=args,
                )
            )

        raw_usage = data.get("usage") or {}
        usage = _parse_openai_usage(raw_usage) if isinstance(raw_usage, dict) else {}

        return LLMResponse(
            content=clean_content,
            thinking="\n\n".join(thinking_parts),
            tool_calls=parsed_calls,
            model=str(data.get("model", self.model)),
            stop_reason=choice.get("finish_reason"),
            usage=usage,
        )

    def parse_sse_lines(
        self,
        lines: Iterable[str],
        *,
        on_chunk: Callable[[StreamChunk], None] | None = None,
    ) -> LLMResponse:
        """Parse an OpenAI-compatible SSE stream into a normalized LLMResponse."""
        acc = _OpenAIStreamAccumulator(self.model, on_chunk=on_chunk)
        for line in lines:
            acc.feed_line(line)
        return acc.finalize()

    @staticmethod
    def _complete_fallback_payloads(payload: dict[str, Any]) -> list[dict[str, Any]]:
        candidates = [payload]
        if "max_tokens" in payload:
            without_max = dict(payload)
            without_max.pop("max_tokens", None)
            candidates.append(without_max)
        return candidates

    @staticmethod
    def _stream_fallback_payloads(payload: dict[str, Any]) -> list[dict[str, Any]]:
        candidates = [payload]
        if "stream_options" in payload:
            without_opts = dict(payload)
            without_opts.pop("stream_options", None)
            candidates.append(without_opts)
        if "max_tokens" in payload:
            without_opts_and_max = dict(payload)
            without_opts_and_max.pop("stream_options", None)
            without_opts_and_max.pop("max_tokens", None)
            candidates.append(without_opts_and_max)
        return candidates

    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        _skip_pacer: bool = False,
    ) -> LLMResponse:
        if not _skip_pacer:
            await self._pace_api_send()
        try:
            url, headers, payload = self.build_request(
                system_prompt=system_prompt, messages=messages, tools=tools, stream=False
            )
            candidates = self._complete_fallback_payloads(payload)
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
        finally:
            if not _skip_pacer:
                self._mark_api_send_finished()

    async def stream_complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_chunk: Callable[[StreamChunk], None] | None = None,
    ) -> LLMResponse:
        await self._pace_api_send()
        try:
            url, headers, payload = self.build_request(
                system_prompt=system_prompt, messages=messages, tools=tools, stream=True
            )
            candidates = self._stream_fallback_payloads(payload)
            last_protocol_error: httpx.RemoteProtocolError | None = None

            for idx, candidate in enumerate(candidates):
                has_next = idx + 1 < len(candidates)
                emitted_any = False

                def _wrapped_on_chunk(chunk: StreamChunk) -> None:
                    nonlocal emitted_any
                    emitted_any = True
                    if on_chunk is not None:
                        on_chunk(chunk)

                acc = _OpenAIStreamAccumulator(self.model, on_chunk=_wrapped_on_chunk)
                retry_next = False
                try:
                    async with create_http_client(
                        url, self.timeout_seconds, transport=self._http_transport
                    ) as client:
                        async with client.stream(
                            "POST", url, headers=headers, json=candidate
                        ) as response:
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
                    _skip_pacer=True,
                )
                emit_response_chunks(fallback_resp, on_chunk)
                return fallback_resp
            raise RuntimeError("Streaming completion exhausted without response.")  # pragma: no cover
        finally:
            self._mark_api_send_finished()

    async def generate_title(self, *, system_prompt: str, user_prompt: str) -> str:
        return await self._request_title_via_complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
