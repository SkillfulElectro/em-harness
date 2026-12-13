"""Gemini-compatible server adapter (/models/{model}:generateContent)."""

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
    parse_json_object_response,
    raise_for_status_with_detail,
)
from em_harness.llm.caching import (
    canonicalize_json_value,
    canonicalize_tool_definitions,
    normalize_system_prompt,
)


def _parse_gemini_usage(raw_usage: dict[str, Any]) -> dict[str, int]:
    """Parse Gemini usageMetadata including cachedContentTokenCount when exposed."""
    usage: dict[str, int] = {}
    if isinstance(raw_usage.get("promptTokenCount"), int):
        usage["prompt_tokens"] = raw_usage["promptTokenCount"]
    if isinstance(raw_usage.get("candidatesTokenCount"), int):
        usage["completion_tokens"] = raw_usage["candidatesTokenCount"]
    if isinstance(raw_usage.get("thoughtsTokenCount"), int):
        usage["reasoning_tokens"] = raw_usage["thoughtsTokenCount"]
    if isinstance(raw_usage.get("totalTokenCount"), int):
        usage["total_tokens"] = raw_usage["totalTokenCount"]
    if isinstance(raw_usage.get("cachedContentTokenCount"), int):
        cached = max(0, raw_usage["cachedContentTokenCount"])
        usage["cache_read_tokens"] = cached
        if "prompt_tokens" in usage:
            usage["uncached_input_tokens"] = max(0, usage["prompt_tokens"] - cached)
    return usage


def _serialize_gemini_user_parts(msg: Message) -> list[dict[str, Any]]:
    """Serialize user turn with native Gemini inlineData parts for images and PDFs."""
    if not msg.attachments:
        return [{"text": msg.content}]

    parts: list[dict[str, Any]] = []
    text_chunks: list[str] = []
    if msg.content:
        text_chunks.append(msg.content)

    for att in msg.attachments:
        if att.category in ("image", "pdf") and att.inline_b64:
            parts.append(
                {
                    "inlineData": {
                        "mimeType": att.media_type,
                        "data": att.inline_b64,
                    }
                }
            )
        else:
            text_chunks.append(format_attachment_text_block(att))

    combined = "\n\n".join(c for c in text_chunks if c)
    if combined:
        parts.insert(0, {"text": combined})
    return parts or [{"text": ""}]


class _GeminiStreamAccumulator:
    """Stateful SSE line parser for Gemini :streamGenerateContent?alt=sse responses."""

    def __init__(
        self,
        default_model: str,
        on_chunk: Callable[[StreamChunk], None] | None = None,
    ) -> None:
        self._model = default_model
        self._on_chunk = on_chunk
        self._text_parts: list[str] = []
        self._thinking_parts: list[str] = []
        self._tool_calls: list[ToolCall] = []
        self._stop_reason: str | None = None
        self._usage: dict[str, int] = {}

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
        if data.get("modelVersion"):
            self._model = str(data["modelVersion"])
        raw_usage = data.get("usageMetadata") or {}
        if isinstance(raw_usage, dict):
            self._usage.update(_parse_gemini_usage(raw_usage))

        candidates = data.get("candidates") or []
        if not candidates:
            return
        candidate = candidates[0]
        if candidate.get("finishReason"):
            self._stop_reason = str(candidate["finishReason"])
        parts = (candidate.get("content") or {}).get("parts") or []
        for part in parts:
            if not isinstance(part, dict):
                continue
            if "text" in part:
                text = str(part["text"])
                if not text:
                    continue
                if part.get("thought") is True:
                    self._thinking_parts.append(text)
                    if self._on_chunk:
                        self._on_chunk(StreamChunk(kind="thinking", text=text))
                else:
                    self._text_parts.append(text)
                    if self._on_chunk:
                        self._on_chunk(StreamChunk(kind="content", text=text))
            elif "functionCall" in part:
                fc = part["functionCall"] or {}
                raw_args = fc.get("args")
                args_dict = raw_args if isinstance(raw_args, dict) else {}
                tc = ToolCall(
                    id=f"gemini_call_{len(self._tool_calls)}",
                    name=str(fc.get("name", "")),
                    arguments=args_dict,
                )
                self._tool_calls.append(tc)
                if self._on_chunk:
                    try:
                        args_preview = json.dumps(args_dict, ensure_ascii=False)
                    except Exception:
                        args_preview = ""
                    self._on_chunk(
                        StreamChunk(
                            kind="tool_call",
                            text=args_preview,
                            tool_name=tc.name,
                            tool_call_id=tc.id,
                        )
                    )

    def finalize(self) -> LLMResponse:
        return LLMResponse(
            content="".join(self._text_parts),
            thinking="".join(self._thinking_parts).strip(),
            tool_calls=self._tool_calls,
            model=self._model,
            stop_reason=self._stop_reason,
            usage=self._usage,
        )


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
        stream: bool = False,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        model_path = self.model if self.model.startswith("models/") else f"models/{self.model}"
        if stream:
            url = f"{self.base_url}/{model_path}:streamGenerateContent?alt=sse"
        else:
            url = f"{self.base_url}/{model_path}:generateContent"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["x-goog-api-key"] = self._api_key

        norm_system = normalize_system_prompt(system_prompt)
        canon_tools = canonicalize_tool_definitions(tools)

        contents: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                fn_part = {
                    "functionResponse": {
                        "name": msg.tool_name or "tool",
                        "response": {"output": msg.content},
                    }
                }
                if (
                    contents
                    and contents[-1]["role"] == "user"
                    and contents[-1]["parts"]
                    and "functionResponse" in contents[-1]["parts"][0]
                ):
                    contents[-1]["parts"].append(fn_part)
                else:
                    contents.append({"role": "user", "parts": [fn_part]})
            elif (
                not contents
                and msg.role == "assistant"
                and not msg.tool_calls
                and msg.content.startswith("[COMPACTED CONTEXT SUMMARY")
            ):
                contents.append({"role": "user", "parts": [{"text": msg.content}]})
            elif msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    parts.append(
                        {
                            "functionCall": {
                                "name": tc.name,
                                "args": canonicalize_json_value(tc.arguments),
                            }
                        }
                    )
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            else:
                contents.append({"role": "user", "parts": _serialize_gemini_user_parts(msg)})

        # Merge consecutive same-role entries so Gemini alternating-turn validation succeeds.
        normalized_contents: list[dict[str, Any]] = []
        for entry in contents:
            if normalized_contents and normalized_contents[-1]["role"] == entry["role"]:
                normalized_contents[-1]["parts"].extend(entry["parts"])
            else:
                normalized_contents.append(entry)
        contents = normalized_contents

        generation_config: dict[str, Any] = {"maxOutputTokens": self.max_tokens}
        if self.thinking_enabled and self.thinking_budget_tokens > 0:
            generation_config["thinkingConfig"] = {
                "includeThoughts": True,
                "thinkingBudget": self.thinking_budget_tokens,
            }

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if norm_system:
            payload["systemInstruction"] = {"parts": [{"text": norm_system}]}
        if canon_tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.input_schema,
                        }
                        for tool in canon_tools
                    ]
                }
            ]
        return url, headers, payload

    def parse_response(self, data: dict[str, Any]) -> LLMResponse:
        if "error" in data and data["error"]:
            detail = extract_api_error_detail(json.dumps(data))
            raise ProviderAPIError(
                f"API error: {detail or str(data['error'])}",
                raw_detail=detail,
            )
        candidates = data.get("candidates") or []
        if not candidates:
            return LLMResponse(content="", model=self.model)
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        parsed_calls: list[ToolCall] = []
        for idx, part in enumerate(parts):
            if "text" in part:
                if part.get("thought") is True:
                    thought = str(part["text"]).strip()
                    if thought:
                        thinking_parts.append(thought)
                else:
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
        raw_usage = data.get("usageMetadata") or {}
        usage = _parse_gemini_usage(raw_usage) if isinstance(raw_usage, dict) else {}
        return LLMResponse(
            content="\n".join(p for p in text_parts if p),
            thinking="\n\n".join(thinking_parts),
            tool_calls=parsed_calls,
            model=str(data.get("modelVersion", self.model)),
            stop_reason=candidate.get("finishReason"),
            usage=usage,
        )

    def parse_sse_lines(
        self,
        lines: Iterable[str],
        *,
        on_chunk: Callable[[StreamChunk], None] | None = None,
    ) -> LLMResponse:
        """Parse a Gemini-compatible SSE stream into a normalized LLMResponse."""
        acc = _GeminiStreamAccumulator(self.model, on_chunk=on_chunk)
        for line in lines:
            acc.feed_line(line)
        return acc.finalize()

    @staticmethod
    def _fallback_payloads(payload: dict[str, Any]) -> list[dict[str, Any]]:
        candidates = [payload]
        gen_cfg = payload.get("generationConfig")
        if isinstance(gen_cfg, dict):
            if "maxOutputTokens" in gen_cfg:
                alt_cfg = dict(gen_cfg)
                alt_cfg.pop("maxOutputTokens", None)
                alt = dict(payload)
                if alt_cfg:
                    alt["generationConfig"] = alt_cfg
                else:
                    alt.pop("generationConfig", None)
                candidates.append(alt)
            if "thinkingConfig" in gen_cfg:
                no_think_cfg = dict(gen_cfg)
                no_think_cfg.pop("thinkingConfig", None)
                no_think = dict(payload)
                if no_think_cfg:
                    no_think["generationConfig"] = no_think_cfg
                else:
                    no_think.pop("generationConfig", None)
                candidates.append(no_think)
                if "maxOutputTokens" in no_think_cfg:
                    bare_cfg = dict(no_think_cfg)
                    bare_cfg.pop("maxOutputTokens", None)
                    bare = dict(payload)
                    if bare_cfg:
                        bare["generationConfig"] = bare_cfg
                    else:
                        bare.pop("generationConfig", None)
                    candidates.append(bare)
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

                acc = _GeminiStreamAccumulator(self.model, on_chunk=_wrapped_on_chunk)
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
