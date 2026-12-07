"""Abstract LLM provider contract shared across OpenAI, Anthropic, and Gemini adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
import json
import re
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

Role = Literal["user", "assistant", "tool"]
StreamChunkKind = Literal["thinking", "content", "tool_call"]

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK_TAG = "<think>"
_CLOSE_THINK_TAG = "</think>"


def extract_inline_think_tags(content: str) -> tuple[str, str]:
    """Extract <think>...</think> blocks (including unclosed trailing blocks) from local reasoning models."""
    if not content or "<think>" not in content.lower():
        return "", content
    thoughts = [m.group(1).strip() for m in _THINK_TAG_RE.finditer(content) if m.group(1).strip()]
    remainder = _THINK_TAG_RE.sub("", content)
    open_idx = remainder.lower().find(_OPEN_THINK_TAG)
    if open_idx != -1:
        unclosed = remainder[open_idx + len(_OPEN_THINK_TAG) :].strip()
        if unclosed:
            thoughts.append(unclosed)
        remainder = remainder[:open_idx]
    cleaned = remainder.strip()
    return "\n\n".join(thoughts), cleaned


@dataclass(slots=True)
class StreamChunk:
    """Incremental token delta emitted during streaming completion."""

    kind: StreamChunkKind
    text: str = ""
    tool_name: str = ""
    tool_call_id: str = ""


class InlineThinkTagStreamParser:
    """Incremental parser splitting <think>...</think> blocks across arbitrary chunk boundaries."""

    def __init__(self) -> None:
        self._buffer = ""
        self._in_think = False

    @staticmethod
    def _trailing_tag_prefix_len(text: str, tag: str) -> int:
        lowered = text.lower()
        max_check = min(len(lowered), len(tag) - 1)
        for length in range(max_check, 0, -1):
            if lowered.endswith(tag[:length]):
                return length
        return 0

    def feed(self, text: str) -> list[StreamChunk]:
        """Consume a raw text delta and emit typed thinking/content chunks."""
        if not text:
            return []
        self._buffer += text
        out: list[StreamChunk] = []

        while self._buffer:
            lowered = self._buffer.lower()
            if not self._in_think:
                idx = lowered.find(_OPEN_THINK_TAG)
                if idx != -1:
                    if idx > 0:
                        out.append(StreamChunk(kind="content", text=self._buffer[:idx]))
                    self._buffer = self._buffer[idx + len(_OPEN_THINK_TAG) :]
                    self._in_think = True
                    continue
                keep = self._trailing_tag_prefix_len(self._buffer, _OPEN_THINK_TAG)
                emit_len = len(self._buffer) - keep
                if emit_len > 0:
                    out.append(StreamChunk(kind="content", text=self._buffer[:emit_len]))
                    self._buffer = self._buffer[emit_len:]
                break
            else:
                idx = lowered.find(_CLOSE_THINK_TAG)
                if idx != -1:
                    if idx > 0:
                        out.append(StreamChunk(kind="thinking", text=self._buffer[:idx]))
                    self._buffer = self._buffer[idx + len(_CLOSE_THINK_TAG) :]
                    self._in_think = False
                    continue
                keep = self._trailing_tag_prefix_len(self._buffer, _CLOSE_THINK_TAG)
                emit_len = len(self._buffer) - keep
                if emit_len > 0:
                    out.append(StreamChunk(kind="thinking", text=self._buffer[:emit_len]))
                    self._buffer = self._buffer[emit_len:]
                break

        return out

    def flush(self) -> list[StreamChunk]:
        """Flush any trailing buffered characters when the stream closes."""
        if not self._buffer:
            return []
        kind: StreamChunkKind = "thinking" if self._in_think else "content"
        chunk = StreamChunk(kind=kind, text=self._buffer)
        self._buffer = ""
        return [chunk]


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
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class LLMResponse:
    """Normalized response returned by any compatible server."""

    content: str
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    stop_reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class DiscoveredModel:
    """Normalized model entry and metadata returned by a provider's /models endpoint."""

    model_id: str
    display_name: str = ""
    context_window_tokens: int | None = None
    max_output_tokens: int | None = None
    owned_by: str = ""
    description: str = ""
    created: int | None = None
    raw_details: dict[str, Any] = field(default_factory=dict)


class ProviderAPIError(RuntimeError):
    """Structured error returned by an LLM API (HTTP error or mid-stream SSE error event)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str = "",
        error_code: str = "",
        raw_detail: str = "",
    ) -> None:
        self.status_code = status_code
        self.error_type = error_type
        self.error_code = error_code
        self.raw_detail = raw_detail
        super().__init__(message)



def is_loopback_url(url: str) -> bool:
    """Return True when *url* points to a local loopback host that should bypass system proxies."""
    host = (urlparse(url).hostname or "").strip().lower()
    if not host:
        return False
    return (
        host == "localhost"
        or host.endswith(".localhost")
        or host in ("127.0.0.1", "::1", "0.0.0.0")
        or host.startswith("127.")
    )


def create_http_client(
    url: str,
    timeout_seconds: float,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Create an httpx.AsyncClient tuned for local and remote LLM servers.

    Loopback URLs bypass ambient HTTP_PROXY/HTTPS_PROXY/ALL_PROXY variables so local
    inference servers (Ollama, llama.cpp, LM Studio, vLLM, MLX) are not hijacked by
    system proxies, and keep-alive pooling is disabled to avoid stale socket disconnects.
    """
    timeout = httpx.Timeout(
        connect=min(timeout_seconds, 15.0),
        read=timeout_seconds,
        write=timeout_seconds,
        pool=min(timeout_seconds, 15.0),
    )
    kwargs: dict[str, Any] = {
        "timeout": timeout,
        "trust_env": not is_loopback_url(url),
        "limits": httpx.Limits(max_keepalive_connections=0),
    }
    if transport is not None:
        kwargs["transport"] = transport
    return httpx.AsyncClient(**kwargs)


def extract_api_error_detail(body_text: str) -> str:
    """Extract a concise, human-readable error message from a JSON or plain-text API error body."""
    raw = (body_text or "").strip()
    if not raw:
        return ""
    try:
        parsed = json.loads(raw)
    except ValueError:
        return " ".join(raw.split())[:600]

    def _from_dict(obj: dict[str, Any]) -> str:
        err = obj.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message") or err.get("detail") or err.get("reason") or "").strip()
            etype = str(err.get("type") or err.get("status") or "").strip()
            ecode = str(err.get("code") or "").strip()
            meta = ", ".join(p for p in (etype, ecode) if p and p != msg)
            if msg and meta:
                return f"{meta}: {msg}"
            if msg:
                return msg
            if meta:
                return meta
        elif isinstance(err, str) and err.strip():
            return err.strip()

        for key in ("message", "detail", "error_description", "reason"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, list) and val:
                parts = [
                    str(item.get("msg") or item.get("message") or item)
                    if isinstance(item, dict)
                    else str(item)
                    for item in val[:4]
                ]
                joined = "; ".join(p.strip() for p in parts if p and p.strip())
                if joined:
                    return joined
        return ""

    extracted = ""
    if isinstance(parsed, dict):
        extracted = _from_dict(parsed)
    elif isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        extracted = _from_dict(parsed[0])

    if extracted:
        return " ".join(extracted.split())[:600]
    return " ".join(raw.split())[:600]


def raise_for_status_with_detail(
    response: httpx.Response,
    *,
    body_text: str | None = None,
) -> None:
    """Raise httpx.HTTPStatusError with the parsed API error message when available."""
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raw_body = body_text
        if raw_body is None:
            try:
                raw_body = response.text
            except (httpx.HTTPError, UnicodeDecodeError):
                raw_body = ""
        detail = extract_api_error_detail(raw_body or "")
        reason = (getattr(response, "reason_phrase", "") or "").strip()
        status_hdr = f"HTTP {response.status_code}" + (f" {reason}" if reason else "")
        req_url = str(exc.request.url) if exc.request is not None else ""
        if detail:
            msg = f"{status_hdr}: {detail}" + (f" ({req_url})" if req_url else "")
            raise httpx.HTTPStatusError(
                msg,
                request=exc.request,
                response=exc.response,
            ) from exc
        if req_url:
            raise httpx.HTTPStatusError(
                f"{status_hdr} from {req_url}",
                request=exc.request,
                response=exc.response,
            ) from exc
        raise


def format_api_error(
    exc: BaseException,
    *,
    provider: str = "",
    model: str = "",
    url: str = "",
) -> str:
    """Return a non-empty, human-readable diagnostic string for any API or runtime exception."""
    prefix = ""
    if provider and model:
        prefix = f"{provider}:{model} — "
    elif provider:
        prefix = f"{provider} — "

    if isinstance(exc, httpx.HTTPStatusError):
        raw_msg = str(exc).strip()
        if raw_msg:
            return f"{prefix}{raw_msg}"
        resp = getattr(exc, "response", None)
        code = getattr(resp, "status_code", "error")
        reason = (getattr(resp, "reason_phrase", "") or "").strip()
        req = getattr(exc, "request", None)
        req_url = str(req.url) if req is not None else url
        suffix = f" ({req_url})" if req_url else ""
        return f"{prefix}HTTP {code}{' ' + reason if reason else ''}{suffix}"

    if isinstance(exc, httpx.TimeoutException):
        req = getattr(exc, "request", None)
        req_url = str(req.url) if req is not None else url
        detail = str(exc).strip()
        kind = type(exc).__name__
        target = f" while contacting {req_url}" if req_url else ""
        extra = f": {detail}" if detail else ""
        return (
            f"{prefix}{kind}{target}{extra}. "
            "The server took too long to respond (check server health or increase Timeout in F2 Settings)."
        )

    if isinstance(exc, httpx.ConnectError):
        req = getattr(exc, "request", None)
        req_url = str(req.url) if req is not None else url
        detail = str(exc).strip()
        cause = str(exc.__cause__).strip() if exc.__cause__ else ""
        reason = detail or cause or "connection refused or host unreachable"
        target = f" to {req_url}" if req_url else ""
        return f"{prefix}ConnectError{target}: {reason}"

    if isinstance(exc, httpx.RequestError):
        req = getattr(exc, "request", None)
        req_url = str(req.url) if req is not None else url
        detail = str(exc).strip() or (str(exc.__cause__).strip() if exc.__cause__ else "")
        kind = type(exc).__name__
        target = f" ({req_url})" if req_url else ""
        if detail:
            return f"{prefix}{kind}{target}: {detail}"
        return f"{prefix}{kind}{target}: network request failed"

    if isinstance(exc, TimeoutError):
        detail = str(exc).strip()
        return f"{prefix}TimeoutError: {detail or 'request timed out'}"

    detail = str(exc).strip()
    if detail:
        if isinstance(exc, ProviderAPIError):
            return f"{prefix}{detail}"
        return f"{prefix}{type(exc).__name__}: {detail}" if prefix else detail

    cause = exc.__cause__ or exc.__context__
    cause_text = str(cause).strip() if cause is not None else ""
    if cause_text:
        return f"{prefix}{type(exc).__name__}: {cause_text}"
    return f"{prefix}{type(exc).__name__}: unexpected error ({repr(exc)})"


def enrich_protocol_error(
    exc: httpx.RemoteProtocolError,
    url: str,
) -> httpx.RemoteProtocolError:
    """Attach endpoint context and troubleshooting guidance to an unrecovered disconnect."""
    return httpx.RemoteProtocolError(
        f"{exc} (POST {url} — verify the server is running and healthy, check server logs "
        "for context/max_tokens or OOM errors, and confirm http:// vs https:// and endpoint path)"
    )


def parse_json_object_response(response: httpx.Response) -> dict[str, Any]:
    """Parse an HTTP response body as a JSON object with a clear error on malformed payloads."""
    try:
        data = response.json()
    except ValueError as exc:
        snippet = " ".join((response.text or "").split())[:200]
        detail = f" (body: {snippet})" if snippet else ""
        raise ValueError(f"Provider returned malformed JSON response{detail}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Provider returned unexpected JSON type: {type(data).__name__}")
    return data


def emit_response_chunks(
    response: LLMResponse,
    on_chunk: Callable[[StreamChunk], None] | None,
) -> None:
    """Emit a completed LLMResponse through a streaming chunk callback."""
    if not on_chunk:
        return
    if response.thinking:
        on_chunk(StreamChunk(kind="thinking", text=response.thinking))
    if response.content:
        on_chunk(StreamChunk(kind="content", text=response.content))
    for tc in response.tool_calls:
        on_chunk(
            StreamChunk(
                kind="tool_call",
                text="",
                tool_name=tc.name,
                tool_call_id=tc.id,
            )
        )


class LLMProvider(ABC):
    """Base class for OpenAI, Anthropic, and Gemini compatible HTTP adapters."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        timeout_seconds: float = 60.0,
        max_tokens: int | None = None,
        thinking_enabled: bool = True,
        reasoning_effort: str = "medium",
        thinking_budget_tokens: int = 2048,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        if max_tokens is None:
            from em_harness.llm.context import resolve_context_window

            resolved_ctx = resolve_context_window(model)
            self.max_tokens = resolved_ctx if resolved_ctx is not None else 4096
        else:
            self.max_tokens = max_tokens
        self.thinking_enabled = thinking_enabled
        self.reasoning_effort = reasoning_effort
        self.thinking_budget_tokens = thinking_budget_tokens
        self._http_transport = http_transport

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

    async def stream_complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_chunk: Callable[[StreamChunk], None] | None = None,
    ) -> LLMResponse:
        """Stream completion chunks via on_chunk, returning the full normalized LLMResponse.

        Concrete provider adapters override this with native SSE streaming. Subclasses that
        only implement ``complete()`` fall back cleanly to emitting the full response once.
        """
        response = await self.complete(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
        )
        emit_response_chunks(response, on_chunk)
        return response

    async def generate_title(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate a short chat title using this provider.

        Concrete HTTP adapters override this to issue a lightweight non-streaming
        completion. Generic/mock base subclasses default to returning an empty string
        so callers fall back cleanly without disturbing turn-counting mocks.
        """
        return ""

    async def _request_title_via_complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Issue a lightweight non-streaming completion for automatic chat titling."""
        prev_thinking = self.thinking_enabled
        prev_max_tokens = self.max_tokens
        prev_timeout = self.timeout_seconds
        try:
            self.thinking_enabled = False
            self.max_tokens = min(prev_max_tokens, 64) if prev_max_tokens else 64
            self.timeout_seconds = min(prev_timeout, 15.0)
            resp = await self.complete(
                system_prompt=system_prompt,
                messages=[Message(role="user", content=user_prompt)],
                tools=None,
            )
            return (resp.content or "").strip()
        finally:
            self.thinking_enabled = prev_thinking
            self.max_tokens = prev_max_tokens
            self.timeout_seconds = prev_timeout
