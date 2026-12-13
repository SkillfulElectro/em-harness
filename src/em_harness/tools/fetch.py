"""Built-in web fetch tool backed by MarkItDown for EM Harness `agent` mode."""

from __future__ import annotations

import asyncio
import io
import ipaddress
import mimetypes
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urlparse

import httpx

from em_harness import __version__
from em_harness.llm.base import ToolDefinition
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

DEFAULT_FETCH_MAX_LENGTH = 20_000
MAX_FETCH_BYTES = 10 * 1024 * 1024  # 10 MiB safety cap

FETCH_TOOL_DEFINITION = ToolDefinition(
    name="fetch",
    description=(
        "Fetch an HTTP or HTTPS URL and convert its contents (HTML, documents, JSON, plain text) "
        "into clean Markdown using MarkItDown as the conversion backbone."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "HTTP or HTTPS URL to fetch"},
            "max_length": {
                "type": "integer",
                "minimum": 100,
                "maximum": 200000,
                "default": DEFAULT_FETCH_MAX_LENGTH,
                "description": "Maximum Markdown characters to return",
            },
            "start_index": {
                "type": "integer",
                "minimum": 0,
                "default": 0,
                "description": "Character offset for paginating long responses",
            },
            "timeout_seconds": {
                "type": "number",
                "minimum": 1,
                "maximum": 60,
                "default": 20.0,
                "description": "HTTP request timeout in seconds",
            },
        },
        "required": ["url"],
    },
)


def _guess_extension(url: str, mimetype: str | None) -> str | None:
    parsed_path = urlparse(url).path
    suffix = PurePosixPath(parsed_path).suffix
    if suffix and len(suffix) <= 10:
        return suffix.lower()
    if mimetype:
        ext = mimetypes.guess_extension(mimetype)
        if ext:
            return ext.lower()
    return None


def _convert_bytes_with_markitdown(
    raw_bytes: bytes,
    *,
    url: str,
    mimetype: str | None,
    charset: str | None,
) -> tuple[str, str | None, str]:
    """Convert raw HTTP response bytes to Markdown via MarkItDown."""
    from markitdown import MarkItDown, StreamInfo

    ext = _guess_extension(url, mimetype)
    converter = MarkItDown()
    stream_info = StreamInfo(
        mimetype=mimetype or None,
        extension=ext,
        charset=charset or None,
        url=url,
    )
    try:
        res = converter.convert_stream(io.BytesIO(raw_bytes), stream_info=stream_info)
        return res.text_content or "", res.title, "markitdown"
    except Exception:
        # Graceful fallback for exotic binary/text content types when MarkItDown raises
        decoded = raw_bytes.decode(charset or "utf-8", errors="replace")
        return decoded, None, "markitdown-text-fallback"


_CLOUD_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "169.254.169.254",
        "169.254.170.2",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
        "fd00:ec2::254",
    }
)


def _assert_not_metadata_url(url: str) -> None:
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if host in _CLOUD_METADATA_HOSTS:
        raise ValueError(f"Access to cloud metadata endpoint '{host}' is blocked.")
    # Also block link-local IPs (169.254.0.0/16, fe80::/10) and IPv4-mapped IPv6 metadata forms
    bare_host = host.split("%", 1)[0]
    try:
        ip_obj = ipaddress.ip_address(bare_host)
    except ValueError:
        return
    mapped = getattr(ip_obj, "ipv4_mapped", None)
    if ip_obj.is_link_local or (mapped is not None and mapped.is_link_local):
        raise ValueError(f"Access to link-local / cloud metadata address '{host}' is blocked.")


async def _read_bounded_http_body(response: httpx.Response, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        if not chunk:
            continue
        remaining = max_bytes - total
        if remaining <= 0:
            break
        if len(chunk) > remaining:
            chunks.append(chunk[:remaining])
            total += remaining
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


async def run_fetch_tool(
    *,
    arguments: dict[str, Any],
    vault: SecretVault,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Fetch an HTTP(S) URL and convert the payload to Markdown using MarkItDown."""
    url = str(arguments.get("url", "")).strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("URL must be a valid http:// or https:// address.")
    _assert_not_metadata_url(url)

    try:
        raw_max_len = arguments.get("max_length")
        max_length = DEFAULT_FETCH_MAX_LENGTH if raw_max_len is None else int(raw_max_len)
        max_length = max(100, min(200_000, max_length))
        raw_start = arguments.get("start_index")
        start_index = 0 if raw_start is None else max(0, int(raw_start))
        raw_timeout = arguments.get("timeout_seconds")
        timeout = 20.0 if raw_timeout is None else max(1.0, min(60.0, float(raw_timeout)))
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid numeric parameter for fetch (max_length, start_index, or timeout_seconds).") from exc

    headers = {
        "User-Agent": f"em-harness/{__version__}",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
    }

    async def _guard_request(request: httpx.Request) -> None:
        if request.url.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported redirect scheme: {request.url.scheme!r}")
        _assert_not_metadata_url(str(request.url))

    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=timeout,
        transport=transport,
        event_hooks={"request": [_guard_request]},
    ) as client:
        async with client.stream("GET", url, headers=headers) as response:
            response.raise_for_status()
            final_url = str(response.url)
            _assert_not_metadata_url(final_url)
            raw_bytes = await _read_bounded_http_body(response, MAX_FETCH_BYTES)
            status_code = response.status_code
            raw_ct = response.headers.get("content-type", "")
            mimetype = raw_ct.split(";", 1)[0].strip().lower() or None
            charset = response.encoding or "utf-8"

    markdown_text, title, converter_name = await asyncio.to_thread(
        _convert_bytes_with_markitdown,
        raw_bytes,
        url=final_url,
        mimetype=mimetype,
        charset=charset,
    )

    clean_full = sanitize_terminal_text(vault.redact(markdown_text))
    total_len = len(clean_full)
    sliced = clean_full[start_index : start_index + max_length]
    truncated = (start_index + len(sliced)) < total_len

    return {
        "url": sanitize_terminal_text(vault.redact(final_url)),
        "status_code": status_code,
        "content_type": sanitize_terminal_text(raw_ct),
        "converter": converter_name,
        "title": sanitize_terminal_text(vault.redact(title)) if title else "",
        "total_length": total_len,
        "start_index": start_index,
        "truncated": truncated,
        "content": sliced,
    }
