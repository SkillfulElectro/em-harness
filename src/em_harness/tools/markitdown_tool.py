"""Built-in MarkItDown document conversion tool (zero MCP servers required)."""

from __future__ import annotations

import asyncio
import base64
import io
import mimetypes
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse

import httpx

from em_harness import __version__
from em_harness.llm.base import ToolDefinition
from em_harness.security.paths import resolve_within_workspace
from em_harness.security.policy import SecurityPolicy
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

DEFAULT_MARKITDOWN_MAX_LENGTH = 20_000
MAX_MARKITDOWN_BYTES = 25 * 1024 * 1024  # 25 MiB safety cap

MARKITDOWN_TOOL_DEFINITION = ToolDefinition(
    name="markitdown",
    description=(
        "Convert a local workspace file (PDF, DOCX, PPTX, XLSX, HTML, CSV, JSON, XML, EPUB, "
        "ZIP, images, audio, or text), an http(s):// URL, a file:// URI inside ${workspace}, "
        "or a data: URI directly into clean Markdown using the built-in MarkItDown engine "
        "(zero MCP servers required)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": (
                    "Workspace-relative or ${workspace}-prefixed path to a local document "
                    "(e.g. 'docs/report.pdf', 'slides/deck.pptx'). Optional if 'uri' is provided."
                ),
            },
            "uri": {
                "type": "string",
                "description": (
                    "Document URI to convert: http://, https://, file:// (inside ${workspace}), "
                    "data: URI, or a plain workspace file path. Optional if 'path' is provided."
                ),
            },
            "max_length": {
                "type": "integer",
                "minimum": 100,
                "maximum": 200000,
                "default": DEFAULT_MARKITDOWN_MAX_LENGTH,
                "description": "Maximum Markdown characters to return",
            },
            "start_index": {
                "type": "integer",
                "minimum": 0,
                "default": 0,
                "description": "Character offset for paginating long converted documents",
            },
            "timeout_seconds": {
                "type": "number",
                "minimum": 1,
                "maximum": 60,
                "default": 20.0,
                "description": "HTTP timeout in seconds when converting http(s):// URIs",
            },
        },
        "required": [],
    },
)


def _guess_extension(source: str, mimetype: str | None) -> str | None:
    parsed_path = urlparse(source).path if "://" in source else source
    suffix = PurePosixPath(parsed_path).suffix
    if suffix and len(suffix) <= 10:
        return suffix.lower()
    if mimetype:
        ext = mimetypes.guess_extension(mimetype)
        if ext:
            return ext.lower()
    return None


def _convert_local_file_with_markitdown(file_path: Path) -> tuple[str, str | None, str]:
    """Convert a local workspace file directly via MarkItDown."""
    from markitdown import MarkItDown

    converter = MarkItDown()
    try:
        res = converter.convert(str(file_path))
        return res.text_content or "", res.title, "markitdown"
    except Exception:
        raw = file_path.read_bytes()[:MAX_MARKITDOWN_BYTES]
        return raw.decode("utf-8", errors="replace"), None, "markitdown-text-fallback"


def _convert_stream_with_markitdown(
    raw_bytes: bytes,
    *,
    source: str,
    mimetype: str | None,
    charset: str | None,
) -> tuple[str, str | None, str]:
    """Convert raw bytes from an HTTP(S) response or data: URI via MarkItDown."""
    from markitdown import MarkItDown, StreamInfo

    ext = _guess_extension(source, mimetype)
    converter = MarkItDown()
    stream_info = StreamInfo(
        mimetype=mimetype or None,
        extension=ext,
        charset=charset or None,
        url=source if source.startswith(("http://", "https://")) else None,
    )
    try:
        res = converter.convert_stream(io.BytesIO(raw_bytes), stream_info=stream_info)
        return res.text_content or "", res.title, "markitdown"
    except Exception:
        decoded = raw_bytes.decode(charset or "utf-8", errors="replace")
        return decoded, None, "markitdown-text-fallback"


def _decode_data_uri(uri: str) -> tuple[bytes, str | None, str]:
    """Parse and decode an RFC 2397 data: URI safely with size cap enforcement."""
    if "," not in uri:
        raise ValueError("Invalid data: URI — missing comma separator.")
    header, payload = uri[5:].split(",", 1)
    parts = [p.strip() for p in header.split(";") if p.strip()]
    is_base64 = False
    mimetype: str | None = None
    charset = "utf-8"
    for part in parts:
        low = part.lower()
        if low == "base64":
            is_base64 = True
        elif low.startswith("charset="):
            charset = part.split("=", 1)[1].strip() or "utf-8"
        elif "/" in part and mimetype is None:
            mimetype = low
    # Enforce size limit BEFORE decoding base64 to prevent memory spikes
    max_encoded_chars = (MAX_MARKITDOWN_BYTES * 4) // 3 + 1024
    if is_base64:
        if len(payload) > max_encoded_chars:
            raise ValueError(
                f"Encoded data: URI exceeds maximum allowed size ({MAX_MARKITDOWN_BYTES:,} bytes)."
            )
        try:
            raw = base64.b64decode(payload, validate=False)
        except Exception as exc:
            raise ValueError(f"Invalid base64 payload in data: URI: {exc}") from exc
    else:
        if len(payload) > MAX_MARKITDOWN_BYTES * 3:
            raise ValueError(
                f"data: URI exceeds maximum allowed size ({MAX_MARKITDOWN_BYTES:,} bytes)."
            )
        raw = unquote(payload).encode(charset, errors="replace")
    if len(raw) > MAX_MARKITDOWN_BYTES:
        raise ValueError(
            f"Decoded data: URI exceeds maximum allowed size ({MAX_MARKITDOWN_BYTES:,} bytes)."
        )
    return raw, mimetype or "text/plain", charset


def _extract_file_uri_path(uri: str) -> str:
    parsed = urlparse(uri)
    if parsed.netloc and parsed.netloc not in {"", "localhost"}:
        raise ValueError("Remote hosts in file:// URIs are not permitted.")
    raw_path = unquote(parsed.path)
    # Handle Windows file:///C:/... URIs cleanly
    if len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":" and raw_path[1].isalpha():
        raw_path = raw_path[1:]
    if not raw_path:
        raise ValueError("Empty path in file:// URI.")
    return raw_path


async def run_markitdown_tool(
    *,
    workspace: Path,
    arguments: dict[str, Any],
    vault: SecretVault,
    policy: SecurityPolicy | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Convert a local workspace file, HTTP(S) URL, file:// URI, or data: URI into Markdown."""
    raw_uri = str(arguments.get("uri", "") or "").strip()
    raw_path = str(arguments.get("path", "") or "").strip()
    target = raw_uri or raw_path
    if not target:
        raise ValueError("Provide either 'path' (local workspace file) or 'uri' (http/https/file/data).")

    try:
        raw_max_len = arguments.get("max_length")
        max_length = DEFAULT_MARKITDOWN_MAX_LENGTH if raw_max_len is None else int(raw_max_len)
        max_length = max(100, min(200_000, max_length))
        raw_start = arguments.get("start_index")
        start_index = 0 if raw_start is None else max(0, int(raw_start))
        raw_timeout = arguments.get("timeout_seconds")
        timeout = 20.0 if raw_timeout is None else max(1.0, min(60.0, float(raw_timeout)))
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid numeric parameter for markitdown (max_length, start_index, or timeout_seconds).") from exc

    lowered = target.lower()
    source_type: str
    source_label: str

    if lowered.startswith(("http://", "https://")):
        from em_harness.tools.fetch import _assert_not_metadata_url, _read_bounded_http_body

        parsed = urlparse(target)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("URL must be a valid http:// or https:// address.")
        _assert_not_metadata_url(target)
        headers = {
            "User-Agent": f"em-harness/{__version__}",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf;q=0.8,*/*;q=0.5",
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
            async with client.stream("GET", target, headers=headers) as response:
                response.raise_for_status()
                final_url = str(response.url)
                _assert_not_metadata_url(final_url)
                raw_bytes = await _read_bounded_http_body(response, MAX_MARKITDOWN_BYTES)
                raw_ct = response.headers.get("content-type", "")
                mimetype = raw_ct.split(";", 1)[0].strip().lower() or None
                charset = response.encoding or "utf-8"

        markdown_text, title, converter_name = await asyncio.to_thread(
            _convert_stream_with_markitdown,
            raw_bytes,
            source=final_url,
            mimetype=mimetype,
            charset=charset,
        )
        source_type = "http"
        source_label = final_url
    elif lowered.startswith("data:"):
        raw_bytes, mimetype, charset = _decode_data_uri(target)
        markdown_text, title, converter_name = await asyncio.to_thread(
            _convert_stream_with_markitdown,
            raw_bytes,
            source="data-uri",
            mimetype=mimetype,
            charset=charset,
        )
        source_type = "data"
        source_label = f"data:{mimetype or 'application/octet-stream'}"
    else:
        local_candidate = _extract_file_uri_path(target) if lowered.startswith("file://") else target
        resolved = resolve_within_workspace(workspace, local_candidate)
        if policy is not None:
            policy.assert_path_not_protected(resolved)
        if not resolved.exists():
            raise FileNotFoundError(f"File not found inside workspace: {local_candidate}")
        if not resolved.is_file():
            raise IsADirectoryError(f"Path is not a file: {local_candidate}")
        file_size = resolved.stat().st_size
        if file_size > MAX_MARKITDOWN_BYTES:
            raise ValueError(
                f"File '{local_candidate}' ({file_size:,} bytes) exceeds maximum size "
                f"limit ({MAX_MARKITDOWN_BYTES:,} bytes)."
            )
        markdown_text, title, converter_name = await asyncio.to_thread(
            _convert_local_file_with_markitdown,
            resolved,
        )
        source_type = "file"
        try:
            source_label = resolved.relative_to(workspace.resolve()).as_posix()
        except ValueError:
            source_label = resolved.name

    clean_full = sanitize_terminal_text(vault.redact(markdown_text))
    total_len = len(clean_full)
    sliced = clean_full[start_index : start_index + max_length]
    truncated = (start_index + len(sliced)) < total_len

    return {
        "source": sanitize_terminal_text(vault.redact(source_label)),
        "source_type": source_type,
        "converter": converter_name,
        "title": sanitize_terminal_text(vault.redact(title)) if title else "",
        "total_length": total_len,
        "start_index": start_index,
        "truncated": truncated,
        "content": sliced,
    }
