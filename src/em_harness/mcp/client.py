"""Safe stdio and Streamable-HTTP MCP clients using argument arrays (NEVER shell interpolation)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
from typing import Any

import httpx

from em_harness import __version__
from em_harness.llm.base import ToolDefinition
from collections import deque
import contextlib
from urllib.parse import urlparse

from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import scrub_sensitive_env

MCP_PROTOCOL_VERSION = "2024-11-05"
DEFAULT_MCP_STARTUP_TIMEOUT = 45.0
DEFAULT_MCP_CALL_TIMEOUT = 30.0


def _resolve_executable(command: str) -> str:
    """Resolve executable path across platforms (including Windows .cmd/.bat shims like npx.cmd)."""
    found = shutil.which(command)
    if found:
        return found
    if sys.platform.startswith("win") and not os.path.splitext(command)[1]:
        for ext in (".cmd", ".bat", ".exe"):
            alt = shutil.which(command + ext)
            if alt:
                return alt
    return command


def parse_mcp_cli_args(raw_args: str) -> list[str]:
    """Parse CLI arguments entered in the Modes MCP form, unwrapping outer quotes cleanly."""
    s = raw_args.strip()
    if not s:
        return []
    tokens = shlex.split(s)
    # If the user wrapped multiple flags in a single outer pair of quotes
    # (e.g. `"-y @modelcontextprotocol/server-memory"`), unwrap into separate tokens
    # unless it looks like an existing path with spaces.
    if (
        len(tokens) == 1
        and " " in tokens[0]
        and ((s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")))
        and (tokens[0].startswith("-") or not Path(tokens[0]).exists())
    ):
        try:
            unwrapped = shlex.split(tokens[0])
            if len(unwrapped) > 1:
                return unwrapped
        except ValueError:
            pass
    return tokens


def _normalize_tool_schema(raw_schema: Any) -> dict[str, Any]:
    if isinstance(raw_schema, dict) and raw_schema:
        schema = dict(raw_schema)
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        return schema
    return {"type": "object", "properties": {}}


def parse_mcp_tools_list(raw_tools: Any) -> list[ToolDefinition]:
    """Convert an MCP ``tools/list`` array into sanitized EM Harness ``ToolDefinition`` objects."""
    if not isinstance(raw_tools, list):
        return []
    out: list[ToolDefinition] = []
    seen: set[str] = set()
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        name = sanitize_terminal_text(str(item.get("name") or "")).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        desc = sanitize_terminal_text(str(item.get("description") or "")).strip()
        schema = _normalize_tool_schema(item.get("inputSchema") or item.get("input_schema"))
        out.append(
            ToolDefinition(
                name=name,
                description=desc or f"MCP tool '{name}'.",
                input_schema=schema,
            )
        )
    return out


def format_mcp_call_result(raw_result: Any) -> dict[str, Any]:
    """Normalize an MCP ``tools/call`` result payload into a structured dict for the LLM."""
    if not isinstance(raw_result, dict):
        return {"content": sanitize_terminal_text(str(raw_result))}

    is_error = bool(raw_result.get("isError", False))
    content_blocks = raw_result.get("content")
    text_parts: list[str] = []
    if isinstance(content_blocks, list):
        for block in content_blocks:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text" and block.get("text") is not None:
                text_parts.append(sanitize_terminal_text(str(block["text"])))
            elif btype == "resource" and isinstance(block.get("resource"), dict):
                res = block["resource"]
                if res.get("text") is not None:
                    text_parts.append(sanitize_terminal_text(str(res["text"])))
                else:
                    text_parts.append(sanitize_terminal_text(json.dumps(res, ensure_ascii=False)))
            else:
                text_parts.append(sanitize_terminal_text(json.dumps(block, ensure_ascii=False)))

    combined_text = "\n".join(part for part in text_parts if part)
    payload: dict[str, Any] = {}
    if is_error:
        payload["error"] = combined_text or "MCP tool returned isError=true."
        payload["isError"] = True
        return payload

    payload["content"] = combined_text
    if "structuredContent" in raw_result:
        try:
            clean_sc = json.loads(
                sanitize_terminal_text(
                    json.dumps(raw_result["structuredContent"], ensure_ascii=False)
                )
            )
            payload["structuredContent"] = clean_sc
        except Exception:
            pass
    if not combined_text and "structuredContent" not in payload:
        payload["content"] = sanitize_terminal_text(json.dumps(raw_result, ensure_ascii=False))
    return payload


class MCPStdioClient:
    """Spawns a local MCP server directly via create_subprocess_exec (shell=False)."""

    def __init__(
        self,
        *,
        name: str,
        command: str,
        args: list[str],
        env: dict[str, str],
        cwd: str,
    ) -> None:
        self.name = name
        self.command = command
        self.args = list(args)
        self.env = dict(env)
        self.cwd = cwd
        self._proc: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._req_id = 0
        self._io_lock = asyncio.Lock()
        self._initialized = False
        self.tools: list[ToolDefinition] = []

    async def _drain_stderr(self, stream: asyncio.StreamReader) -> None:
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                text = sanitize_terminal_text(line.decode("utf-8", errors="replace")).strip()
                if text:
                    self._stderr_tail.append(text[:500])
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def start(self) -> None:
        if self._proc is not None:
            await self.stop()
        merged_env = scrub_sensitive_env()
        # PyInstaller changes the dynamic linker search path for its own bundled
        # libraries. Restore the host path for external programs such as node.
        if getattr(sys, "frozen", False):
            for key in ("LD_LIBRARY_PATH", "LIBPATH"):
                original = os.environ.get(key + "_ORIG")
                merged_env.pop(key + "_ORIG", None)
                if original is None:
                    merged_env.pop(key, None)
                else:
                    merged_env[key] = original
        merged_env.update(self.env)
        exe = _resolve_executable(self.command)
        # Strictly argument-array exec (equivalent to subprocess shell=False)
        # Use 10 MiB StreamReader limit so large JSON-RPC tool outputs do not hit 64 KiB LimitOverrunError.
        self._proc = await asyncio.create_subprocess_exec(
            exe,
            *self.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.cwd,
            env=merged_env,
            limit=10 * 1024 * 1024,
        )
        self._stderr_tail.clear()
        if self._proc.stderr is not None:
            self._stderr_task = asyncio.create_task(self._drain_stderr(self._proc.stderr))
        self._initialized = False
        self.tools = []

    async def _read_stderr_snippet(self) -> str:
        if self._stderr_tail:
            return " | ".join(list(self._stderr_tail)[-5:])[:1000]
        return ""

    async def send_notification(
        self, method: str, params: dict[str, Any] | None = None
    ) -> None:
        """Write a JSON-RPC 2.0 notification (no response expected)."""
        if not self._proc or not self._proc.stdin:
            raise RuntimeError(f"MCP server {self.name!r} is not running.")
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        wire = (json.dumps(payload) + "\n").encode("utf-8")
        async with self._io_lock:
            self._proc.stdin.write(wire)
            await self._proc.stdin.drain()

    async def _rpc_call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = DEFAULT_MCP_CALL_TIMEOUT,
    ) -> dict[str, Any]:
        """Send a JSON-RPC 2.0 request and await its matching response ID."""
        if not self._proc or not self._proc.stdin or not self._proc.stdout:
            raise RuntimeError(f"MCP server {self.name!r} is not running.")

        async with self._io_lock:
            self._req_id += 1
            req_id = self._req_id
            payload = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
                "params": params or {},
            }
            wire = (json.dumps(payload) + "\n").encode("utf-8")
            self._proc.stdin.write(wire)
            await self._proc.stdin.drain()

            loop = asyncio.get_running_loop()
            deadline = loop.time() + max(1.0, timeout)
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for MCP server {self.name!r} on '{method}'."
                    )
                line = await asyncio.wait_for(
                    self._proc.stdout.readline(), timeout=remaining
                )
                if not line:
                    err_hint = await self._read_stderr_snippet()
                    detail = f": {err_hint}" if err_hint else "."
                    raise RuntimeError(
                        f"MCP server {self.name!r} closed stdout unexpectedly{detail}"
                    )
                raw_text = line.decode("utf-8", errors="replace").strip()
                if not raw_text:
                    continue
                try:
                    parsed = json.loads(raw_text)
                except json.JSONDecodeError:
                    # Ignore non-JSON banner lines written to stdout by package runners
                    continue
                if not isinstance(parsed, dict):
                    continue
                # Skip server-initiated notifications or unrelated messages
                if "id" not in parsed or parsed.get("id") != req_id:
                    continue
                if "error" in parsed and parsed["error"]:
                    err_obj = parsed["error"]
                    msg = (
                        err_obj.get("message", str(err_obj))
                        if isinstance(err_obj, dict)
                        else str(err_obj)
                    )
                    raise RuntimeError(
                        f"MCP server {self.name!r} error in '{method}': "
                        f"{sanitize_terminal_text(str(msg))}"
                    )
                return parsed

    async def send_request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """Send a JSON-RPC request and return a terminal-sanitized response dict."""
        parsed = await self._rpc_call(method, params, timeout=timeout)
        if "result" in parsed:
            text = json.dumps(parsed["result"], ensure_ascii=False)
            return {"result": sanitize_terminal_text(text)}
        return parsed

    async def initialize_and_list_tools(
        self, *, startup_timeout: float = DEFAULT_MCP_STARTUP_TIMEOUT
    ) -> list[ToolDefinition]:
        """Perform standard MCP ``initialize`` handshake and fetch all tools via ``tools/list``."""
        if not self._initialized:
            await self._rpc_call(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "em-harness", "version": __version__},
                },
                timeout=startup_timeout,
            )
            await self.send_notification("notifications/initialized")
            self._initialized = True

        discovered: list[ToolDefinition] = []
        cursor: str | None = None
        for _ in range(20):
            params: dict[str, Any] = {"cursor": cursor} if cursor else {}
            resp = await self._rpc_call("tools/list", params, timeout=startup_timeout)
            result = resp.get("result") or {}
            if not isinstance(result, dict):
                break
            discovered.extend(parse_mcp_tools_list(result.get("tools")))
            next_cursor = result.get("nextCursor")
            if isinstance(next_cursor, str) and next_cursor and next_cursor != cursor:
                cursor = next_cursor
            else:
                break

        self.tools = discovered
        return list(self.tools)

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float = DEFAULT_MCP_CALL_TIMEOUT,
    ) -> dict[str, Any]:
        """Execute ``tools/call`` on this stdio MCP server."""
        if not self._initialized:
            await self.initialize_and_list_tools(startup_timeout=max(timeout, DEFAULT_MCP_STARTUP_TIMEOUT))
        resp = await self._rpc_call(
            "tools/call",
            {"name": tool_name, "arguments": dict(arguments or {})},
            timeout=timeout,
        )
        return format_mcp_call_result(resp.get("result"))

    async def stop(self) -> None:
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await self._stderr_task
            self._stderr_task = None
        proc = self._proc
        self._proc = None
        self._initialized = False
        if proc is None:
            return
        if proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.close()
        if proc.returncode is None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except TimeoutError:
                proc.kill()
                await proc.wait()
            except ProcessLookupError:
                pass


class MCPHttpClient:
    """Lightweight JSON-RPC Streamable-HTTP MCP client for HTTP(S) MCP endpoints."""

    def __init__(
        self,
        *,
        name: str,
        url: str,
        headers: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        parsed_url = urlparse(url.strip())
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError(f"HTTP MCP server {name!r} URL must be a valid http:// or https:// address.")
        self.name = name
        self.url = url.strip()
        self.headers = dict(headers or {})
        self._transport = transport
        self._req_id = 0
        self._session_id: str | None = None
        self._initialized = False
        self.tools: list[ToolDefinition] = []

    def _build_headers(self) -> dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.headers,
        }
        if self._session_id:
            hdrs["Mcp-Session-Id"] = self._session_id
        return hdrs

    @staticmethod
    def _decode_http_rpc_body(raw_body: str, content_type: str, req_id: int) -> dict[str, Any]:
        ct = content_type.lower()
        if "text/event-stream" in ct:
            for line in raw_body.splitlines():
                stripped = line.strip()
                if not stripped.startswith("data:"):
                    continue
                data_part = stripped[5:].strip()
                if not data_part:
                    continue
                try:
                    parsed = json.loads(data_part)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict) and parsed.get("id") == req_id:
                    return parsed
        parsed_json = json.loads(raw_body)
        if isinstance(parsed_json, dict):
            return parsed_json
        raise ValueError("Invalid JSON-RPC payload from HTTP MCP server.")

    async def _rpc_call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = DEFAULT_MCP_CALL_TIMEOUT,
    ) -> dict[str, Any]:
        self._req_id += 1
        req_id = self._req_id
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params or {},
        }
        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=timeout,
            transport=self._transport,
        ) as client:
            response = await client.post(
                self.url,
                headers=self._build_headers(),
                json=payload,
            )
            response.raise_for_status()
            sid = response.headers.get("mcp-session-id")
            if sid:
                self._session_id = sid
            parsed = self._decode_http_rpc_body(
                response.text, response.headers.get("content-type", ""), req_id
            )
        if "error" in parsed and parsed["error"]:
            err_obj = parsed["error"]
            msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
            raise RuntimeError(
                f"HTTP MCP server {self.name!r} error in '{method}': {sanitize_terminal_text(str(msg))}"
            )
        return parsed

    async def initialize_and_list_tools(
        self, *, timeout: float = 15.0
    ) -> list[ToolDefinition]:
        """Attempt MCP HTTP handshake and ``tools/list`` discovery."""
        await self._rpc_call(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "em-harness", "version": __version__},
            },
            timeout=timeout,
        )
        try:
            async with httpx.AsyncClient(
                follow_redirects=False,
                timeout=timeout,
                transport=self._transport,
            ) as client:
                await client.post(
                    self.url,
                    headers=self._build_headers(),
                    json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                )
        except Exception:
            pass
        self._initialized = True
        discovered: list[ToolDefinition] = []
        cursor: str | None = None
        for _ in range(50):
            params: dict[str, Any] = {"cursor": cursor} if cursor else {}
            resp = await self._rpc_call("tools/list", params, timeout=timeout)
            result = resp.get("result") or {}
            if not isinstance(result, dict):
                break
            discovered.extend(parse_mcp_tools_list(result.get("tools")))
            next_cursor = result.get("nextCursor")
            if not next_cursor or not isinstance(next_cursor, str) or next_cursor == cursor:
                break
            cursor = next_cursor
        self.tools = discovered
        return list(self.tools)

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float = DEFAULT_MCP_CALL_TIMEOUT,
    ) -> dict[str, Any]:
        resp = await self._rpc_call(
            "tools/call",
            {"name": tool_name, "arguments": dict(arguments or {})},
            timeout=timeout,
        )
        return format_mcp_call_result(resp.get("result"))
