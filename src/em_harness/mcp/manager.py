"""Per-mode MCP server lifecycle manager with tool discovery, routing, and secret redaction."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from em_harness.llm.base import ToolDefinition
from em_harness.mcp.client import (
    DEFAULT_MCP_CALL_TIMEOUT,
    DEFAULT_MCP_STARTUP_TIMEOUT,
    MCPHttpClient,
    MCPStdioClient,
)
from em_harness.modes.models import MCPServerConfig
from em_harness.security.paths import expand_workspace_variable
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault


@dataclass(slots=True)
class MCPServerLoadStatus:
    """Status and discovered tools for one MCP server after startup."""

    name: str
    transport: str
    active: bool
    tools: list[ToolDefinition] = field(default_factory=list)
    error: str = ""

    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]


class MCPServerManager:
    """Starts only the active mode's MCP servers, discovers their tools, and shuts them down cleanly."""

    def __init__(
        self,
        *,
        workspace: Path,
        vault: SecretVault,
        http_transport: Any | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.vault = vault
        self._http_transport = http_transport
        self._active_clients: dict[str, MCPStdioClient] = {}
        self._active_http_clients: dict[str, MCPHttpClient] = {}
        self._active_http_endpoints: dict[str, dict[str, Any]] = {}
        self._server_tools: dict[str, list[ToolDefinition]] = {}
        self._server_statuses: dict[str, MCPServerLoadStatus] = {}
        self._tool_routes: dict[str, tuple[str, str]] = {}
        self._last_reserved_tool_names: set[str] = set()
        self._lifecycle_lock: asyncio.Lock | None = None

    def _get_lifecycle_lock(self) -> asyncio.Lock:
        if self._lifecycle_lock is None:
            self._lifecycle_lock = asyncio.Lock()
        return self._lifecycle_lock

    @property
    def active_count(self) -> int:
        return len(self._active_clients) + len(self._active_http_endpoints)

    @property
    def server_statuses(self) -> dict[str, MCPServerLoadStatus]:
        return dict(self._server_statuses)

    @property
    def server_tools(self) -> dict[str, list[ToolDefinition]]:
        return {srv: list(tools) for srv, tools in self._server_tools.items()}

    def resolve_server_config(self, cfg: MCPServerConfig) -> dict[str, Any]:
        """Resolve ${workspace} (with traversal validation) and ${secret:...} in memory only."""
        resolved_args = [
            self.vault.resolve_text(expand_workspace_variable(arg, self.workspace))
            for arg in cfg.args
        ]
        resolved_env = {
            key: self.vault.resolve_text(expand_workspace_variable(val, self.workspace))
            for key, val in cfg.env.items()
        }
        resolved_headers = {
            key: self.vault.resolve_text(val) for key, val in cfg.headers.items()
        }
        return {
            "transport": cfg.transport,
            "command": cfg.command,
            "args": resolved_args,
            "env": resolved_env,
            "url": cfg.url,
            "headers": resolved_headers,
        }

    def _rebuild_tool_routes(
        self, reserved_tool_names: set[str] | None = None
    ) -> list[ToolDefinition]:
        """Build deduplicated exposed ToolDefinitions and route map across active MCP servers."""
        if reserved_tool_names is not None:
            self._last_reserved_tool_names = set(reserved_tool_names)
        taken = set(self._last_reserved_tool_names)
        self._tool_routes.clear()
        exposed: list[ToolDefinition] = []

        for srv_name in sorted(self._server_tools.keys()):
            for td in self._server_tools[srv_name]:
                exposed_name = td.name
                if exposed_name in taken or exposed_name in self._tool_routes:
                    exposed_name = f"{srv_name}__{td.name}"
                if exposed_name in taken or exposed_name in self._tool_routes:
                    continue
                self._tool_routes[exposed_name] = (srv_name, td.name)
                desc = (
                    td.description
                    if f"[MCP:{srv_name}]" in td.description
                    else f"[MCP:{srv_name}] {td.description}".strip()
                )
                exposed.append(
                    ToolDefinition(
                        name=exposed_name,
                        description=desc,
                        input_schema=dict(td.input_schema),
                    )
                )
        return exposed

    def get_tool_definitions(
        self, *, reserved_tool_names: set[str] | None = None
    ) -> list[ToolDefinition]:
        """Return all discovered MCP ToolDefinitions safe to expose to the LLM."""
        return self._rebuild_tool_routes(reserved_tool_names=reserved_tool_names)

    def get_tool_server(self, exposed_tool_name: str) -> str | None:
        """Return the MCP server name owning ``exposed_tool_name`` (if any)."""
        if not self._tool_routes and self._server_tools:
            self._rebuild_tool_routes()
        route = self._tool_routes.get(exposed_tool_name)
        if route is not None:
            return route[0]
        if "__" in exposed_tool_name:
            srv_prefix, raw_name = exposed_tool_name.split("__", 1)
            for td in self._server_tools.get(srv_prefix, []):
                if td.name == raw_name:
                    return srv_prefix
        return None

    def has_tool(self, exposed_tool_name: str) -> bool:
        return self.get_tool_server(exposed_tool_name) is not None

    def format_loaded_servers_summary(
        self, *, disabled_tools: set[str] | None = None
    ) -> list[str]:
        """Return human-readable summary lines showing each loaded MCP server and its tools."""
        disabled = set(disabled_tools or set())
        lines: list[str] = []
        for srv_name in sorted(self._server_statuses.keys()):
            st = self._server_statuses[srv_name]
            safe_srv = sanitize_terminal_text(srv_name)
            if not st.active:
                err_txt = sanitize_terminal_text(self.vault.redact(st.error or "failed to start"))
                lines.append(f"[mcp:{safe_srv}] failed to load: {err_txt}")
                continue
            names = [sanitize_terminal_text(n) for n in st.tool_names]
            if names:
                disabled_for_srv = [
                    n for n in names if n in disabled or f"{srv_name}__{n}" in disabled
                ]
                joined = ", ".join(
                    f"{n} [off]" if n in disabled_for_srv else n for n in names
                )
                if disabled_for_srv:
                    enabled_count = len(names) - len(disabled_for_srv)
                    lines.append(
                        f"[mcp:{safe_srv}] loaded {enabled_count}/{len(names)} tool(s) enabled: {joined}"
                    )
                else:
                    lines.append(
                        f"[mcp:{safe_srv}] loaded {len(names)} tool(s): {joined}"
                    )
            elif st.error:
                err_txt = sanitize_terminal_text(self.vault.redact(st.error))
                lines.append(
                    f"[mcp:{safe_srv}] connected (0 tools discovered: {err_txt})"
                )
            else:
                lines.append(f"[mcp:{safe_srv}] connected (0 tools exposed)")
        return lines

    async def start_servers(
        self,
        servers: dict[str, MCPServerConfig],
        *,
        startup_timeout: float = DEFAULT_MCP_STARTUP_TIMEOUT,
    ) -> dict[str, MCPServerLoadStatus]:
        """Start configured MCP servers, run ``initialize`` + ``tools/list``, and record tools."""
        async with self._get_lifecycle_lock():
            await self._shutdown_all_unlocked()
            new_clients: dict[str, MCPStdioClient] = {}
            new_http_clients: dict[str, MCPHttpClient] = {}
            new_http_endpoints: dict[str, dict[str, Any]] = {}
            new_server_tools: dict[str, list[ToolDefinition]] = {}
            new_server_statuses: dict[str, MCPServerLoadStatus] = {}
            try:
                for name, cfg in servers.items():
                    try:
                        resolved = self.resolve_server_config(cfg)
                    except Exception as exc:
                        new_server_statuses[name] = MCPServerLoadStatus(
                            name=name,
                            transport=cfg.transport,
                            active=False,
                            tools=[],
                            error=sanitize_terminal_text(self.vault.redact(str(exc))),
                        )
                        continue

                    if resolved["transport"] == "stdio" and resolved["command"]:
                        client = MCPStdioClient(
                            name=name,
                            command=resolved["command"],
                            args=resolved["args"],
                            env=resolved["env"],
                            cwd=str(self.workspace),
                        )
                        try:
                            await client.start()
                            tools = await client.initialize_and_list_tools(
                                startup_timeout=startup_timeout
                            )
                            new_clients[name] = client
                            new_server_tools[name] = tools
                            new_server_statuses[name] = MCPServerLoadStatus(
                                name=name,
                                transport="stdio",
                                active=True,
                                tools=list(tools),
                            )
                        except Exception as exc:
                            await client.stop()
                            new_server_statuses[name] = MCPServerLoadStatus(
                                name=name,
                                transport="stdio",
                                active=False,
                                tools=[],
                                error=sanitize_terminal_text(self.vault.redact(str(exc))),
                            )
                    elif resolved["transport"] == "http" and resolved["url"]:
                        new_http_endpoints[name] = {
                            "url": resolved["url"],
                            "headers": resolved["headers"],
                        }
                        http_client = MCPHttpClient(
                            name=name,
                            url=resolved["url"],
                            headers=resolved["headers"],
                            transport=self._http_transport,
                        )
                        new_http_clients[name] = http_client
                        try:
                            tools = await http_client.initialize_and_list_tools(timeout=10.0)
                            new_server_tools[name] = tools
                            new_server_statuses[name] = MCPServerLoadStatus(
                                name=name,
                                transport="http",
                                active=True,
                                tools=list(tools),
                            )
                        except Exception as exc:
                            # Keep HTTP endpoint registered even if remote server is offline or SSE-only
                            new_server_tools[name] = []
                            new_server_statuses[name] = MCPServerLoadStatus(
                                name=name,
                                transport="http",
                                active=True,
                                tools=[],
                                error=sanitize_terminal_text(self.vault.redact(str(exc))),
                            )
            except BaseException:
                for client in list(new_clients.values()):
                    try:
                        await client.stop()
                    except Exception:
                        pass
                raise

            self._active_clients.update(new_clients)
            self._active_http_clients.update(new_http_clients)
            self._active_http_endpoints.update(new_http_endpoints)
            self._server_tools.update(new_server_tools)
            self._server_statuses.update(new_server_statuses)
            self._rebuild_tool_routes()
            return dict(self._server_statuses)

    def _redact_outcome(self, outcome: dict[str, Any]) -> dict[str, Any]:
        try:
            raw = json.dumps(outcome, ensure_ascii=False)
            clean = sanitize_terminal_text(self.vault.redact(raw))
            parsed = json.loads(clean)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        return {
            k: sanitize_terminal_text(self.vault.redact(str(v)))
            for k, v in outcome.items()
        }

    async def call_tool(
        self,
        exposed_tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float = DEFAULT_MCP_CALL_TIMEOUT,
    ) -> dict[str, Any]:
        """Execute an MCP tool by its exposed LLM tool name and return sanitized output."""
        if exposed_tool_name not in self._tool_routes:
            self._rebuild_tool_routes()
        route = self._tool_routes.get(exposed_tool_name)
        if route is None and "__" in exposed_tool_name:
            srv_prefix, raw_name = exposed_tool_name.split("__", 1)
            for td in self._server_tools.get(srv_prefix, []):
                if td.name == raw_name:
                    route = (srv_prefix, raw_name)
                    break
        if route is None:
            raise KeyError(f"Unknown MCP tool {exposed_tool_name!r}.")

        srv_name, original_tool_name = route
        args = dict(arguments or {})
        if srv_name in self._active_clients:
            raw_res = await self._active_clients[srv_name].call_tool(
                original_tool_name,
                args,
                timeout=timeout,
            )
            redacted = self._redact_outcome(raw_res)
            redacted.setdefault("mcp_server", srv_name)
            return redacted

        if srv_name in self._active_http_clients:
            raw_res = await self._active_http_clients[srv_name].call_tool(
                original_tool_name,
                args,
                timeout=timeout,
            )
            redacted = self._redact_outcome(raw_res)
            redacted.setdefault("mcp_server", srv_name)
            return redacted

        raise RuntimeError(f"MCP server {srv_name!r} is not currently running.")

    async def _shutdown_all_unlocked(self) -> None:
        # Snapshot and clear active client/tool state BEFORE awaiting stop() so callers
        # never observe dying servers or invoke tools on processes mid-termination.
        clients = list(self._active_clients.values())
        self._active_clients.clear()
        self._active_http_clients.clear()
        self._active_http_endpoints.clear()
        self._server_tools.clear()
        self._server_statuses.clear()
        self._tool_routes.clear()
        for client in clients:
            try:
                await client.stop()
            except Exception:
                pass

    async def shutdown_all(self) -> None:
        async with self._get_lifecycle_lock():
            await self._shutdown_all_unlocked()
