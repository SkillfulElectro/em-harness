"""Per-mode MCP server lifecycle manager with canonical workspace & in-memory secret expansion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from em_harness.mcp.client import MCPStdioClient
from em_harness.modes.models import MCPServerConfig
from em_harness.security.paths import expand_workspace_variable
from em_harness.security.secrets import SecretVault


class MCPServerManager:
    """Starts only the active mode's MCP servers and cleanly shuts them down on mode switch."""

    def __init__(self, *, workspace: Path, vault: SecretVault) -> None:
        self.workspace = workspace.resolve()
        self.vault = vault
        self._active_clients: dict[str, MCPStdioClient] = {}
        self._active_http_endpoints: dict[str, dict[str, Any]] = {}

    @property
    def active_count(self) -> int:
        return len(self._active_clients) + len(self._active_http_endpoints)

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

    async def start_servers(self, servers: dict[str, MCPServerConfig]) -> None:
        await self.shutdown_all()
        for name, cfg in servers.items():
            resolved = self.resolve_server_config(cfg)
            if resolved["transport"] == "stdio" and resolved["command"]:
                client = MCPStdioClient(
                    name=name,
                    command=resolved["command"],
                    args=resolved["args"],
                    env=resolved["env"],
                    cwd=str(self.workspace),
                )
                await client.start()
                self._active_clients[name] = client
            elif resolved["transport"] == "http" and resolved["url"]:
                self._active_http_endpoints[name] = {
                    "url": resolved["url"],
                    "headers": resolved["headers"],
                }

    async def shutdown_all(self) -> None:
        for client in list(self._active_clients.values()):
            await client.stop()
        self._active_clients.clear()
        self._active_http_endpoints.clear()
