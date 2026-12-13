"""Regression tests for race-free MCP server shutdown/reload and lifecycle serialization."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

import pytest

from em_harness.llm.base import ToolCall, ToolDefinition
from em_harness.mcp.client import MCPStdioClient
from em_harness.modes.manager import ModeManager
from em_harness.modes.models import MCPServerConfig
from em_harness.security.secrets import SecretVault
from em_harness.versioning.git_store import DulwichConfigStore

_ECHO_MCP_SERVER = r"""import json, sys

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    method = msg.get("method")
    if method == "notifications/initialized":
        continue
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "echo-mcp", "version": "1.0.0"},
            },
        }
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "alpha_tool",
                        "description": "Echo alpha",
                        "inputSchema": {"type": "object", "properties": {}},
                    }
                ]
            },
        }
    elif method == "tools/call":
        tname = (msg.get("params") or {}).get("name", "")
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": f"ok:{tname}"}]},
        }
    else:
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


class _SlowStopClient:
    """Fake MCP stdio client whose stop() yields before process teardown completes."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.stopped = False
        self.entered_stop = asyncio.Event()
        self.release_stop = asyncio.Event()

    async def stop(self) -> None:
        self.entered_stop.set()
        await self.release_stop.wait()
        self.stopped = True


@pytest.mark.asyncio
async def test_mcp_shutdown_clears_tools_before_process_stop_awaits(tmp_path: Path) -> None:
    """Dying MCP tools must vanish synchronously at shutdown start, never while stop() awaits."""
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault.json", use_keyring=False)
    manager = ModeManager(
        harness_home=home,
        workspace=ws,
        vault=vault,
        git_store=DulwichConfigStore(home),
    )

    slow_client = _SlowStopClient("demo")
    manager.mcp_manager._active_clients["demo"] = slow_client  # type: ignore[assignment]
    manager.mcp_manager._server_tools["demo"] = [
        ToolDefinition(name="alpha_tool", description="Alpha", input_schema={"type": "object"}),
    ]
    manager.mcp_manager._rebuild_tool_routes()
    assert manager.mcp_manager.active_count == 1
    assert any(t.name == "alpha_tool" for t in manager.mcp_manager.get_tool_definitions())

    shutdown_task = asyncio.create_task(manager.mcp_manager.shutdown_all())
    await slow_client.entered_stop.wait()

    # While stop() is still awaiting OS process exit, tools/clients must already be cleared.
    assert manager.mcp_manager.active_count == 0
    assert manager.mcp_manager.get_tool_definitions() == []
    assert not any(t.name == "alpha_tool" for t in manager.get_available_tools())

    slow_client.release_stop.set()
    await shutdown_task
    assert slow_client.stopped is True


@pytest.mark.asyncio
async def test_concurrent_reload_active_mode_serializes_cleanly(tmp_path: Path) -> None:
    """Concurrent reload_active_mode calls must serialize cleanly and leave live MCP tools callable."""
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()
    server_script = tmp_path / "echo_mcp.py"
    server_script.write_text(_ECHO_MCP_SERVER, encoding="utf-8")

    vault = SecretVault(fallback_path=tmp_path / "vault.json", use_keyring=False)
    manager = ModeManager(
        harness_home=home,
        workspace=ws,
        vault=vault,
        git_store=DulwichConfigStore(home),
    )
    manager.add_mode_mcp_server(
        "base",
        "demo",
        MCPServerConfig(
            transport="stdio",
            command=sys.executable,
            args=["-u", str(server_script)],
        ),
    )

    try:
        await asyncio.gather(manager.reload_active_mode(), manager.reload_active_mode())
        assert manager.mcp_manager.active_count == 1
        assert "alpha_tool" in {t.name for t in manager.get_available_tools()}
        out = await manager.execute_tool_call_async(
            ToolCall(id="tc_concurrent", name="alpha_tool", arguments={})
        )
        assert "ok:alpha_tool" in json.dumps(out)
    finally:
        await manager.mcp_manager.shutdown_all()
        assert isinstance(MCPStdioClient.__name__, str)
