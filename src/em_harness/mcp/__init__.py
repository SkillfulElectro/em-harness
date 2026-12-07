"""Per-mode Model Context Protocol (MCP) client and process lifecycle manager."""

from em_harness.mcp.client import MCPHttpClient, MCPStdioClient

def __getattr__(name: str):
    if name in {"MCPServerLoadStatus", "MCPServerManager"}:
        from em_harness.mcp.manager import MCPServerLoadStatus, MCPServerManager
        return {"MCPServerLoadStatus": MCPServerLoadStatus, "MCPServerManager": MCPServerManager}[name]
    raise AttributeError(name)

__all__ = [
    "MCPHttpClient",
    "MCPServerLoadStatus",
    "MCPServerManager",
    "MCPStdioClient",
]
