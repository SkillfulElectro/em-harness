"""Per-mode Model Context Protocol (MCP) client and process lifecycle manager."""

from em_harness.mcp.client import MCPStdioClient
from em_harness.mcp.manager import MCPServerManager

__all__ = ["MCPServerManager", "MCPStdioClient"]
