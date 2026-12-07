"""Built-in tools for EM Harness modes (zero MCP servers required)."""

from em_harness.tools.fetch import FETCH_TOOL_DEFINITION, run_fetch_tool
from em_harness.tools.filesystem import FilesystemToolkit
from em_harness.tools.markitdown_tool import MARKITDOWN_TOOL_DEFINITION, run_markitdown_tool
from em_harness.tools.shell import SHELL_TOOL_DEFINITION, run_shell_tool

__all__ = [
    "FETCH_TOOL_DEFINITION",
    "FilesystemToolkit",
    "MARKITDOWN_TOOL_DEFINITION",
    "SHELL_TOOL_DEFINITION",
    "run_fetch_tool",
    "run_markitdown_tool",
    "run_shell_tool",
]
