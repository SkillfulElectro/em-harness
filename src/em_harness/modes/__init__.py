"""Isolated mode architecture for EM Harness."""

from em_harness.modes.builtin import BASE_MODE, CUSTOMIZATION_MODE

def __getattr__(name: str):
    if name in {"AgentTurnResult", "ModeManager"}:
        from em_harness.modes.manager import AgentTurnResult, ModeManager
        return {"AgentTurnResult": AgentTurnResult, "ModeManager": ModeManager}[name]
    raise AttributeError(name)
from em_harness.modes.models import MCPServerConfig, ModeBundle, ModeMetadata, ToolManifest

__all__ = [
    "AgentTurnResult",
    "BASE_MODE",
    "CUSTOMIZATION_MODE",
    "MCPServerConfig",
    "ModeBundle",
    "ModeManager",
    "ModeMetadata",
    "ToolManifest",
]
