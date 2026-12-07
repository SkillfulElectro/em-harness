"""Data models for EM Harness modes, MCP server entries, skills, and custom tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ModeMetadata(BaseModel):
    name: str
    description: str
    allowed_capabilities: list[str] = Field(default_factory=list)
    immutable: bool = False
    disabled_tools: list[str] = Field(default_factory=list)
    disabled_skills: list[str] = Field(default_factory=list)
    disabled_mcp_servers: list[str] = Field(default_factory=list)
    enabled_builtin_tools: list[str] = Field(default_factory=list)


class MCPServerConfig(BaseModel):
    transport: Literal["stdio", "http"] = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)


class ToolManifest(BaseModel):
    name: str
    description: str
    entrypoint: str
    capabilities: list[str] = Field(default_factory=list)
    input_schema: dict[str, object] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class ModeUserOverride(BaseModel):
    """Human-authored TUI overrides for built-in modes (stored in protected mode_overrides.json)."""

    description: str | None = None
    system_prompt: str | None = None
    disabled_tools: list[str] = Field(default_factory=list)
    disabled_skills: list[str] = Field(default_factory=list)
    disabled_mcp_servers: list[str] = Field(default_factory=list)
    enabled_builtin_tools: list[str] = Field(default_factory=list)
    skills: dict[str, str] = Field(default_factory=dict)
    mcp_servers: dict[str, MCPServerConfig] = Field(default_factory=dict)


@dataclass(slots=True)
class ModeBundle:
    metadata: ModeMetadata
    system_prompt: str
    mcp_servers: dict[str, MCPServerConfig] = field(default_factory=dict)
    skills: dict[str, str] = field(default_factory=dict)
    tools: dict[str, tuple[ToolManifest, Path]] = field(default_factory=dict)


@dataclass(slots=True)
class ModeResourceInventory:
    """Complete inspectable/editable resource snapshot for a mode in the Modes TUI tab."""

    name: str
    description: str
    immutable: bool
    has_override: bool
    system_prompt: str
    tools: list[tuple[str, str, bool]]  # (tool_name, source_tag, enabled)
    skills: list[tuple[str, bool]]  # (skill_name, enabled)
    mcp_servers: list[tuple[str, str, bool, list[str]]] = field(
        default_factory=list
    )  # (server_name, summary, enabled, discovered_tool_names)
    mcp_server_tools: dict[str, list[tuple[str, str, bool]]] = field(
        default_factory=dict
    )  # server_name -> [(exposed_tool_name, description, enabled)]
