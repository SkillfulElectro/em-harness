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


@dataclass(slots=True)
class ModeBundle:
    metadata: ModeMetadata
    system_prompt: str
    mcp_servers: dict[str, MCPServerConfig] = field(default_factory=dict)
    skills: dict[str, str] = field(default_factory=dict)
    tools: dict[str, tuple[ToolManifest, Path]] = field(default_factory=dict)
