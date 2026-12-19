"""Data models for EM Harness modes, 5-module RSI policies, MCP server entries, skills, and tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class LoopPolicyConfig(BaseModel):
    """ModularRSI Module 1 (Agent Loop): controls round budget and error-loop stops."""

    max_rounds: int = Field(default=24, ge=1, le=64)
    max_consecutive_tool_errors: int = Field(default=4, ge=1, le=20)
    stop_on_repeated_error: bool = True


class ObservationPolicyConfig(BaseModel):
    """ModularRSI Module 3 (Observation): controls tool output truncation and sanitization."""

    max_tool_output_chars: int = Field(default=32_768, ge=512, le=131_072)
    redact_secrets: bool = True
    strip_ansi: bool = True


class ContextPolicyConfig(BaseModel):
    """ModularRSI Module 4 (Context): controls compaction thresholds, FreeHand self-context, and meter."""

    auto_compact_threshold: float | None = Field(default=None, ge=0.3, le=0.98)
    keep_recent_thinking_turns: int = Field(default=2, ge=0, le=20)
    enable_prompt_caching: bool = True
    model_managed_context: bool = False
    enable_turn_meter: bool = False
    last_resort_compaction_only: bool = False
    enable_learning_loop_nudges: bool = True


class CompletionGateConfig(BaseModel):
    """ModularRSI Module 5 (Completion Detection): deterministic verification before finalizing."""

    block_empty_final_answer: bool = True
    require_verification_command: bool = False
    verification_command: str = ""
    max_gate_retries: int = Field(default=1, ge=0, le=3)


class ModeMetadata(BaseModel):
    name: str
    description: str
    allowed_capabilities: list[str] = Field(default_factory=list)
    immutable: bool = False
    disabled_tools: list[str] = Field(default_factory=list)
    disabled_skills: list[str] = Field(default_factory=list)
    disabled_mcp_servers: list[str] = Field(default_factory=list)
    enabled_builtin_tools: list[str] = Field(default_factory=list)
    # Ephemeral sub-agent nesting & budget caps
    max_nesting_depth: int = Field(default=1, ge=0, le=4)
    max_subagent_rounds: int = Field(default=12, ge=1, le=32)
    max_subagent_tokens: int = Field(default=32_000, ge=1024, le=256_000)
    # ModularRSI 5-module typed sub-configs (Module 2 Tool Use is governed by allowed_capabilities / tools)
    loop_policy: LoopPolicyConfig = Field(default_factory=LoopPolicyConfig)
    observation_policy: ObservationPolicyConfig = Field(default_factory=ObservationPolicyConfig)
    context_policy: ContextPolicyConfig = Field(default_factory=ContextPolicyConfig)
    completion_gate: CompletionGateConfig = Field(default_factory=CompletionGateConfig)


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
