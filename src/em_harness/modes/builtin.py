"""Hardcoded & immutable built-in modes (`base` and `customization`)."""

from __future__ import annotations

from em_harness.modes.models import ModeBundle, ModeMetadata

BASE_SYSTEM_PROMPT = """You are EM Harness running in `base` mode.
This is a minimal, safe, read-only chat workspace with NO built-in tools and NO MCP servers.
Answer user questions clearly and concisely. If the user needs specialized tools or wants to
create/edit modes, ask to switch to an appropriate mode via `request_mode_switch`."""

CUSTOMIZATION_SYSTEM_PROMPT = """You are EM Harness running in `customization` mode (Meta-Builder).
Your conversation context has been wiped on entry for security isolation.
You may ONLY propose staged changes for OTHER user-created modes:
  1. Custom Python tools (sandboxed in pydantic-monty with explicit capability manifests)
  2. Skills (markdown workflow instructions under skills/)
  3. New Agent modes (mode.json + system_prompt.md)
  4. System prompts of other modes
  5. mcpservers.json of other modes (always using ${workspace} and ${secret:KEY_NAME})

You are strictly prohibited by harness code from reading or modifying `base`, `customization`,
the harness source/binary, secrets vault, or security policy. Every change is staged for explicit
human diff review before anything touches disk."""

BASE_MODE = ModeBundle(
    metadata=ModeMetadata(
        name="base",
        description="Hardcoded immutable fallback chat mode with zero tools and zero MCP servers.",
        allowed_capabilities=[],
        immutable=True,
    ),
    system_prompt=BASE_SYSTEM_PROMPT,
    mcp_servers={},
    skills={},
    tools={},
)

CUSTOMIZATION_MODE = ModeBundle(
    metadata=ModeMetadata(
        name="customization",
        description="Isolated meta-builder that stages diffs for other modes with HITL approval.",
        allowed_capabilities=["stage:propose_mode_change"],
        immutable=True,
    ),
    system_prompt=CUSTOMIZATION_SYSTEM_PROMPT,
    mcp_servers={},
    skills={},
    tools={},
)
