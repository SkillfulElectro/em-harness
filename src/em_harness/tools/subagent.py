"""Built-in `spawn_subagent` tool definition for ephemeral blank-context delegation."""

from __future__ import annotations

from typing import Any

from em_harness.llm.base import ToolDefinition
from em_harness.runtime.subagent import SubagentRequest, SubagentResult, SubagentRunner

SPAWN_SUBAGENT_TOOL_DEFINITION = ToolDefinition(
    name="spawn_subagent",
    description=(
        "Delegate a focused subtask to an ephemeral child sub-agent with a blank conversation "
        "context (zero parent history leak). Use mode='explorer' for fast read-only workspace "
        "discovery (auto-approved under auto_safe) or set isolate_workspace=true for isolated "
        "parallel edits via pure-Python dulwich temp trees. Child memory is immediately released "
        "on completion."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "Self-contained instructions for the ephemeral sub-agent.",
            },
            "mode": {
                "type": "string",
                "description": "Child mode name: 'explorer' (default, read-only), 'agent', or a custom mode.",
                "default": "explorer",
            },
            "isolate_workspace": {
                "type": "boolean",
                "description": "When true, run child in an isolated pure-dulwich temp copy and return a unified diff.",
                "default": False,
            },
            "max_rounds": {
                "type": "integer",
                "description": "Optional round budget cap (clamped to mode max_subagent_rounds).",
                "minimum": 1,
                "maximum": 32,
            },
        },
        "required": ["task"],
    },
)


def format_subagent_tool_result(res: SubagentResult) -> dict[str, Any]:
    """Serialize a distilled SubagentResult into a compact tool response dict."""
    payload: dict[str, Any] = {
        "subagent_id": res.subagent_id,
        "mode": res.mode,
        "depth": res.depth,
        "status": res.status,
        "summary": res.summary,
        "rounds_used": res.rounds_used,
        "tokens_used": res.tokens_used,
        "memory_released": res.memory_released,
    }
    if res.trace_path is not None:
        payload["trace_file"] = res.trace_path.name
    if res.changed_files:
        payload["changed_files"] = list(res.changed_files)
    if res.unified_diff:
        payload["unified_diff"] = res.unified_diff
    return payload


async def run_spawn_subagent_tool(
    *,
    parent_manager: Any,
    arguments: dict[str, Any],
    provider: Any,
    approval_policy: Any = "auto_safe",
    approval_callback: Any | None = None,
    fetch_transport: Any | None = None,
    session_id: str = "ephemeral",
    tool_timeout_seconds: float = 5.0,
    tool_max_memory_mb: int = 64,
) -> dict[str, Any]:
    task = str(arguments.get("task") or "").strip()
    if not task:
        raise ValueError("'task' cannot be empty for spawn_subagent.")
    mode = str(arguments.get("mode") or "explorer").strip().lower()
    isolate = bool(arguments.get("isolate_workspace", False))
    raw_rounds = arguments.get("max_rounds")
    max_rounds = int(raw_rounds) if raw_rounds is not None else None

    runner = SubagentRunner(parent_manager=parent_manager)
    req = SubagentRequest(
        task=task,
        mode=mode,
        isolate_workspace=isolate,
        max_rounds=max_rounds,
        session_id=session_id,
    )
    res = await runner.run(
        req,
        provider=provider,
        approval_policy=approval_policy,
        approval_callback=approval_callback,
        fetch_transport=fetch_transport,
        tool_timeout_seconds=tool_timeout_seconds,
        tool_max_memory_mb=tool_max_memory_mb,
    )
    return format_subagent_tool_result(res)
