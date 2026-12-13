"""Built-in multi-agent team orchestration tools for Boss / Manager mode."""

from __future__ import annotations

from typing import Any, Callable

from em_harness.llm.base import LLMProvider, ToolCall, ToolDefinition
from em_harness.security.approval import ApprovalPolicy, ToolSafetyInfo

CREATE_TEAM_AGENT_TOOL = ToolDefinition(
    name="create_team_agent",
    description=(
        "Spawn a new worker agent running on the SAME shared workspace (host or active virtual OCI workspace) "
        "with a specific name, role, mode ('agent', 'explorer', 'documents'), and assigned task."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Short human-readable name for the agent (e.g. 'Backend-Coder')."},
            "role": {"type": "string", "description": "Specialized role/responsibility on the workspace."},
            "task": {"type": "string", "description": "Concrete task instructions for this worker agent."},
            "mode": {
                "type": "string",
                "description": "Worker mode ('agent', 'explorer', 'documents', or a custom mode). Defaults to 'agent'.",
                "default": "agent",
            },
            "max_rounds": {
                "type": "integer",
                "description": "Max tool rounds for this worker (1-24, default 12).",
                "default": 12,
            },
            "wait": {
                "type": "boolean",
                "description": "If true, wait for the worker to finish before returning; if false, run concurrently.",
                "default": False,
            },
        },
        "required": ["name", "role", "task"],
    },
)

ASSIGN_AGENT_TASK_TOOL = ToolDefinition(
    name="assign_agent_task",
    description="Assign a new task or follow-up Boss directive to an existing team agent on the shared workspace.",
    input_schema={
        "type": "object",
        "properties": {
            "agent_id": {"type": "string", "description": "Target agent ID or name."},
            "task": {"type": "string", "description": "New task or directive from the Boss/Manager."},
            "wait": {"type": "boolean", "description": "Wait for completion before returning.", "default": False},
        },
        "required": ["agent_id", "task"],
    },
)

LIST_TEAM_AGENTS_TOOL = ToolDefinition(
    name="list_team_agents",
    description="List all managed worker agents on the shared workspace with live status, rounds, touched files, and summaries.",
    input_schema={"type": "object", "properties": {}},
)

INSPECT_AGENT_OUTPUT_TOOL = ToolDefinition(
    name="inspect_agent_output",
    description="Inspect a specific team agent's full summary, touched files, conflict warnings, and trace path.",
    input_schema={
        "type": "object",
        "properties": {
            "agent_id": {"type": "string", "description": "Target agent ID or name."},
        },
        "required": ["agent_id"],
    },
)

STOP_TEAM_AGENT_TOOL = ToolDefinition(
    name="stop_team_agent",
    description="Stop a single running team agent cleanly.",
    input_schema={
        "type": "object",
        "properties": {
            "agent_id": {"type": "string", "description": "Target agent ID or name."},
        },
        "required": ["agent_id"],
    },
)

STOP_ALL_TEAM_AGENTS_TOOL = ToolDefinition(
    name="stop_all_team_agents",
    description="Stop all running team agents on the shared workspace immediately.",
    input_schema={"type": "object", "properties": {}},
)

DISMISS_TEAM_AGENT_TOOL = ToolDefinition(
    name="dismiss_team_agent",
    description="Dismiss a finished or stopped team agent and immediately free its memory.",
    input_schema={
        "type": "object",
        "properties": {
            "agent_id": {"type": "string", "description": "Target agent ID or name."},
        },
        "required": ["agent_id"],
    },
)

BROADCAST_DIRECTIVE_TOOL = ToolDefinition(
    name="broadcast_directive",
    description="Broadcast a Boss/Manager directive to all managed worker agents on the shared workspace.",
    input_schema={
        "type": "object",
        "properties": {
            "message": {"type": "string", "description": "Directive message to broadcast to all agents."},
        },
        "required": ["message"],
    },
)

TEAM_TOOL_DEFINITIONS: tuple[ToolDefinition, ...] = (
    CREATE_TEAM_AGENT_TOOL,
    ASSIGN_AGENT_TASK_TOOL,
    LIST_TEAM_AGENTS_TOOL,
    INSPECT_AGENT_OUTPUT_TOOL,
    STOP_TEAM_AGENT_TOOL,
    STOP_ALL_TEAM_AGENTS_TOOL,
    DISMISS_TEAM_AGENT_TOOL,
    BROADCAST_DIRECTIVE_TOOL,
)

TEAM_TOOL_NAMES: frozenset[str] = frozenset(td.name for td in TEAM_TOOL_DEFINITIONS)
TEAM_READONLY_OR_CONTROL_TOOLS: frozenset[str] = frozenset(
    {
        "list_team_agents",
        "inspect_agent_output",
        "stop_team_agent",
        "stop_all_team_agents",
        "dismiss_team_agent",
    }
)


async def run_team_tool(
    *,
    parent_manager: Any,
    tool_name: str,
    arguments: dict[str, Any],
    provider: LLMProvider | None,
    approval_policy: ApprovalPolicy | Callable[[], ApprovalPolicy] = "auto_safe",
    approval_callback: Callable[[ToolCall, ToolSafetyInfo], Any] | None = None,
    fetch_transport: Any | None = None,
    tool_timeout_seconds: float = 5.0,
    tool_max_memory_mb: int = 64,
) -> dict[str, Any]:
    """Execute a Boss/Manager team orchestration tool against the shared WorkspaceAgentOrchestrator."""
    orch = parent_manager.get_team_orchestrator()
    if tool_name == "create_team_agent":
        rec = await orch.spawn_agent(
            name=str(arguments.get("name") or ""),
            role=str(arguments.get("role") or "Worker"),
            task=str(arguments.get("task") or ""),
            mode=str(arguments.get("mode") or "agent"),
            provider=provider,
            approval_policy=approval_policy,
            approval_callback=approval_callback,
            fetch_transport=fetch_transport,
            max_rounds=int(arguments.get("max_rounds") or 12),
            tool_timeout_seconds=tool_timeout_seconds,
            tool_max_memory_mb=tool_max_memory_mb,
            wait=bool(arguments.get("wait", False)),
        )
        ws_img = getattr(parent_manager, "_workspace_image", None)
        return {
            "status": "spawned",
            "workspace": str(parent_manager.workspace),
            "workspace_mode": "virtual" if ws_img else "actual",
            "workspace_image": ws_img or "host",
            "agent": rec.to_dict(),
        }

    if tool_name == "assign_agent_task":
        rec = await orch.assign_task(
            str(arguments.get("agent_id") or ""),
            str(arguments.get("task") or ""),
            provider=provider,
            approval_policy=approval_policy,
            approval_callback=approval_callback,
            fetch_transport=fetch_transport,
            tool_timeout_seconds=tool_timeout_seconds,
            tool_max_memory_mb=tool_max_memory_mb,
            wait=bool(arguments.get("wait", False)),
        )
        return {"status": "assigned", "agent": rec.to_dict()}

    if tool_name == "list_team_agents":
        ws_img = getattr(parent_manager, "_workspace_image", None)
        agents = [a.to_dict() for a in orch.list_agents()]
        return {
            "workspace": str(parent_manager.workspace),
            "workspace_mode": "virtual" if ws_img else "actual",
            "workspace_image": ws_img or "host",
            "active_count": orch.active_count,
            "total_count": orch.total_count,
            "agents": agents,
        }

    if tool_name == "inspect_agent_output":
        rec = orch.get_agent(str(arguments.get("agent_id") or ""))
        if rec is None:
            return {"error": f"Unknown team agent: {arguments.get('agent_id')!r}"}
        return {
            "agent": rec.to_dict(),
            "trace_events": orch.read_agent_trace(rec.agent_id, limit=60),
        }

    if tool_name == "stop_team_agent":
        stopped = orch.stop_agent(str(arguments.get("agent_id") or ""))
        return {"stopped": stopped, "agent_id": str(arguments.get("agent_id") or "")}

    if tool_name == "stop_all_team_agents":
        count = orch.stop_all()
        return {"stopped_count": count}

    if tool_name == "dismiss_team_agent":
        dismissed = orch.dismiss_agent(str(arguments.get("agent_id") or ""))
        return {"dismissed": dismissed, "agent_id": str(arguments.get("agent_id") or "")}

    if tool_name == "broadcast_directive":
        notified = orch.broadcast_directive(str(arguments.get("message") or ""))
        return {"broadcast_count": len(notified), "agent_ids": notified}

    raise KeyError(f"Unknown team tool: {tool_name!r}")


__all__ = [
    "ASSIGN_AGENT_TASK_TOOL",
    "BROADCAST_DIRECTIVE_TOOL",
    "CREATE_TEAM_AGENT_TOOL",
    "DISMISS_TEAM_AGENT_TOOL",
    "INSPECT_AGENT_OUTPUT_TOOL",
    "LIST_TEAM_AGENTS_TOOL",
    "STOP_ALL_TEAM_AGENTS_TOOL",
    "STOP_TEAM_AGENT_TOOL",
    "TEAM_READONLY_OR_CONTROL_TOOLS",
    "TEAM_TOOL_DEFINITIONS",
    "TEAM_TOOL_NAMES",
    "run_team_tool",
]
