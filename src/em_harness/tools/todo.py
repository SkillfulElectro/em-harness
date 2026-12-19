"""Built-in structured session task/plan tracker (`todo_write`, `todo_read`).

Inspired by Claude Code and OpenCode's TodoWrite/TodoRead tools so agents maintain
an explicit, inspectable execution plan across complex multi-step engineering tasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from em_harness.llm.base import ToolDefinition
from em_harness.security.sanitizer import sanitize_terminal_text

TodoStatus = Literal["pending", "in_progress", "completed", "cancelled"]
TodoPriority = Literal["high", "medium", "low"]

TODO_TOOLS: frozenset[str] = frozenset({"todo_write", "todo_read"})
_VALID_STATUSES: frozenset[str] = frozenset({"pending", "in_progress", "completed", "cancelled"})
_VALID_PRIORITIES: frozenset[str] = frozenset({"high", "medium", "low"})


@dataclass(slots=True)
class TodoItem:
    id: str
    content: str
    status: TodoStatus = "pending"
    priority: TodoPriority = "medium"

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "content": self.content,
            "status": self.status,
            "priority": self.priority,
        }


class TodoToolkit:
    """In-session structured task checklist toolkit."""

    def __init__(self) -> None:
        self._items: list[TodoItem] = []
        self.tool_names: frozenset[str] = TODO_TOOLS

    @property
    def items(self) -> list[TodoItem]:
        return list(self._items)

    def clear(self) -> None:
        self._items.clear()

    def get_tool_definitions(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name="todo_write",
                description=(
                    "Create or update the structured session task checklist to plan and track "
                    "multi-step engineering work (pending, in_progress, completed, cancelled)."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "todos": {
                            "type": "array",
                            "description": "Complete updated list of checklist items.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string", "description": "Short unique task ID"},
                                    "content": {"type": "string", "description": "Concise task description"},
                                    "status": {
                                        "type": "string",
                                        "enum": ["pending", "in_progress", "completed", "cancelled"],
                                    },
                                    "priority": {
                                        "type": "string",
                                        "enum": ["high", "medium", "low"],
                                    },
                                },
                                "required": ["id", "content", "status"],
                            },
                        }
                    },
                    "required": ["todos"],
                },
            ),
            ToolDefinition(
                name="todo_read",
                description="Read the current session task checklist and completion counts.",
                input_schema={"type": "object", "properties": {}},
            ),
        ]

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        if name == "todo_read":
            return self._snapshot()
        if name == "todo_write":
            raw_todos = args.get("todos")
            if not isinstance(raw_todos, list):
                return {"error": "'todos' must be a list of task objects."}
            parsed: list[TodoItem] = []
            seen_ids: set[str] = set()
            for idx, entry in enumerate(raw_todos[:100]):
                if not isinstance(entry, dict):
                    return {"error": f"Todo item #{idx + 1} must be an object."}
                tid = sanitize_terminal_text(str(entry.get("id") or f"task-{idx + 1}")).strip()
                content = sanitize_terminal_text(str(entry.get("content") or "")).strip()
                status = str(entry.get("status") or "pending").strip().lower()
                priority = str(entry.get("priority") or "medium").strip().lower()
                if not content:
                    return {"error": f"Todo item '{tid}' has empty content."}
                if status not in _VALID_STATUSES:
                    return {"error": f"Invalid todo status '{status}' for '{tid}'."}
                if priority not in _VALID_PRIORITIES:
                    priority = "medium"
                if tid in seen_ids:
                    tid = f"{tid}-{idx + 1}"
                seen_ids.add(tid)
                parsed.append(
                    TodoItem(
                        id=tid,
                        content=content[:300],
                        status=status,  # type: ignore[arg-type]
                        priority=priority,  # type: ignore[arg-type]
                    )
                )
            self._items = parsed
            return self._snapshot()
        raise KeyError(f"Unknown Todo tool: {name}")

    def _snapshot(self) -> dict[str, Any]:
        counts = {
            "pending": sum(1 for i in self._items if i.status == "pending"),
            "in_progress": sum(1 for i in self._items if i.status == "in_progress"),
            "completed": sum(1 for i in self._items if i.status == "completed"),
            "cancelled": sum(1 for i in self._items if i.status == "cancelled"),
        }
        return {
            "total": len(self._items),
            "counts": counts,
            "todos": [i.to_dict() for i in self._items],
        }
