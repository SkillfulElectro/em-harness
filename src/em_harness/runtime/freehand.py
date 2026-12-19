"""Microsoft FreeHand ideology runtime primitives: per-turn resource meter & model-owned context management.

Embodies FreeHand's Bitter-Lesson harness philosophy ("give the model a shell, its own memory,
and a meter, and let it decide everything else"):
  1. `TurnMeter`: tracks turn number, estimated context occupancy, input/output/cached tokens,
     and elapsed wall time, rendering a compact single-line telemetry footer after each round.
  2. `context_manage`: gives the model direct runtime agency to inspect, prune, shorten, or
     reorganize its own conversation history rather than relying exclusively on fixed-threshold
     auto-compaction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

from em_harness.llm.base import Message, ToolDefinition
from em_harness.llm.conversation import new_message_id

CONTEXT_MANAGE_TOOL_DEFINITION = ToolDefinition(
    name="context_manage",
    description=(
        "Inspect, prune, shorten, or reorganize your own active conversation context at runtime "
        "(FreeHand model-managed context). Actions: 'inspect' (list message indices and token estimates), "
        "'replace_range' (replace messages [start_index..end_index] with a concise replacement_summary), "
        "'drop_tool_outputs' (compact bulky older tool outputs while keeping recent ones intact)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["inspect", "replace_range", "drop_tool_outputs"],
                "description": "Context management action to execute",
            },
            "start_index": {
                "type": "integer",
                "description": "0-based start message index (inclusive) for 'replace_range'",
            },
            "end_index": {
                "type": "integer",
                "description": "0-based end message index (inclusive) for 'replace_range'",
            },
            "replacement_summary": {
                "type": "string",
                "description": "Concise summary replacing the pruned range for 'replace_range'",
            },
            "keep_recent": {
                "type": "integer",
                "description": "Number of most recent messages to preserve untouched for 'drop_tool_outputs' (default 4)",
            },
        },
        "required": ["action"],
    },
)


def estimate_message_tokens(msg: Message) -> int:
    """Fast deterministic token estimate (~4 chars/token) for context meter calculations."""
    chars = len(msg.content or "") + len(msg.thinking or "")
    for tc in msg.tool_calls:
        chars += len(tc.name) + len(str(tc.arguments))
    return max(4, int(round(chars / 4.0)))


def estimate_conversation_tokens(messages: list[Message]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def _fmt_k(n: int) -> str:
    if n >= 1000:
        return f"{n / 1000.0:.1f}K"
    return str(n)


@dataclass(slots=True)
class TurnMeter:
    """FreeHand-style per-turn telemetry meter (context size, tokens, cache share, elapsed time)."""

    context_window_tokens: int = 128_000
    started_at: float = field(default_factory=time.monotonic)
    turns: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_tokens: int = 0
    last_context_tokens: int = 0
    last_context_pct: float = 0.0

    def record_round(
        self,
        *,
        conversation: list[Message],
        usage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.turns += 1
        u = usage or {}
        in_tok = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        out_tok = int(u.get("output_tokens") or u.get("completion_tokens") or 0)
        cached_tok = int(
            u.get("cached_tokens")
            or u.get("cache_read_input_tokens")
            or u.get("prompt_tokens_cached")
            or 0
        )
        self.total_input_tokens += max(0, in_tok)
        self.total_output_tokens += max(0, out_tok)
        self.total_cached_tokens += max(0, cached_tok)

        est_ctx = estimate_conversation_tokens(conversation)
        ctx_tokens = max(est_ctx, in_tok)
        self.last_context_tokens = ctx_tokens
        win = max(1024, int(self.context_window_tokens))
        self.last_context_pct = round(min(100.0, (ctx_tokens / win) * 100.0), 1)
        elapsed = round(max(0.0, time.monotonic() - self.started_at), 1)
        cache_pct = (
            round((self.total_cached_tokens / max(1, self.total_input_tokens)) * 100.0, 1)
            if self.total_input_tokens > 0
            else 0.0
        )
        return {
            "turn": self.turns,
            "context_tokens": ctx_tokens,
            "context_window": win,
            "context_pct": self.last_context_pct,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "cache_hit_pct": cache_pct,
            "elapsed_seconds": elapsed,
            "line": self.format_line(elapsed=elapsed, cache_pct=cache_pct),
            "bar": self.format_bar(),
        }

    def format_bar(self, width: int = 12) -> str:
        filled = max(0, min(width, int(round((self.last_context_pct / 100.0) * width))))
        return "━" * filled + "─" * (width - filled) + f" {int(round(self.last_context_pct)):>3}%"

    def format_line(self, *, elapsed: float | None = None, cache_pct: float | None = None) -> str:
        el = round(max(0.0, time.monotonic() - self.started_at), 1) if elapsed is None else elapsed
        cp = (
            round((self.total_cached_tokens / max(1, self.total_input_tokens)) * 100.0, 1)
            if cache_pct is None and self.total_input_tokens > 0
            else (cache_pct or 0.0)
        )
        return (
            f"[meter | turn {self.turns} | "
            f"ctx {_fmt_k(self.last_context_tokens)}/{_fmt_k(self.context_window_tokens)} ({self.last_context_pct:.1f}%) | "
            f"tok in={_fmt_k(self.total_input_tokens)} ({cp:.0f}% cached) out={_fmt_k(self.total_output_tokens)} | "
            f"elapsed {el:.1f}s]"
        )


def execute_context_manage(
    conversation: list[Message],
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Execute model-owned context inspection or pruning directly on `conversation`."""
    action = str(arguments.get("action") or "inspect").strip().lower()
    before_tokens = estimate_conversation_tokens(conversation)
    before_count = len(conversation)

    if action == "inspect":
        items = [
            {
                "index": idx,
                "role": msg.role,
                "tool_name": msg.tool_name or "",
                "est_tokens": estimate_message_tokens(msg),
                "preview": (msg.content or "").replace("\n", " ")[:120],
            }
            for idx, msg in enumerate(conversation)
        ]
        return {
            "success": True,
            "action": "inspect",
            "message_count": before_count,
            "estimated_tokens": before_tokens,
            "messages": items,
        }

    if action == "replace_range":
        if "start_index" not in arguments or "end_index" not in arguments:
            return {
                "success": False,
                "error": "'start_index' and 'end_index' are required for action='replace_range'.",
            }
        start = int(arguments["start_index"])
        end = int(arguments["end_index"])
        summary = str(arguments.get("replacement_summary") or "").strip()
        if not summary:
            return {
                "success": False,
                "error": "'replacement_summary' cannot be empty for action='replace_range'.",
            }
        if start < 0 or end < start or end >= len(conversation):
            return {
                "success": False,
                "error": f"Invalid range [{start}..{end}] for conversation of length {len(conversation)}.",
            }
        replacement = Message(
            role="user",
            content=f"[MODEL-EDITED CONTEXT SUMMARY ({start}..{end})]\n{summary}",
            id=new_message_id(),
        )
        conversation[start : end + 1] = [replacement]
        after_tokens = estimate_conversation_tokens(conversation)
        saved_pct = round(((before_tokens - after_tokens) / max(1, before_tokens)) * 100.0, 1)
        return {
            "success": True,
            "action": "replace_range",
            "messages_before": before_count,
            "messages_after": len(conversation),
            "tokens_before": before_tokens,
            "tokens_after": after_tokens,
            "saved_pct": saved_pct,
        }

    if action == "drop_tool_outputs":
        keep_recent = max(1, int(arguments.get("keep_recent") or 4))
        cutoff = max(0, len(conversation) - keep_recent)
        compacted = 0
        for idx in range(cutoff):
            msg = conversation[idx]
            if msg.role == "tool" and len(msg.content) > 240:
                tname = msg.tool_name or "tool"
                msg.content = f"[pruned {tname} output ({len(msg.content)} chars) by model]"
                compacted += 1
        after_tokens = estimate_conversation_tokens(conversation)
        saved_pct = round(((before_tokens - after_tokens) / max(1, before_tokens)) * 100.0, 1)
        return {
            "success": True,
            "action": "drop_tool_outputs",
            "compacted_tool_messages": compacted,
            "tokens_before": before_tokens,
            "tokens_after": after_tokens,
            "saved_pct": saved_pct,
        }

    return {"success": False, "error": f"Unsupported action '{action}'."}
