"""Context window discovery, accurate chat context tracking, and conversation compaction.

If a model's context window size is unknown, resolve_context_window() returns None so the
TUI or CLI MUST explicitly ask the user instead of silently guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from em_harness.llm.base import LLMProvider, Message, ToolDefinition
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

# Longest-prefix-matched registry of well-known OpenAI, Anthropic, and Gemini models.
KNOWN_MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    # OpenAI models
    "gpt-5": 400_000,
    "gpt-4.1": 1_047_576,
    "gpt-4.1-mini": 1_047_576,
    "gpt-4.1-nano": 1_047_576,
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4-turbo": 128_000,
    "o4-mini": 200_000,
    "o3-mini": 200_000,
    "o3": 200_000,
    "o1": 200_000,
    # Anthropic models
    "claude-opus-4": 200_000,
    "claude-sonnet-4": 200_000,
    "claude-3-7-sonnet": 200_000,
    "claude-3-5-sonnet": 200_000,
    "claude-3-5-haiku": 200_000,
    "claude-3-opus": 200_000,
    # Gemini models
    "gemini-2.5-pro": 1_048_576,
    "gemini-2.5-flash": 1_048_576,
    "gemini-2.0-flash": 1_048_576,
    "gemini-1.5-pro": 2_097_152,
    "gemini-1.5-flash": 1_048_576,
}

COMPACTION_SYSTEM_PROMPT = (
    "You are compacting an AI coding/assistant conversation so it fits cleanly within the "
    "model's context window. Preserve key decisions, file paths, constraints, open tasks, and "
    "user preferences in concise bullet points. Never invent facts or include secrets."
)


@dataclass(slots=True)
class CompactionResult:
    compacted: bool
    tokens_before: int
    tokens_after: int
    messages_compacted: int
    messages_preserved: int
    summary_text: str


def normalize_model_key(model: str) -> str:
    cleaned = model.strip().lower()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    return cleaned


def resolve_context_window(
    model: str,
    *,
    configured_override: int | None = None,
    custom_registry: Mapping[str, int] | None = None,
) -> int | None:
    """Resolve the model's context window in tokens, or return None if unknown.

    Priority:
      1. Explicit per-provider override (configured_override)
      2. Saved user-supplied model context window (custom_registry)
      3. Built-in KNOWN_MODEL_CONTEXT_WINDOWS prefix lookup
      4. None -> caller MUST prompt the user for the context window size
    """
    if configured_override is not None and configured_override >= 1024:
        return int(configured_override)

    norm = normalize_model_key(model)
    if not norm:
        return None

    if custom_registry:
        for key, value in custom_registry.items():
            if normalize_model_key(key) == norm and value >= 1024:
                return int(value)

    # Exact match first
    if norm in KNOWN_MODEL_CONTEXT_WINDOWS:
        return KNOWN_MODEL_CONTEXT_WINDOWS[norm]

    # Longest-prefix match for dated model snapshots (e.g. claude-sonnet-4-20250514)
    for prefix in sorted(KNOWN_MODEL_CONTEXT_WINDOWS.keys(), key=len, reverse=True):
        if norm.startswith(f"{prefix}-") or norm.startswith(f"{prefix}:") or norm.startswith(f"{prefix}@"):
            return KNOWN_MODEL_CONTEXT_WINDOWS[prefix]

    return None


def estimate_tokens(text: str) -> int:
    """Lightweight cross-platform token estimator (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _estimate_tools_tokens(tools: Sequence[ToolDefinition] | None) -> int:
    if not tools:
        return 0
    total = 0
    for tool in tools:
        try:
            schema_str = json.dumps(tool.input_schema, separators=(",", ":"), ensure_ascii=False)
        except Exception:
            schema_str = str(tool.input_schema)
        total += estimate_tokens(tool.name) + estimate_tokens(tool.description) + estimate_tokens(schema_str) + 12
    return total


def _estimate_messages_tokens(messages: Sequence[Message]) -> int:
    total = 0
    for msg in messages:
        total += estimate_tokens(msg.content) + 8
        if msg.tool_name:
            total += estimate_tokens(msg.tool_name) + 4
        if msg.tool_call_id:
            total += estimate_tokens(msg.tool_call_id) + 2
        for tc in msg.tool_calls:
            try:
                args_str = json.dumps(tc.arguments, separators=(",", ":"), ensure_ascii=False)
            except Exception:
                args_str = str(tc.arguments)
            total += estimate_tokens(tc.name) + estimate_tokens(args_str) + 8
    return total


def estimate_conversation_tokens(
    system_prompt: str,
    messages: Sequence[Message],
    *,
    tools: Sequence[ToolDefinition] | None = None,
) -> int:
    """Estimate total tokens sent to the LLM (system prompt + tool schemas + messages)."""
    return estimate_tokens(system_prompt) + 16 + _estimate_tools_tokens(tools) + _estimate_messages_tokens(messages)


def compute_chat_context_tokens(
    system_prompt: str,
    messages: Sequence[Message],
    *,
    tools: Sequence[ToolDefinition] | None = None,
    extra_output_tokens: int = 0,
) -> tuple[int, bool]:
    """Compute whole-chat context occupancy accurately using server usage when available.

    Walks ``messages`` from newest to oldest to find the most recent turn with authoritative
    provider-reported usage (``estimated == False`` and ``prompt_tokens > 0`` or
    ``total_tokens > 0``). That anchor represents the exact context window footprint of the
    full conversation sent to the LLM through that turn (including system prompt and tool
    schemas), to which any subsequent unmeasured messages and live streaming output tokens
    are added.

    Returns ``(used_tokens, is_estimated)``.
    """
    extra = max(0, int(extra_output_tokens))
    anchor_idx = -1
    anchor_ctx = 0

    for idx in range(len(messages) - 1, -1, -1):
        stats = messages[idx].stats
        if not stats or bool(stats.get("estimated", True)):
            continue
        prompt_tok = int(stats.get("prompt_tokens", 0) or 0)
        output_tok = int(stats.get("output_tokens", 0) or 0)
        total_tok = int(stats.get("total_tokens", 0) or 0)
        if prompt_tok > 0:
            anchor_idx = idx
            anchor_ctx = prompt_tok + output_tok
            break
        if total_tok > 0:
            anchor_idx = idx
            anchor_ctx = total_tok
            break

    if anchor_idx >= 0:
        trailing = messages[anchor_idx + 1 :]
        trailing_tok = _estimate_messages_tokens(trailing)
        used = max(0, anchor_ctx + trailing_tok + extra)
        is_estimated = bool(trailing) or extra > 0
        return used, is_estimated

    used = max(0, estimate_conversation_tokens(system_prompt, messages, tools=tools) + extra)
    return used, True


def format_chat_context_usage(
    used_tokens: int,
    context_window: int | None,
    *,
    estimated: bool = False,
) -> str:
    """Format whole-chat context occupancy in ``used/total`` format for the model header bar."""
    used = max(0, int(used_tokens))
    prefix = "~" if estimated else ""
    if context_window is not None and context_window > 0:
        pct = min(100, int((used / context_window) * 100))
        return f"{prefix}{used:,}/{context_window:,} ({pct}%)"
    return f"{prefix}{used:,}/unknown"


def build_message_stats(
    *,
    role: str,
    content: str = "",
    thinking: str = "",
    tool_call_chars: int = 0,
    usage: Mapping[str, int] | None = None,
    elapsed_seconds: float | None = None,
    context_used: int = 0,
    context_window: int | None = None,
) -> dict[str, Any]:
    """Build structured per-message telemetry (tk/s, prompt/output tokens, context anchor)."""
    usage_map = usage or {}
    ctx_used = max(0, int(context_used))

    if role == "user":
        msg_tokens = estimate_tokens(content)
        total_tokens = max(ctx_used, msg_tokens)
        return {
            "role": "user",
            "message_tokens": msg_tokens,
            "context_used": ctx_used,
            "context_window": context_window,
            "total_tokens": total_tokens,
            "estimated": True,
        }

    reported_prompt = int(usage_map.get("prompt_tokens", 0) or 0)
    reported_completion = int(usage_map.get("completion_tokens", 0) or 0)
    reported_reasoning = int(usage_map.get("reasoning_tokens", 0) or 0)
    reported_total = int(usage_map.get("total_tokens", 0) or 0)

    est_output = estimate_tokens(content) + estimate_tokens(thinking)
    if tool_call_chars > 0:
        est_output += max(1, (tool_call_chars + 3) // 4)

    has_server_usage = any(
        val > 0 for val in (reported_prompt, reported_completion, reported_total)
    )
    output_tokens = reported_completion if reported_completion > 0 else est_output
    if reported_prompt > 0:
        prompt_tokens = reported_prompt
        # Trust authoritative server-reported context footprint directly
        effective_ctx = reported_prompt + output_tokens
    else:
        prompt_tokens = max(0, ctx_used - output_tokens)
        effective_ctx = ctx_used

    if reported_total > 0:
        total_tokens = reported_total
    elif prompt_tokens > 0 or output_tokens > 0:
        total_tokens = prompt_tokens + output_tokens
    else:
        total_tokens = effective_ctx

    elapsed = max(0.0, float(elapsed_seconds)) if elapsed_seconds is not None else 0.0
    tps = round(output_tokens / max(elapsed, 0.01), 1) if (output_tokens > 0 and elapsed > 0.0) else 0.0

    stats: dict[str, Any] = {
        "role": "assistant",
        "tokens_per_second": tps,
        "output_tokens": output_tokens,
        "prompt_tokens": prompt_tokens,
        "total_tokens": total_tokens,
        "context_used": effective_ctx,
        "context_window": context_window,
        "elapsed_seconds": round(elapsed, 2),
        "estimated": not has_server_usage,
    }
    if reported_reasoning > 0:
        stats["reasoning_tokens"] = reported_reasoning
    return stats


def format_message_stats(stats: Mapping[str, Any] | None, *, live: bool = False) -> str:
    """Format per-message telemetry cleanly for display beneath each message.

    Whole-chat context is rendered in the dedicated model/context header bar rather than
    repeated underneath every message.
    """
    if not stats:
        return ""

    role = str(stats.get("role", "assistant"))
    estimated = bool(stats.get("estimated", False))
    prefix = "~" if estimated else ""

    if role == "user":
        msg_tokens = int(stats.get("message_tokens", 0) or 0)
        return f"Msg: ~{msg_tokens:,} tok"

    tps = float(stats.get("tokens_per_second", 0.0) or 0.0)
    live_suffix = " live" if live else ""
    tps_part = f"{prefix}{tps:.1f} tk/s{live_suffix}" if tps > 0.0 else f"— tk/s{live_suffix}"

    prompt_tokens = int(stats.get("prompt_tokens", 0) or 0)
    output_tokens = int(stats.get("output_tokens", 0) or 0)
    total_tokens = int(stats.get("total_tokens", prompt_tokens + output_tokens) or 0)
    if not live and prompt_tokens > 0 and output_tokens > 0:
        total_part = f"Total: {prefix}{total_tokens:,} tok (in {prompt_tokens:,} / out {output_tokens:,})"
    elif live and output_tokens > 0:
        total_part = f"Out: ~{output_tokens:,} tok"
    else:
        total_part = f"Total: {prefix}{total_tokens:,} tok"

    parts = [tps_part, total_part]
    reasoning_tokens = int(stats.get("reasoning_tokens", 0) or 0)
    if reasoning_tokens > 0:
        parts.append(f"Reason: {reasoning_tokens:,} tok")
    return " · ".join(parts)


class ContextCompactor:
    """Compacts older conversation turns when context usage approaches the model limit."""

    def __init__(
        self,
        *,
        threshold_ratio: float = 0.80,
        keep_recent_messages: int = 4,
    ) -> None:
        self.threshold_ratio = max(0.5, min(0.95, threshold_ratio))
        self.keep_recent_messages = max(1, keep_recent_messages)

    def needs_compaction(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        context_window: int | None,
        tools: Sequence[ToolDefinition] | None = None,
    ) -> bool:
        if context_window is None or context_window < 1024:
            return False
        if len(messages) <= self.keep_recent_messages:
            return False
        used, _ = compute_chat_context_tokens(system_prompt, messages, tools=tools)
        return used >= int(context_window * self.threshold_ratio)

    async def compact(
        self,
        *,
        provider: LLMProvider | None,
        system_prompt: str,
        messages: list[Message],
        vault: SecretVault | None = None,
        force: bool = False,
        tools: Sequence[ToolDefinition] | None = None,
        on_progress: Callable[[str, str], None] | None = None,
    ) -> tuple[list[Message], CompactionResult]:
        """Summarize older turns into a single compacted recap while keeping recent turns intact.

        When ``force=True`` (used by the manual Compact button and ``/compact``), the minimum
        message-count guard (``keep_recent_messages``) is removed so any non-empty conversation
        can be compacted immediately.
        """
        def _emit(phase: str, detail: str) -> None:
            if on_progress is not None:
                try:
                    on_progress(phase, detail)
                except Exception:
                    pass

        tokens_before, _ = compute_chat_context_tokens(system_prompt, messages, tools=tools)
        _emit("analyzing", f"Scanning {len(messages)} message(s) ({tokens_before:,} tokens)...")
        if not messages or (not force and len(messages) <= self.keep_recent_messages):
            return messages, CompactionResult(
                compacted=False,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                messages_compacted=0,
                messages_preserved=len(messages),
                summary_text="",
            )

        if len(messages) > self.keep_recent_messages:
            split_idx = len(messages) - self.keep_recent_messages
            # Never split a tool-result sequence away from its preceding assistant tool_calls turn
            while split_idx > 0 and messages[split_idx].role == "tool":
                split_idx -= 1
            if split_idx == 0:
                split_idx = len(messages) - self.keep_recent_messages
                while split_idx < len(messages) and messages[split_idx].role == "tool":
                    split_idx += 1
            older = messages[:split_idx]
            recent = messages[split_idx:]
        else:
            older = list(messages)
            recent = []

        _emit(
            "summarizing",
            f"Summarizing {len(older)} earlier turn(s) (keeping {len(recent)} recent)...",
        )
        transcript_lines: list[str] = []
        for m in older:
            if m.content.strip():
                transcript_lines.append(f"{m.role.upper()}: {m.content}")
            elif m.tool_calls:
                names = ", ".join(tc.name for tc in m.tool_calls)
                transcript_lines.append(f"{m.role.upper()}: [tool calls: {names}]")

        raw_transcript = "\n".join(transcript_lines)
        if vault is not None:
            raw_transcript = vault.redact(raw_transcript)

        summary_text = ""
        if provider is not None:
            try:
                response = await provider.complete(
                    system_prompt=COMPACTION_SYSTEM_PROMPT,
                    messages=[
                        Message(
                            role="user",
                            content=f"Summarize the following earlier conversation turns concisely:\n\n{raw_transcript}",
                        )
                    ],
                    tools=None,
                )
                summary_text = response.content.strip()
            except Exception:
                summary_text = ""

        if not summary_text:
            # Deterministic local extractive fallback if the provider call fails or is unavailable
            excerpt_lines = [
                f"- {line[:160]}" for line in transcript_lines[:6]
            ] or ["- Compacted earlier conversation turns."]
            summary_text = "Key earlier points:\n" + "\n".join(excerpt_lines)

        _emit("applying", "Rebuilding compacted context and recalculating token usage...")
        if vault is not None:
            summary_text = vault.redact(summary_text)
        summary_text = sanitize_terminal_text(summary_text)

        compacted_msg = Message(
            role="assistant",
            content=f"[COMPACTED CONTEXT SUMMARY ({len(older)} earlier turns)]\n{summary_text}",
        )
        # Clear stale pre-compaction server usage stats on preserved messages so the chat
        # context counter recalculates accurately from the newly compacted transcript.
        cleaned_recent: list[Message] = []
        for m in recent:
            cleaned_recent.append(
                Message(
                    role=m.role,
                    content=m.content,
                    thinking=m.thinking,
                    tool_calls=list(m.tool_calls),
                    tool_call_id=m.tool_call_id,
                    tool_name=m.tool_name,
                    stats={},
                )
            )
        new_messages = [compacted_msg, *cleaned_recent]
        tokens_after = estimate_conversation_tokens(system_prompt, new_messages, tools=tools)
        return new_messages, CompactionResult(
            compacted=True,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            messages_compacted=len(older),
            messages_preserved=len(cleaned_recent),
            summary_text=summary_text,
        )
