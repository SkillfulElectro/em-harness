"""Context window discovery and automatic/manual conversation compaction.

If a model's context window size is unknown, resolve_context_window() returns None so the
TUI or CLI MUST explicitly ask the user instead of silently guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from em_harness.llm.base import LLMProvider, Message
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
    """Lightweight cross-platform token estimator (~4 chars/token + message framing overhead)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_conversation_tokens(system_prompt: str, messages: list[Message]) -> int:
    total = estimate_tokens(system_prompt) + 16
    for msg in messages:
        total += estimate_tokens(msg.content) + 8
        for tc in msg.tool_calls:
            total += estimate_tokens(tc.name) + estimate_tokens(str(tc.arguments)) + 8
    return total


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
    ) -> bool:
        if context_window is None or context_window < 1024:
            return False
        if len(messages) <= self.keep_recent_messages:
            return False
        used = estimate_conversation_tokens(system_prompt, messages)
        return used >= int(context_window * self.threshold_ratio)

    async def compact(
        self,
        *,
        provider: LLMProvider | None,
        system_prompt: str,
        messages: list[Message],
        vault: SecretVault | None = None,
    ) -> tuple[list[Message], CompactionResult]:
        """Summarize older turns into a single compacted recap while keeping recent turns intact."""
        tokens_before = estimate_conversation_tokens(system_prompt, messages)
        if len(messages) <= self.keep_recent_messages:
            return messages, CompactionResult(
                compacted=False,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                messages_compacted=0,
                messages_preserved=len(messages),
                summary_text="",
            )

        older = messages[: -self.keep_recent_messages]
        recent = messages[-self.keep_recent_messages :]

        transcript_lines = [f"{m.role.upper()}: {m.content}" for m in older if m.content.strip()]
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
            ]
            summary_text = "Key earlier points:\n" + "\n".join(excerpt_lines)

        if vault is not None:
            summary_text = vault.redact(summary_text)
        summary_text = sanitize_terminal_text(summary_text)

        compacted_msg = Message(
            role="assistant",
            content=f"[COMPACTED CONTEXT SUMMARY ({len(older)} earlier turns)]\n{summary_text}",
        )
        new_messages = [compacted_msg, *recent]
        tokens_after = estimate_conversation_tokens(system_prompt, new_messages)

        return new_messages, CompactionResult(
            compacted=True,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            messages_compacted=len(older),
            messages_preserved=len(recent),
            summary_text=summary_text,
        )
