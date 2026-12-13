"""Message-level conversation editing, deletion, and tool-sequence integrity."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import secrets
from typing import Sequence

from em_harness.llm.base import FileAttachment, Message, ToolCall


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def new_message_id() -> str:
    """Generate a compact stable identifier for a conversation message."""
    return f"msg_{secrets.token_hex(6)}"


def ensure_message_ids(messages: list[Message]) -> list[Message]:
    """Ensure every message in-place has a unique non-empty ``id``."""
    seen: set[str] = set()
    for msg in messages:
        if not msg.id or msg.id in seen:
            msg.id = new_message_id()
        seen.add(msg.id)
    return messages


def _clone_message(
    msg: Message,
    *,
    content: str | None = None,
    tool_calls: list[ToolCall] | None = None,
    stats: dict | None = None,
    edited: bool | None = None,
    edited_at: str | None = None,
) -> Message:
    return Message(
        role=msg.role,
        content=msg.content if content is None else content,
        thinking=msg.thinking,
        tool_calls=list(msg.tool_calls) if tool_calls is None else list(tool_calls),
        tool_call_id=msg.tool_call_id,
        tool_name=msg.tool_name,
        stats=dict(msg.stats) if stats is None else dict(stats),
        id=msg.id or new_message_id(),
        attachments=[
            FileAttachment(
                id=a.id,
                name=a.name,
                path=a.path,
                media_type=a.media_type,
                category=a.category,
                size_bytes=a.size_bytes,
                extracted_text=a.extracted_text,
                truncated=a.truncated,
                page_count=a.page_count,
                inline_b64=a.inline_b64,
            )
            for a in msg.attachments
        ],
        edited=msg.edited if edited is None else edited,
        edited_at=msg.edited_at if edited_at is None else edited_at,
    )


def normalize_tool_sequences(messages: Sequence[Message]) -> list[Message]:
    """Guarantee valid assistant(tool_calls) <-> tool(tool_call_id) relationships.

    - Removes orphaned ``role="tool"`` entries whose preceding assistant tool call does not exist.
    - Strips dangling ``ToolCall`` entries from assistant messages that have no matching tool result.
    - Drops empty assistant messages left behind if all of their tool calls were stripped and they
      have no text content.
    """
    working = [_clone_message(m) for m in messages]
    cleaned: list[Message] = []
    idx = 0
    total = len(working)
    while idx < total:
        msg = working[idx]
        if msg.role == "tool":
            # Orphaned tool result with no preceding assistant(tool_calls)
            idx += 1
            continue
        if msg.role == "assistant" and msg.tool_calls:
            expected_ids = [tc.id for tc in msg.tool_calls]
            expected_set = set(expected_ids)
            j = idx + 1
            matched_tools: list[Message] = []
            seen_result_ids: set[str] = set()
            while j < total and working[j].role == "tool":
                tmsg = working[j]
                tc_id = tmsg.tool_call_id or ""
                if tc_id in expected_set and tc_id not in seen_result_ids:
                    matched_tools.append(tmsg)
                    seen_result_ids.add(tc_id)
                j += 1
            valid_calls = [tc for tc in msg.tool_calls if tc.id in seen_result_ids]
            if valid_calls:
                msg.tool_calls = valid_calls
                cleaned.append(msg)
                # Preserve original tool-result ordering restricted to valid calls
                valid_id_set = {tc.id for tc in valid_calls}
                for tmsg in matched_tools:
                    if (tmsg.tool_call_id or "") in valid_id_set:
                        cleaned.append(tmsg)
            elif msg.content.strip() or msg.thinking.strip():
                msg.tool_calls = []
                cleaned.append(msg)
            idx = j
            continue
        cleaned.append(msg)
        idx += 1
    return cleaned


def apply_selection_replacement(
    original: str,
    replacement: str,
    start: int,
    end: int,
) -> str:
    """Replace ``original[start:end]`` with ``replacement``, preserving unselected text."""
    if start < 0 or end < start or end > len(original):
        raise ValueError(
            f"Selection range [{start}:{end}] is out of bounds for text of length {len(original)}."
        )
    return original[:start] + replacement + original[end:]


@dataclass(slots=True)
class DeleteMessageResult:
    """Outcome of deleting one message (and any dependent tool entries)."""

    messages: list[Message]
    deleted_indices: list[int]
    deleted_count: int


@dataclass(slots=True)
class EditMessageResult:
    """Outcome of editing a full message or a selected text span."""

    messages: list[Message]
    edited_message: Message
    truncated_downstream_count: int


def find_dependent_delete_indices(messages: Sequence[Message], index: int) -> list[int]:
    """Return sorted indices that must be removed when deleting ``messages[index]``."""
    if index < 0 or index >= len(messages):
        raise IndexError(f"Message index {index} out of range (0..{len(messages) - 1}).")
    target = messages[index]
    to_remove: set[int] = {index}
    if target.role == "assistant" and target.tool_calls:
        call_ids = {tc.id for tc in target.tool_calls}
        j = index + 1
        while j < len(messages) and messages[j].role == "tool":
            if not call_ids or (messages[j].tool_call_id or "") in call_ids:
                to_remove.add(j)
            j += 1
    return sorted(to_remove)


def delete_message_at(
    messages: Sequence[Message],
    index: int,
    *,
    clear_downstream_stats: bool = True,
) -> DeleteMessageResult:
    """Delete ``messages[index]`` while preserving valid tool-call/tool-result invariants.

    - Deleting an assistant message with tool calls also removes its linked tool result entries.
    - Deleting a tool result removes the matching ToolCall from its parent assistant message
      (and removes the parent assistant message if it becomes completely empty).
    - Clears cached server token anchors on remaining messages after the deletion point so
      context occupancy recalculates accurately from the modified history.
    """
    if index < 0 or index >= len(messages):
        raise IndexError(f"Message index {index} out of range.")

    target = messages[index]
    remove_indices = set(find_dependent_delete_indices(messages, index))
    working = [_clone_message(m) for m in messages]

    if target.role == "tool" and target.tool_call_id:
        # Remove the matching ToolCall from the preceding assistant turn so no dangling call remains
        for back in range(index - 1, -1, -1):
            if working[back].role == "tool":
                continue
            if working[back].role == "assistant" and working[back].tool_calls:
                remaining_calls = [
                    tc for tc in working[back].tool_calls if tc.id != target.tool_call_id
                ]
                working[back].tool_calls = remaining_calls
                if not remaining_calls and not working[back].content.strip() and not working[back].thinking.strip():
                    remove_indices.add(back)
            break

    kept: list[Message] = []
    first_removed = min(remove_indices)
    for idx, msg in enumerate(working):
        if idx in remove_indices:
            continue
        if clear_downstream_stats and idx >= first_removed:
            msg.stats = {}
        kept.append(msg)

    normalized = normalize_tool_sequences(kept)
    return DeleteMessageResult(
        messages=normalized,
        deleted_indices=sorted(remove_indices),
        deleted_count=len(messages) - len(normalized),
    )


def edit_message_at(
    messages: Sequence[Message],
    index: int,
    new_text: str,
    *,
    selection_start: int | None = None,
    selection_end: int | None = None,
    truncate_downstream: bool = True,
) -> EditMessageResult:
    """Edit a message in full or by replacing a selected character span ``[start:end]``.

    - Preserves unselected text verbatim when ``selection_start``/``selection_end`` are given.
    - Preserves message identity (``id``), role, and attachments.
    - Marks the message as ``edited=True`` with a UTC ``edited_at`` timestamp.
    - When ``truncate_downstream=True`` (the default for historical context integrity), removes
      stale downstream messages after ``index`` so subsequent model turns are never conditioned
      on responses generated from superseded context.
    """
    if index < 0 or index >= len(messages):
        raise IndexError(f"Message index {index} out of range.")

    orig = messages[index]
    if selection_start is not None or selection_end is not None:
        if selection_start is None or selection_end is None:
            raise ValueError("Both selection_start and selection_end must be provided together.")
        updated_content = apply_selection_replacement(
            orig.content, new_text, selection_start, selection_end
        )
    else:
        updated_content = new_text

    if not updated_content.strip() and not orig.tool_calls and not orig.attachments:
        raise ValueError("Edited message content cannot be empty.")

    edited_msg = _clone_message(
        orig,
        content=updated_content,
        stats={},
        edited=True,
        edited_at=_utc_now_iso(),
    )

    working = [_clone_message(m) for m in messages[:index]]
    working.append(edited_msg)

    truncated_count = 0
    if truncate_downstream:
        # If editing an assistant message that had tool calls, keep nothing downstream because
        # downstream tool calls/responses were generated against the pre-edit state.
        if edited_msg.role == "assistant" and edited_msg.tool_calls:
            edited_msg.tool_calls = []
        truncated_count = max(0, len(messages) - (index + 1))
    else:
        for downstream in messages[index + 1 :]:
            cloned = _clone_message(downstream, stats={})
            working.append(cloned)

    normalized = normalize_tool_sequences(working)
    # Locate the edited message in normalized list by id
    final_edited = edited_msg
    for candidate in normalized:
        if candidate.id == edited_msg.id:
            final_edited = candidate
            break
    return EditMessageResult(
        messages=normalized,
        edited_message=final_edited,
        truncated_downstream_count=truncated_count,
    )
