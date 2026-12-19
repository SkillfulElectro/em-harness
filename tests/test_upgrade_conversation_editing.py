"""Offline tests for message-level deletion, text-selection editing, persistence, and TUI integration."""

from __future__ import annotations

import asyncio
import copy
from pathlib import Path
from typing import Any

import pytest
from textual.widgets import Button

from em_harness.history.store import ChatHistoryStore
from em_harness.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition
from em_harness.llm.conversation import (
    apply_selection_replacement,
    delete_message_at,
    edit_message_at,
    normalize_tool_sequences,
)
from em_harness.modes.manager import ModeManager
from em_harness.security.secrets import SecretVault
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import ConfirmDeleteMessageModal, EditMessageModal
from em_harness.tui.widgets import AssistantResponseBox, ClipboardTextArea, UserMessageBox
from em_harness.versioning.git_store import DulwichConfigStore


class _CapturingProvider(LLMProvider):
    """Offline mock provider that records every message list sent to it."""

    def __init__(self, reply: str = "Acknowledged.") -> None:
        super().__init__(base_url="http://local", model="mock-edit", api_key="")
        self.reply = reply
        self.seen_requests: list[list[Message]] = []

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        return self.base_url, {}, {}

    def parse_response(self, payload: dict[str, Any]) -> LLMResponse:
        return LLMResponse(content=self.reply)

    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.seen_requests.append([copy.copy(m) for m in messages])
        return LLMResponse(content=self.reply, usage={"prompt_tokens": 20, "completion_tokens": 5})


async def _wait_until(predicate: Any, pilot: Any, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await pilot.pause(0.05)
    raise TimeoutError("Timed out waiting for TUI condition")


def test_delete_message_maintains_tool_call_integrity() -> None:
    msgs = [
        Message(id="m1", role="user", content="Read config"),
        Message(
            id="m2",
            role="assistant",
            content="Reading config...",
            tool_calls=[ToolCall(id="call_a", name="read_file", arguments={"path": "a.txt"})],
        ),
        Message(id="m3", role="tool", content="alpha=1", tool_call_id="call_a", tool_name="read_file"),
        Message(id="m4", role="assistant", content="Config says alpha=1"),
    ]
    # Deleting the assistant tool_call message MUST also remove its linked tool result
    res = delete_message_at(msgs, 1)
    assert res.deleted_indices == [1, 2]
    assert [m.id for m in res.messages] == ["m1", "m4"]
    assert all(m.role != "tool" for m in res.messages)

    # Deleting a tool result message MUST also drop the broken tool_call reference
    res2 = delete_message_at(msgs, 2)
    assert 2 in res2.deleted_indices
    normalized = normalize_tool_sequences(res2.messages)
    assert all(m.role != "tool" for m in normalized)


def test_edit_selected_text_preserves_unselected_portions_and_truncates_downstream() -> None:
    original = "Please analyze revenue for Q1 2024 in North America only."
    start = original.index("Q1 2024")
    end = start + len("Q1 2024")
    updated = apply_selection_replacement(original, "Q4 2025", start, end)
    assert updated == "Please analyze revenue for Q4 2025 in North America only."

    msgs = [
        Message(id="u1", role="user", content=original),
        Message(id="a1", role="assistant", content="Here is Q1 2024 analysis."),
        Message(id="u2", role="user", content="Thanks, follow up on Q1 2024."),
    ]
    res = edit_message_at(
        msgs,
        0,
        "Q4 2025",
        selection_start=start,
        selection_end=end,
        truncate_downstream=True,
    )
    assert res.truncated_downstream_count == 2
    assert len(res.messages) == 1
    assert res.messages[0].content == "Please analyze revenue for Q4 2025 in North America only."
    assert res.messages[0].edited is True
    assert res.messages[0].edited_at is not None


@pytest.mark.asyncio
async def test_deleted_and_edited_messages_affect_future_provider_context_and_persist(
    tmp_path: Path,
) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault.json", use_keyring=False)
    store = DulwichConfigStore(harness_home)
    history = ChatHistoryStore(harness_home)
    manager = ModeManager(
        harness_home=harness_home, workspace=workspace, vault=vault, git_store=store
    )
    provider = _CapturingProvider("Updated response")

    manager.conversation = [
        Message(id="m1", role="user", content="Secret phrase: BANANA_REMOVE_ME"),
        Message(id="m2", role="assistant", content="Noted BANANA_REMOVE_ME."),
        Message(id="m3", role="user", content="Keep target region: EMEA"),
        Message(id="m4", role="assistant", content="Focusing on EMEA."),
    ]
    sid = history.create_session(mode="base").session_id
    history.rewrite_session(sid, manager.conversation, mode="base")

    # 1. Delete turns 0 and 1
    manager.delete_conversation_message(0)
    manager.delete_conversation_message(0)
    history.rewrite_session(sid, manager.conversation, mode="base")

    # 2. Edit selected text ("EMEA" -> "APAC") in remaining user message (index 0)
    target_text = manager.conversation[0].content
    s_idx = target_text.index("EMEA")
    manager.edit_conversation_message(
        0,
        "APAC",
        selection_start=s_idx,
        selection_end=s_idx + 4,
        truncate_downstream=True,
    )
    history.rewrite_session(sid, manager.conversation, mode="base")

    # 3. Reload from disk (simulating restart)
    reloaded = history.load_messages(sid)
    assert len(reloaded) == 1
    assert reloaded[0].content == "Keep target region: APAC"
    assert reloaded[0].edited is True
    assert reloaded[0].edited_at is not None

    # 4. Run next turn with reloaded history and verify what the provider receives
    manager.conversation = reloaded
    manager.conversation.append(Message(id="m5", role="user", content="Summarize target region"))
    await manager.run_agent_turn(provider=provider, stream=False)

    assert len(provider.seen_requests) == 1
    sent_texts = [m.content for m in provider.seen_requests[0]]
    joined = "\n".join(sent_texts)
    assert "BANANA_REMOVE_ME" not in joined
    assert "EMEA" not in joined
    assert "Keep target region: APAC" in joined


@pytest.mark.asyncio
async def test_tui_message_toolbar_delete_and_selection_edit(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    app.settings.model_context_windows[app.settings.llm.model] = 32768
    provider = _CapturingProvider("Hello from mock")
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]

    async with app.run_test(size=(140, 42)) as pilot:
        await pilot.pause()
        sid = app.history_store.create_session(mode="base").session_id
        app.active_session_id = sid
        app.mode_manager.conversation = [
            Message(id="u1", role="user", content="Draft report for Alpha Corp in 2024."),
            Message(id="a1", role="assistant", content="Drafting report for Alpha Corp."),
            Message(id="u2", role="user", content="Temporary side note to delete."),
        ]
        app.history_store.rewrite_session(sid, app.mode_manager.conversation, mode="base")
        app._rebuild_chat_timeline()
        await pilot.pause()

        user_boxes = list(app.query(UserMessageBox))
        asst_boxes = list(app.query(AssistantResponseBox))
        assert len(user_boxes) == 2
        assert len(asst_boxes) == 1

        # Every message box has top toolbar Delete and Edit controls alongside Select Text & Copy Message
        for box in (user_boxes[0], asst_boxes[0]):
            assert box.query_one(".msg-select-btn", Button) is not None
            assert box.query_one(".msg-edit-btn", Button) is not None
            assert box.query_one(".msg-copy-btn", Button) is not None
            assert box.query_one(".msg-delete-btn", Button) is not None

        # 1. Click Delete on the second user message -> ConfirmDeleteMessageModal -> confirm
        del_btn = user_boxes[1].query_one(".msg-delete-btn", Button)
        await pilot.click(del_btn)
        await pilot.pause()
        await _wait_until(
            lambda: isinstance(app.screen, ConfirmDeleteMessageModal)
            and bool(list(app.screen.query("#btn-confirm-delete")))
            and app.screen.query_one("#btn-confirm-delete", Button).region.width > 0,
            pilot,
        )
        await pilot.click("#btn-confirm-delete")
        await _wait_until(lambda: len(app.mode_manager.conversation) == 2, pilot)
        await pilot.pause()

        assert [m.id for m in app.mode_manager.conversation] == ["u1", "a1"]
        reloaded_after_del = app.history_store.load_messages(sid)
        assert len(reloaded_after_del) == 2

        # 2. Edit a selected substring ("Alpha Corp" -> "Beta Labs") on first user message
        u0_box = list(app.query(UserMessageBox))[0]
        raw = u0_box.markdown_text
        sel_start = raw.index("Alpha Corp")
        sel_end = sel_start + len("Alpha Corp")
        u0_box.request_edit(selection_start=sel_start, selection_end=sel_end)
        await pilot.pause()
        await _wait_until(
            lambda: isinstance(app.screen, EditMessageModal)
            and bool(list(app.screen.query("#edit-msg-editor")))
            and bool(list(app.screen.query("#btn-edit-save")))
            and app.screen.query_one("#btn-edit-save", Button).region.width > 0,
            pilot,
        )

        editor = app.screen.query_one("#edit-msg-editor", ClipboardTextArea)
        assert editor.text == "Alpha Corp"
        editor.load_text("Beta Labs")
        await pilot.click("#btn-edit-save")
        await _wait_until(
            lambda: len(app.mode_manager.conversation) == 1
            and "Beta Labs" in app.mode_manager.conversation[0].content,
            pilot,
        )
        await pilot.pause()

        edited_msg = app.mode_manager.conversation[0]
        assert edited_msg.content == "Draft report for Beta Labs in 2024."
        assert edited_msg.edited is True
        # UI card reflects the edited badge
        updated_box = list(app.query(UserMessageBox))[0]
        assert "edited" in str(updated_box.border_title).lower()
        # Persisted on disk
        persisted = app.history_store.load_messages(sid)
        assert len(persisted) == 1
        assert persisted[0].content == "Draft report for Beta Labs in 2024."
        assert persisted[0].edited is True
def test_release_version_bumped_to_v021() -> None:
    from em_harness import __version__

    repo_root = Path(__file__).resolve().parent.parent
    assert __version__ == "0.4.4"
    assert 'version = "0.4.4"' in (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert "### v0.2.1 Highlights" in readme
    assert "v0.3.1" in readme


def test_detached_clipboard_textarea_and_input_tolerate_cleared_component_styles() -> None:
    from em_harness.tui.widgets import ClipboardInput, ClipboardTextArea

    ta = ClipboardTextArea("line 1\nline 2", read_only=True, classes="msg-raw-view")
    inp = ClipboardInput(value="hello")

    # Simulate Textual DOMNode detach clearing _component_styles before a queued
    # screen compositor refresh executes.
    ta._component_styles.clear()
    inp._component_styles.clear()

    assert ta.get_component_styles("text-area--gutter") is not None
    assert ta.render_lines(None) == []
    assert inp.get_component_styles("input--cursor") is not None
