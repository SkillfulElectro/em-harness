"""Verification tests for EM Harness v0.3.6:
  1. Copyable code parts in both user messages and LLM responses (.msg-code-bar / Copy Code).
  2. Mid-loop user messaging during an active agentic loop (#btn-send-queued / Enter while busy).
  3. Clickable/inspectable launched tool items (ToolExecutionBox / ToolActivityBox -> ToolInspectionModal).
  4. Automatic continuation after approved model-requested mode switch (sends tool result back).
  5. Actual workspace selection hides directory list until user types matching folders.
  6. Top Activated / Activate indicators on WorkspacePickerModal + 'Save' button label.
  7. Virtual Workspaces Manager list: create, modify (rename & edit files), export, remove, and attach.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from textual.widgets import Button, Input, ListView, Select, Static

from em_harness import __version__
from em_harness.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition
from em_harness.modes.manager import ModeManager
from em_harness.sandbox.oci_store import OCIImageStore
from em_harness.security.secrets import SecretVault
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import (
    ModeSwitchModal,
    ToolInspectionModal,
    VirtualWorkspaceModifyModal,
    WorkspacePickerModal,
)
from em_harness.tui.widgets import (
    AssistantResponseBox,
    PromptTextArea,
    ToolActivityBox,
    ToolExecutionBox,
    UserMessageBox,
    extract_code_blocks,
    extract_copyable_code_parts,
    extract_inline_code_spans,
)
from em_harness.versioning.git_store import DulwichConfigStore


def test_v036_version_and_code_extraction_helpers() -> None:
    assert __version__ == "0.4.4"
    md = (
        "Here is Python:\n```python\nprint('hello')\n```\n"
        "And shell:\n```bash\nls -la\n```\n"
        "Plus `inline_val`."
    )
    blocks = extract_code_blocks(md)
    assert len(blocks) == 2
    assert blocks[0]["language"] == "python"
    assert blocks[0]["code"] == "print('hello')"
    assert blocks[1]["language"] == "bash"
    assert blocks[1]["code"] == "ls -la"

    inline_only = "Run `pytest -q` and `ruff check`."
    spans = extract_inline_code_spans(inline_only)
    assert spans == ["pytest -q", "ruff check"]
    parts = extract_copyable_code_parts(inline_only)
    assert [p["code"] for p in parts] == ["pytest -q", "ruff check"]


def test_oci_store_virtual_workspace_crud_and_file_editing(tmp_path: Path) -> None:
    home = tmp_path / ".em-harness"
    store = OCIImageStore(home)
    meta, _upper = store.create_empty_ubuntu_workspace(
        session_id="alpha", image_ref="ubuntu:24.04", allow_network=False
    )
    store.write_workspace_file(
        meta.full_ref, session_id="alpha", rel_path="src/app.py", content="print('v1')\n"
    )
    assert store.list_workspace_files(meta.full_ref, session_id="alpha") == ["src/app.py"]
    assert store.read_workspace_file(meta.full_ref, session_id="alpha", rel_path="src/app.py") == "print('v1')\n"

    recs = store.list_virtual_workspace_records()
    alpha_rec = next(r for r in recs if r.workspace_id == "alpha")
    assert alpha_rec.file_count == 1

    store.rename_workspace_upperdir(meta.full_ref, old_session_id="alpha", new_session_id="beta")
    assert store.read_workspace_file(meta.full_ref, session_id="beta", rel_path="src/app.py") == "print('v1')\n"
    assert store.delete_workspace_file(meta.full_ref, session_id="beta", rel_path="src/app.py") is True
    assert store.list_workspace_files(meta.full_ref, session_id="beta") == []


@pytest.mark.asyncio
async def test_user_and_assistant_boxes_have_copyable_code_buttons(tmp_path: Path) -> None:
    ws = tmp_path / "ws_copy"
    ws.mkdir()
    app = EMHarnessApp(workspace=ws, harness_home=tmp_path / ".em-harness")
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        u_box = app._append_user_box("Check this:\n```python\nx = 42\n```")
        a_box = app._append_assistant_box(
            "Use:\n```bash\necho hi\n```\nAnd:\n```python\ny = 7\n```",
            streaming=False,
        )
        await pilot.pause()
        u_btns = list(u_box.query(".msg-code-copy-btn"))
        a_btns = list(a_box.query(".msg-code-copy-btn"))
        assert len(u_btns) == 1
        assert len(a_btns) == 2  # 1 top-right copy button per code block
        assert u_box.code_blocks == ["x = 42"]
        assert a_box.code_blocks == ["echo hi", "y = 7"]


class _SlowToolMidLoopProvider(LLMProvider):
    """Provider that runs a slow tool so the user can send a mid-loop message."""

    def __init__(self, target_file: Path) -> None:
        super().__init__(
            base_url="http://localhost",
            model="gpt-4o",
            api_key="",
            api_delay_min_seconds=0.0,
            api_delay_max_seconds=0.0,
        )
        self.calls: list[list[dict[str, Any]]] = []
        self.target_file = target_file
        self.step1_entered = asyncio.Event()
        self.allow_step1_finish = asyncio.Event()

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        return ("http://localhost/chat", {}, {})

    def parse_response(self, data: dict[str, Any]) -> LLMResponse:
        return LLMResponse(content="done")

    async def complete(
        self,
        *,
        system_prompt: str = "",
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        snapshot = [{"role": m.role, "content": m.content, "tool_name": m.tool_name} for m in messages]
        self.calls.append(snapshot)
        idx = len(self.calls)
        if idx == 1:
            return LLMResponse(
                content="Reading file first.",
                tool_calls=[
                    ToolCall(
                        id="tc_1",
                        name="read_file",
                        arguments={"path": self.target_file.name},
                    )
                ],
            )
        seen_mid_user = any(
            m.role == "user" and "mid-loop steer" in m.content for m in messages
        )
        reply = "Got mid-loop steer!" if seen_mid_user else "Finished without mid-loop message."
        return LLMResponse(content=reply, tool_calls=[])


@pytest.mark.asyncio
async def test_mid_loop_user_message_and_tool_inspection_modal(tmp_path: Path) -> None:
    ws = tmp_path / "ws_mid"
    ws.mkdir()
    sample = ws / "notes.txt"
    sample.write_text("hello world\n", encoding="utf-8")

    provider = _SlowToolMidLoopProvider(sample)
    app = EMHarnessApp(workspace=ws, harness_home=tmp_path / ".em-harness")
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]
    app.settings.llm.stream_enabled = False
    app.settings.approval_policy = "auto_approve"
    await app.mode_manager.switch_mode("agent", user_approved=True)

    orig_exec = app.mode_manager.execute_tool_call_async

    async def _slow_exec(call: ToolCall, **kwargs: Any) -> dict[str, Any]:
        provider.step1_entered.set()
        await provider.allow_step1_finish.wait()
        return await orig_exec(call, **kwargs)

    app.mode_manager.execute_tool_call_async = _slow_exec  # type: ignore[method-assign]

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await app._submit_prompt_text("Inspect notes.txt")
        await asyncio.wait_for(provider.step1_entered.wait(), timeout=5.0)
        await pilot.pause()

        # While agentic loop is busy executing read_file, user sends a mid-loop message!
        assert app._busy is True
        send_q_btn = app.query_one("#btn-send-queued", Button)
        assert send_q_btn.has_class("visible")
        accepted = await app._submit_prompt_text("Also apply this mid-loop steer")
        assert accepted is True

        provider.allow_step1_finish.set()
        for _ in range(80):
            await pilot.pause(0.05)
            if not app._busy and len(provider.calls) >= 2:
                break

        assert len(provider.calls) == 2
        assert any("Got mid-loop steer!" in b.markdown_text for b in app.query(AssistantResponseBox))

        # Launched tool notice is a clickable ToolExecutionBox -> opens ToolInspectionModal
        tool_boxes = list(app.query(ToolExecutionBox))
        assert tool_boxes, "Expected ToolExecutionBox for executed read_file"
        tool_boxes[0].action_inspect_tool()
        for _ in range(40):
            await pilot.pause(0.05)
            if isinstance(app.screen, ToolInspectionModal) and list(app.screen.query("#btn-ti-close")):
                break
        assert isinstance(app.screen, ToolInspectionModal)
        assert "read_file" in str(app.screen.query_one("#ti-title", Static).render())
        assert "notes.txt" in app.screen.query_one("#ti-args-view").text
        close_btn = app.screen.query_one("#btn-ti-close", Button)
        await pilot.click(close_btn)
        await pilot.pause(0.05)
        assert not isinstance(app.screen, ToolInspectionModal)


class _ModeSwitchAutoContinueProvider(LLMProvider):
    """Requests switch to 'agent' on round 1, then immediately acts once tool result returns."""

    def __init__(self) -> None:
        super().__init__(
            base_url="http://localhost",
            model="gpt-4o",
            api_key="",
            api_delay_min_seconds=0.0,
            api_delay_max_seconds=0.0,
        )
        self.calls: list[tuple[list[dict[str, Any]], list[str]]] = []

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        return ("http://localhost/chat", {}, {})

    def parse_response(self, data: dict[str, Any]) -> LLMResponse:
        return LLMResponse(content="done")

    async def complete(
        self,
        *,
        system_prompt: str = "",
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        tool_names = [t.name for t in (tools or [])]
        snap = [{"role": m.role, "content": m.content, "tool_name": m.tool_name} for m in messages]
        self.calls.append((snap, tool_names))
        if len(self.calls) == 1:
            return LLMResponse(
                content="Switching to agent mode to edit files.",
                tool_calls=[
                    ToolCall(
                        id="ms_1",
                        name="request_mode_switch",
                        arguments={"target_mode": "agent", "reason": "Need file editing tools"},
                    )
                ],
            )
        return LLMResponse(
            content="Now working in agent mode!",
            tool_calls=[],
        )


@pytest.mark.asyncio
async def test_mode_switch_tool_result_auto_continues_model(tmp_path: Path) -> None:
    ws = tmp_path / "ws_ms"
    ws.mkdir()
    provider = _ModeSwitchAutoContinueProvider()
    app = EMHarnessApp(workspace=ws, harness_home=tmp_path / ".em-harness")
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]
    app.settings.llm.stream_enabled = False
    assert app.mode_manager.active_mode.metadata.name == "base"

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await app._submit_prompt_text("Please edit my project")
        for _ in range(80):
            await pilot.pause(0.05)
            if isinstance(app.screen, ModeSwitchModal) and list(app.screen.query("#approve")):
                break
        assert isinstance(app.screen, ModeSwitchModal)
        await pilot.click("#approve")

        for _ in range(80):
            await pilot.pause(0.05)
            if not app._busy and len(provider.calls) >= 2:
                break

        assert app.mode_manager.active_mode.metadata.name == "agent"
        assert len(provider.calls) == 2
        second_msgs, second_tools = provider.calls[1]
        assert "write_file" in second_tools
        tool_msgs = [m for m in second_msgs if m["role"] == "tool" and m["tool_name"] == "request_mode_switch"]
        assert tool_msgs and '"approved"' in tool_msgs[-1]["content"]
        assert any("Now working in agent mode!" in b.markdown_text for b in app.query(AssistantResponseBox))


@pytest.mark.asyncio
async def test_workspace_modal_typeahead_activation_save_and_virtual_manager(tmp_path: Path) -> None:
    ws = tmp_path / "ws_host"
    ws.mkdir()
    sub = ws / "subdir_match"
    sub.mkdir()
    home = tmp_path / ".em-harness"
    app = EMHarnessApp(workspace=ws, harness_home=home)

    async with app.run_test(size=(120, 42)) as pilot:
        await pilot.pause()
        await pilot.click("#btn-workspace")
        await pilot.pause()
        assert isinstance(app.screen, WorkspacePickerModal)

        # 1. No static 'Available directories' label, #ws-dir-list hidden until user types, Save button present
        assert not app.screen.query("#ws-browsing-label")
        dir_list = app.screen.query_one("#ws-dir-list", ListView)
        assert not dir_list.has_class("has-suggestions")
        assert str(app.screen.query_one("#btn-ws-select", Button).label) == "Save"

        # Top Activated / Activate indicators reflect host active initially
        assert str(app.screen.query_one("#btn-ws-top-actual-state", Button).label) == "Activated"
        assert str(app.screen.query_one("#btn-ws-top-activate-virtual", Button).label) == "Activate"

        # Typing in #ws-path-input shows matching folders
        path_inp = app.screen.query_one("#ws-path-input", Input)
        path_inp.value = str(ws / "sub")
        for _ in range(20):
            await pilot.pause(0.02)
            if dir_list.has_class("has-suggestions") and len(dir_list.children) >= 1:
                break
        assert dir_list.has_class("has-suggestions")
        assert len(dir_list.children) >= 1

        # 2. Create a named virtual workspace from the modal and attach it
        app.screen.query_one("#ws-create-name", Input).value = "vws-alpha"
        await pilot.click("#btn-ws-create-virtual")
        await pilot.pause()
        assert app.mode_manager.has_virtual_workspace() is True
        assert app.mode_manager._workspace_session_id == "vws-alpha"

        # 3. Re-open modal -> Virtual is Activated on top bar; virtual workspace appears in #ws-vws-list
        await pilot.click("#btn-workspace")
        await pilot.pause()
        assert isinstance(app.screen, WorkspacePickerModal)
        assert str(app.screen.query_one("#btn-ws-top-virtual-state", Button).label) == "Activated"
        assert str(app.screen.query_one("#btn-ws-top-activate-host", Button).label) == "Activate"
        assert app.screen.query("#btn-vws-active--0")
        assert app.screen.query("#btn-vws-modify--0")
        assert app.screen.query("#btn-vws-export--0")
        assert app.screen.query("#btn-vws-remove--0")

        # 4. Modify virtual workspace: edit file inside /workspace
        await pilot.click("#btn-vws-modify--0")
        await pilot.pause()
        assert isinstance(app.screen, VirtualWorkspaceModifyModal)
        app.screen.query_one("#vws-file-path", Input).value = "hello.txt"
        app.screen.query_one("#vws-file-content").load_text("modified content\n")
        await pilot.click("#btn-vws-save-file")
        await pilot.pause()
        await pilot.click("#btn-vws-close")
        await pilot.pause()
        assert isinstance(app.screen, WorkspacePickerModal)

        # 5. Export virtual workspace from list row
        export_tar = tmp_path / "exported_alpha.tar"
        app.screen.query_one("#ws-export-path", Input).value = str(export_tar)
        await pilot.click("#btn-vws-export--0")
        await pilot.pause()
        assert export_tar.is_file()

        # 6. Top Activate button on Host switches back cleanly
        await pilot.click("#btn-workspace")
        await pilot.pause()
        await pilot.click("#btn-ws-top-activate-host")
        await pilot.pause()
        assert app.mode_manager.has_virtual_workspace() is False

        # 7. Attach existing virtual workspace directly from Workspaces button -> Virtual Workspaces List
        await pilot.click("#btn-workspace")
        await pilot.pause()
        await pilot.click("#btn-vws-attach--0")
        await pilot.pause()
        assert app.mode_manager.has_virtual_workspace() is True
        assert app.mode_manager._workspace_session_id == "vws-alpha"

        # 8. Two-step Remove deletes virtual workspace and detaches cleanly back to host
        await pilot.click("#btn-workspace")
        await pilot.pause()
        await pilot.click("#btn-vws-remove--0")
        for _ in range(20):
            await pilot.pause(0.05)
            if not app.screen.query_one("#btn-vws-remove--0", Button).has_class("-active"):
                break
        assert str(app.screen.query_one("#btn-vws-remove--0", Button).label) == "Confirm"
        await pilot.click("#btn-vws-remove--0")
        await pilot.pause()
        assert app.mode_manager.has_virtual_workspace() is False
        await pilot.click("#btn-ws-cancel")
        await pilot.pause()
        assert app.mode_manager.has_virtual_workspace() is False
