"""Regression & feature tests for EM Harness v0.2.2.

Covers:
  1. SUPPORTED_ATTACHMENT_EXTENSIONS export & AttachFileModal file discovery (no ImportError).
  2. Opening previous chat sessions containing tool messages (msg.tool_name, no AttributeError).
  3. Easy workspace directory selection (discover_workspace_options, list_directory_suggestions,
     WorkspacePickerModal, SettingsModal quick-select/browse, and /workspace slash command).
  4. Built-in document tools addable to existing agents (agent/base/custom) and selectable when
     creating new custom agents.
  5. Unbounded shell execution without timeouts while preserving Stop cancellation & legacy config loading.
  6. Release version v0.2.2 consistency.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

import pytest
from textual.widgets import Button, Input, Select, Switch

from em_harness import __version__
from em_harness.attachments import (
    IMAGE_EXTENSIONS,
    OFFICE_EXTENSIONS,
    SUPPORTED_ATTACHMENT_EXTENSIONS,
    TEXT_EXTENSIONS,
    classify_attachment,
    is_supported_attachment_path,
)
from em_harness.config import HarnessSettings
from em_harness.llm.base import Message, ToolCall
from em_harness.modes.manager import ModeManager
from em_harness.security.secrets import SecretVault
from em_harness.tools.documents import ALL_DOCUMENT_TOOLS
from em_harness.tools.shell import SHELL_TOOL_DEFINITION, run_shell_tool
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import (
    AttachFileModal,
    ModePickerModal,
    SettingsModal,
    WorkspacePickerModal,
    discover_workspace_options,
    list_directory_suggestions,
)
from em_harness.versioning.git_store import DulwichConfigStore


def test_release_version_bumped_to_v022() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assert __version__ == "0.4.4"
    assert 'version = "0.4.4"' in (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert "### v0.2.2 Highlights" in readme
    assert "v0.2.2" in readme


def test_supported_attachment_extensions_and_attach_modal_discovery(tmp_path: Path) -> None:
    expected = set(IMAGE_EXTENSIONS) | set(TEXT_EXTENSIONS) | set(OFFICE_EXTENSIONS)
    assert set(SUPPORTED_ATTACHMENT_EXTENSIONS) == expected

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "notes.md").write_text("# Notes\n", encoding="utf-8")
    (ws / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (ws / ".env.example").write_text("KEY=value\n", encoding="utf-8")
    (ws / "binary.exe").write_bytes(b"MZ")

    assert is_supported_attachment_path(ws / "notes.md") is True
    assert is_supported_attachment_path(ws / ".env.example") is True
    assert is_supported_attachment_path(ws / "binary.exe") is False
    assert classify_attachment(ws / ".env.example") == ("text/plain", "text")

    modal = AttachFileModal(ws)
    assert "notes.md" in modal._candidate_files
    assert "diagram.png" in modal._candidate_files
    assert ".env.example" in modal._candidate_files
    assert "binary.exe" not in modal._candidate_files


@pytest.mark.asyncio
async def test_open_previous_chat_with_tool_messages_succeeds(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    sid = app.history_store.create_session(mode="agent").session_id
    app.history_store.append_message(
        sid,
        Message(id="u1", role="user", content="Run workspace check"),
        mode="agent",
    )
    app.history_store.append_message(
        sid,
        Message(
            id="t1",
            role="tool",
            tool_call_id="tc_1",
            tool_name="shell",
            content='{"exit_code": 0, "stdout": "ok"}',
        ),
        mode="agent",
    )
    app.history_store.append_message(
        sid,
        Message(id="a1", role="assistant", content="All checks passed."),
        mode="agent",
    )

    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        app._load_chat_session(sid)
        await pilot.pause()

        assert app.active_session_id == sid
        assert len(app.mode_manager.conversation) == 3
        assert app.mode_manager.conversation[1].tool_name == "shell"


def test_workspace_option_discovery_and_live_directory_suggestions(tmp_path: Path) -> None:
    parent = tmp_path / "projects"
    alpha = parent / "alpha"
    beta = parent / "beta-app"
    sub = alpha / "packages"
    for d in (alpha, beta, sub):
        d.mkdir(parents=True)

    options = discover_workspace_options(alpha)
    paths = [val for _label, val in options]
    assert str(alpha.resolve()) in paths
    assert str(parent.resolve()) in paths
    assert str(beta.resolve()) in paths
    assert str(sub.resolve()) in paths

    # Exact directory lists parent + visible subdirs
    base_dir, entries = list_directory_suggestions(str(parent), alpha)
    assert base_dir == parent.resolve()
    entry_paths = [val for _lbl, val in entries]
    assert str(alpha.resolve()) in entry_paths
    assert str(beta.resolve()) in entry_paths

    # Partial prefix filters available matching subdirectories
    prefix_base, filtered = list_directory_suggestions(str(parent / "be"), alpha)
    assert prefix_base == parent.resolve()
    assert [val for _lbl, val in filtered] == [str(beta.resolve())]


@pytest.mark.asyncio
async def test_tui_workspace_picker_settings_and_slash_command(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    ws1 = tmp_path / "ws_one"
    ws2 = tmp_path / "ws_two"
    ws1.mkdir()
    ws2.mkdir()

    app = EMHarnessApp(workspace=ws1, harness_home=harness_home)
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()

        # 1. Open WorkspacePickerModal directly via top-bar button
        await pilot.click("#btn-workspace")
        await pilot.pause()
        assert isinstance(app.screen, WorkspacePickerModal)
        dlg_region = app.screen.query_one("#ws-dialog").region
        btn_region = app.screen.query_one("#btn-ws-select", Button).region
        assert btn_region.bottom <= dlg_region.bottom
        app.screen.query_one("#ws-path-input", Input).value = str(ws2)
        await pilot.click("#btn-ws-select")
        await pilot.pause()
        assert app.workspace == ws2.resolve()
        assert app.mode_manager.workspace == ws2.resolve()

        # 2. Switch back via /workspace <path>
        await app._handle_slash_command(f"/workspace {ws1}")
        await pilot.pause()
        assert app.workspace == ws1.resolve()

        # 3. SettingsModal exposes quick workspace selector + Browse button and NO shell timeout input
        await pilot.click("#btn-settings")
        await pilot.pause()
        assert isinstance(app.screen, SettingsModal)
        assert len(app.screen.query("#set-shell-timeout")) == 0
        assert app.screen.query_one("#btn-browse-workspace", Button) is not None
        quick = app.screen.query_one("#set-workspace-quick", Select)
        assert quick is not None
        await pilot.click("#cancel")
        await pilot.pause()


@pytest.mark.asyncio
async def test_doc_tools_can_be_added_to_agent_and_new_custom_modes(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "brief.txt").write_text("Quarterly summary text.", encoding="utf-8")

    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    store = DulwichConfigStore(harness_home)
    manager = ModeManager(
        harness_home=harness_home, workspace=workspace, vault=vault, git_store=store
    )

    # 1. Agent mode inventory exposes built-in doc tools (OFF by default) and allows enabling them
    agent_inv = manager.get_mode_inventory("agent")
    agent_doc_entries = {t: on for t, src, on in agent_inv.tools if src == "built-in doc"}
    assert "inspect_document" in agent_doc_entries
    assert "create_docx" in agent_doc_entries
    assert agent_doc_entries["inspect_document"] is False

    manager.update_mode_config("agent", enabled_builtin_tools=["inspect_document", "create_docx"])
    await manager.switch_mode("agent", user_approved=True)
    agent_tool_names = {td.name for td in manager.get_available_tools()}
    assert "inspect_document" in agent_tool_names
    assert "create_docx" in agent_tool_names
    assert "shell" in agent_tool_names

    # Executing an enabled doc tool inside agent mode succeeds
    inspect_res = await manager.execute_tool_call_async(
        ToolCall(id="tc_doc1", name="inspect_document", arguments={"path": "brief.txt"})
    )
    assert inspect_res["path"] == "brief.txt"

    # 2. Creating a new custom agent with doc tools enabled works and executes doc tools
    created = manager.create_mode(
        "doc-coder",
        description="Coding agent with document tools",
        system_prompt="You build software and generate reports.",
        enabled_builtin_tools=sorted(ALL_DOCUMENT_TOOLS),
    )
    assert "doc:inspect" in created.metadata.allowed_capabilities
    assert "doc:author" in created.metadata.allowed_capabilities
    await manager.switch_mode("doc-coder", user_approved=True)
    custom_tools = {td.name for td in manager.get_available_tools()}
    assert ALL_DOCUMENT_TOOLS.issubset(custom_tools)

    custom_res = await manager.execute_tool_call_async(
        ToolCall(id="tc_doc2", name="inspect_document", arguments={"path": "brief.txt"})
    )
    assert custom_res["path"] == "brief.txt"


@pytest.mark.asyncio
async def test_tui_modes_modal_create_and_bulk_enable_doc_tools(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    async with app.run_test(size=(145, 44)) as pilot:
        await pilot.pause()
        await pilot.click("#btn-modes")
        await pilot.pause()
        assert isinstance(app.screen, ModePickerModal)

        # 1. Create a new custom agent with the built-in documents switch toggled ON
        await pilot.click("#btn-create-mode")
        await pilot.pause()
        app.screen.query_one("#create-mode-name", Input).value = "report-agent"
        app.screen.query_one("#create-mode-desc", Input).value = "Agent with doc tools"
        sw = app.screen.query_one("#create-tool-documents", Switch)
        sw.scroll_visible(animate=False)
        sw.value = True
        await pilot.click("#btn-confirm-create")
        await pilot.pause()

        loaded = app.mode_manager.load_mode("report-agent")
        assert ALL_DOCUMENT_TOOLS.issubset(set(loaded.metadata.enabled_builtin_tools))

        # 2. Switch editor to built-in 'agent' mode and bulk-enable all doc tools in one click
        await pilot.click("#select-mode--agent")
        await pilot.pause()
        app.screen.query_one("#btn-enable-all-doc-tools", Button).scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click("#btn-enable-all-doc-tools")
        await pilot.pause()
        await pilot.click("#btn-save-mode")
        await pilot.pause()

        agent_bundle = app.mode_manager.load_mode("agent")
        assert ALL_DOCUMENT_TOOLS.issubset(set(agent_bundle.metadata.enabled_builtin_tools))
        assert "shell" not in agent_bundle.metadata.disabled_tools

        await pilot.click("#close")
        await pilot.pause()


@pytest.mark.asyncio
async def test_shell_tool_has_no_timeout_and_legacy_settings_still_validate(tmp_path: Path) -> None:
    # Tool schema has no timeout_seconds field
    assert "timeout_seconds" not in SHELL_TOOL_DEFINITION.input_schema["properties"]

    # Legacy settings.json containing shell_timeout_seconds still parses cleanly
    legacy = HarnessSettings.model_validate({"shell_timeout_seconds": 30.0})
    assert legacy.shell_timeout_seconds == 30.0
    fresh = HarnessSettings()
    assert fresh.shell_timeout_seconds is None

    # Running a command longer than a tiny legacy timeout_seconds value does NOT time out
    ws = tmp_path / "ws"
    ws.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    py = f'"{sys.executable}"'
    res = await run_shell_tool(
        workspace=ws,
        arguments={
            "command": f"{py} -c \"import time; time.sleep(0.25); print('finished')\"",
            "timeout_seconds": 0.05,
        },
        vault=vault,
        default_timeout=0.05,
    )
    assert res["exit_code"] == 0
    assert res["timed_out"] is False
    assert "finished" in res["stdout"]

    # Cancellation via Stop still terminates long-running commands cleanly
    task = asyncio.create_task(
        run_shell_tool(
            workspace=ws,
            arguments={"command": f"{py} -c \"import time; time.sleep(30)\""},
            vault=vault,
        )
    )
    await asyncio.sleep(0.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
