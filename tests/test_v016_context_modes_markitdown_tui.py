"""Comprehensive tests for EM Harness v0.1.6:
- Accurate whole-chat context counter in used/total format under the model ID header (removed from beneath messages)
- Modes tab: manual create mode, delete button per mode, toggle tools/skills/MCP servers ON/OFF, edit system prompt
- Built-in MarkItDown tool requiring zero MCP servers
- Enhanced TUI layout & release version bumped to v0.1.6
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest
from textual.widgets import Button, Input, Static, Switch, TextArea

from em_harness import __version__
from em_harness.llm.base import LLMProvider, LLMResponse, Message, StreamChunk, ToolCall, ToolDefinition
from em_harness.llm.context import (
    build_message_stats,
    compute_chat_context_tokens,
    format_chat_context_usage,
    format_message_stats,
)
from em_harness.modes.manager import ModeManager
from em_harness.modes.models import MCPServerConfig
from em_harness.security.approval import requires_user_approval
from em_harness.security.paths import PathSecurityError
from em_harness.security.policy import ImmutabilityError
from em_harness.security.secrets import SecretVault
from em_harness.tools.markitdown_tool import run_markitdown_tool
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import ModePickerModal
from em_harness.tui.widgets import AssistantResponseBox, PromptTextArea, UserMessageBox
from em_harness.versioning.git_store import DulwichConfigStore


async def _wait_until(predicate, pilot, *, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("Timed out waiting for TUI condition")
        await pilot.pause(0.02)


class _MultiTurnUsageProvider(LLMProvider):
    """Returns exact server usage on each turn to verify whole-chat context tracking."""

    def __init__(self) -> None:
        super().__init__(base_url="https://mock.local/v1", model="gpt-4o", api_key="sk-test")
        self.calls = 0

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        return self.base_url, {}, {}

    def parse_response(self, data: dict[str, Any]) -> LLMResponse:
        return LLMResponse(content="")

    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        prompt_tok = 400 * self.calls
        completion_tok = 80
        return LLMResponse(
            content=f"Reply number {self.calls}",
            model=self.model,
            usage={
                "prompt_tokens": prompt_tok,
                "completion_tokens": completion_tok,
                "total_tokens": prompt_tok + completion_tok,
            },
        )

    async def stream_complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_chunk=None,
    ) -> LLMResponse:
        resp = await self.complete(system_prompt=system_prompt, messages=messages, tools=tools)
        if on_chunk:
            on_chunk(StreamChunk(kind="content", text=resp.content))
        return resp


def test_release_version_is_0_1_6() -> None:
    assert __version__ == "0.1.11"
    pyproject_text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert 'version = "0.1.11"' in pyproject_text


def test_whole_chat_context_calculation_and_removal_from_message_stats() -> None:
    # 1. Server-reported usage anchors context accurately (never inflated by char/4 overestimate)
    stats = build_message_stats(
        role="assistant",
        content="Short answer",
        usage={"prompt_tokens": 350, "completion_tokens": 50, "total_tokens": 400},
        elapsed_seconds=2.0,
        context_used=999,
        context_window=128_000,
    )
    assert stats["context_used"] == 400
    assert stats["estimated"] is False

    # Context must NOT appear underneath user or assistant messages
    assert "Context:" not in format_message_stats(stats)
    user_stats = build_message_stats(role="user", content="Hi there", context_used=400, context_window=128_000)
    assert "Context:" not in format_message_stats(user_stats)
    assert format_message_stats(user_stats).startswith("Msg: ~")

    # 2. Whole-chat context anchors on server usage and adds trailing messages cleanly
    msgs = [
        Message(role="user", content="Hello"),
        Message(role="assistant", content="Short answer", stats=stats),
    ]
    used, is_est = compute_chat_context_tokens("System prompt", msgs)
    assert used == 400
    assert is_est is False
    assert format_chat_context_usage(used, 128_000, estimated=is_est) == "400/128,000 (0%)"

    # Appending a new user turn adds only the trailing delta on top of server anchor
    msgs.append(Message(role="user", content="A" * 40))
    used2, is_est2 = compute_chat_context_tokens("System prompt", msgs)
    assert used2 > 400
    assert is_est2 is True
    assert format_chat_context_usage(used2, 128_000, estimated=is_est2).startswith(f"~{used2:,}/128,000")

    # Tool definitions are included in pre-response estimates
    sample_tools = [
        ToolDefinition(
            name="markitdown",
            description="Convert documents to Markdown",
            input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
        )
    ]
    no_tools_est, _ = compute_chat_context_tokens("System prompt", [])
    with_tools_est, _ = compute_chat_context_tokens("System prompt", [], tools=sample_tools)
    assert with_tools_est > no_tools_est


@pytest.mark.asyncio
async def test_builtin_markitdown_tool_converts_local_http_and_data_without_mcp(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    vault.set_secret("DOC_SECRET", "super-secret-doc-token")

    # Local HTML file inside workspace
    html_file = workspace / "guide.html"
    html_file.write_text(
        "<html><head><title>Spec</title></head><body><h1>Architecture</h1>"
        "<p>Built-in <strong>MarkItDown</strong> with super-secret-doc-token.</p></body></html>",
        encoding="utf-8",
    )
    local_res = await run_markitdown_tool(
        workspace=workspace,
        arguments={"path": "guide.html"},
        vault=vault,
    )
    assert local_res["source_type"] == "file"
    assert local_res["converter"] == "markitdown"
    assert "Architecture" in local_res["content"]
    assert "super-secret-doc-token" not in local_res["content"]
    assert "[REDACTED_SECRET]" in local_res["content"]

    # file:// URI inside workspace works cleanly
    file_uri_res = await run_markitdown_tool(
        workspace=workspace,
        arguments={"uri": html_file.as_uri()},
        vault=vault,
    )
    assert file_uri_res["source_type"] == "file"
    assert "Architecture" in file_uri_res["content"]

    # Path traversal outside workspace is strictly blocked
    with pytest.raises(PathSecurityError):
        await run_markitdown_tool(
            workspace=workspace,
            arguments={"path": "../outside.txt"},
            vault=vault,
        )

    # HTTP(S) URL conversion via mock transport
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            content=b"<html><body><h2>Remote Doc</h2><p>Zero MCP needed.</p></body></html>",
            request=request,
        )
    )
    http_res = await run_markitdown_tool(
        workspace=workspace,
        arguments={"uri": "https://example.test/doc.html"},
        vault=vault,
        transport=transport,
    )
    assert http_res["source_type"] == "http"
    assert "Remote Doc" in http_res["content"]

    # data: URI conversion
    data_res = await run_markitdown_tool(
        workspace=workspace,
        arguments={"uri": "data:text/html,<h1>Inline</h1><p>Hello</p>"},
        vault=vault,
    )
    assert data_res["source_type"] == "data"
    assert "Inline" in data_res["content"]

    # Approval policy: auto_safe auto-approves, always_review prompts
    assert requires_user_approval("auto_safe", "markitdown", {"path": "guide.html"})[0] is False
    assert requires_user_approval("always_review", "markitdown", {"path": "guide.html"})[0] is True


@pytest.mark.asyncio
async def test_mode_manager_create_delete_toggle_resources_and_prompt(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "notes.html").write_text("<h1>Notes</h1><p>Hello world</p>", encoding="utf-8")

    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    store = DulwichConfigStore(harness_home)
    manager = ModeManager(harness_home=harness_home, workspace=workspace, vault=vault, git_store=store)

    # 1. Agent mode exposes markitdown out of the box (zero MCP servers)
    await manager.switch_mode("agent", user_approved=True)
    agent_tools = {t.name for t in manager.get_available_tools()}
    assert "markitdown" in agent_tools

    # 2. Manually create a custom mode with markitdown enabled
    created = manager.create_mode(
        "researcher",
        description="Document analyst",
        system_prompt="You analyze project documents.",
        enabled_builtin_tools=["markitdown"],
    )
    assert created.metadata.name == "researcher"
    assert "researcher" in [m.name for m in manager.list_modes()]

    # Add a skill and an MCP server, then toggle them OFF and verify runtime behavior
    manager.add_mode_skill("researcher", "citation", "Always cite source filenames.")
    manager.add_mode_mcp_server(
        "researcher",
        "docs-http",
        MCPServerConfig(transport="http", url="https://mcp.example.test/sse"),
    )

    await manager.switch_mode("researcher", user_approved=True)
    assert "markitdown" in {t.name for t in manager.get_available_tools()}
    assert "Always cite source filenames." in manager.compose_system_prompt()
    assert manager.mcp_manager.active_count == 1

    # Execute markitdown directly in custom mode without MCP
    md_out = await manager.execute_tool_call_async(
        ToolCall(id="tc1", name="markitdown", arguments={"path": "notes.html"})
    )
    assert "Notes" in md_out["content"]

    # Turn OFF markitdown, citation skill, and docs-http MCP server, and edit system prompt
    manager.update_mode_config(
        "researcher",
        system_prompt="Updated custom analyst prompt.",
        disabled_tools=["markitdown"],
        disabled_skills=["citation"],
        disabled_mcp_servers=["docs-http"],
        enabled_builtin_tools=[],
    )
    await manager.reload_active_mode()
    assert "Updated custom analyst prompt." in manager.compose_system_prompt()
    assert "Always cite source filenames." not in manager.compose_system_prompt()
    assert "markitdown" not in {t.name for t in manager.get_available_tools()}
    assert manager.mcp_manager.active_count == 0

    # Calling a disabled tool is blocked
    with pytest.raises(PermissionError, match="disabled"):
        await manager.execute_tool_call_async(
            ToolCall(id="tc2", name="markitdown", arguments={"path": "notes.html"})
        )

    # 3. Deleting an immutable built-in mode is forbidden
    with pytest.raises(ImmutabilityError):
        manager.delete_mode("base")
    with pytest.raises(ImmutabilityError):
        manager.delete_mode("agent")

    # 4. Deleting an unwanted custom mode removes it and falls back cleanly to base
    assert manager.delete_mode("researcher") is True
    assert "researcher" not in [m.name for m in manager.list_modes()]
    assert manager.active_mode.metadata.name == "base"

    # 5. Built-in overrides remain protected from AI customization mode
    with pytest.raises(ImmutabilityError):
        manager.policy.assert_path_not_protected(harness_home / "mode_overrides.json")


@pytest.mark.asyncio
async def test_tui_context_bar_under_model_id_and_modes_modal_crud(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    provider = _MultiTurnUsageProvider()
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]

    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()

        # 1. Context bar exists right under #status-bar with used/total format
        ctx_bar = app.query_one("#model-context-bar", Static)
        assert ctx_bar is not None
        assert "gpt-4o" in app._format_model_context_bar()
        assert "/128,000" in app._format_model_context_bar()

        # Submit a prompt and verify message boxes have NO Context:, while header bar shows 480/128,000
        inp = app.query_one("#prompt-input", PromptTextArea)
        inp.value = "First turn check"
        await pilot.press("enter")
        await _wait_until(lambda: not app._busy, pilot, timeout=5.0)
        await pilot.pause()

        user_boxes = list(app.query(UserMessageBox))
        asst_boxes = list(app.query(AssistantResponseBox))
        assert "Context:" not in user_boxes[0].stats_text
        assert "Context:" not in asst_boxes[0].stats_text
        assert "480/128,000" in app._format_model_context_bar()

        # 2. Open Modes tab -> create a new custom mode manually -> edit prompt -> delete it
        await pilot.click("#btn-modes")
        await pilot.pause()
        assert isinstance(app.screen, ModePickerModal)

        # Built-in modes have disabled delete buttons in front of them
        assert app.screen.query_one("#del-mode--base", Button).disabled is True
        assert app.screen.query_one("#del-mode--agent", Button).disabled is True

        # Click Create Mode button and fill form
        await pilot.click("#btn-create-mode")
        await pilot.pause()
        app.screen.query_one("#create-mode-name", Input).value = "dochelper"
        app.screen.query_one("#create-mode-desc", Input).value = "Markdown converter mode"
        app.screen.query_one("#create-mode-prompt", TextArea).load_text("Convert docs accurately.")
        await pilot.click("#btn-confirm-create")
        await pilot.pause()

        assert "dochelper" in [m.name for m in app.mode_manager.list_modes()]
        assert app.screen.query_one("#del-mode--dochelper", Button).disabled is False

        # Modify system prompt & toggle tool OFF and save
        app.screen.query_one("#mode-prompt-input", TextArea).load_text("Updated prompt from Modes tab.")
        for sw_id, (tname, _src) in app.screen._tool_switch_map.items():
            if tname == "markitdown":
                app.screen.query_one(f"#{sw_id}", Switch).value = False
        await pilot.click("#btn-save-mode")
        await pilot.pause()

        loaded = app.mode_manager.load_mode("dochelper")
        assert "Updated prompt from Modes tab." in loaded.system_prompt
        assert "markitdown" not in loaded.metadata.enabled_builtin_tools

        # Delete the custom mode right from the Del button in front of the mode row
        await pilot.click("#del-mode--dochelper")
        await pilot.pause()
        assert "dochelper" not in [m.name for m in app.mode_manager.list_modes()]

        await pilot.click("#close")
        await pilot.pause()
