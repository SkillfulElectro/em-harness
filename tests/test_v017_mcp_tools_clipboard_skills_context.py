"""Comprehensive tests for EM Harness v0.1.9:
- MCP stdio & HTTP tool discovery (`initialize` + `tools/list`) and tool execution (`tools/call`)
- Displaying loaded MCP servers and their discovered tool lists in chat notices and Modes panel
- Universal copy/cut/paste (`ClipboardInput` & `ClipboardTextArea`) across all text inputs in TUI
- Adding mode skills from HTTP(S) URLs (including GitHub tree/blob links), local skill directories, or inline Markdown
- Top bar & model context bar showing context window usage (`CTX:` + `Context Window Used:`)
- Release version bumped to v0.1.9
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from textual import events
from textual.widgets import Button, Input, TextArea

from em_harness import __version__
from em_harness.llm.base import (
    LLMProvider,
    LLMResponse,
    Message,
    ToolCall,
    ToolDefinition,
)
from em_harness.modes.manager import ModeManager
from em_harness.modes.models import MCPServerConfig
from em_harness.security.secrets import SecretVault
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import (
    ContextWindowModal,
    ModePickerModal,
    SecretsModal,
    SettingsModal,
)
from em_harness.tui.widgets import (
    ClipboardInput,
    ClipboardTextArea,
    PromptTextArea,
    SystemNoticeBox,
)
from em_harness.versioning.git_store import DulwichConfigStore


async def _wait_until(predicate, pilot, *, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("Timed out waiting for TUI condition")
        await pilot.pause(0.02)


_MOCK_MEMORY_MCP_SERVER_CODE = """\
import json
import sys

ENTITIES = []

TOOLS = [
    {
        "name": "create_entities",
        "description": "Create multiple new entities in the knowledge graph",
        "inputSchema": {
            "type": "object",
            "properties": {"entities": {"type": "array"}},
            "required": ["entities"],
        },
    },
    {
        "name": "read_graph",
        "description": "Read the entire knowledge graph",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "search_nodes",
        "description": "Search for nodes in the knowledge graph based on a query",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
]

# Simulate a package runner printing a non-JSON banner before JSON-RPC starts
sys.stdout.write("Starting mock @modelcontextprotocol/server-memory...\\n")
sys.stdout.flush()

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        continue
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {"listChanged": True}},
                "serverInfo": {"name": "memory-server", "version": "0.6.3"},
            },
        }
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    elif method == "tools/call":
        tname = params.get("name")
        targs = params.get("arguments") or {}
        if tname == "create_entities":
            added = targs.get("entities") or []
            ENTITIES.extend(added)
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"created": len(added)})}],
                },
            }
        elif tname == "read_graph":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"entities": ENTITIES})}],
                    "structuredContent": {"entities": ENTITIES},
                },
            }
        elif tname == "search_nodes":
            q = str(targs.get("query", "")).lower()
            found = [e for e in ENTITIES if q in json.dumps(e).lower()]
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps({"matches": found})}]},
            }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": True, "content": [{"type": "text", "text": f"Unknown: {tname}"}]},
            }
    else:
        resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Method not found"}}

    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
"""


class _ToolInspectorLLM(LLMProvider):
    """Captures exposed ToolDefinitions and calls MCP memory tools."""

    def __init__(self) -> None:
        super().__init__(base_url="https://mock.local/v1", model="gpt-4o", api_key="sk-test")
        self.seen_tool_names: list[list[str]] = []
        self.turn_count = 0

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
        self.turn_count += 1
        names = [t.name for t in (tools or [])]
        self.seen_tool_names.append(names)
        if self.turn_count == 1:
            return LLMResponse(
                content="",
                tool_calls=[ToolCall(id="call_mem_1", name="read_graph", arguments={})],
                model=self.model,
                usage={"prompt_tokens": 300, "completion_tokens": 20, "total_tokens": 320},
            )
        return LLMResponse(
            content=f"Available tools include: {', '.join(names)}",
            model=self.model,
            usage={"prompt_tokens": 360, "completion_tokens": 35, "total_tokens": 395},
        )

    async def stream_complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_chunk=None,
    ) -> LLMResponse:
        return await self.complete(system_prompt=system_prompt, messages=messages, tools=tools)


def test_release_version_is_0_1_7() -> None:
    from em_harness.mcp.client import parse_mcp_cli_args

    assert __version__ == "0.4.4"
    pyproject_text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert 'version = "0.4.4"' in pyproject_text
    readme_text = (Path(__file__).resolve().parent.parent / "README.md").read_text(
        encoding="utf-8"
    )
    assert "v0.3.1" in readme_text
    assert parse_mcp_cli_args("-y @modelcontextprotocol/server-memory") == [
        "-y",
        "@modelcontextprotocol/server-memory",
    ]
    assert parse_mcp_cli_args('"-y @modelcontextprotocol/server-memory"') == [
        "-y",
        "@modelcontextprotocol/server-memory",
    ]


@pytest.mark.asyncio
async def test_mcp_stdio_and_http_tool_discovery_listing_and_execution(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    server_script = tmp_path / "mock_memory_mcp.py"
    server_script.write_text(_MOCK_MEMORY_MCP_SERVER_CODE, encoding="utf-8")

    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    store = DulwichConfigStore(harness_home)
    manager = ModeManager(harness_home=harness_home, workspace=workspace, vault=vault, git_store=store)

    # Add MCP memory server to built-in 'base' mode (reproducing user's Modes panel workflow)
    manager.add_mode_mcp_server(
        "base",
        "mem",
        MCPServerConfig(
            transport="stdio",
            command=sys.executable,
            args=["-u", str(server_script)],
        ),
    )
    await manager.reload_active_mode()
    try:
        assert manager.mcp_manager.active_count == 1
        summary_lines = manager.mcp_manager.format_loaded_servers_summary()
        assert len(summary_lines) == 1
        assert "[mcp:mem] loaded 3 tool(s): create_entities, read_graph, search_nodes" in summary_lines[0]

        exposed_tools = {t.name for t in manager.get_available_tools()}
        assert {"create_entities", "read_graph", "search_nodes"}.issubset(exposed_tools)

        # Execute write & read MCP tools end-to-end
        write_out = await manager.execute_tool_call_async(
            ToolCall(
                id="c1",
                name="create_entities",
                arguments={"entities": [{"name": "EM-Harness", "entityType": "project"}]},
            )
        )
        assert write_out["mcp_server"] == "mem"
        assert '"created": 1' in write_out["content"]

        # Run full LLM agent turn where model sees memory tools and calls read_graph
        llm = _ToolInspectorLLM()
        manager.conversation.append(Message(role="user", content="List your tools and read memory"))
        turn = await manager.run_agent_turn(provider=llm, approval_policy="auto_safe")
        assert "create_entities" in llm.seen_tool_names[0]
        assert "read_graph" in llm.seen_tool_names[0]
        assert "search_nodes" in llm.seen_tool_names[0]
        assert "read_graph" in turn.final_text
    finally:
        await manager.mcp_manager.shutdown_all()


@pytest.mark.asyncio
async def test_tui_modes_panel_adds_mcp_shows_tool_list_and_exposes_to_new_chat(
    tmp_path: Path,
) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    server_script = tmp_path / "mock_memory_mcp.py"
    server_script.write_text(_MOCK_MEMORY_MCP_SERVER_CODE, encoding="utf-8")

    llm = _ToolInspectorLLM()
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    app.settings.llm.stream_enabled = False
    app._create_llm_provider = lambda: llm  # type: ignore[method-assign]

    async with app.run_test(size=(150, 46)) as pilot:
        await pilot.pause()

        # Top status bar AND model context bar both display context window usage
        assert "CTX:" in app._format_status_bar()
        assert "/128,000" in app._format_status_bar()
        assert "Context Window Used:" in app._format_model_context_bar()
        assert "/128,000" in app._format_model_context_bar()

        # Open Modes panel, add 'mem' server, close panel, start new chat
        await pilot.click("#btn-modes")
        await pilot.pause()
        assert isinstance(app.screen, ModePickerModal)

        mcp_json_ta = app.screen.query_one("#mcp-json-input", ClipboardTextArea)
        mcp_json_ta.load_text(
            json.dumps(
                {
                    "mcpServers": {
                        "mem": {
                            "command": sys.executable,
                            "args": ["-u", str(server_script)],
                        }
                    }
                },
                indent=2,
            )
        )
        save_mcp_btn = app.screen.query_one("#btn-save-mcp-json", Button)
        for _ in range(10):
            save_mcp_btn.scroll_visible(animate=False, immediate=True)
            await pilot.pause()
            if (
                0 <= save_mcp_btn.region.y
                and save_mcp_btn.region.bottom <= app.screen.size.height
            ):
                break
        await pilot.click("#btn-save-mcp-json")
        await _wait_until(
            lambda: bool(app.mode_manager.get_mode_inventory("base").mcp_servers)
            and any(
                t[0] == "read_graph" and t[1] == "mcp:mem"
                for t in app.mode_manager.get_mode_inventory("base").tools
            ),
            pilot,
            timeout=5.0,
        )

        # Modes modal status & inventory immediately display discovered MCP tools
        inv = app.mode_manager.get_mode_inventory("base")
        mcp_row = inv.mcp_servers[0]
        assert mcp_row[0] == "mem"
        assert "create_entities" in mcp_row[3]
        assert "read_graph" in mcp_row[3]
        assert any(t[0] == "read_graph" and t[1] == "mcp:mem" for t in inv.tools)

        await pilot.click("#close")
        await pilot.pause(0.2)

        # Chat timeline shows loaded MCP server and its list of tools
        notices_after_modes = [n.notice_text for n in app.query(SystemNoticeBox)]
        assert any(
            "[mcp:mem] loaded 3 tool(s): create_entities, read_graph, search_nodes" in n
            for n in notices_after_modes
        )
        assert "MCP: 1 (3t)" in app._format_status_bar()

        # Start a new chat (/new) -> MCP server tools remain loaded & listed in new chat
        await app._handle_slash_command("/new")
        await pilot.pause()
        notices_after_new = [n.notice_text for n in app.query(SystemNoticeBox)]
        assert any(
            "[mcp:mem] loaded 3 tool(s): create_entities, read_graph, search_nodes" in n
            for n in notices_after_new
        )

        # Ask model for its tools -> model receives memory tools!
        composer = app.query_one("#prompt-input", PromptTextArea)
        composer.focus()
        composer.value = "What tools do you have?"
        await pilot.pause()
        await pilot.press("enter")
        await _wait_until(lambda: not app._busy and llm.turn_count >= 2, pilot, timeout=5.0)
        await pilot.pause()

        assert "create_entities" in llm.seen_tool_names[0]
        assert "read_graph" in llm.seen_tool_names[0]
        assert "search_nodes" in llm.seen_tool_names[0]

        await app.mode_manager.mcp_manager.shutdown_all()


@pytest.mark.asyncio
async def test_skill_addition_from_url_and_skill_directory_path(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    # 1. Local skill directory with SKILL.md + extra reference file
    skill_dir = workspace / "my-review-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: code-review-pro\n---\n# Code Review Skill\nCheck edge cases and types.\n",
        encoding="utf-8",
    )
    (skill_dir / "checklist.md").write_text("- Verify error paths\n- Verify tests\n", encoding="utf-8")

    # 2. Mock HTTP transport serving a GitHub skill tree URL -> raw SKILL.md
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if url_str == "https://raw.githubusercontent.com/org/skills/main/security-audit/SKILL.md":
            return httpx.Response(
                200,
                headers={"content-type": "text/markdown; charset=utf-8"},
                text="# Security Audit Skill\nNever log raw tokens or secrets.\n",
            )
        return httpx.Response(404, text="Not found")

    transport = httpx.MockTransport(_mock_handler)
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    store = DulwichConfigStore(harness_home)
    manager = ModeManager(harness_home=harness_home, workspace=workspace, vault=vault, git_store=store)
    manager.create_mode("auditor", description="Audit mode")

    # Add from skill directory path (auto-deriving name from frontmatter)
    saved_dir_name, kind1 = await manager.add_mode_skill_from_input(
        "auditor",
        "",
        str(skill_dir),
    )
    assert kind1 == "directory"
    assert saved_dir_name == "code-review-pro"

    # Add from GitHub tree URL (auto-deriving name from URL path)
    saved_url_name, kind2 = await manager.add_mode_skill_from_input(
        "auditor",
        "",
        "https://github.com/org/skills/tree/main/security-audit",
        transport=transport,
    )
    assert kind2 == "url"
    assert saved_url_name == "security-audit"

    await manager.switch_mode("auditor", user_approved=True)
    prompt = manager.compose_system_prompt()
    assert "Code Review Skill" in prompt
    assert "Verify error paths" in prompt
    assert "Security Audit Skill" in prompt

    # Also test Streamable-HTTP MCP server discovery & tool execution via MockTransport
    from em_harness.mcp.client import MCPHttpClient

    def _mcp_http_handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        payload = _json.loads(request.content.decode("utf-8"))
        method = payload.get("method")
        req_id = payload.get("id")
        if method == "notifications/initialized":
            return httpx.Response(202, text="")
        if method == "initialize":
            return httpx.Response(
                200,
                headers={"content-type": "application/json", "mcp-session-id": "sess-123"},
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "http-mcp", "version": "1.0"},
                    },
                },
            )
        if method == "tools/list":
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "lookup_doc",
                                "description": "Look up documentation",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"topic": {"type": "string"}},
                                },
                            }
                        ]
                    },
                },
            )
        if method == "tools/call":
            topic = (payload.get("params") or {}).get("arguments", {}).get("topic", "")
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": f"Doc for {topic}"}]},
                },
            )
        return httpx.Response(404)

    http_client = MCPHttpClient(
        name="docs",
        url="https://mcp.example.test/mcp",
        headers={},
        transport=httpx.MockTransport(_mcp_http_handler),
    )
    tools = await http_client.initialize_and_list_tools()
    assert [t.name for t in tools] == ["lookup_doc"]
    call_res = await http_client.call_tool("lookup_doc", {"topic": "MCP"})
    assert "Doc for MCP" in call_res["content"]


@pytest.mark.asyncio
async def test_copy_paste_works_on_all_text_inputs_across_tui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulate an OS clipboard independent of Textual's internal buffer
    os_clip = {"text": ""}
    monkeypatch.setattr(
        "em_harness.tui.widgets.read_system_clipboard",
        lambda timeout_seconds=0.5: os_clip["text"],
    )
    monkeypatch.setattr(
        "em_harness.tui.widgets.write_system_clipboard",
        lambda text, timeout_seconds=0.5: os_clip.__setitem__("text", text) or True,
    )

    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    async with app.run_test(size=(145, 44)) as pilot:
        await pilot.pause()

        # 1. SettingsModal: every Input is a ClipboardInput supporting OS Ctrl+V, Paste event, & Ctrl+C
        await pilot.click("#btn-settings")
        await pilot.pause()
        assert isinstance(app.screen, SettingsModal)
        for inp in app.screen.query(Input):
            assert isinstance(inp, ClipboardInput)

        base_url_inp = app.screen.query_one("#set-base-url", ClipboardInput)
        base_url_inp.value = ""
        os_clip["text"] = "https://openrouter.ai/api/v1\r\n"
        base_url_inp.action_paste()
        assert base_url_inp.value == "https://openrouter.ai/api/v1"

        # Copy selection back to clipboard
        base_url_inp.action_select_all()
        base_url_inp.action_copy()
        assert app.clipboard == "https://openrouter.ai/api/v1"
        await pilot.click("#cancel")
        await pilot.pause()

        # 2. SecretsModal: ClipboardInput paste works cleanly
        await pilot.click("#btn-secrets")
        await pilot.pause()
        assert isinstance(app.screen, SecretsModal)
        for inp in app.screen.query(Input):
            assert isinstance(inp, ClipboardInput)
        sec_key = app.screen.query_one("#sec-key", ClipboardInput)
        os_clip["text"] = "MY_PASTED_TOKEN"
        sec_key.action_paste()
        assert sec_key.value == "MY_PASTED_TOKEN"
        await pilot.click("#close")
        await pilot.pause()

        # 3. ModePickerModal: all Input & TextArea fields support OS clipboard & multi-token paste
        await pilot.click("#btn-modes")
        await pilot.pause()
        assert isinstance(app.screen, ModePickerModal)
        for inp in app.screen.query(Input):
            assert isinstance(inp, ClipboardInput)
        for ta in app.screen.query(TextArea):
            assert isinstance(ta, ClipboardTextArea)

        skill_body_inp = app.screen.query_one("#new-skill-body", ClipboardInput)
        skill_body_inp.post_message(events.Paste("-y\n@modelcontextprotocol/server-memory"))
        await pilot.pause()
        assert skill_body_inp.value == "-y @modelcontextprotocol/server-memory"

        prompt_ta = app.screen.query_one("#mode-prompt-input", ClipboardTextArea)
        prompt_ta.load_text("")
        os_clip["text"] = "Line 1\nLine 2"
        prompt_ta.action_paste()
        assert prompt_ta.text == "Line 1\nLine 2"
        await pilot.click("#close")
        await pilot.pause()

        # 4. ContextWindowModal: ClipboardInput paste works cleanly
        ctx_modal = ContextWindowModal("custom-llm")
        app.push_screen(ctx_modal)
        await pilot.pause()
        ctx_inp = app.screen.query_one("#ctx-input", ClipboardInput)
        os_clip["text"] = "131072"
        ctx_inp.action_paste()
        assert ctx_inp.value == "131072"
        await pilot.click("#cancel")
        await pilot.pause()
