"""Comprehensive tests for EM Harness v0.1.9:
- MCP JSON-only config (no server/command/args inputs) + per-tool ON/OFF toggles under loaded MCP servers
- Copy text from all message boxes (User, Thinking, Assistant, SystemNotice, ToolActivity, CompactionActivity)
- Agent Skills (SKILL.md) best practices: YAML frontmatter validation/scaffolding, <skill>/SKILL.md layout,
  progressive disclosure catalog, auto-activation, and read_skill on-demand tool
- Chat header below options action-bar showing provider/model/mode + tokens/context % filled, without
  provider/model/mode metadata inside chat messages
- Live animated CompactionActivityBox + Compact button progress state during compaction
- Release version bumped to v0.1.9
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any

import pytest
from textual.widgets import Button, Input, Static, Switch

from em_harness import __version__
from em_harness.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition
from em_harness.modes.manager import ModeManager
from em_harness.modes.skill_loader import (
    ensure_skill_frontmatter,
    extract_skill_spec,
    parse_skill_frontmatter,
    should_auto_activate_skill,
)
from em_harness.security.secrets import SecretVault
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import ModePickerModal
from em_harness.tui.widgets import (
    AssistantResponseBox,
    ClipboardTextArea,
    CompactionActivityBox,
    PromptTextArea,
    SystemNoticeBox,
    ThinkingMessageBox,
    ToolActivityBox,
    UserMessageBox,
)
from em_harness.versioning.git_store import DulwichConfigStore


_MOCK_MCP_SERVER = r"""
import json, sys

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    method = msg.get("method")
    if method == "notifications/initialized":
        continue
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-mcp", "version": "1.0.0"},
            },
        }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "alpha_tool",
                        "description": "Run alpha operation",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                    {
                        "name": "beta_tool",
                        "description": "Run beta operation",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
            },
        }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    elif method == "tools/call":
        tname = (msg.get("params") or {}).get("name", "")
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": f"called:{tname}"}]},
        }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
"""


class _SlowCompactProvider(LLMProvider):
    """Simulates a gated async compaction LLM call so tests can observe the live animation."""

    def __init__(self, delay: float = 0.05) -> None:
        super().__init__(base_url="https://mock.local", model="gpt-4o", api_key="test-key")
        self.delay = delay
        self.calls = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        return self.base_url, {}, {}

    def parse_response(self, data: dict[str, Any]) -> LLMResponse:
        return LLMResponse(content="", model=self.model)

    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        self.entered.set()
        await self.release.wait()
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        return LLMResponse(content="- Compacted summary of earlier turns.", model=self.model)


async def _wait_until(predicate: Any, pilot: Any, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await pilot.pause(0.03)
    assert predicate(), "Timed out waiting for condition"


def test_v019_version_bump() -> None:
    root = Path(__file__).resolve().parent.parent
    assert __version__ == "0.1.11"
    assert 'version = "0.1.11"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "v0.1.11" in (root / "README.md").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_mcp_json_only_and_per_tool_toggles_in_modes_modal(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    server_script = tmp_path / "mock_mcp.py"
    server_script.write_text(_MOCK_MCP_SERVER, encoding="utf-8")

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    async with app.run_test(size=(150, 48)) as pilot:
        await pilot.pause()

        await pilot.click("#btn-modes")
        await pilot.pause()
        assert isinstance(app.screen, ModePickerModal)

        # Redundant per-server input boxes (server/command/args) are removed
        assert len(app.screen.query("#new-mcp-name")) == 0
        assert len(app.screen.query("#new-mcp-cmd")) == 0
        assert len(app.screen.query("#new-mcp-args")) == 0
        assert len(app.screen.query("#btn-add-mcp")) == 0

        # Configure MCP server solely via mcpServers JSON
        ta = app.screen.query_one("#mcp-json-input", ClipboardTextArea)
        ta.load_text(
            json.dumps(
                {
                    "mcpServers": {
                        "demo": {
                            "command": sys.executable,
                            "args": ["-u", str(server_script)],
                        }
                    }
                },
                indent=2,
            )
        )
        save_json_btn = app.screen.query_one("#btn-save-mcp-json", Button)
        save_json_btn.scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click("#btn-save-mcp-json")
        await _wait_until(
            lambda: "alpha_tool" in app.screen._mcp_tool_switch_map.values()
            and "beta_tool" in app.screen._mcp_tool_switch_map.values(),
            pilot,
            timeout=5.0,
        )

        # Discovered tools appear with individual ON/OFF switches under the loaded MCP server
        tool_switches = app.screen._mcp_tool_switch_map
        assert "alpha_tool" in tool_switches.values()
        assert "beta_tool" in tool_switches.values()

        # Turn OFF beta_tool and save mode changes
        for sw_id, tname in tool_switches.items():
            if tname == "beta_tool":
                app.screen.query_one(f"#{sw_id}", Switch).value = False
        await pilot.pause()
        await pilot.click("#btn-save-mode")
        await _wait_until(
            lambda: "alpha_tool" in {t.name for t in app.mode_manager.get_available_tools()}
            and "beta_tool" not in {t.name for t in app.mode_manager.get_available_tools()},
            pilot,
            timeout=5.0,
        )

        available_names = {t.name for t in app.mode_manager.get_available_tools()}
        assert "alpha_tool" in available_names
        assert "beta_tool" not in available_names
        assert "MCP: 1 (1/2t)" in app._format_status_bar()

        # Executing disabled MCP tool is blocked by mode policy
        with pytest.raises(PermissionError, match="disabled"):
            await app.mode_manager.execute_tool_call_async(
                ToolCall(id="tc1", name="beta_tool", arguments={})
            )

        # Executing enabled MCP tool succeeds
        res = await app.mode_manager.execute_tool_call_async(
            ToolCall(id="tc2", name="alpha_tool", arguments={})
        )
        assert "called:alpha_tool" in str(res.get("content", ""))

        await pilot.click("#close")
        await pilot.pause()
        await app.mode_manager.mcp_manager.shutdown_all()


@pytest.mark.asyncio
async def test_copy_text_works_on_all_message_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os_clip = {"text": ""}
    monkeypatch.setattr(
        "em_harness.tui.widgets.write_system_clipboard",
        lambda text, timeout_seconds=0.5: os_clip.__setitem__("text", text) or True,
    )

    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)

    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()

        user_box = app._append_user_box("Hello user copy test")
        think_box = app._append_thinking_box("Chain of thought trace", streaming=False)
        asst_box = app._append_assistant_box("Final assistant answer", streaming=False)
        notice_box = SystemNoticeBox("[notice] Tool finished cleanly", level="success")
        app._append_chat_widget(notice_box)
        tool_box = ToolActivityBox(phase="done", tool_name="read_file")
        tool_box.mark_complete("✓ Ran read_file cleanly")
        app._append_chat_widget(tool_box)
        compact_box = CompactionActivityBox(auto=False)
        compact_box.mark_complete("[compacted] 4 turns -> 1 summary")
        app._append_chat_widget(compact_box)
        await pilot.pause()

        # 1. Copy button on every message box copies exact text to OS & Textual clipboard
        for box, expected in (
            (user_box, "Hello user copy test"),
            (think_box, "Chain of thought trace"),
            (asst_box, "Final assistant answer"),
            (notice_box, "[notice] Tool finished cleanly"),
            (tool_box, "✓ Ran read_file cleanly"),
            (compact_box, "[compacted] 4 turns -> 1 summary"),
        ):
            assert box.action_copy_message() is True
            assert expected in os_clip["text"]
            assert expected in app.clipboard

        # 2. Select view toggles a read-only ClipboardTextArea for partial selection copy
        opened = await asst_box.toggle_select_view()
        await pilot.pause()
        assert opened is True
        assert asst_box.is_select_view_open is True
        raw_ta = asst_box.query_one(".msg-raw-view", ClipboardTextArea)
        assert raw_ta.read_only is True
        assert raw_ta.text == "Final assistant answer"
        closed = await asst_box.toggle_select_view()
        assert closed is False


@pytest.mark.asyncio
async def test_agent_skills_standard_validation_and_progressive_disclosure(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    # Frontmatter scaffolding & validation
    scaffolded = ensure_skill_frontmatter(
        "commit-helper",
        "Write clear conventional commit messages.",
        description="Generates Conventional Commits from git diff. Use when writing commits.",
    )
    fm, body, had_fm = parse_skill_frontmatter(scaffolded)
    assert had_fm is True
    assert fm["name"] == "commit-helper"
    assert "Conventional Commits" in fm["description"]
    assert "Write clear conventional commit messages." in body

    # Large skill triggers 500-line advisory & progressive disclosure
    long_lines = "\n".join(f"- Guideline item {i}: verify kubernetes helm deployment manifest." for i in range(520))
    long_skill_md = (
        "---\n"
        "name: helm-deploy\n"
        "description: Audits Helm charts and Kubernetes deployments. Use when deploying charts.\n"
        "license: Apache-2.0\n"
        "compatibility: Requires helm and kubectl\n"
        "---\n\n"
        + long_lines
    )
    spec = extract_skill_spec("helm-deploy", long_skill_md)
    assert spec.is_large is True
    assert any("500" in w for w in spec.warnings)
    assert should_auto_activate_skill(spec, "Please audit our helm charts deployment") is True
    assert should_auto_activate_skill(spec, "Tell me a joke about cats") is False

    # ModeManager stores custom skills in standard <skill>/SKILL.md layout & applies progressive disclosure
    vault = SecretVault()
    git_store = DulwichConfigStore(harness_home)
    manager = ModeManager(
        harness_home=harness_home,
        workspace=workspace,
        vault=vault,
        git_store=git_store,
    )
    manager.create_mode("devops", description="DevOps helper", system_prompt="You assist with infra.")
    manager.add_mode_skill("devops", "helm-deploy", long_skill_md)
    saved_skill_file = harness_home / "modes" / "devops" / "skills" / "helm-deploy" / "SKILL.md"
    assert saved_skill_file.is_file()

    # Add a bundled reference file inside references/
    ref_dir = saved_skill_file.parent / "references"
    ref_dir.mkdir()
    (ref_dir / "VALUES.md").write_text("# Values Reference\nSet replicaCount >= 2.\n", encoding="utf-8")

    await manager.switch_mode("devops", user_approved=True)

    # Discovery stage: catalog is in system prompt, full 520-line body is NOT dumped until triggered!
    prompt_idle = manager.compose_system_prompt(user_query="What is 2+2?")
    assert "Available Skills (Agent Skills Catalog)" in prompt_idle
    assert "helm-deploy" in prompt_idle
    assert "Guideline item 500" not in prompt_idle

    # Activation stage: relevant query activates full SKILL.md body
    prompt_active = manager.compose_system_prompt(user_query="Audit our helm charts deployment")
    assert "Guideline item 500" in prompt_active

    # Execution stage: read_skill tool is exposed and loads full SKILL.md or bundled references safely
    tool_names = {t.name for t in manager.get_available_tools()}
    assert "read_skill" in tool_names
    res_full = await manager.execute_tool_call_async(
        ToolCall(id="rs1", name="read_skill", arguments={"name": "helm-deploy"})
    )
    assert "Guideline item 500" in res_full["content"]
    res_ref = await manager.execute_tool_call_async(
        ToolCall(
            id="rs2",
            name="read_skill",
            arguments={"name": "helm-deploy", "reference": "references/VALUES.md"},
        )
    )
    assert "replicaCount >= 2" in res_ref["content"]


@pytest.mark.asyncio
async def test_chat_header_below_options_bar_and_no_metadata_in_messages(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    async with app.run_test(size=(145, 44)) as pilot:
        await pilot.pause()

        # Chat header (#model-context-bar) is placed directly BELOW the options bar (#action-bar)
        top_children_ids = [w.id for w in app.screen.children[0].children if getattr(w, "id", None)]
        assert top_children_ids.index("action-bar") < top_children_ids.index("model-context-bar")
        assert top_children_ids.index("model-context-bar") < top_children_ids.index("chat-scroll")

        # Verify zero vertical overlap between status bar, options bar, chat header, and chat scroll
        status_bar = app.query_one("#status-bar")
        action_bar = app.query_one("#action-bar")
        header_bar = app.query_one("#model-context-bar")
        chat_scroll = app.query_one("#chat-scroll")
        assert status_bar.region.bottom <= action_bar.region.y
        assert action_bar.region.bottom <= header_bar.region.y
        assert header_bar.region.bottom <= chat_scroll.region.y

        # Chat header contains provider, model id, mode, AND tokens/context size X% filled underneath
        header_lines = app._format_model_context_bar().splitlines()
        assert len(header_lines) == 2
        assert "gpt-4o" in header_lines[0]
        assert "Mode: base" in header_lines[0]
        assert "/128,000" in header_lines[1]
        assert "% filled" in header_lines[1]

        # Fresh chat has NO startup "Provider: OpenAI [openai:gpt-4o] | Mode: base" notice inside messages
        notices = [n.notice_text for n in app.query(SystemNoticeBox)]
        assert not any("Provider:" in n and "Mode:" in n for n in notices)

        # Assistant response box header does not repeat mode/model metadata
        asst = app._append_assistant_box("Clean response", streaming=False)
        assert asst.border_title.strip() == "Assistant"


@pytest.mark.asyncio
async def test_compact_button_shows_live_animation_and_phases(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    slow_provider = _SlowCompactProvider(delay=0.05)
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    app._create_llm_provider = lambda: slow_provider  # type: ignore[method-assign]

    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()

        app.mode_manager.conversation = [
            Message(role="user", content="Turn 1 detailed request about architecture."),
            Message(role="assistant", content="Turn 1 detailed architectural analysis."),
            Message(role="user", content="Turn 2 follow-up question."),
            Message(role="assistant", content="Turn 2 answer."),
        ]

        await pilot.click("#btn-compact")
        await _wait_until(
            lambda: slow_provider.entered.is_set()
            and bool(list(app.query(CompactionActivityBox)))
            and list(app.query(CompactionActivityBox))[0].is_animating,
            pilot,
            timeout=5.0,
        )

        # While compacting: CompactionActivityBox is animating AND Compact button indicates progress
        compact_box = list(app.query(CompactionActivityBox))[0]
        assert compact_box.is_animating is True
        assert str(app.query_one("#btn-compact", Button).label) == "Compacting..."
        assert "Compacting" in compact_box.notice_text

        # Release the compaction provider and wait for compaction to finish cleanly
        slow_provider.release.set()
        await _wait_until(lambda: not app._compacting, pilot, timeout=5.0)
        await pilot.pause()

        assert compact_box.phase == "done"
        assert compact_box.is_animating is False
        assert "analyzing" in compact_box.step_history
        assert "summarizing" in compact_box.step_history
        assert "done" in compact_box.step_history
        assert "[compacted]" in compact_box.notice_text
        assert str(app.query_one("#btn-compact", Button).label) == "Compact"
