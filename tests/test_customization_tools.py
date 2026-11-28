from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from em_harness.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition
from em_harness.modes.manager import ModeManager
from em_harness.security.secrets import SecretVault
from em_harness.versioning.git_store import DulwichConfigStore


class _ScriptedCustomizationProvider(LLMProvider):
    """Simulates a real multi-turn tool-calling LLM staging a new mode and custom tool."""

    def __init__(self) -> None:
        super().__init__(base_url="http://local", model="gpt-4o", api_key="")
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
        return LLMResponse(content="", model=self.model)

    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        tool_names = {t.name for t in (tools or [])}
        assert "stage_mode_file" in tool_names
        assert "list_modes" in tool_names
        assert "read_mode_file" in tool_names
        assert "open_diff_review" in tool_names

        if self.calls == 1:
            return LLMResponse(
                content="",
                thinking="Planning a new 'coder' mode with a sandboxed line-counting Python tool.",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="stage_mode_file",
                        arguments={
                            "mode_name": "coder",
                            "relative_path": "mode.json",
                            "content": json.dumps(
                                {
                                    "name": "coder",
                                    "description": "Coding workspace mode",
                                    "allowed_capabilities": ["fs:read_workspace"],
                                }
                            ),
                        },
                    ),
                    ToolCall(
                        id="call_2",
                        name="stage_mode_file",
                        arguments={
                            "mode_name": "coder",
                            "relative_path": "tools/count_lines.json",
                            "content": json.dumps(
                                {
                                    "name": "count_lines",
                                    "description": "Count lines in a workspace file",
                                    "entrypoint": "count_lines.py",
                                    "capabilities": ["fs:read_workspace"],
                                    "input_schema": {
                                        "type": "object",
                                        "properties": {"rel_path": {"type": "string"}},
                                        "required": ["rel_path"],
                                    },
                                }
                            ),
                        },
                    ),
                    ToolCall(
                        id="call_3",
                        name="stage_mode_file",
                        arguments={
                            "mode_name": "coder",
                            "relative_path": "tools/count_lines.py",
                            "content": "len(read_workspace(rel_path).splitlines())\n",
                        },
                    ),
                ],
                model=self.model,
            )

        return LLMResponse(
            content="I have staged the new 'coder' mode and 'count_lines' tool. Opening diff review now.",
            tool_calls=[ToolCall(id="call_4", name="open_diff_review", arguments={})],
            model=self.model,
        )


@pytest.mark.asyncio
async def test_customization_multi_step_tool_loop_stages_and_commits_new_mode(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    store = DulwichConfigStore(harness_home)
    manager = ModeManager(
        harness_home=harness_home, workspace=workspace, vault=vault, git_store=store
    )

    await manager.switch_mode("customization", user_approved=True)
    manager.conversation.append(Message(role="user", content="Create a coder mode with count_lines tool"))

    provider = _ScriptedCustomizationProvider()
    turn = await manager.run_agent_turn(provider=provider)

    assert provider.calls == 2
    assert turn.should_open_diff_review is True
    assert len(turn.thinking_blocks) == 1
    assert "coder" in turn.final_text

    # Nothing touches disk until explicit user approval
    assert not (harness_home / "modes" / "coder").exists()

    review = manager.staging.build_review()
    assert len(review.changes) == 3
    sha = manager.staging.apply_approved(store)
    assert len(sha) == 40

    # New mode is now loadable and includes the custom tool
    bundle = manager.load_mode("coder")
    assert bundle.metadata.name == "coder"
    assert "count_lines" in bundle.tools
