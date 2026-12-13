"""Phase 2 tests: Ephemeral sub-agents, read-only explorer mode, zero context leak,
depth guard, pure-dulwich workspace isolation, and flat memory across 20+ sequential calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from em_harness.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition
from em_harness.modes.manager import ModeManager
from em_harness.runtime.memory import get_process_rss_mb
from em_harness.runtime.subagent import (
    SubagentNestingError,
    SubagentRequest,
    SubagentRunner,
)
from em_harness.security.approval import requires_user_approval
from em_harness.security.policy import IMMUTABLE_MODES, ImmutabilityError
from em_harness.security.secrets import SecretVault
from em_harness.versioning.git_store import DulwichConfigStore


class ScriptedSubagentProvider(LLMProvider):
    """Deterministic fake LLM provider that records every message list sent to it."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.recorded_messages: list[list[Message]] = []

    def build_request(self, *, system_prompt: str, messages: list[Message], tools: list[ToolDefinition] | None = None):
        return ("https://fake.local", {}, {})

    def parse_response(self, payload: dict[str, Any]) -> LLMResponse:
        return LLMResponse(content="")

    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        self.recorded_messages.append(list(messages))
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(content="done", usage={"total_tokens": 50})


def _make_manager(tmp_path: Path) -> ModeManager:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    (workspace / "notes.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    store = DulwichConfigStore(harness_home)
    return ModeManager(harness_home=harness_home, workspace=workspace, vault=vault, git_store=store)


@pytest.mark.asyncio
async def test_explorer_mode_is_immutable_readonly_and_auto_safe(tmp_path: Path) -> None:
    assert "explorer" in IMMUTABLE_MODES
    mgr = _make_manager(tmp_path)
    with pytest.raises(ImmutabilityError):
        mgr.policy.validate_target_mode_name("explorer")

    await mgr.switch_mode("explorer", user_approved=True)
    tool_names = {t.name for t in mgr.get_available_tools()}
    assert "read_text_file" in tool_names
    assert "list_directory" in tool_names
    assert "write_file" not in tool_names
    assert "shell" not in tool_names
    assert "spawn_subagent" not in tool_names

    # spawn_subagent with mode=explorer is auto-approved under auto_safe; agent mode requires review
    needs_exp, info_exp = requires_user_approval("auto_safe", "spawn_subagent", {"mode": "explorer", "task": "find foo"})
    assert needs_exp is False
    assert info_exp.is_safe is True

    needs_worker, info_worker = requires_user_approval("auto_safe", "spawn_subagent", {"mode": "agent", "task": "edit foo"})
    assert needs_worker is True
    assert info_worker.is_safe is False


@pytest.mark.asyncio
async def test_subagent_zero_context_leak_and_depth_guard(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    await mgr.switch_mode("agent", user_approved=True)
    mgr.conversation.append(Message(role="user", content="PARENT_PRIVATE_SECRET_CONTEXT_42"))
    mgr.conversation.append(Message(role="assistant", content="Acknowledged parent private context."))

    provider = ScriptedSubagentProvider(
        [
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="read_text_file", arguments={"path": "notes.txt"})],
                usage={"total_tokens": 120},
            ),
            LLMResponse(content="Found notes.txt with alpha and beta.", usage={"total_tokens": 90}),
        ]
    )

    runner = SubagentRunner(parent_manager=mgr)
    res = await runner.run(
        SubagentRequest(task="Inspect notes.txt", mode="explorer", session_id="sess-zero-leak"),
        provider=provider,
    )

    assert res.status == "completed"
    assert res.depth == 1
    assert res.memory_released is True
    assert "alpha" in res.summary
    # Zero parent context leaked to child
    for call_msgs in provider.recorded_messages:
        joined = "\n".join(m.content for m in call_msgs)
        assert "PARENT_PRIVATE_SECRET_CONTEXT_42" not in joined
    # Zero child messages retained in parent conversation
    assert len(mgr.conversation) == 2
    # Trace streamed directly to sessions/<id>.subagents.jsonl
    assert res.trace_path is not None and res.trace_path.is_file()
    trace_lines = [json.loads(line) for line in res.trace_path.read_text(encoding="utf-8").splitlines()]
    assert any(ev.get("event") == "teardown" for ev in trace_lines)

    # Depth guard: child at depth=1 (when max_nesting_depth=1) cannot spawn depth=2
    nested_mgr = ModeManager(
        harness_home=mgr.harness_home,
        workspace=mgr.workspace,
        vault=mgr.vault,
        git_store=mgr.git_store,
        nesting_depth=1,
    )
    await nested_mgr.switch_mode("agent", user_approved=True)
    # spawn_subagent is not even exposed when at max depth
    assert "spawn_subagent" not in {t.name for t in nested_mgr.get_available_tools()}
    with pytest.raises(SubagentNestingError):
        await SubagentRunner(parent_manager=nested_mgr).run(
            SubagentRequest(task="Should be blocked", mode="explorer"),
            provider=ScriptedSubagentProvider([]),
        )


@pytest.mark.asyncio
async def test_subagent_pure_dulwich_isolated_worker_and_cleanup(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    await mgr.switch_mode("agent", user_approved=True)

    provider = ScriptedSubagentProvider(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "notes.txt", "content": "alpha\nbeta\ngamma\n"},
                    )
                ],
                usage={"total_tokens": 110},
            ),
            LLMResponse(content="Added gamma to notes.txt in isolated tree.", usage={"total_tokens": 80}),
        ]
    )

    res = await SubagentRunner(parent_manager=mgr).run(
        SubagentRequest(
            task="Append gamma to notes.txt",
            mode="agent",
            isolate_workspace=True,
            session_id="sess-isolated",
        ),
        provider=provider,
        approval_policy="auto_approve",
    )

    assert res.status == "completed"
    assert "notes.txt" in res.changed_files
    assert "+gamma" in res.unified_diff
    # Host workspace remains completely untouched!
    assert (mgr.workspace / "notes.txt").read_text(encoding="utf-8") == "alpha\nbeta\n"


@pytest.mark.asyncio
async def test_subagent_flat_memory_across_22_sequential_calls(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    await mgr.switch_mode("agent", user_approved=True)
    runner = SubagentRunner(parent_manager=mgr)

    # Warm up once, then measure RSS before & after 22 sequential calls
    await runner.run(
        SubagentRequest(task="warmup", mode="explorer", session_id="rss-test"),
        provider=ScriptedSubagentProvider([LLMResponse(content="ok", usage={"total_tokens": 20})]),
    )
    rss_before = get_process_rss_mb()

    for idx in range(22):
        # Generate noticeable transient payload inside each child turn
        big_reply = f"run-{idx} " + ("x" * 6000)
        res = await runner.run(
            SubagentRequest(task=f"Inspect item {idx}", mode="explorer", session_id="rss-test"),
            provider=ScriptedSubagentProvider([LLMResponse(content=big_reply, usage={"total_tokens": 30})]),
        )
        assert res.memory_released is True

    rss_after = get_process_rss_mb()
    # Parent conversation stays empty and RSS does not balloon across 22 sequential calls
    assert len(mgr.conversation) == 0
    if rss_before > 0 and rss_after > 0:
        assert (rss_after - rss_before) < 64.0
