"""Tests for model context window discovery and conversation context compaction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from em_harness.llm.base import LLMProvider, LLMResponse, Message, ToolDefinition
from em_harness.llm.context import ContextCompactor, resolve_context_window
from em_harness.modes.manager import ModeManager
from em_harness.security.secrets import SecretVault
from em_harness.versioning.git_store import DulwichConfigStore


class _StubSummaryProvider(LLMProvider):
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
        return LLMResponse(
            content="- Summarized architecture and pending refactor tasks.\n- Secret sk-compaction-leak-9999 must be scrubbed.",
            model=self.model,
        )


def test_known_models_resolve_and_unknown_models_return_none() -> None:
    assert resolve_context_window("gpt-4o") == 128_000
    assert resolve_context_window("claude-sonnet-4-20250514") == 200_000
    assert resolve_context_window("gemini-2.5-pro") == 1_048_576

    # Unknown custom / self-hosted model MUST return None so the harness asks the user
    assert resolve_context_window("my-local-finetune-v3") is None

    # Once the user supplies the context window size, custom_registry resolves it cleanly
    assert (
        resolve_context_window(
            "my-local-finetune-v3",
            custom_registry={"my-local-finetune-v3": 32_768},
        )
        == 32_768
    )


@pytest.mark.asyncio
async def test_compaction_triggers_above_threshold_redacts_secrets_and_wipes_in_customization(
    tmp_path: Path,
) -> None:
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    vault.set_secret("DEMO_KEY", "sk-compaction-leak-9999")

    compactor = ContextCompactor(threshold_ratio=0.80, keep_recent_messages=2)
    long_history = [
        Message(role="user", content=f"Turn {i}: " + ("detailed context data " * 40))
        for i in range(8)
    ]

    assert compactor.needs_compaction(
        system_prompt="System", messages=long_history, context_window=2048
    )
    assert not compactor.needs_compaction(
        system_prompt="System", messages=long_history, context_window=None
    )

    provider = _StubSummaryProvider(base_url="http://local", model="custom-model", api_key="")
    compacted_msgs, result = await compactor.compact(
        provider=provider,
        system_prompt="System",
        messages=long_history,
        vault=vault,
    )

    assert result.compacted is True
    assert result.messages_compacted == 6
    assert result.messages_preserved == 2
    assert result.tokens_after < result.tokens_before
    assert len(compacted_msgs) == 3
    assert compacted_msgs[0].content.startswith("[COMPACTED CONTEXT SUMMARY")
    assert "sk-compaction-leak-9999" not in compacted_msgs[0].content
    assert "[REDACTED_SECRET]" in compacted_msgs[0].content

    # Hard Context Isolation: entering customization mode MUST wipe compacted summaries too
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    store = DulwichConfigStore(harness_home)
    manager = ModeManager(
        harness_home=harness_home, workspace=workspace, vault=vault, git_store=store
    )
    manager.conversation = compacted_msgs
    await manager.switch_mode("customization", user_approved=True)
    assert manager.conversation == []
