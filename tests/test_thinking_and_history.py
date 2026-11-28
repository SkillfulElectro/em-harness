from __future__ import annotations

from pathlib import Path

import pytest

from em_harness.history.store import ChatHistoryStore
from em_harness.llm.anthropic_compat import AnthropicCompatibleProvider
from em_harness.llm.base import Message, ToolCall
from em_harness.llm.gemini_compat import GeminiCompatibleProvider
from em_harness.llm.openai_compat import OpenAICompatibleProvider
from em_harness.versioning.git_store import DulwichConfigStore


def test_thinking_wire_format_and_parsing_across_all_three_providers() -> None:
    # 1. OpenAI reasoning_effort + reasoning_content + <think> tag extraction
    openai = OpenAICompatibleProvider(
        base_url="https://api.openai.com/v1",
        model="o3-mini",
        api_key="sk-test",
        thinking_enabled=True,
        reasoning_effort="high",
    )
    _, _, payload = openai.build_request(
        system_prompt="sys", messages=[Message(role="user", content="Solve it")]
    )
    assert payload["reasoning_effort"] == "high"
    parsed_oai = openai.parse_response(
        {
            "model": "deepseek-r1",
            "choices": [
                {
                    "message": {
                        "reasoning_content": "Step 1: check constraints.",
                        "content": "<think>Double-check edge cases.</think>Final answer.",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"total_tokens": 100, "completion_tokens_details": {"reasoning_tokens": 42}},
        }
    )
    assert "Step 1" in parsed_oai.thinking
    assert "Double-check" in parsed_oai.thinking
    assert parsed_oai.content == "Final answer."
    assert parsed_oai.usage["reasoning_tokens"] == 42

    # 2. Anthropic thinking config + thinking block parsing + grouped tool results
    anthropic = AnthropicCompatibleProvider(
        base_url="https://api.anthropic.com/v1",
        model="claude-sonnet-4-20250514",
        api_key="sk-ant",
        max_tokens=2048,
        thinking_enabled=True,
        thinking_budget_tokens=2048,
    )
    _, _, ant_payload = anthropic.build_request(
        system_prompt="sys",
        messages=[
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(id="t1", name="stage_mode_file", arguments={}),
                    ToolCall(id="t2", name="stage_mode_file", arguments={}),
                ],
            ),
            Message(role="tool", content="ok1", tool_call_id="t1", tool_name="stage_mode_file"),
            Message(role="tool", content="ok2", tool_call_id="t2", tool_name="stage_mode_file"),
        ],
    )
    assert ant_payload["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert ant_payload["max_tokens"] > 2048
    # Consecutive tool results must be grouped into a single user message
    assert len(ant_payload["messages"]) == 2
    assert len(ant_payload["messages"][1]["content"]) == 2

    parsed_ant = anthropic.parse_response(
        {
            "content": [
                {"type": "thinking", "thinking": "Evaluating tool schema..."},
                {"type": "text", "text": "Done."},
            ]
        }
    )
    assert parsed_ant.thinking == "Evaluating tool schema..."
    assert parsed_ant.content == "Done."

    # 3. Gemini thinkingConfig + thought part parsing + grouped functionResponse
    gemini = GeminiCompatibleProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-pro",
        api_key="gm-key",
        thinking_enabled=True,
        thinking_budget_tokens=1024,
    )
    _, _, gem_payload = gemini.build_request(
        system_prompt="sys",
        messages=[
            Message(role="tool", content="r1", tool_call_id="g1", tool_name="stage_mode_file"),
            Message(role="tool", content="r2", tool_call_id="g2", tool_name="stage_mode_file"),
        ],
    )
    assert gem_payload["generationConfig"]["thinkingConfig"]["includeThoughts"] is True
    assert len(gem_payload["contents"]) == 1
    assert len(gem_payload["contents"][0]["parts"]) == 2

    parsed_gem = gemini.parse_response(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Internal reasoning...", "thought": True},
                            {"text": "Visible answer."},
                        ]
                    }
                }
            ],
            "usageMetadata": {"thoughtsTokenCount": 77},
        }
    )
    assert parsed_gem.thinking == "Internal reasoning..."
    assert parsed_gem.content == "Visible answer."
    assert parsed_gem.usage["reasoning_tokens"] == 77


def test_jsonl_chat_history_persists_isolates_customization_and_survives_git_rollback(
    tmp_path: Path,
) -> None:
    harness_home = tmp_path / ".em-harness"
    git_store = DulwichConfigStore(harness_home)
    initial_sha = git_store.history(limit=1)[0].sha

    history = ChatHistoryStore(harness_home)
    with pytest.raises(PermissionError):
        history.create_session(mode="customization")

    meta = history.create_session(mode="base")
    history.append_message(meta.session_id, Message(role="user", content="Hello EM Harness"), mode="base")
    history.append_message(
        meta.session_id,
        Message(role="assistant", content="Hi!", thinking="Greeting user cleanly."),
        mode="base",
    )

    listed = history.list_sessions()
    assert len(listed) == 1
    assert listed[0].title == "Hello EM Harness"
    assert listed[0].message_count == 2

    loaded = history.load_messages(meta.session_id)
    assert len(loaded) == 2
    assert loaded[1].thinking == "Greeting user cleanly."

    # Rolling back ~/.em-harness/ config via dulwich MUST NOT erase saved chat sessions
    (harness_home / "modes" / "temp").mkdir(parents=True, exist_ok=True)
    (harness_home / "modes" / "temp" / "mode.json").write_text("{}", encoding="utf-8")
    git_store.commit_all("add temp mode")
    git_store.rollback(initial_sha)

    assert len(history.load_messages(meta.session_id)) == 2
    assert history.delete_session(meta.session_id) is True
    assert history.list_sessions() == []
