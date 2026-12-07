from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from em_harness import __version__
from em_harness.cli import build_parser
from em_harness.config import ProviderSettings
from em_harness.llm.anthropic_compat import AnthropicCompatibleProvider
from em_harness.llm.base import (
    InlineThinkTagStreamParser,
    LLMProvider,
    LLMResponse,
    Message,
    StreamChunk,
    ToolDefinition,
)
from em_harness.llm.gemini_compat import GeminiCompatibleProvider
from em_harness.llm.openai_compat import OpenAICompatibleProvider
from em_harness.modes.manager import ModeManager
from em_harness.security.secrets import SecretVault
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.widgets import (
    AssistantResponseBox,
    ThinkingMessageBox,
    UserMessageBox,
    build_markdown_renderable,
)
from em_harness.versioning.git_store import DulwichConfigStore


def test_release_version_is_0_1_4() -> None:
    assert __version__ == "0.1.11"
    pyproject_text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert 'version = "0.1.11"' in pyproject_text


def test_stream_setting_default_and_cli_flags() -> None:
    cfg = ProviderSettings()
    assert cfg.stream_enabled is True

    parser = build_parser()
    args_on = parser.parse_args(["provider", "set", "--provider", "openai", "--stream"])
    assert args_on.stream is True

    args_off = parser.parse_args(["provider", "set", "--provider", "openai", "--no-stream"])
    assert args_off.stream is False


def test_inline_think_tag_stream_parser_handles_split_tags_char_by_char() -> None:
    parser = InlineThinkTagStreamParser()
    source = "Intro <think>Step **1**: check `x`</think>Final **answer**."
    chunks: list[StreamChunk] = []
    for ch in source:
        chunks.extend(parser.feed(ch))
    chunks.extend(parser.flush())

    thinking = "".join(c.text for c in chunks if c.kind == "thinking")
    content = "".join(c.text for c in chunks if c.kind == "content")
    assert thinking == "Step **1**: check `x`"
    assert content == "Intro Final **answer**."


def test_openai_sse_streaming_parses_thinking_markdown_and_tool_calls() -> None:
    provider = OpenAICompatibleProvider(
        base_url="https://api.openai.com/v1",
        model="deepseek-r1",
        api_key="sk-test",
    )
    _, _, payload = provider.build_request(
        system_prompt="sys",
        messages=[Message(role="user", content="Hi")],
        stream=True,
    )
    assert payload["stream"] is True

    lines = [
        'data: {"model":"deepseek-r1","choices":[{"delta":{"reasoning_content":"Checking "},"finish_reason":null}]}',
        'data: {"model":"deepseek-r1","choices":[{"delta":{"reasoning_content":"plan."},"finish_reason":null}]}',
        'data: {"model":"deepseek-r1","choices":[{"delta":{"content":"## Result\\n- "},"finish_reason":null}]}',
        'data: {"model":"deepseek-r1","choices":[{"delta":{"content":"**Done**"},"finish_reason":null}]}',
        'data: {"model":"deepseek-r1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_9","function":{"name":"list_","arguments":"{\\"a\\":"}}]},"finish_reason":null}]}',
        'data: {"model":"deepseek-r1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"modes","arguments":"1}"}}]},"finish_reason":"tool_calls"}]}',
        'data: {"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30,"completion_tokens_details":{"reasoning_tokens":7}}}',
        "data: [DONE]",
    ]
    seen: list[StreamChunk] = []
    resp = provider.parse_sse_lines(lines, on_chunk=seen.append)

    assert resp.thinking == "Checking plan."
    assert resp.content == "## Result\n- **Done**"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_9"
    assert resp.tool_calls[0].name == "list_modes"
    assert resp.tool_calls[0].arguments == {"a": 1}
    assert resp.usage["reasoning_tokens"] == 7
    assert any(c.kind == "thinking" for c in seen)
    assert any(c.kind == "content" for c in seen)


def test_anthropic_sse_streaming_parses_thinking_text_and_tool_use() -> None:
    provider = AnthropicCompatibleProvider(
        base_url="https://api.anthropic.com/v1",
        model="claude-sonnet-4-20250514",
        api_key="sk-ant",
    )
    _, _, payload = provider.build_request(
        system_prompt="sys",
        messages=[Message(role="user", content="Hi")],
        stream=True,
    )
    assert payload["stream"] is True

    lines = [
        'data: {"type":"message_start","message":{"model":"claude-sonnet-4-20250514","usage":{"input_tokens":12}}}',
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Analyzing "}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"markdown."}}',
        'data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}',
        'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"### Hello\\nWorld"}}',
        'data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_7","name":"request_mode_switch","input":{}}}',
        'data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"target_mode\\":\\"base\\"}"}}',
        'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":19}}',
        'data: {"type":"message_stop"}',
    ]
    seen: list[StreamChunk] = []
    resp = provider.parse_sse_lines(lines, on_chunk=seen.append)

    assert resp.thinking == "Analyzing markdown."
    assert resp.content == "### Hello\nWorld"
    assert resp.stop_reason == "tool_use"
    assert resp.usage == {"prompt_tokens": 12, "completion_tokens": 19}
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "request_mode_switch"
    assert resp.tool_calls[0].arguments == {"target_mode": "base"}
    assert [c.kind for c in seen if c.kind != "tool_call"] == ["thinking", "thinking", "content"]
    assert any(c.kind == "tool_call" and c.tool_name == "request_mode_switch" for c in seen)


def test_gemini_sse_streaming_uses_header_and_parses_thought_and_text_parts() -> None:
    provider = GeminiCompatibleProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-pro",
        api_key="AIza-secret-key",
    )
    url, headers, _ = provider.build_request(
        system_prompt="sys",
        messages=[Message(role="user", content="Hi")],
        stream=True,
    )
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    assert "AIza-secret-key" not in url
    assert headers["x-goog-api-key"] == "AIza-secret-key"

    lines = [
        'data: {"modelVersion":"gemini-2.5-pro","candidates":[{"content":{"parts":[{"text":"Thinking step...","thought":true}]}}]}',
        'data: {"modelVersion":"gemini-2.5-pro","candidates":[{"content":{"parts":[{"text":"`ok`"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":4,"thoughtsTokenCount":11,"totalTokenCount":20}}',
    ]
    seen: list[StreamChunk] = []
    resp = provider.parse_sse_lines(lines, on_chunk=seen.append)

    assert resp.thinking == "Thinking step..."
    assert resp.content == "`ok`"
    assert resp.stop_reason == "STOP"
    assert resp.usage["reasoning_tokens"] == 11
    assert [c.kind for c in seen] == ["thinking", "content"]


class _StreamingStubProvider(LLMProvider):
    """Deterministic streaming provider for ModeManager streaming tests."""

    def __init__(self) -> None:
        super().__init__(base_url="http://local", model="gpt-4o", api_key="")
        self.stream_calls = 0
        self.complete_calls = 0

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
        self.complete_calls += 1
        return LLMResponse(
            content="**Batch** reply",
            thinking="Batch reasoning",
            model=self.model,
        )

    async def stream_complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_chunk=None,
    ) -> LLMResponse:
        self.stream_calls += 1
        chunks = [
            StreamChunk(kind="thinking", text="Inspecting \x1b[31msecret-token-9999\x1b[0m..."),
            StreamChunk(kind="content", text="## Answer\n"),
            StreamChunk(kind="content", text="- Safe output"),
        ]
        if on_chunk:
            for chunk in chunks:
                on_chunk(chunk)
        return LLMResponse(
            content="## Answer\n- Safe output",
            thinking="Inspecting \x1b[31msecret-token-9999\x1b[0m...",
            model=self.model,
        )


@pytest.mark.asyncio
async def test_mode_manager_run_agent_turn_supports_selectable_streaming(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    vault.set_secret("DEMO_KEY", "secret-token-9999")
    store = DulwichConfigStore(harness_home)
    manager = ModeManager(
        harness_home=harness_home, workspace=workspace, vault=vault, git_store=store
    )
    manager.conversation.append(Message(role="user", content="Hello"))

    provider = _StreamingStubProvider()
    received: list[StreamChunk] = []
    completed_rounds: list[tuple[int, str, str]] = []

    turn_stream = await manager.run_agent_turn(
        provider=provider,
        stream=True,
        on_stream_chunk=received.append,
        on_round_complete=lambda idx, th, txt: completed_rounds.append((idx, th, txt)),
    )
    assert provider.stream_calls == 1
    assert provider.complete_calls == 0
    assert turn_stream.final_text == "## Answer\n- Safe output"
    assert all("secret-token-9999" not in c.text and "\x1b" not in c.text for c in received)
    assert "[REDACTED_SECRET]" in completed_rounds[0][1]

    turn_batch = await manager.run_agent_turn(provider=provider, stream=False)
    assert provider.complete_calls == 1
    assert turn_batch.final_text == "**Batch** reply"


def test_markdown_message_boxes_sanitize_and_render_markdown() -> None:
    md_renderable = build_markdown_renderable("# Title\n\n- **Bold**\n\x1b]8;;https://evil.test\x07click\x1b]8;;\x07")
    assert md_renderable.hyperlinks is False

    user_box = UserMessageBox("**User** `prompt`\x1b[31m!")
    assert user_box.markdown_text == "**User** `prompt`!"

    think_box = ThinkingMessageBox(streaming=True)
    think_box.append_chunk("1. First step\n")
    think_box.append_chunk("2. Second step")
    assert think_box.is_streaming is True
    assert "1. First step" in think_box.markdown_text
    think_box.mark_complete(subtitle=" reasoning · 0.4s ")
    assert think_box.is_streaming is False

    resp_box = AssistantResponseBox(mode_name="base", streaming=True)
    resp_box.append_chunk("## Summary\n\n```python\nprint('hi')\n```")
    resp_box.mark_complete()
    assert resp_box.is_streaming is False
    assert "## Summary" in resp_box.markdown_text


@pytest.mark.asyncio
async def test_tui_stream_toggle_and_markdown_boxes(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert app.settings.llm.stream_enabled is True
        assert "v0.1.11" in app._format_status_bar()
        assert "STREAM: on" in app._format_status_bar()

        await pilot.press("f7")
        await pilot.pause()
        assert app.settings.llm.stream_enabled is False
        assert "STREAM: off" in app._format_status_bar()

        await app._handle_slash_command("/stream on")
        await pilot.pause()
        assert app.settings.llm.stream_enabled is True

        app._append_user_box("Hello **Markdown**!")
        think_box = app._append_thinking_box("- Step 1", streaming=False)
        app._append_assistant_box("### Ready\n\n- Item A", streaming=False)
        await pilot.pause()

        assert len(app.query(UserMessageBox)) == 1
        assert len(app.query(ThinkingMessageBox)) == 1
        assert len(app.query(AssistantResponseBox)) == 1
        assert think_box.display is True

        app.action_toggle_thinking()
        await pilot.pause()
        assert think_box.display is False

        app.action_toggle_thinking()
        await pilot.pause()
        assert think_box.display is True
