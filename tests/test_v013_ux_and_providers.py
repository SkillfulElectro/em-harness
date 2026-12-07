"""Comprehensive tests for EM Harness v0.1.3: tool animations, human approval view, and multi-provider/model settings."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from textual.widgets import Button, Input

from em_harness import __version__
from em_harness.cli import main as cli_main
from em_harness.config import (
    HarnessSettings,
    ModelEntry,
    ProviderProfile,
    load_settings,
    save_settings,
)
from em_harness.llm.anthropic_compat import AnthropicCompatibleProvider
from em_harness.llm.base import LLMProvider, LLMResponse, Message, StreamChunk, ToolCall, ToolDefinition
from em_harness.llm.gemini_compat import GeminiCompatibleProvider
from em_harness.llm.openai_compat import OpenAICompatibleProvider
from em_harness.security.approval import ToolSafetyInfo
from em_harness.security.secrets import SecretVault
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.approval_format import (
    format_raw_json_preview,
    format_tool_approval_markdown,
    format_tool_approval_summary,
)
from em_harness.tui.modals import SettingsModal, ToolApprovalModal
from em_harness.tui.widgets import PromptTextArea, ToolActivityBox


async def _wait_until(predicate, pilot, *, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("Timed out waiting for TUI condition")
        await pilot.pause(0.02)


def test_release_version_is_0_1_4() -> None:
    assert __version__ == "0.1.11"
    pyproject_text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert 'version = "0.1.11"' in pyproject_text


def test_tool_call_stream_chunks_emitted_across_all_three_providers() -> None:
    # OpenAI SSE
    oa = OpenAICompatibleProvider(base_url="https://api.openai.com/v1", model="gpt-4o", api_key="sk")
    oa_chunks: list[StreamChunk] = []
    oa_resp = oa.parse_sse_lines(
        [
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"write_file","arguments":""}}]},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"path\\":\\"a.py\\",\\"content\\":\\"hi\\"}"}}]},"finish_reason":"tool_calls"}]}',
            "data: [DONE]",
        ],
        on_chunk=oa_chunks.append,
    )
    assert oa_resp.tool_calls[0].name == "write_file"
    assert any(c.kind == "tool_call" and c.tool_name == "write_file" for c in oa_chunks)
    assert any(c.kind == "tool_call" and "a.py" in c.text for c in oa_chunks)

    # Anthropic SSE
    ant = AnthropicCompatibleProvider(
        base_url="https://api.anthropic.com/v1", model="claude-sonnet-4-20250514", api_key="sk"
    )
    ant_chunks: list[StreamChunk] = []
    ant_resp = ant.parse_sse_lines(
        [
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"shell","input":{}}}',
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"command\\":\\"pytest\\"}"}}',
            'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"}}',
        ],
        on_chunk=ant_chunks.append,
    )
    assert ant_resp.tool_calls[0].name == "shell"
    assert any(c.kind == "tool_call" and c.tool_name == "shell" for c in ant_chunks)
    assert any(c.kind == "tool_call" and "pytest" in c.text for c in ant_chunks)

    # Gemini SSE
    gem = GeminiCompatibleProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-pro",
        api_key="AIza-test",
    )
    gem_chunks: list[StreamChunk] = []
    gem_resp = gem.parse_sse_lines(
        [
            'data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"edit_file","args":{"path":"x.py","edits":[]}}}]},"finishReason":"STOP"}]}',
        ],
        on_chunk=gem_chunks.append,
    )
    assert gem_resp.tool_calls[0].name == "edit_file"
    assert any(c.kind == "tool_call" and c.tool_name == "edit_file" for c in gem_chunks)


def test_human_readable_approval_formatter_renders_diffs_code_and_redacts_secrets(tmp_path: Path) -> None:
    vault = SecretVault(fallback_path=tmp_path / "vault.json", use_keyring=False)
    vault.set_secret("DEMO_TOKEN", "sk-super-secret-value-42")

    # 1. edit_file produces unified diff instead of raw escaped JSON
    edit_md = format_tool_approval_markdown(
        "edit_file",
        {
            "path": "src/app.py",
            "edits": [
                {
                    "oldText": "def greet():\n    return 'old'\n",
                    "newText": "def greet():\n    return 'new'\n",
                }
            ],
        },
        vault=vault,
    )
    assert "### Edit File" in edit_md
    assert "`src/app.py`" in edit_md
    assert "```diff" in edit_md
    assert "-    return 'old'" in edit_md
    assert "+    return 'new'" in edit_md
    assert '"oldText"' not in edit_md

    # 2. write_file renders syntax-highlighted code with real newlines & secret redaction
    write_md = format_tool_approval_markdown(
        "write_file",
        {
            "path": "scripts/run.py",
            "content": "TOKEN = 'sk-super-secret-value-42'\nprint('\x1b[31mhi\x1b[0m')\n",
        },
        vault=vault,
    )
    assert "```python" in write_md
    assert "sk-super-secret-value-42" not in write_md
    assert "[REDACTED_SECRET]" in write_md
    assert "\x1b" not in write_md

    # 3. shell renders bash code block and summary
    shell_md = format_tool_approval_markdown(
        "shell",
        {"command": "rm -rf build && pytest -v", "cwd": "packages/core"},
        vault=vault,
    )
    assert "### Run Shell Command" in shell_md
    assert "```bash" in shell_md
    assert "packages/core" in shell_md
    assert "Run shell command:" in format_tool_approval_summary("shell", {"command": "pytest -v"}, vault=vault)

    # 4. custom tool renders structured readable arguments + raw json redacts secrets
    custom_md = format_tool_approval_markdown(
        "deploy_release",
        {"environment": "staging", "notes": "Line 1\nLine 2", "dry_run": True},
        safety=ToolSafetyInfo(risk="custom", is_safe=False, reason="Custom tool"),
        vault=vault,
    )
    assert "### Tool Call: `deploy_release`" in custom_md
    assert "**Environment**: `staging`" in custom_md
    assert "**Dry run**: **Yes**" in custom_md
    raw_preview = format_raw_json_preview({"secret": "sk-super-secret-value-42"}, vault=vault)
    assert "sk-super-secret-value-42" not in raw_preview
    assert "[REDACTED_SECRET]" in raw_preview


def test_multi_provider_and_multi_model_settings_with_distinct_context_windows(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"

    # Legacy v0.1.2 settings.json automatically migrates to providers list
    legacy_path = harness_home / "settings.json"
    harness_home.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        json.dumps(
            {
                "llm": {
                    "provider": "openai",
                    "base_url": "https://api.openai.com/v1",
                    "model": "gpt-4o",
                    "api_key_ref": "${secret:OPENAI_API_KEY}",
                },
                "model_context_windows": {"gpt-4o": 128000},
            }
        ),
        encoding="utf-8",
    )
    migrated = load_settings(harness_home)
    assert len(migrated.providers) == 1
    assert migrated.active_provider_id == migrated.providers[0].id
    assert migrated.llm.model == "gpt-4o"

    # Add multiple providers per server type, each with multiple models & different context windows
    settings = HarnessSettings(
        providers=[
            ProviderProfile(
                id="openai-cloud",
                name="OpenAI Cloud",
                provider="openai",
                base_url="https://api.openai.com/v1",
                api_key_ref="${secret:OPENAI_API_KEY}",
                models=[
                    ModelEntry(model_id="gpt-4o", context_window_tokens=128_000),
                    ModelEntry(model_id="gpt-4.1", context_window_tokens=1_047_576),
                ],
                active_model="gpt-4o",
            ),
            ProviderProfile(
                id="local-ollama",
                name="Local Ollama",
                provider="openai",
                base_url="http://localhost:11434/v1",
                api_key_ref="",
                models=[
                    ModelEntry(model_id="qwen2.5-coder:32b", context_window_tokens=32_768),
                    ModelEntry(model_id="deepseek-r1:14b", context_window_tokens=65_536),
                ],
                active_model="qwen2.5-coder:32b",
            ),
            ProviderProfile(
                id="anthropic-direct",
                name="Anthropic Direct",
                provider="anthropic",
                base_url="https://api.anthropic.com/v1",
                api_key_ref="${secret:ANTHROPIC_API_KEY}",
                models=[
                    ModelEntry(model_id="claude-sonnet-4-20250514", context_window_tokens=200_000),
                    ModelEntry(model_id="claude-opus-4-20250514", context_window_tokens=200_000),
                ],
                active_model="claude-sonnet-4-20250514",
            ),
            ProviderProfile(
                id="anthropic-proxy",
                name="Corp Anthropic Proxy",
                provider="anthropic",
                base_url="https://llm.internal/anthropic/v1",
                api_key_ref="${secret:CORP_ANTHROPIC_KEY}",
                models=[
                    ModelEntry(model_id="claude-sonnet-4-20250514", context_window_tokens=64_000),
                ],
                active_model="claude-sonnet-4-20250514",
            ),
            ProviderProfile(
                id="gemini-direct",
                name="Google Gemini",
                provider="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta",
                api_key_ref="${secret:GEMINI_API_KEY}",
                models=[
                    ModelEntry(model_id="gemini-2.5-pro", context_window_tokens=1_048_576),
                    ModelEntry(model_id="gemini-2.5-flash", context_window_tokens=512_000),
                ],
                active_model="gemini-2.5-pro",
            ),
        ],
        active_provider_id="openai-cloud",
    )
    save_settings(settings, harness_home=harness_home)
    reloaded = load_settings(harness_home)

    assert len(reloaded.list_providers("openai")) == 2
    assert len(reloaded.list_providers("anthropic")) == 2
    assert len(reloaded.list_providers("gemini")) == 1

    # Switching models on same provider updates context window
    assert reloaded.llm.model == "gpt-4o"
    assert reloaded.llm.context_window_tokens == 128_000
    reloaded.set_active_model("gpt-4.1")
    assert reloaded.llm.model == "gpt-4.1"
    assert reloaded.llm.context_window_tokens == 1_047_576

    # Same model name on two different Anthropic providers keeps distinct context windows
    reloaded.set_active_provider("anthropic-direct")
    assert reloaded.llm.context_window_tokens == 200_000
    reloaded.set_active_provider("anthropic-proxy")
    assert reloaded.llm.context_window_tokens == 64_000

    # Raw API keys remain forbidden on ProviderProfile
    with pytest.raises(ValueError, match="raw secrets are forbidden"):
        ProviderProfile(
            id="bad",
            name="Bad",
            provider="openai",
            base_url="https://api.openai.com/v1",
            api_key_ref="sk-raw-leak-1234",
        )


def test_cli_multi_provider_and_model_commands(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    assert (
        cli_main(
            [
                "--harness-home",
                str(harness_home),
                "provider",
                "set",
                "--provider",
                "openai",
                "--profile-id",
                "ollama-local",
                "--name",
                "Local Ollama",
                "--base-url",
                "http://localhost:11434/v1",
                "--model",
                "qwen2.5:14b",
                "--secret",
                "",
                "--context-window",
                "32768",
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "--harness-home",
                str(harness_home),
                "provider",
                "add-model",
                "ollama-local",
                "--model",
                "llama3.3:70b",
                "--context-window",
                "131072",
                "--activate",
            ]
        )
        == 0
    )
    loaded = load_settings(harness_home)
    assert loaded.active_provider_id == "ollama-local"
    assert loaded.llm.model == "llama3.3:70b"
    assert loaded.llm.context_window_tokens == 131072
    assert len(loaded.get_active_provider().models) == 2

    assert (
        cli_main(
            [
                "--harness-home",
                str(harness_home),
                "provider",
                "use",
                "ollama-local",
                "--model",
                "qwen2.5:14b",
            ]
        )
        == 0
    )
    loaded2 = load_settings(harness_home)
    assert loaded2.llm.model == "qwen2.5:14b"
    assert loaded2.llm.context_window_tokens == 32768


class _SlowToolStreamingProvider(LLMProvider):
    """Streams tool call chunks slowly so tests can observe the live ToolActivityBox animation."""

    def __init__(self) -> None:
        super().__init__(base_url="http://local", model="gpt-4o", api_key="")
        self.calls = 0
        self.tool_chunk_started = asyncio.Event()
        self.release_tool_stream = asyncio.Event()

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
        return LLMResponse(content="done", model=self.model)

    async def stream_complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_chunk=None,
    ) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            if on_chunk:
                on_chunk(StreamChunk(kind="tool_call", text="", tool_name="write_file", tool_call_id="tc_1"))
                on_chunk(
                    StreamChunk(
                        kind="tool_call",
                        text='{"path":"demo.py","content":"print(1)"}',
                        tool_name="write_file",
                        tool_call_id="tc_1",
                    )
                )
            self.tool_chunk_started.set()
            await self.release_tool_stream.wait()
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc_1",
                        name="write_file",
                        arguments={"path": "demo.py", "content": "print(1)\n"},
                    )
                ],
                model=self.model,
            )
        return LLMResponse(content="All done.", model=self.model)


@pytest.mark.asyncio
async def test_tui_shows_tool_animation_and_human_readable_approval_modal(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    provider = _SlowToolStreamingProvider()
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home, initial_mode="agent")
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]

    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        inp = app.query_one("#prompt-input", PromptTextArea)
        inp.value = "Write demo.py"
        await pilot.press("enter")

        await asyncio.wait_for(provider.tool_chunk_started.wait(), timeout=5.0)
        await _wait_until(
            lambda: bool(list(app.query(ToolActivityBox)))
            and list(app.query(ToolActivityBox))[0].is_animating,
            pilot,
            timeout=5.0,
        )

        # Animated ToolActivityBox is mounted and actively animating while tool call streams!
        activity_boxes = list(app.query(ToolActivityBox))
        assert len(activity_boxes) == 1
        assert activity_boxes[0].phase == "generating"
        assert activity_boxes[0].is_animating is True
        assert "write_file" in activity_boxes[0].tool_names
        assert activity_boxes[0].arg_chars > 0
        assert "Generating tool call: write_file" in app._render_banner_text()

        # Release stream -> ToolApprovalModal opens with human-readable Markdown by default
        provider.release_tool_stream.set()
        await _wait_until(
            lambda: isinstance(app.screen, ToolApprovalModal)
            and bool(list(app.screen.query("#toggle-raw-json")))
            and app.screen.query_one("#toggle-raw-json", Button).region.width > 0,
            pilot,
            timeout=5.0,
        )
        await pilot.pause()

        modal = app.screen
        assert isinstance(modal, ToolApprovalModal)
        assert modal.showing_raw_json is False
        assert "### Write File" in modal.human_markdown
        assert "```python" in modal.human_markdown

        # Toggle raw JSON view and back cleanly (wait past Textual's 0.5s click chain / active window)
        await pilot.click("#toggle-raw-json")
        await pilot.pause(0.55)
        assert modal.showing_raw_json is True
        await pilot.click("#toggle-raw-json")
        await pilot.pause(0.55)
        assert modal.showing_raw_json is False

        # Approve and verify clean completion
        await pilot.click("#approve")
        await _wait_until(lambda: not app._busy, pilot, timeout=5.0)
        await pilot.pause()
        assert (workspace / "demo.py").read_text(encoding="utf-8") == "print(1)\n"
        assert activity_boxes[0].is_animating is False


@pytest.mark.asyncio
async def test_tui_settings_modal_creates_multiple_providers_and_models(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await pilot.click("#btn-settings")
        await pilot.pause()
        assert isinstance(app.screen, SettingsModal)

        # Add a second OpenAI-compatible provider (e.g., Local Ollama) with 2 models & diff context sizes
        await pilot.click("#btn-add-provider")
        await pilot.pause()

        app.screen.query_one("#set-provider-name", Input).value = "Local Ollama"
        app.screen.query_one("#set-base-url", Input).value = "http://localhost:11434/v1"
        app.screen.query_one("#set-secret-ref", Input).value = ""
        app.screen.query_one("#set-model", Input).value = "qwen2.5-coder:32b"
        app.screen.query_one("#set-context-window", Input).value = "32768"
        app.screen.query_one("#btn-upsert-model", Button).scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click("#btn-upsert-model")
        await pilot.pause(0.55)

        app.screen.query_one("#set-model", Input).value = "deepseek-r1:14b"
        app.screen.query_one("#set-context-window", Input).value = "65536"
        app.screen.query_one("#btn-upsert-model", Button).scroll_visible(animate=False)
        await pilot.pause(0.1)
        await pilot.click("#btn-upsert-model")
        await pilot.pause(0.55)

        await pilot.click("#save")
        await pilot.pause()

        reloaded = load_settings(harness_home)
        assert len(reloaded.providers) == 2
        active = reloaded.get_active_provider()
        assert active.name == "Local Ollama"
        assert active.active_model == "deepseek-r1:14b"
        assert reloaded.llm.context_window_tokens == 65536
        assert app._current_context_window() == 65536

        # Switch model via /model slash command and confirm context window changes immediately
        await app._handle_slash_command("/model qwen2.5-coder:32b")
        await pilot.pause()
        assert app.settings.llm.model == "qwen2.5-coder:32b"
        assert app._current_context_window() == 32768
