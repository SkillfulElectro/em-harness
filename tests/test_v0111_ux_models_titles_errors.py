"""Regression and feature tests for EM Harness v0.1.11.

Covers:
1. Version bump to v0.1.11 (package, pyproject.toml, README highlights).
2. Descriptive, borderless single-row message action buttons (CompactActionButton).
3. Live API model discovery & metadata parsing (OpenAI/OpenRouter/llama.cpp, Anthropic, Gemini)
   plus SettingsModal fetch/select/import integration.
4. Automatic ChatGPT-style chat naming on the first message (LLM + local fallback),
   header display, persistence, /rename, and customization-mode isolation.
5. Detailed API error reporting (HTTP status + JSON error bodies, mid-stream SSE error events,
   and empty-string httpx Timeout/ConnectError exceptions never rendering bare '[error]').
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from textual.widgets import Button, Input, Select, Static

from em_harness import __version__
from em_harness.config import load_settings
from em_harness.history.store import ChatHistoryStore
from em_harness.llm import (
    AnthropicCompatibleProvider,
    DiscoveredModel,
    GeminiCompatibleProvider,
    LLMProvider,
    LLMResponse,
    Message,
    OpenAICompatibleProvider,
    ProviderAPIError,
    clean_generated_title,
    derive_fallback_title,
    extract_api_error_detail,
    fetch_provider_models,
    format_api_error,
    generate_chat_title,
)
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import ChatHistoryModal, SettingsModal
from em_harness.tui.widgets import (
    CompactActionButton,
    SystemNoticeBox,
    ToolActivityBox,
)


def test_v0111_version_metadata() -> None:
    assert __version__ == "0.1.11"
    repo_root = Path(__file__).resolve().parent.parent
    assert 'version = "0.1.11"' in (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert "### v0.1.11 Highlights" in readme
    assert "v0.1.11" in readme


# ---------------------------------------------------------------------------
# 1. Descriptive, visible message action buttons
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_message_action_buttons_are_descriptive_and_borderless(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)

    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()

        user_box = app._append_user_box("Check buttons")
        think_box = app._append_thinking_box("Reasoning step", streaming=False)
        asst_box = app._append_assistant_box("Done.", streaming=False)
        notice_box = SystemNoticeBox("[info] Ready", level="info")
        app._append_chat_widget(notice_box)
        tool_box = ToolActivityBox(phase="done", tool_name="read_file")
        tool_box.mark_complete("✓ Finished")
        app._append_chat_widget(tool_box)
        await pilot.pause()

        for box in (user_box, think_box, asst_box):
            sel_btn = box.query_one(".msg-select-btn", Button)
            copy_btn = box.query_one(".msg-copy-btn", Button)
            assert isinstance(sel_btn, CompactActionButton)
            assert isinstance(copy_btn, CompactActionButton)
            assert str(sel_btn.label) == "Select Text"
            assert str(copy_btn.label) == "Copy Message"
            assert sel_btn.region.height == 1
            assert copy_btn.region.height == 1
            assert sel_btn.styles.border_top[0] in ("", "none")
            assert sel_btn.styles.border_bottom[0] in ("", "none")
            assert copy_btn.styles.border_top[0] in ("", "none")
            assert copy_btn.styles.border_bottom[0] in ("", "none")

        await asst_box.toggle_select_view()
        await pilot.pause()
        assert str(asst_box.query_one(".msg-select-btn", Button).label) == "Hide Text"
        await asst_box.toggle_select_view()
        await pilot.pause()
        assert str(asst_box.query_one(".msg-select-btn", Button).label) == "Select Text"

        notice_btn = notice_box.query_one(".notice-copy-btn", Button)
        tool_btn = tool_box.query_one(".activity-copy-btn", Button)
        assert str(notice_btn.label) == "Copy Notice"
        assert str(tool_btn.label) == "Copy Activity"
        assert notice_btn.region.height == 1
        assert tool_btn.region.height == 1


# ---------------------------------------------------------------------------
# 2. Live API model discovery & metadata + SettingsModal UI
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_provider_models_openai_llamacpp_anthropic_gemini() -> None:
    # 1. OpenAI-compatible (OpenRouter + llama.cpp meta + /props fallback)
    def _openai_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "openrouter/claude-sonnet",
                            "name": "Claude Sonnet",
                            "owned_by": "anthropic",
                            "context_length": 200000,
                            "top_provider": {"max_completion_tokens": 16384},
                            "description": "Balanced reasoning model",
                        },
                        {
                            "id": "/models/Inkling-2-Mini.gguf",
                            "owned_by": "llamacpp",
                        },
                    ]
                },
            )
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={"default_generation_settings": {"n_ctx": 131072}},
            )
        return httpx.Response(404)

    oa_models = await fetch_provider_models(
        provider="openai",
        base_url="http://127.0.0.1:8080/v1",
        api_key="",
        http_transport=httpx.MockTransport(_openai_handler),
    )
    assert len(oa_models) == 2
    assert oa_models[0].model_id == "openrouter/claude-sonnet"
    assert oa_models[0].context_window_tokens == 200000
    assert oa_models[0].max_output_tokens == 16384
    assert oa_models[0].owned_by == "anthropic"
    assert oa_models[1].model_id == "/models/Inkling-2-Mini.gguf"
    assert oa_models[1].context_window_tokens == 131072

    # 2. Anthropic-compatible
    def _anthropic_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-api-key") == "sk-ant-test"
        assert request.headers.get("anthropic-version") == "2023-06-01"
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "claude-sonnet-4-20250514",
                        "display_name": "Claude Sonnet 4",
                        "max_input_tokens": 200000,
                        "max_tokens": 64000,
                    }
                ]
            },
        )

    ant_models = await fetch_provider_models(
        provider="anthropic",
        base_url="https://api.anthropic.com/v1",
        api_key="sk-ant-test",
        http_transport=httpx.MockTransport(_anthropic_handler),
    )
    assert len(ant_models) == 1
    assert ant_models[0].model_id == "claude-sonnet-4-20250514"
    assert ant_models[0].display_name == "Claude Sonnet 4"
    assert ant_models[0].context_window_tokens == 200000
    assert ant_models[0].max_output_tokens == 64000

    # 3. Gemini-compatible (header auth only, strips models/ prefix, filters generateContent)
    def _gemini_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-goog-api-key") == "gm-secret"
        assert "key=" not in str(request.url)
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "models/gemini-2.5-pro",
                        "displayName": "Gemini 2.5 Pro",
                        "description": "Flagship multimodal reasoning",
                        "inputTokenLimit": 1048576,
                        "outputTokenLimit": 65536,
                        "supportedGenerationMethods": ["generateContent", "countTokens"],
                    },
                    {
                        "name": "models/text-embedding-004",
                        "displayName": "Embedding",
                        "inputTokenLimit": 2048,
                        "supportedGenerationMethods": ["embedContent"],
                    },
                ]
            },
        )

    gem_models = await fetch_provider_models(
        provider="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        api_key="gm-secret",
        http_transport=httpx.MockTransport(_gemini_handler),
    )
    assert len(gem_models) == 1
    assert gem_models[0].model_id == "gemini-2.5-pro"
    assert gem_models[0].context_window_tokens == 1048576
    assert gem_models[0].max_output_tokens == 65536


@pytest.mark.asyncio
async def test_settings_modal_fetches_and_imports_models_from_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    discovered = [
        DiscoveredModel(
            model_id="qwen2.5-coder-32b",
            display_name="Qwen 2.5 Coder 32B",
            context_window_tokens=65536,
            max_output_tokens=8192,
            owned_by="local",
            description="Code specialist model",
        ),
        DiscoveredModel(
            model_id="llama-3.3-70b",
            context_window_tokens=131072,
            max_output_tokens=4096,
            owned_by="meta",
        ),
    ]

    async def _fake_fetch(**_kwargs: Any) -> list[DiscoveredModel]:
        return discovered

    monkeypatch.setattr("em_harness.tui.modals.fetch_provider_models", _fake_fetch)

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    async with app.run_test(size=(140, 48)) as pilot:
        await pilot.pause()
        app.action_open_settings()
        await pilot.pause()
        assert isinstance(app.screen, SettingsModal)

        fetch_btn = app.screen.query_one("#btn-fetch-models", Button)
        fetch_btn.scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click("#btn-fetch-models")
        if app.screen._fetch_models_task is not None:
            await app.screen._fetch_models_task
        await pilot.pause()

        assert app.screen.query_one("#set-model", Input).value == "qwen2.5-coder-32b"
        assert app.screen.query_one("#set-context-window", Input).value == "65536"
        assert app.screen.query_one("#set-max-tokens", Input).value == "8192"
        details_text = str(app.screen.query_one("#set-fetched-model-details", Static).render())
        assert "65,536 tokens" in details_text
        assert "Code specialist model" in details_text

        # Bulk import all fetched models and save
        add_all_btn = app.screen.query_one("#btn-add-all-fetched", Button)
        assert add_all_btn.disabled is False
        add_all_btn.scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click("#btn-add-all-fetched")
        await pilot.pause()

        save_btn = app.screen.query_one("#save", Button)
        save_btn.scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click("#save")
        await pilot.pause()

        reloaded = load_settings(harness_home)
        active = reloaded.get_active_provider()
        by_id = {m.model_id: m for m in active.models}
        assert "qwen2.5-coder-32b" in by_id
        assert by_id["qwen2.5-coder-32b"].context_window_tokens == 65536
        assert by_id["qwen2.5-coder-32b"].max_tokens == 8192
        assert "llama-3.3-70b" in by_id
        assert by_id["llama-3.3-70b"].context_window_tokens == 131072


# ---------------------------------------------------------------------------
# 3. Automatic ChatGPT-style chat naming on first message
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_title_generation_cleaning_and_live_provider() -> None:
    assert clean_generated_title('<think>hmm</think>\n"Python Async Queue Debugging."') == (
        "Python Async Queue Debugging"
    )
    assert clean_generated_title("Title: Fix OAuth Token Refresh") == "Fix OAuth Token Refresh"
    assert derive_fallback_title("can you please help me fix nginx reverse proxy 502 error?") == (
        "Fix nginx reverse proxy 502 error"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["messages"][-1]["role"] == "user"
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o",
                "choices": [
                    {"message": {"role": "assistant", "content": '"Docker Compose Build Fix"'}}
                ],
            },
        )

    provider = OpenAICompatibleProvider(
        base_url="http://127.0.0.1:8080/v1",
        model="gpt-4o",
        api_key="",
        http_transport=httpx.MockTransport(_handler),
    )
    title = await generate_chat_title(provider, "Why is my docker compose build failing on arm64?")
    assert title == "Docker Compose Build Fix"


class _TitleGeneratingProvider(LLMProvider):
    def build_request(self, *, system_prompt: str, messages: list[Message], tools=None):
        return "http://mock/v1/chat/completions", {}, {}

    def parse_response(self, data: dict[str, Any]) -> LLMResponse:
        return LLMResponse(content="ok", model=self.model)

    async def complete(self, *, system_prompt: str, messages: list[Message], tools=None) -> LLMResponse:
        return LLMResponse(content="Here is how to configure pytest fixtures.", model=self.model)

    async def generate_title(self, *, system_prompt: str, user_prompt: str) -> str:
        return "Pytest Fixture Configuration Guide"


@pytest.mark.asyncio
async def test_first_message_names_chat_and_displays_in_header_and_history(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    provider = _TitleGeneratingProvider(base_url="http://mock/v1", model="gpt-4o", api_key="")
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]

    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await app._submit_prompt_text("How do I share pytest fixtures across multiple modules?")
        if app._active_turn_task is not None:
            await app._active_turn_task
        if app._title_task is not None:
            await app._title_task
        await pilot.pause()

        assert app.active_session_id is not None
        meta = app.history_store.get_session_meta(app.active_session_id)
        assert meta is not None
        assert meta.title == "Pytest Fixture Configuration Guide"

        header = app._format_model_context_bar()
        assert len(header.splitlines()) == 2
        assert "Chat: Pytest Fixture Configuration Guide" in header.splitlines()[1]

        # /rename updates persisted title and header
        await app._submit_prompt_text("/rename Custom Fixture Notes")
        await pilot.pause()
        meta_after = app.history_store.get_session_meta(app.active_session_id)
        assert meta_after is not None
        assert meta_after.title == "Custom Fixture Notes"
        assert "Chat: Custom Fixture Notes" in app._format_model_context_bar()

        # F5 Chats modal displays the named chat
        app.action_open_chats()
        await pilot.pause()
        assert isinstance(app.screen, ChatHistoryModal)


# ---------------------------------------------------------------------------
# 4. Detailed API error reporting (never bare '[error]')
# ---------------------------------------------------------------------------


def test_api_error_extraction_and_empty_exception_formatting() -> None:
    oa_body = json.dumps(
        {
            "error": {
                "message": "Incorrect API key provided: sk-***",
                "type": "invalid_request_error",
                "code": "invalid_api_key",
            }
        }
    )
    assert "Incorrect API key provided" in extract_api_error_detail(oa_body)
    assert "invalid_api_key" in extract_api_error_detail(oa_body)

    ant_body = json.dumps(
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    )
    assert "overloaded_error: Overloaded" in extract_api_error_detail(ant_body)

    gem_body = json.dumps(
        {"error": {"code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT"}}
    )
    assert "API key not valid." in extract_api_error_detail(gem_body)

    # Empty-string ReadTimeout / ConnectError / TimeoutError must produce rich descriptions
    req = httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions")
    timeout_msg = format_api_error(
        httpx.ReadTimeout("", request=req),
        provider="openai",
        model="local-gguf",
    )
    assert "ReadTimeout" in timeout_msg
    assert "http://127.0.0.1:8080/v1/chat/completions" in timeout_msg
    assert "Timeout" in timeout_msg

    conn_msg = format_api_error(
        httpx.ConnectError("", request=req),
        provider="openai",
        model="local-gguf",
    )
    assert "ConnectError" in conn_msg
    assert "connection refused" in conn_msg.lower()

    bare_msg = format_api_error(TimeoutError())
    assert "TimeoutError" in bare_msg


def test_sse_stream_error_events_raise_provider_api_error() -> None:
    oa = OpenAICompatibleProvider(base_url="http://mock/v1", model="gpt-4o", api_key="")
    with pytest.raises(ProviderAPIError, match="Context length exceeded"):
        oa.parse_sse_lines(
            ['data: {"error":{"message":"Context length exceeded","type":"invalid_request_error"}}']
        )

    ant = AnthropicCompatibleProvider(base_url="http://mock/v1", model="claude-sonnet-4", api_key="")
    with pytest.raises(ProviderAPIError, match="Overloaded"):
        ant.parse_sse_lines(
            ['data: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}']
        )

    gem = GeminiCompatibleProvider(base_url="http://mock/v1beta", model="gemini-2.5-pro", api_key="")
    with pytest.raises(ProviderAPIError, match="Quota exceeded"):
        gem.parse_sse_lines(
            ['data: {"error":{"code":429,"message":"Quota exceeded","status":"RESOURCE_EXHAUSTED"}}']
        )


class _FailingTimeoutProvider(LLMProvider):
    def build_request(self, *, system_prompt: str, messages: list[Message], tools=None):
        return "http://127.0.0.1:8080/v1/chat/completions", {}, {}

    def parse_response(self, data: dict[str, Any]) -> LLMResponse:
        return LLMResponse(content="", model=self.model)

    async def complete(self, *, system_prompt: str, messages: list[Message], tools=None) -> LLMResponse:
        req = httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions")
        raise httpx.ReadTimeout("", request=req)


@pytest.mark.asyncio
async def test_tui_displays_full_api_error_instead_of_bare_error_tag(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    app.settings.llm.stream_enabled = False
    failing = _FailingTimeoutProvider(
        base_url="http://127.0.0.1:8080/v1",
        model="gpt-4o",
        api_key="",
    )
    app._create_llm_provider = lambda: failing  # type: ignore[method-assign]

    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await app._submit_prompt_text("hello")
        if app._active_turn_task is not None:
            await app._active_turn_task
        await pilot.pause()

        error_notices = [
            n.notice_text for n in app.query(SystemNoticeBox) if n.notice_level == "error"
        ]
        assert error_notices, "Expected an error notice to be rendered"
        latest = error_notices[-1]
        assert latest.strip() != "[error]"
        assert "ReadTimeout" in latest
        assert "127.0.0.1:8080" in latest
