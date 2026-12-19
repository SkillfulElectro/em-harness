"""Comprehensive tests for EM Harness v0.1.5:
- Default max output tokens equals resolved context window length
- Unconditional Compact button & /compact (works on short conversations too)
- Multi-line input & code pasting in PromptTextArea composer
- Release version bumped to v0.1.5
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from textual import events
from textual.widgets import Button, Input

from em_harness import __version__
from em_harness.cli import main as cli_main
from em_harness.config import (
    DEFAULT_FALLBACK_MAX_TOKENS,
    HarnessSettings,
    ModelEntry,
    ProviderProfile,
    ProviderSettings,
    load_settings,
)
from em_harness.llm.anthropic_compat import AnthropicCompatibleProvider
from em_harness.llm.base import LLMProvider, LLMResponse, Message, ToolDefinition
from em_harness.llm.context import ContextCompactor
from em_harness.llm.gemini_compat import GeminiCompatibleProvider
from em_harness.llm.openai_compat import OpenAICompatibleProvider
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import SettingsModal
from em_harness.tui.widgets import PromptTextArea, SystemNoticeBox, UserMessageBox


async def _wait_until(predicate, pilot, *, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("Timed out waiting for TUI condition")
        await pilot.pause(0.02)


class _EchoProvider(LLMProvider):
    """Deterministic test provider capturing submitted user prompts."""

    def __init__(self) -> None:
        super().__init__(base_url="https://mock.local/v1", model="gpt-4o", api_key="sk-test")
        self.received_messages: list[Message] = []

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
        self.received_messages = list(messages)
        return LLMResponse(
            content="Received your message.",
            model=self.model,
            usage={"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
        )


def test_release_version_is_0_1_5() -> None:
    assert __version__ == "0.4.4"
    pyproject_text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert 'version = "0.4.4"' in pyproject_text


def test_default_max_tokens_matches_context_length_across_models_and_providers() -> None:
    # Default HarnessSettings uses gpt-4o (128,000 context window)
    settings = HarnessSettings()
    assert settings.llm.model == "gpt-4o"
    assert settings.llm.max_tokens == 128_000
    assert settings.get_active_provider().max_tokens is None

    # Anthropic & Gemini models resolve > 128,000 without artificial cap
    ant = ProviderSettings(provider="anthropic", model="claude-sonnet-4-20250514")
    assert ant.max_tokens == 200_000

    gem = ProviderSettings(provider="gemini", model="gemini-2.5-pro")
    assert gem.max_tokens == 1_048_576

    # Custom model with explicit context window matches that context window
    custom = ProviderSettings(model="my-local-qwen", context_window_tokens=32_768)
    assert custom.max_tokens == 32_768

    # Unknown model without context window falls back cleanly
    unknown = ProviderSettings(model="unknown-local-model")
    assert unknown.max_tokens == DEFAULT_FALLBACK_MAX_TOKENS

    # Direct provider adapters also default max_tokens to model context length
    oa_client = OpenAICompatibleProvider(
        base_url="https://api.openai.com/v1", model="gpt-4o", api_key="sk"
    )
    assert oa_client.max_tokens == 128_000
    ant_client = AnthropicCompatibleProvider(
        base_url="https://api.anthropic.com/v1", model="claude-sonnet-4-20250514", api_key="sk"
    )
    assert ant_client.max_tokens == 200_000
    gem_client = GeminiCompatibleProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-pro",
        api_key="sk",
    )
    assert gem_client.max_tokens == 1_048_576

    # Multi-model profile dynamically tracks each model's context length when switching
    prof = ProviderProfile(
        id="local-ollama",
        name="Local Ollama",
        provider="openai",
        base_url="http://localhost:11434/v1",
        api_key_ref="",
        models=[
            ModelEntry(model_id="qwen-32k", context_window_tokens=32_768),
            ModelEntry(model_id="deepseek-64k", context_window_tokens=65_536),
            ModelEntry(model_id="capped-model", context_window_tokens=65_536, max_tokens=8_192),
        ],
        active_model="qwen-32k",
    )
    settings.upsert_provider(prof, activate=True)
    assert settings.llm.max_tokens == 32_768

    # Toggling unrelated settings via sync_from_llm does not lock auto max_tokens
    settings.llm.show_thinking = False
    settings.sync_from_llm()
    assert settings.get_active_provider().max_tokens is None

    settings.set_active_model("deepseek-64k")
    assert settings.llm.max_tokens == 65_536

    # Explicit per-model override is respected
    settings.set_active_model("capped-model")
    assert settings.llm.max_tokens == 8_192


def test_cli_provider_set_defaults_max_tokens_to_context_window(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    rc = cli_main(
        [
            "--harness-home",
            str(harness_home),
            "provider",
            "set",
            "--provider",
            "openai",
            "--profile-id",
            "local-vllm",
            "--base-url",
            "http://localhost:8000/v1",
            "--model",
            "custom-coder-32b",
            "--context-window",
            "65536",
            "--secret",
            "",
        ]
    )
    assert rc == 0
    loaded = load_settings(harness_home)
    assert loaded.llm.context_window_tokens == 65_536
    assert loaded.llm.max_tokens == 65_536


@pytest.mark.asyncio
async def test_settings_modal_defaults_max_tokens_to_context_and_accepts_override(
    tmp_path: Path,
) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        await pilot.click("#btn-settings")
        await pilot.pause()
        assert isinstance(app.screen, SettingsModal)

        max_inp = app.screen.query_one("#set-max-tokens", Input)
        assert max_inp.value == ""
        assert "128,000" in max_inp.placeholder

        # Changing context window updates placeholder and saves matching default max_tokens
        app.screen.query_one("#set-context-window", Input).value = "262144"
        await pilot.pause()
        assert "262,144" in max_inp.placeholder

        await pilot.click("#save")
        await pilot.pause()
        assert app.settings.llm.context_window_tokens == 262_144
        assert app.settings.llm.max_tokens == 262_144

        # Explicit override in SettingsModal is honored
        await pilot.click("#btn-settings")
        await pilot.pause()
        app.screen.query_one("#set-max-tokens", Input).value = "16384"
        await pilot.click("#save")
        await pilot.pause()
        assert app.settings.llm.max_tokens == 16_384


@pytest.mark.asyncio
async def test_compact_button_works_without_minimum_message_condition(tmp_path: Path) -> None:
    # 1. Pure ContextCompactor: force=True compacts even 1 or 2 messages
    compactor = ContextCompactor(threshold_ratio=0.80, keep_recent_messages=4)
    short_msgs = [
        Message(role="user", content="Here is a very long specification " * 30),
        Message(role="assistant", content="Detailed design response " * 30),
    ]
    # Full-conversation compaction summarizes all messages with zero raw recent messages retained
    auto_compacted, auto_res = await compactor.compact(
        provider=None,
        system_prompt="System",
        messages=short_msgs,
        force=False,
    )
    assert auto_res.compacted is True
    assert auto_res.messages_preserved == 0
    assert len(auto_compacted) == 1

    # Manual / forced compaction works immediately without the > keep_recent_messages condition
    compacted, forced_res = await compactor.compact(
        provider=None,
        system_prompt="System",
        messages=short_msgs,
        force=True,
    )
    assert forced_res.compacted is True
    assert forced_res.messages_compacted == 2
    assert forced_res.messages_preserved == 0
    assert len(compacted) == 1
    assert compacted[0].content.startswith("[COMPACTED CONTEXT SUMMARY (2 earlier turns)]")

    # 2. TUI Compact button compacts a 2-message conversation immediately
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    provider = _EchoProvider()
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]

    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        app.mode_manager.conversation = [
            Message(role="user", content="First long message " * 20),
            Message(role="assistant", content="First detailed answer " * 20),
        ]
        await pilot.click("#btn-compact")
        await _wait_until(
            lambda: len(app.mode_manager.conversation) == 1 and not app._compacting,
            pilot,
            timeout=5.0,
        )
        await pilot.pause()
        assert app.mode_manager.conversation[0].content.startswith("[COMPACTED CONTEXT SUMMARY")
        notices = [n.notice_text for n in app.query(SystemNoticeBox)]
        assert any("[compacted]" in n for n in notices)


@pytest.mark.asyncio
async def test_multiline_input_and_code_pasting_in_prompt_composer(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    provider = _EchoProvider()
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    app.settings.llm.stream_enabled = False
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]

    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        composer = app.query_one("#prompt-input", PromptTextArea)
        send_btn = app.query_one("#btn-stop", Button)
        assert send_btn.disabled is True

        # 1. Multi-line typing using Ctrl+J (and Shift+Enter) inserts newlines without submitting
        await pilot.press("h", "i")
        await pilot.press("ctrl+j")
        await pilot.press("l", "i", "n", "e", "2")
        await pilot.pause()
        assert composer.text == "hi\nline2"
        assert app._busy is False
        assert send_btn.disabled is False

        # 2. Pasting multi-line code via terminal bracketed Paste preserves newlines & indentation
        composer.value = ""
        await pilot.pause()
        pasted_code = (
            "// Review this snippet\r\n"
            "def greet(name: str) -> str:\r\n"
            "    if not name:\r\n"
            "        return 'hello'\r\n"
            "    return f'hello {name}'\r\n"
        )
        composer.post_message(events.Paste(pasted_code))
        await pilot.pause()

        assert app._busy is False
        assert composer.text.startswith("// Review this snippet\ndef greet(name: str) -> str:\n")
        assert "    if not name:\n        return 'hello'\n" in composer.text
        assert "\r" not in composer.text
        assert send_btn.disabled is False

        # 3. Pressing Enter submits the entire multi-line code snippet (NOT treated as slash command!)
        await pilot.press("enter")
        await _wait_until(lambda: not app._busy and len(app.mode_manager.conversation) >= 2, pilot, timeout=5.0)
        await pilot.pause()

        assert composer.text == ""
        assert send_btn.disabled is True
        submitted_user_msg = app.mode_manager.conversation[0].content
        assert "// Review this snippet" in submitted_user_msg
        assert "def greet(name: str) -> str:" in submitted_user_msg
        assert "        return 'hello'" in submitted_user_msg
        user_boxes = list(app.query(UserMessageBox))
        assert len(user_boxes) == 1
        assert "def greet(name: str) -> str:" in user_boxes[0].markdown_text

        # 4. Ctrl+V action_paste works via clipboard fallback too
        app.copy_to_clipboard("line_a\n    line_b")
        composer.action_paste()
        await pilot.pause()
        assert composer.text == "line_a\n    line_b"


def test_fresh_process_cli_version_and_import_order_has_no_circular_import() -> None:
    import os
    import subprocess
    import sys

    src_dir = str(Path(__file__).resolve().parent.parent / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    for cmd in (
        [sys.executable, "-m", "em_harness", "--version"],
        [sys.executable, "-c", "import em_harness.config; print(em_harness.config.HarnessSettings().llm.max_tokens)"],
        [sys.executable, "-c", "import em_harness.cli"],
        [sys.executable, "-c", "import em_harness.llm"],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        assert proc.returncode == 0, f"Command {cmd} failed: {proc.stderr}"
    ver_proc = subprocess.run(
        [sys.executable, "-m", "em_harness", "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert ver_proc.returncode == 0
    assert "0.4.4" in ver_proc.stdout


def test_loopback_url_detection_and_proxy_bypass() -> None:
    from em_harness.llm.base import create_http_client, is_loopback_url

    assert is_loopback_url("http://localhost:11434/v1/chat/completions") is True
    assert is_loopback_url("http://127.0.0.1:8080/v1/chat/completions") is True
    assert is_loopback_url("http://[::1]:1234/v1/chat/completions") is True
    assert is_loopback_url("http://0.0.0.0:8000/v1/chat/completions") is True
    assert is_loopback_url("https://api.openai.com/v1/chat/completions") is False
    assert is_loopback_url("https://api.anthropic.com/v1/messages") is False

    local_client = create_http_client("http://127.0.0.1:8080/v1/chat/completions", 60.0)
    remote_client = create_http_client("https://api.openai.com/v1/chat/completions", 60.0)
    assert local_client._trust_env is False
    assert remote_client._trust_env is True


@pytest.mark.asyncio
async def test_openai_recovers_from_real_tcp_server_disconnect_on_large_max_tokens() -> None:
    import asyncio
    import json

    seen_payloads: list[dict] = []

    async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_headers = await reader.readuntil(b"\r\n\r\n")
            header_text = raw_headers.decode("latin1")
            content_len = 0
            for line in header_text.splitlines()[1:]:
                if line.lower().startswith("content-length:"):
                    content_len = int(line.split(":", 1)[1].strip())
            body = await reader.readexactly(content_len) if content_len else b"{}"
            payload = json.loads(body.decode("utf-8"))
            seen_payloads.append(payload)

            # Simulate a local LLM server that disconnects without sending any response
            # when stream_options or a full-context max_tokens value is supplied.
            if "stream_options" in payload or "max_tokens" in payload:
                writer.close()
                await writer.wait_closed()
                return

            sse_body = (
                'data: {"choices":[{"delta":{"content":"Recovered reply"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
            response_bytes = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                + f"Content-Length: {len(sse_body)}\r\n".encode("ascii")
                + b"Connection: close\r\n\r\n"
                + sse_body
            )
            writer.write(response_bytes)
            await writer.drain()
        finally:
            if not writer.is_closing():
                writer.close()
                await writer.wait_closed()

    server = await asyncio.start_server(_handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server:
        provider = OpenAICompatibleProvider(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="gpt-4o",
            api_key="",
        )
        chunks: list[str] = []
        resp = await provider.stream_complete(
            system_prompt="You are helpful.",
            messages=[Message(role="user", content="hello")],
            on_chunk=lambda c: chunks.append(c.text) if c.kind == "content" else None,
        )

    assert resp.content == "Recovered reply"
    assert "".join(chunks) == "Recovered reply"
    assert len(seen_payloads) == 3
    assert seen_payloads[0]["max_tokens"] == 128_000
    assert "stream_options" in seen_payloads[0]
    assert "stream_options" not in seen_payloads[1]
    assert "max_tokens" in seen_payloads[1]
    assert "stream_options" not in seen_payloads[2]
    assert "max_tokens" not in seen_payloads[2]


@pytest.mark.asyncio
async def test_openai_stream_falls_back_to_non_streaming_on_sse_disconnect() -> None:
    import asyncio
    import json

    seen_stream_flags: list[bool] = []

    async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_headers = await reader.readuntil(b"\r\n\r\n")
            header_text = raw_headers.decode("latin1")
            content_len = 0
            for line in header_text.splitlines()[1:]:
                if line.lower().startswith("content-length:"):
                    content_len = int(line.split(":", 1)[1].strip())
            body = await reader.readexactly(content_len) if content_len else b"{}"
            payload = json.loads(body.decode("utf-8"))
            is_stream = bool(payload.get("stream"))
            seen_stream_flags.append(is_stream)

            # Drop every streaming request without sending a response
            if is_stream:
                writer.close()
                await writer.wait_closed()
                return

            json_body = json.dumps(
                {
                    "model": "local-model",
                    "choices": [
                        {"message": {"role": "assistant", "content": "Non-stream fallback ok"}, "finish_reason": "stop"}
                    ],
                }
            ).encode("utf-8")
            response_bytes = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(json_body)}\r\n".encode("ascii")
                + b"Connection: close\r\n\r\n"
                + json_body
            )
            writer.write(response_bytes)
            await writer.drain()
        finally:
            if not writer.is_closing():
                writer.close()
                await writer.wait_closed()

    server = await asyncio.start_server(_handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server:
        provider = OpenAICompatibleProvider(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="local-model",
            api_key="",
            max_tokens=32_768,
        )
        chunks: list[str] = []
        resp = await provider.stream_complete(
            system_prompt="",
            messages=[Message(role="user", content="ping")],
            on_chunk=lambda c: chunks.append(c.text) if c.kind == "content" else None,
        )

    assert resp.content == "Non-stream fallback ok"
    assert "".join(chunks) == "Non-stream fallback ok"
    assert seen_stream_flags[-1] is False


@pytest.mark.asyncio
async def test_providers_recover_from_400_max_tokens_and_enrich_persistent_disconnect() -> None:
    import json
    import httpx

    # Anthropic steps down max_tokens on HTTP 400
    ant_seen: list[int] = []

    def _ant_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        ant_seen.append(body["max_tokens"])
        if body["max_tokens"] > 64_000:
            return httpx.Response(400, json={"error": {"message": "max_tokens exceeds 64000"}})
        return httpx.Response(
            200,
            json={
                "model": "claude-sonnet-4-20250514",
                "content": [{"type": "text", "text": "Anthropic ok"}],
                "stop_reason": "end_turn",
            },
        )

    ant = AnthropicCompatibleProvider(
        base_url="https://api.anthropic.com/v1",
        model="claude-sonnet-4-20250514",
        api_key="test-key",
        http_transport=httpx.MockTransport(_ant_handler),
    )
    ant_resp = await ant.complete(system_prompt="", messages=[Message(role="user", content="hi")])
    assert ant_resp.content == "Anthropic ok"
    assert ant_seen == [200_000, 64_000]

    # Gemini drops maxOutputTokens on HTTP 400
    gem_seen: list[dict] = []

    def _gem_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        gem_seen.append(body)
        if "maxOutputTokens" in (body.get("generationConfig") or {}):
            return httpx.Response(400, json={"error": {"message": "maxOutputTokens too large"}})
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Gemini ok"}]}, "finishReason": "STOP"}],
            },
        )

    gem = GeminiCompatibleProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-pro",
        api_key="test-key",
        http_transport=httpx.MockTransport(_gem_handler),
    )
    gem_resp = await gem.complete(system_prompt="", messages=[Message(role="user", content="hi")])
    assert gem_resp.content == "Gemini ok"
    assert len(gem_seen) == 2
    assert gem_seen[0]["generationConfig"]["maxOutputTokens"] == 1_048_576
    assert "maxOutputTokens" not in (gem_seen[1].get("generationConfig") or {})

    # Persistent disconnect raises enriched RemoteProtocolError with URL context
    def _always_drop(request: httpx.Request) -> httpx.Response:
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.")

    oa_drop = OpenAICompatibleProvider(
        base_url="http://127.0.0.1:9999/v1",
        model="gpt-4o",
        api_key="",
        http_transport=httpx.MockTransport(_always_drop),
    )
    with pytest.raises(httpx.RemoteProtocolError) as exc_info:
        await oa_drop.stream_complete(system_prompt="", messages=[Message(role="user", content="hi")])
    assert "http://127.0.0.1:9999/v1/chat/completions" in str(exc_info.value)
