"""Comprehensive tests for EM Harness v0.1.4: per-message stats, Compact button, dynamic Send/Stop, and live mid-session Approval switching."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from textual.widgets import Button, Static

from em_harness import __version__
from em_harness.history.store import ChatHistoryStore
from em_harness.llm.base import LLMProvider, LLMResponse, Message, StreamChunk, ToolCall, ToolDefinition
from em_harness.llm.context import build_message_stats, format_message_stats
from em_harness.llm.openai_compat import OpenAICompatibleProvider
from em_harness.modes.manager import ModeManager
from em_harness.security.secrets import SecretVault
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import ApprovalPolicyModal, ToolApprovalModal
from em_harness.tui.widgets import AssistantResponseBox, PromptTextArea, SystemNoticeBox, UserMessageBox
from em_harness.versioning.git_store import DulwichConfigStore


async def _wait_until(predicate, pilot, *, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("Timed out waiting for TUI condition")
        await pilot.pause(0.02)


class _StatsProvider(LLMProvider):
    """Deterministic streaming provider returning explicit token usage."""

    def __init__(self) -> None:
        super().__init__(base_url="https://mock.local/v1", model="gpt-4o", api_key="sk-test")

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
        return LLMResponse(
            content="Summary of earlier turns.",
            model=self.model,
            usage={"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
        )

    async def stream_complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_chunk=None,
    ) -> LLMResponse:
        await asyncio.sleep(0.03)
        parts = ["Hello ", "**world**", " from v0.1.4!"]
        for p in parts:
            if on_chunk:
                on_chunk(StreamChunk(kind="content", text=p))
            await asyncio.sleep(0.01)
        return LLMResponse(
            content="".join(parts),
            model=self.model,
            usage={
                "prompt_tokens": 250,
                "completion_tokens": 50,
                "total_tokens": 300,
            },
        )


class _MultiToolLiveApprovalProvider(LLMProvider):
    """Emits two tool calls in one round, then a final text answer."""

    def __init__(self) -> None:
        super().__init__(base_url="https://mock.local/v1", model="gpt-4o", api_key="sk-test")
        self.round_count = 0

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
        self.round_count += 1
        if self.round_count == 1:
            return LLMResponse(
                content="",
                model=self.model,
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="write_file",
                        arguments={"path": "first.txt", "content": "one\n"},
                    ),
                    ToolCall(
                        id="call_2",
                        name="write_file",
                        arguments={"path": "second.txt", "content": "two\n"},
                    ),
                ],
                usage={"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
            )
        return LLMResponse(
            content="Both files processed.",
            model=self.model,
            usage={"prompt_tokens": 180, "completion_tokens": 20, "total_tokens": 200},
        )


class _GatedStreamingProvider(LLMProvider):
    """Holds streaming open until released or cancelled."""

    def __init__(self) -> None:
        super().__init__(base_url="https://mock.local/v1", model="gpt-4o", api_key="sk-test")
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False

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
        return LLMResponse(content="ok", model=self.model)

    async def stream_complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_chunk=None,
    ) -> LLMResponse:
        try:
            if on_chunk:
                on_chunk(StreamChunk(kind="content", text="Streaming... "))
            self.started.set()
            await self.release.wait()
            if on_chunk:
                on_chunk(StreamChunk(kind="content", text="Done."))
            return LLMResponse(
                content="Streaming... Done.",
                model=self.model,
                usage={"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52},
            )
        except asyncio.CancelledError:
            self.cancelled = True
            raise


def test_release_version_is_0_1_4() -> None:
    assert __version__ == "0.1.11"
    pyproject_text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert 'version = "0.1.11"' in pyproject_text


def test_openai_streaming_request_includes_usage_option() -> None:
    provider = OpenAICompatibleProvider(
        base_url="https://api.openai.com/v1",
        model="gpt-4o",
        api_key="sk-test",
    )
    _, _, payload = provider.build_request(
        system_prompt="sys",
        messages=[Message(role="user", content="Hello")],
        stream=True,
    )
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}


def test_build_and_format_message_stats_assistant_and_user() -> None:
    assistant_stats = build_message_stats(
        role="assistant",
        content="Hello world!",
        usage={"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200},
        elapsed_seconds=4.0,
        context_used=1200,
        context_window=128_000,
    )
    assert assistant_stats["tokens_per_second"] == 50.0
    assert assistant_stats["total_tokens"] == 1200
    assert assistant_stats["estimated"] is False

    rendered = format_message_stats(assistant_stats)
    assert "50.0 tk/s" in rendered
    assert "Context:" not in rendered
    assert "Total: 1,200 tok (in 1,000 / out 200)" in rendered

    # Fallback estimation when provider does not return usage
    est_stats = build_message_stats(
        role="assistant",
        content="a" * 80,
        elapsed_seconds=1.0,
        context_used=500,
        context_window=None,
    )
    assert est_stats["estimated"] is True
    assert est_stats["tokens_per_second"] == 20.0
    est_rendered = format_message_stats(est_stats)
    assert "~20.0 tk/s" in est_rendered
    assert "Context:" not in est_rendered
    assert "Total: ~500 tok" in est_rendered

    # User message stats (per-message token count only; whole-chat context sits under model ID)
    user_stats = build_message_stats(
        role="user",
        content="Check this codebase please",
        context_used=400,
        context_window=10_000,
    )
    user_rendered = format_message_stats(user_stats)
    assert "Context:" not in user_rendered
    assert "Msg: ~" in user_rendered


def test_message_stats_persist_and_restore_in_history_store(tmp_path: Path) -> None:
    store = ChatHistoryStore(tmp_path / ".em-harness")
    meta = store.create_session(mode="base", title="Stats persistence")
    stats = {"role": "assistant", "tokens_per_second": 42.5, "context_used": 600, "total_tokens": 600}
    store.append_message(
        meta.session_id,
        Message(role="assistant", content="Saved reply", stats=stats),
        mode="base",
    )
    loaded = store.load_messages(meta.session_id)
    assert len(loaded) == 1
    assert loaded[0].stats == stats


@pytest.mark.asyncio
async def test_tui_message_boxes_display_stats_under_user_and_assistant_messages(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    provider = _StatsProvider()
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]

    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        inp = app.query_one("#prompt-input", PromptTextArea)
        inp.value = "Show me message metrics"
        await pilot.press("enter")
        await _wait_until(lambda: not app._busy, pilot, timeout=5.0)
        await pilot.pause()

        user_boxes = list(app.query(UserMessageBox))
        assistant_boxes = list(app.query(AssistantResponseBox))
        assert len(user_boxes) == 1
        assert len(assistant_boxes) == 1

        assert "Context:" not in user_boxes[0].stats_text
        assert "Msg:" in user_boxes[0].stats_text
        assert user_boxes[0].query_one(".msg-stats", Static).has_class("has-stats")

        assert "tk/s" in assistant_boxes[0].stats_text
        assert "Context:" not in assistant_boxes[0].stats_text
        assert "Total: 300 tok" in assistant_boxes[0].stats_text
        assert assistant_boxes[0].query_one(".msg-stats", Static).has_class("has-stats")

        # Whole-chat context counter sits directly beneath the model ID header bar in used/total format
        ctx_bar = app._format_model_context_bar()
        assert "300/128,000" in ctx_bar


@pytest.mark.asyncio
async def test_tui_dynamic_send_stop_button_states_and_click_to_send(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    provider = _GatedStreamingProvider()
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]

    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        stop_btn = app.query_one("#btn-stop", Button)
        compact_btn = app.query_one("#btn-compact", Button)
        inp = app.query_one("#prompt-input", PromptTextArea)

        # 1. Empty input box -> "Send" with inactive/disabled feeling
        assert str(stop_btn.label) == "Send"
        assert stop_btn.disabled is True
        assert stop_btn.has_class("send-inactive")
        assert compact_btn.disabled is False

        # 2. Typed input -> "Send" becomes active & clickable
        inp.value = "Hello via Send button"
        await pilot.pause()
        assert str(stop_btn.label) == "Send"
        assert stop_btn.disabled is False
        assert not stop_btn.has_class("send-inactive")
        assert stop_btn.has_class("send-active")

        # 3. Clicking Send submits the message and flips button to "Stop"
        await pilot.click("#btn-stop")
        await asyncio.wait_for(provider.started.wait(), timeout=5.0)
        await pilot.pause()

        assert app._busy is True
        assert str(stop_btn.label) == "Stop"
        assert stop_btn.disabled is False
        assert compact_btn.disabled is True

        # 4. Clicking Stop cancels generation and returns to inactive "Send"
        await pilot.click("#btn-stop")
        await _wait_until(lambda: not app._busy, pilot, timeout=5.0)
        await pilot.pause()

        assert provider.cancelled is True
        assert str(stop_btn.label) == "Send"
        assert stop_btn.disabled is True
        assert stop_btn.has_class("send-inactive")
        assert compact_btn.disabled is False


@pytest.mark.asyncio
async def test_tui_compact_button_next_to_stop_button_compacts_conversation(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    provider = _StatsProvider()
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]

    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        composer_ids = [w.id for w in app.query_one("#composer-bar").children]
        assert composer_ids == ["prompt-input", "btn-stop", "btn-compact"]

        # Seed 8 turns so ContextCompactor (keep_recent=4) has older turns to summarize
        app.mode_manager.conversation = [
            Message(role="user" if i % 2 == 0 else "assistant", content=f"Turn {i} details " * 8)
            for i in range(8)
        ]

        await pilot.click("#btn-compact")
        await _wait_until(
            lambda: len(app.mode_manager.conversation) == 5 and not app._compacting,
            pilot,
            timeout=5.0,
        )
        await pilot.pause()

        assert app.mode_manager.conversation[0].content.startswith("[COMPACTED CONTEXT SUMMARY")
        notices = [n.notice_text for n in app.query(SystemNoticeBox)]
        assert any("[compacted]" in n for n in notices)


@pytest.mark.asyncio
async def test_mid_session_approval_policy_change_takes_effect_immediately(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    # Part 1: Pure ModeManager dynamic callable policy test (auto_approve -> always_review mid-turn)
    vault = SecretVault()
    git_store = DulwichConfigStore(harness_home)
    manager = ModeManager(harness_home=harness_home, workspace=workspace, vault=vault, git_store=git_store)
    await manager.switch_mode("agent", user_approved=True)
    manager.conversation.append(Message(role="user", content="Write two files"))

    current_policy = "auto_approve"
    prompted_tools: list[str] = []

    async def _approve_cb(call: ToolCall, _safety) -> bool:
        prompted_tools.append(call.name)
        return True

    def _on_tool_event(tool_name: str, _outcome: dict[str, Any]) -> None:
        nonlocal current_policy
        # Switch policy mid-turn after the first tool completes!
        if tool_name == "write_file" and current_policy == "auto_approve":
            current_policy = "always_review"

    provider1 = _MultiToolLiveApprovalProvider()
    await manager.run_agent_turn(
        provider=provider1,
        approval_policy=lambda: current_policy,  # type: ignore[arg-type]
        approval_callback=_approve_cb,
        on_tool_event=_on_tool_event,
    )
    # First write_file ran under auto_approve (not prompted); second prompted under always_review!
    assert prompted_tools == ["write_file"]
    assert (workspace / "first.txt").read_text(encoding="utf-8") == "one\n"
    assert (workspace / "second.txt").read_text(encoding="utf-8") == "two\n"

    # Part 2: Live TUI test — start in always_review, switch to auto_approve while ToolApprovalModal is open!
    workspace2 = tmp_path / "ws2"
    workspace2.mkdir()
    harness_home2 = tmp_path / ".em-harness-2"
    provider2 = _MultiToolLiveApprovalProvider()
    app = EMHarnessApp(workspace=workspace2, harness_home=harness_home2, initial_mode="agent")
    app.settings.llm.stream_enabled = False
    app.settings.approval_policy = "always_review"
    app._create_llm_provider = lambda: provider2  # type: ignore[method-assign]

    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        inp = app.query_one("#prompt-input", PromptTextArea)
        inp.value = "Write two files"
        await pilot.press("enter")

        # Wait for ToolApprovalModal layout to complete on first write_file
        await _wait_until(
            lambda: isinstance(app.screen, ToolApprovalModal)
            and bool(list(app.screen.query("#change-policy")))
            and app.screen.query_one("#change-policy", Button).region.width > 0,
            pilot,
            timeout=5.0,
        )
        await pilot.pause()

        # Change approval policy mid-session via Policy (F8) button directly from the approval modal!
        await pilot.click("#change-policy")
        await _wait_until(
            lambda: isinstance(app.screen, ApprovalPolicyModal)
            and bool(list(app.screen.query("#policy-auto_approve")))
            and app.screen.query_one("#policy-auto_approve", Button).region.width > 0,
            pilot,
            timeout=5.0,
        )
        await pilot.pause()
        await pilot.click("#policy-auto_approve")

        # Switching to auto_approve auto-approves the pending first tool AND lets the second run immediately!
        await _wait_until(lambda: not app._busy, pilot, timeout=5.0)
        await pilot.pause()

        assert app.settings.approval_policy == "auto_approve"
        assert (workspace2 / "first.txt").read_text(encoding="utf-8") == "one\n"
        assert (workspace2 / "second.txt").read_text(encoding="utf-8") == "two\n"
