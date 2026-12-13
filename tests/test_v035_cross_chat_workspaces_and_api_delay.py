"""Verification tests for EM Harness v0.3.5:
  1. Reuse virtual workspaces from other chats in other chats (attach live or clone),
     across WorkspacePickerModal, ChatHistoryModal ('Use WS'), and `/workspace list|use|clone`.
  2. Random 2~5 seconds break between sending each message (user messages, tool results,
     compaction, titling, and all API sends) across OpenAI, Anthropic, and Gemini adapters.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from textual.widgets import Button, Select

from em_harness import __version__
from em_harness.config import HarnessSettings, ProviderSettings
from em_harness.llm.anthropic_compat import AnthropicCompatibleProvider
from em_harness.llm.base import (
    APIMessagePacer,
    Message,
    ToolDefinition,
    get_shared_api_pacer,
    reset_shared_api_pacers,
)
from em_harness.llm.factory import create_provider
from em_harness.llm.gemini_compat import GeminiCompatibleProvider
from em_harness.llm.openai_compat import OpenAICompatibleProvider
from em_harness.modes.manager import ModeManager
from em_harness.security.secrets import SecretVault
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import ChatHistoryModal, WorkspacePickerModal
from em_harness.versioning.git_store import DulwichConfigStore


def test_v035_version_and_default_api_delay_settings() -> None:
    assert __version__ == "0.3.7"
    settings = HarnessSettings()
    assert settings.api_delay_min_seconds == 2.0
    assert settings.api_delay_max_seconds == 5.0


@pytest.mark.asyncio
async def test_api_pacer_enforces_random_2_to_5s_break_between_messages() -> None:
    now = 100.0
    sleeps: list[float] = []
    drawn_bounds: list[tuple[float, float]] = []

    def _clock() -> float:
        return now

    async def _sleep(dt: float) -> None:
        nonlocal now
        sleeps.append(dt)
        now += dt

    def _rng(lo: float, hi: float) -> float:
        drawn_bounds.append((lo, hi))
        return 3.4 if len(drawn_bounds) % 2 == 1 else 4.2

    pacer = APIMessagePacer(
        min_delay_seconds=2.0,
        max_delay_seconds=5.0,
        clock=_clock,
        sleep_fn=_sleep,
        rng_fn=_rng,
    )

    # First message goes immediately; subsequent sends wait within [2.0, 5.0]
    w0 = await pacer.wait_before_send()
    assert w0 == 0.0
    pacer.mark_completed()

    # Simulate immediate tool result send 0.1s later -> sleeps remaining ~3.3s/4.1s
    now += 0.1
    w1 = await pacer.wait_before_send()
    assert 2.0 <= (w1 + 0.1) <= 5.0
    assert sleeps and sleeps[-1] == pytest.approx(w1)
    pacer.mark_completed()

    # Simulate another follow-up user message 1.0s later -> sleeps remaining gap
    now += 1.0
    w2 = await pacer.wait_before_send()
    assert 2.0 <= (w2 + 1.0) <= 5.0
    assert all(lo == 2.0 and hi == 5.0 for lo, hi in drawn_bounds)


@pytest.mark.asyncio
async def test_providers_pace_user_messages_and_tool_results_across_adapters(tmp_path: Path) -> None:
    reset_shared_api_pacers()
    now = 10.0
    recorded_waits: list[float] = []

    async def _fake_sleep(dt: float) -> None:
        nonlocal now
        recorded_waits.append(dt)
        now += dt

    pacer = APIMessagePacer(
        min_delay_seconds=2.0,
        max_delay_seconds=5.0,
        clock=lambda: now,
        sleep_fn=_fake_sleep,
        rng_fn=lambda lo, hi: 2.5,
    )

    call_count = 0

    def _oa_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4o",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "list_modes",
                                            "arguments": "{}",
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o",
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "All done"}}
                ],
            },
        )

    oa = OpenAICompatibleProvider(
        base_url="https://api.example.test/v1",
        model="gpt-4o",
        api_key="sk-test",
        http_transport=httpx.MockTransport(_oa_handler),
        api_pacer=pacer,
    )
    # Round 1 (user message) + Round 2 (tool results)
    r1 = await oa.complete(
        system_prompt="sys",
        messages=[Message(role="user", content="check modes")],
        tools=[ToolDefinition(name="list_modes", description="list", input_schema={"type": "object"})],
    )
    assert len(r1.tool_calls) == 1
    r2 = await oa.complete(
        system_prompt="sys",
        messages=[
            Message(role="user", content="check modes"),
            Message(role="assistant", content="", tool_calls=r1.tool_calls),
            Message(role="tool", content="[]", tool_call_id="call_1", tool_name="list_modes"),
        ],
    )
    assert r2.content == "All done"
    assert recorded_waits == [pytest.approx(2.5)]

    # Anthropic and Gemini adapters also respect the shared pacer (including titling)
    ant = AnthropicCompatibleProvider(
        base_url="https://api.example.test/v1",
        model="claude-sonnet-4-20250514",
        api_key="k",
        http_transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"content": [{"type": "text", "text": "Title"}], "stop_reason": "end_turn"},
            )
        ),
        api_pacer=pacer,
    )
    gem = GeminiCompatibleProvider(
        base_url="https://api.example.test/v1beta",
        model="gemini-2.5-pro",
        api_key="k",
        http_transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "gem"}]}, "finishReason": "STOP"}]},
            )
        ),
        api_pacer=pacer,
    )
    await ant.generate_title(system_prompt="s", user_prompt="u")
    await gem.complete(system_prompt="s", messages=[Message(role="user", content="hi")])
    assert len(recorded_waits) == 3
    assert all(2.0 <= w <= 5.0 for w in recorded_waits)

    # create_provider configures 2~5s shared pacer automatically
    reset_shared_api_pacers()
    vault = SecretVault(fallback_path=tmp_path / "v035-vault.json", use_keyring=False)
    vault.set_secret("OPENAI_API_KEY", "sk-test-v035")
    created = create_provider(ProviderSettings(), vault)
    assert created._api_pacer is not None
    assert created._api_pacer.min_delay_seconds == 2.0
    assert created._api_pacer.max_delay_seconds == 5.0


@pytest.mark.asyncio
async def test_reuse_and_clone_virtual_workspace_across_chats(tmp_path: Path) -> None:
    ws = tmp_path / "host_ws"
    ws.mkdir()
    home = tmp_path / ".em-harness"
    app = EMHarnessApp(workspace=ws, harness_home=home)

    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()

        # 1. Chat A creates an empty Ubuntu virtual workspace and writes a file inside it
        await app._handle_slash_command("/workspace create ubuntu")
        await pilot.pause()
        chat_a_id = app.active_session_id
        assert chat_a_id is not None
        assert app.mode_manager.has_virtual_workspace() is True
        eff_a = app.mode_manager.effective_workspace()
        (eff_a / "shared_artifact.txt").write_text("from chat A\n", encoding="utf-8")

        # 2. Start Chat B -> previous virtual workspace is cleanly detached; Chat B can attach Chat A's virtual workspace
        await app._handle_slash_command("/new")
        await pilot.pause()
        assert app.active_session_id is None
        assert app.mode_manager.has_virtual_workspace() is False

        # Open WorkspacePickerModal and attach Chat A's virtual workspace
        await pilot.click("#btn-workspace")
        await pilot.pause()
        assert isinstance(app.screen, WorkspacePickerModal)
        sel = app.screen.query_one("#ws-chat-ws-select", Select)
        sel.value = f"chat:{chat_a_id}"
        await pilot.click("#btn-ws-attach-chat-ws")
        await pilot.pause()

        chat_b_id = app.active_session_id
        assert chat_b_id is not None and chat_b_id != chat_a_id
        assert app.mode_manager.has_virtual_workspace() is True
        eff_b = app.mode_manager.effective_workspace()
        assert (eff_b / "shared_artifact.txt").read_text(encoding="utf-8") == "from chat A\n"
        (eff_b / "from_chat_b.txt").write_text("written in chat B\n", encoding="utf-8")

        meta_b = app.history_store.get_session_meta(chat_b_id)
        assert meta_b is not None and meta_b.has_virtual_workspace is True
        assert meta_b.workspace_id == chat_a_id

        # 3. Start Chat C and use ChatHistoryModal's 'Use WS' button to attach Chat A's virtual workspace
        await app._handle_slash_command("/new")
        await pilot.pause()
        await pilot.click("#btn-chats")
        await pilot.pause()
        assert isinstance(app.screen, ChatHistoryModal)
        await pilot.click(f"#use-ws--{chat_a_id}")
        await pilot.pause()
        chat_c_id = app.active_session_id
        assert chat_c_id is not None and chat_c_id not in {chat_a_id, chat_b_id}
        eff_c = app.mode_manager.effective_workspace()
        assert (eff_c / "from_chat_b.txt").read_text(encoding="utf-8") == "written in chat B\n"

        # 4. Clone Chat A's virtual workspace into Chat D via `/workspace clone` and verify isolation
        await app._handle_slash_command("/new")
        await pilot.pause()
        await app._handle_slash_command(f"/workspace clone {chat_a_id}")
        await pilot.pause()
        chat_d_id = app.active_session_id
        assert chat_d_id is not None and chat_d_id not in {chat_a_id, chat_b_id, chat_c_id}
        eff_d = app.mode_manager.effective_workspace()
        assert (eff_d / "shared_artifact.txt").read_text(encoding="utf-8") == "from chat A\n"
        (eff_d / "only_in_d.txt").write_text("isolated clone\n", encoding="utf-8")
        assert not (eff_a / "only_in_d.txt").exists()

        # 5. Re-loading Chat B restores Chat A's shared virtual workspace automatically
        app._load_chat_session(chat_b_id)
        await pilot.pause()
        assert app.mode_manager.has_virtual_workspace() is True
        assert getattr(app.mode_manager, "_workspace_session_id", "") == chat_a_id
        assert (app.mode_manager.effective_workspace() / "shared_artifact.txt").is_file()
        assert not (app.mode_manager.effective_workspace() / "only_in_d.txt").exists()
