"""Verification tests for EM Harness v0.3.5:
1. Unmistakable Actual (Host) vs Virtual (OCI) workspace mode visibility & clean switching
   (status bar, action bar button, composer meta bar, WorkspacePickerModal active banner &
   section highlighting, /workspace status, and switching back to Actual host workspace).
2. Live & post-run visibility for spawned agents in Team / Boss-Manager mode
   (activity_log, current_action, tool_calls_count, live TeamAgentActivityBox in chat,
   live auto-refresh & Inspector panel in TeamManagerModal, /agent inspect, and inspect_agent_output).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from textual.widgets import Button, Static

from em_harness import __version__
from em_harness.llm.base import LLMProvider, LLMResponse, ToolCall
from em_harness.modes.manager import ModeManager
from em_harness.runtime.team_manager import WorkspaceAgentOrchestrator
from em_harness.security.secrets import SecretVault
from em_harness.tools.team import run_team_tool
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import TeamManagerModal, WorkspacePickerModal
from em_harness.tui.widgets import SystemNoticeBox, TeamAgentActivityBox
from em_harness.versioning.git_store import DulwichConfigStore


async def _wait_until(predicate, pilot, *, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await pilot.pause(0.05)
    raise AssertionError("Timed out waiting for condition")


class _TrackedWorkerProvider(LLMProvider):
    """Deterministic multi-step worker provider that writes a file and reports its result."""

    def __init__(self, target_file: str = "worker_result.txt", content: str = "done by worker\n") -> None:
        super().__init__(base_url="http://localhost", model="gpt-4o", api_key="")
        self.target_file = target_file
        self.content = content
        self.calls = 0

    def build_request(self, *, system_prompt, messages, tools=None):
        return ("http://localhost/chat", {}, {})

    def parse_response(self, data):
        return LLMResponse(content="done")

    async def complete(self, *, system_prompt, messages, tools=None):
        self.calls += 1
        if self.calls == 1 and tools:
            return LLMResponse(
                content="Writing the requested output file now.",
                thinking="Planning write_file call on the shared workspace.",
                tool_calls=[
                    ToolCall(
                        id="tc_worker_1",
                        name="write_file",
                        arguments={"path": self.target_file, "content": self.content},
                    )
                ],
            )
        return LLMResponse(
            content=f"Finished creating {self.target_file} and verified contents.",
            usage={"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
        )


def test_v034_version_matches_pyproject() -> None:
    assert __version__ == "0.3.7"
    repo_root = Path(__file__).resolve().parent.parent
    assert 'version = "0.3.7"' in (repo_root / "pyproject.toml").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_workspace_actual_vs_virtual_mode_visibility_and_switching(tmp_path: Path) -> None:
    ws_a = tmp_path / "project_alpha"
    ws_a.mkdir()
    ws_b = tmp_path / "project_beta"
    ws_b.mkdir()
    home = tmp_path / ".em-harness"

    app = EMHarnessApp(workspace=ws_a, harness_home=home)
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()

        # 1. Default state: unmistakably ACTUAL (Host) mode in status bar, composer meta, and button
        status = app._format_status_bar()
        meta = app._format_composer_meta()
        ws_btn = app.query_one("#btn-workspace", Button)
        assert "WS: ACTUAL (project_alpha)" in status
        assert "WS: ACTUAL (project_alpha)" in meta
        assert str(ws_btn.label) == "WS: Actual"
        assert ws_btn.variant == "default"

        # 2. Open WorkspacePickerModal -> active banner clearly identifies ACTUAL mode
        await pilot.click("#btn-workspace")
        await pilot.pause()
        assert isinstance(app.screen, WorkspacePickerModal)
        banner = app.screen.query_one("#ws-active-banner", Static)
        assert banner.has_class("ws-mode-actual")
        assert "ACTUAL" in str(banner.render())
        assert str(ws_a.resolve()) in str(banner.render())
        assert app.screen.query_one("#ws-host-section").has_class("ws-section-active")
        assert not app.screen.query_one("#ws-virtual-section").has_class("ws-section-active")

        # 3. Create Empty Ubuntu Virtual Workspace -> UI clearly flips to VIRTUAL mode everywhere
        await pilot.click("#btn-ws-create-ubuntu")
        await pilot.pause()

        assert app.mode_manager.has_virtual_workspace() is True
        status_v = app._format_status_bar()
        meta_v = app._format_composer_meta()
        assert "WS: VIRTUAL (oci:ubuntu:24.04)" in status_v
        assert "WS: VIRTUAL (ubuntu:24.04)" in meta_v
        assert str(ws_btn.label) == "WS: Virtual"
        assert ws_btn.variant == "warning"

        # 4. Re-open WorkspacePickerModal -> active banner & virtual section are clearly ACTIVE
        await pilot.click("#btn-workspace")
        await pilot.pause()
        assert isinstance(app.screen, WorkspacePickerModal)
        banner_v = app.screen.query_one("#ws-active-banner", Static)
        assert banner_v.has_class("ws-mode-virtual")
        assert "VIRTUAL" in str(banner_v.render())
        assert "ubuntu:24.04" in str(banner_v.render())
        assert app.screen.query_one("#ws-virtual-section").has_class("ws-section-active")
        assert not app.screen.query_one("#ws-host-section").has_class("ws-section-active")

        # 5. Clicking Select Host Workspace (#btn-ws-select) while in Virtual mode MUST cleanly switch to ACTUAL Host mode
        await pilot.click("#btn-ws-select")
        await pilot.pause()
        assert app.mode_manager.has_virtual_workspace() is False
        assert "WS: ACTUAL (project_alpha)" in app._format_status_bar()
        assert str(ws_btn.label) == "WS: Actual"
        assert ws_btn.variant == "default"

        # 6. /workspace status prints clear active mode report
        await app._handle_slash_command("/workspace status")
        await pilot.pause()
        notices = list(app.query(SystemNoticeBox))
        assert any("Active Mode: ACTUAL" in n.notice_text for n in notices)

        # 7. Switching to a second host directory updates all indicators immediately
        await app._handle_slash_command(f"/workspace {ws_b}")
        await pilot.pause()
        assert "WS: ACTUAL (project_beta)" in app._format_status_bar()
        assert "WS: ACTUAL (project_beta)" in app._format_composer_meta()


@pytest.mark.asyncio
async def test_workspace_modal_stays_visible_on_compact_80x24_terminal(tmp_path: Path) -> None:
    ws = tmp_path / "compact_ws"
    ws.mkdir()
    home = tmp_path / ".em-harness"
    app = EMHarnessApp(workspace=ws, harness_home=home)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.click("#btn-workspace")
        await pilot.pause()
        assert isinstance(app.screen, WorkspacePickerModal)
        assert app.screen.query_one("#btn-ws-select", Button).region.bottom <= 24


@pytest.mark.asyncio
async def test_team_agent_live_activity_card_inspector_and_commands(tmp_path: Path) -> None:
    ws = tmp_path / "team_ws"
    ws.mkdir()
    home = tmp_path / ".em-harness"
    provider = _TrackedWorkerProvider(target_file="hello_team.txt", content="from backend agent\n")

    app = EMHarnessApp(workspace=ws, harness_home=home)
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]

    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        app.settings.approval_policy = "auto_approve"

        # Spawn an agent via /agent spawn -> live TeamAgentActivityBox appears and updates through completion
        await app._handle_slash_command("/agent spawn BackendBot | Backend | Create hello_team.txt")
        orch = app.mode_manager.get_team_orchestrator()
        await _wait_until(
            lambda: len(orch.list_agents()) == 1 and orch.list_agents()[0].status == "completed",
            pilot,
            timeout=5.0,
        )
        await pilot.pause()

        rec = orch.list_agents()[0]
        assert rec.tool_calls_count == 1
        assert "hello_team.txt" in rec.touched_files
        assert len(rec.activity_log) >= 4
        assert any(ev.get("kind") == "tool_start" and "write_file" in str(ev.get("message")) for ev in rec.activity_log)
        assert any(ev.get("kind") == "tool_done" and "write_file" in str(ev.get("message")) for ev in rec.activity_log)
        assert (ws / "hello_team.txt").read_text(encoding="utf-8") == "from backend agent\n"

        # Live card is mounted in chat and reflects completed status, tools, touched files, and output
        cards = list(app.query(TeamAgentActivityBox))
        assert len(cards) == 1
        card = cards[0]
        assert card.agent_id == rec.agent_id
        assert card.agent_status == "completed"
        assert "hello_team.txt" in card.copyable_text
        assert "write_file" in card.copyable_text
        assert "Finished creating hello_team.txt" in card.copyable_text

        # Toggle details expands and collapses cleanly
        assert card.expanded is False
        card.toggle_details()
        assert card.expanded is True

        # Top bar Team button reflects managed agent count
        team_btn = app.query_one("#btn-team", Button)
        assert "1" in str(team_btn.label)

        # Open TeamManagerModal -> click Inspect Output & Log -> Inspector panel displays full timeline & output
        await pilot.click("#btn-team")
        await pilot.pause()
        assert isinstance(app.screen, TeamManagerModal)
        await pilot.click(f"#tm-inspect--{rec.agent_id}")
        await pilot.pause()
        inspector_panel = app.screen.query_one("#tm-inspector-panel")
        inspector_body = app.screen.query_one("#tm-inspector-body", Static)
        assert inspector_panel.has_class("visible")
        body_txt = str(inspector_body.render())
        assert "BackendBot" in body_txt
        assert "hello_team.txt" in body_txt
        assert "write_file" in body_txt
        assert "Finished creating hello_team.txt" in body_txt
        await pilot.click("#btn-tm-close")
        await pilot.pause()

        # /agent inspect <name> prints full activity log & output into chat
        await app._handle_slash_command("/agent inspect BackendBot")
        await pilot.pause()
        notices = list(app.query(SystemNoticeBox))
        assert any("[team:inspect]" in n.notice_text and "hello_team.txt" in n.notice_text for n in notices)


@pytest.mark.asyncio
async def test_inspect_agent_output_tool_returns_activity_log_and_trace(tmp_path: Path) -> None:
    ws = tmp_path / "tool_ws"
    ws.mkdir()
    home = tmp_path / ".em-harness"
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    git_store = DulwichConfigStore(home)
    mgr = ModeManager(harness_home=home, workspace=ws, vault=vault, git_store=git_store)
    provider = _TrackedWorkerProvider(target_file="api.py", content="print('ok')\n")

    orch: WorkspaceAgentOrchestrator = mgr.get_team_orchestrator()
    rec = await orch.spawn_agent(
        name="ApiWorker",
        role="API",
        task="Create api.py",
        mode="agent",
        provider=provider,
        approval_policy="auto_approve",
        wait=True,
    )
    inspected = await run_team_tool(
        parent_manager=mgr,
        tool_name="inspect_agent_output",
        arguments={"agent_id": rec.agent_id},
        provider=provider,
    )
    assert inspected["agent"]["tool_calls_count"] == 1
    assert len(inspected["agent"]["activity_log"]) >= 4
    assert len(inspected["trace_events"]) >= 2
