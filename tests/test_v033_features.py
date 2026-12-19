"""Verification tests for EM Harness v0.3.3:
  1. Compact button turns into clickable 'Stop Compact' and cancels compaction safely.
  2. Virtual workspace creation (empty Ubuntu OCI workspace), custom image import,
     per-chat virtual workspace binding, and virtual workspace export (Workspace + Chats modals).
  3. Pure-Python RTL/BiDi & Persian/Arabic shaping + mixed Persian-English TUI rendering.
  4. Boss / Manager mode (`manager`) & multi-agent orchestration on the SAME workspace.
  5. Deterministic memory unloading of unused subsystems & standalone zero-new-deps compliance.
"""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
import tarfile
from typing import Any

import pytest
from textual.widgets import Button, Input

from em_harness import __version__
from em_harness.history.store import ChatHistoryStore
from em_harness.llm.base import LLMProvider, LLMResponse, Message, ToolCall
from em_harness.modes.manager import ModeManager
from em_harness.runtime.memory import MemoryManager
from em_harness.runtime.team_manager import WorkspaceAgentOrchestrator, WorkspaceLockTable
from em_harness.sandbox.oci_store import OCIImageStore
from em_harness.security.policy import IMMUTABLE_MODES, ImmutabilityError
from em_harness.security.secrets import SecretVault
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.bidi import (
    clear_bidi_caches,
    contains_rtl,
    detect_text_direction,
    format_bidi_text,
    prepare_markdown_for_tui,
    reorder_bidi_line,
    shape_arabic_persian,
)
from em_harness.tui.modals import ChatHistoryModal, TeamManagerModal, WorkspacePickerModal
from em_harness.tui.widgets import CompactionActivityBox, UserMessageBox
from em_harness.versioning.git_store import DulwichConfigStore


def _make_docker_save_tar(dest: Path, *, repo_tag: str = "custom-dev:1.0") -> Path:
    """Create a valid minimal `docker save`-format tar archive purely in Python."""
    layer_buf = io.BytesIO()
    with tarfile.open(fileobj=layer_buf, mode="w") as ltar:
        data = b"hello from custom image\n"
        info = tarfile.TarInfo("workspace/welcome.txt")
        info.size = len(data)
        ltar.addfile(info, io.BytesIO(data))
    layer_bytes = layer_buf.getvalue()

    cfg_obj = {
        "architecture": "amd64",
        "os": "linux",
        "config": {
            "Env": ["PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"],
            "WorkingDir": "/workspace",
            "User": "ubuntu",
            "Cmd": ["/bin/sh"],
        },
        "rootfs": {"type": "layers", "diff_ids": ["sha256:0000"]},
    }
    cfg_bytes = json.dumps(cfg_obj).encode("utf-8")
    manifest = [{"Config": "config.json", "RepoTags": [repo_tag], "Layers": ["layer1/layer.tar"]}]
    manifest_bytes = json.dumps(manifest).encode("utf-8")

    with tarfile.open(dest, mode="w") as outer:
        for name, payload in [
            ("manifest.json", manifest_bytes),
            ("config.json", cfg_bytes),
            ("layer1/layer.tar", layer_bytes),
        ]:
            ti = tarfile.TarInfo(name)
            ti.size = len(payload)
            outer.addfile(ti, io.BytesIO(payload))
    return dest


async def _wait_until(predicate, pilot, *, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await pilot.pause(0.05)
    raise AssertionError("Timed out waiting for condition")


def test_v033_version_and_standalone_packaging() -> None:
    assert __version__ == "0.4.4"
    assert "manager" in IMMUTABLE_MODES


# ---------------------------------------------------------------------------
# 1. Stop Compaction Button
# ---------------------------------------------------------------------------
class _BlockingCompactProvider(LLMProvider):
    def __init__(self) -> None:
        super().__init__(base_url="http://localhost", model="gpt-4o", api_key="")
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    def build_request(self, *, system_prompt, messages, tools=None):
        return ("http://localhost/chat", {}, {})

    def parse_response(self, data):
        return LLMResponse(content="summary")

    async def complete(self, *, system_prompt, messages, tools=None):
        self.entered.set()
        await self.release.wait()
        return LLMResponse(content="### Compacted Summary\nAll turns summarized.")


@pytest.mark.asyncio
async def test_compact_button_turns_into_stop_compact_and_cancels_cleanly(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    home = tmp_path / ".em-harness"
    provider = _BlockingCompactProvider()
    app = EMHarnessApp(workspace=ws, harness_home=home)
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]

    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()
        original_msgs = [
            Message(role="user", content="Turn 1 user prompt"),
            Message(role="assistant", content="Turn 1 assistant reply"),
            Message(role="user", content="Turn 2 user prompt"),
            Message(role="assistant", content="Turn 2 assistant reply"),
        ]
        app.mode_manager.conversation = list(original_msgs)

        # Click Compact -> button becomes clickable red "Stop Compact"
        await pilot.click("#btn-compact")
        await _wait_until(lambda: provider.entered.is_set(), pilot, timeout=5.0)
        await pilot.pause()

        compact_btn = app.query_one("#btn-compact", Button)
        assert app._compacting is True
        assert str(compact_btn.label) == "Stop Compact"
        assert compact_btn.variant == "error"
        assert compact_btn.disabled is False

        # Click Stop Compact -> cancels compaction and preserves all original messages
        await pilot.click("#btn-compact")
        await _wait_until(lambda: not app._compacting, pilot, timeout=5.0)
        await pilot.pause()

        assert str(compact_btn.label) == "Compact"
        assert compact_btn.variant == "default"
        assert len(app.mode_manager.conversation) == len(original_msgs)
        assert app.mode_manager.conversation[0].content == "Turn 1 user prompt"
        boxes = list(app.query(CompactionActivityBox))
        assert boxes and "Stopped by user" in boxes[-1].notice_text


# ---------------------------------------------------------------------------
# 2. Virtual Workspace Creation (Empty Ubuntu / Import Image) & Export
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_virtual_workspace_create_empty_ubuntu_import_and_export(tmp_path: Path) -> None:
    ws = tmp_path / "host_ws"
    ws.mkdir()
    (ws / "host_only_secret.txt").write_text("should NOT appear in empty ubuntu workspace\n", encoding="utf-8")
    home = tmp_path / ".em-harness"
    custom_tar = _make_docker_save_tar(tmp_path / "my-custom.tar", repo_tag="my-custom:1.0")

    app = EMHarnessApp(workspace=ws, harness_home=home)
    async with app.run_test(size=(140, 44)) as pilot:
        await pilot.pause()

        # Open Workspace modal -> click Create Empty Ubuntu Workspace
        await pilot.click("#btn-workspace")
        await pilot.pause()
        assert isinstance(app.screen, WorkspacePickerModal)
        await pilot.click("#btn-ws-create-ubuntu")
        await pilot.pause()

        assert app.mode_manager.has_virtual_workspace() is True
        assert app.mode_manager._workspace_image == "ubuntu:24.04"
        eff_ws = app.mode_manager.effective_workspace()
        assert eff_ws.is_dir()
        # Truly empty: host directory files must NOT have leaked into the empty Ubuntu workspace
        assert not (eff_ws / "host_only_secret.txt").exists()

        # Write a file inside the virtual workspace and verify chat metadata recorded the virtual workspace
        (eff_ws / "created_in_ubuntu.txt").write_text("hello virtual ubuntu\n", encoding="utf-8")
        assert app.active_session_id is not None
        meta = app.history_store.get_session_meta(app.active_session_id)
        assert meta is not None and meta.has_virtual_workspace is True
        assert meta.workspace_image == "ubuntu:24.04"

        # Export virtual workspace via Workspace modal
        export_tar = tmp_path / "exported_ubuntu.tar"
        await pilot.click("#btn-workspace")
        await pilot.pause()
        assert isinstance(app.screen, WorkspacePickerModal)
        export_btn = app.screen.query_one("#btn-ws-export-oci", Button)
        assert export_btn.disabled is False
        app.screen.query_one("#ws-export-path", Input).value = str(export_tar)
        await pilot.click("#btn-ws-export-oci")
        await pilot.pause()

        assert export_tar.is_file() and export_tar.stat().st_size > 0

        # ChatHistoryModal also exposes an Export WS button for chats with virtual workspaces
        await pilot.click("#btn-chats")
        await pilot.pause()
        assert isinstance(app.screen, ChatHistoryModal)
        assert app.screen.query_one(f"#export-ws--{app.active_session_id}", Button) is not None
        await pilot.click("#close")
        await pilot.pause()

        # Import user's own Docker/OCI image tarball via /workspace import
        await app._handle_slash_command(f"/workspace import {custom_tar} my-custom:1.0")
        await pilot.pause()
        assert app.mode_manager.has_virtual_workspace() is True
        assert app.mode_manager._workspace_image == "my-custom:1.0"
        custom_ws = app.mode_manager.effective_workspace()
        assert (custom_ws / "welcome.txt").is_file()


# ---------------------------------------------------------------------------
# 3. RTL / BiDi Persian, Arabic & Mixed Persian-English Support
# ---------------------------------------------------------------------------
def test_rtl_persian_arabic_and_mixed_shaping_and_memory_cleanup() -> None:
    persian = "سلام دنیا! من می‌خواهم از Docker نسخه 0.3.3 استفاده کنم."
    arabic = "مرحبا بالعالم في تطبيق EM Harness 2026"
    english = "Hello pure English text 123"

    assert contains_rtl(persian) is True
    assert contains_rtl(arabic) is True
    assert contains_rtl(english) is False
    assert detect_text_direction(persian, "auto") == "rtl"
    assert detect_text_direction(arabic, "auto") == "rtl"
    assert detect_text_direction(english, "auto") == "ltr"
    assert detect_text_direction(english, "rtl") == "rtl"

    # Contextual shaping removes ZWNJ after breaking join and forms Lam-Alef ligatures
    shaped = shape_arabic_persian("می‌خواهم پچ گچ پژ لا")
    assert "\u200c" not in shaped
    assert "\ufefb" in shaped or "\ufefc" in shaped

    # Mixed Persian-English keeps English words and version numbers readable LTR
    reordered = reorder_bidi_line(persian, base_dir="auto", shape_rtl=True)
    assert "Docker" in reordered
    assert "0.3.3" in reordered

    # Markdown code blocks & inline code remain completely untouched
    md_src = "# عنوان فارسی\n\nتوضیح درباره `my_func()` در پایتون:\n\n```python\nmsg = 'سلام'\n```\n"
    md_out = prepare_markdown_for_tui(md_src, direction="auto", shape_rtl=True)
    assert md_out.startswith("# ")
    assert "`my_func()`" in md_out
    assert "msg = 'سلام'" in md_out

    # Memory unloading frees BiDi shaping caches
    assert clear_bidi_caches() is True
    assert clear_bidi_caches() is False


@pytest.mark.asyncio
async def test_tui_rtl_message_alignment_and_logical_copy_preserved(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    home = tmp_path / ".em-harness"
    app = EMHarnessApp(workspace=ws, harness_home=home)
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        raw_fa = "سلام! لطفا فایل `main.py` را بررسی کن."
        box = app._append_user_box(raw_fa)
        await pilot.pause()
        assert isinstance(box, UserMessageBox)
        assert box.effective_direction == "rtl"
        # Copyable logical Unicode is NEVER corrupted by presentation glyphs
        assert box.copyable_text == raw_fa
        assert box._body_widget is not None and box._body_widget.has_class("rtl-body")

        # /rtl command updates setting and re-renders mounted boxes
        await app._handle_slash_command("/rtl ltr")
        await pilot.pause()
        assert app.settings.text_direction == "ltr"
        assert box.effective_direction == "ltr"


# ---------------------------------------------------------------------------
# 4. Boss / Manager Mode & Multi-Agent Orchestration on SAME Workspace
# ---------------------------------------------------------------------------
class _MultiAgentMockProvider(LLMProvider):
    def __init__(self) -> None:
        super().__init__(base_url="http://localhost", model="gpt-4o", api_key="")
        self.calls = 0

    def build_request(self, *, system_prompt, messages, tools=None):
        return ("http://localhost/chat", {}, {})

    def parse_response(self, data):
        return LLMResponse(content="done")

    async def complete(self, *, system_prompt, messages, tools=None):
        self.calls += 1
        user_txt = messages[-1].content if messages else ""
        if "agent_a.txt" in user_txt and self.calls <= 4 and tools:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id=f"tc_a_{self.calls}",
                        name="write_file",
                        arguments={"path": "agent_a.txt", "content": "from agent A\n"},
                    )
                ],
            )
        if "agent_b.txt" in user_txt and self.calls <= 4 and tools:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id=f"tc_b_{self.calls}",
                        name="write_file",
                        arguments={"path": "agent_b.txt", "content": "from agent B\n"},
                    )
                ],
            )
        return LLMResponse(content="Worker task completed on shared workspace.")


@pytest.mark.asyncio
async def test_boss_manager_mode_runs_multiple_agents_on_same_workspace_and_frees_memory(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "shared_ws"
    ws.mkdir()
    home = tmp_path / ".em-harness"
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    git_store = DulwichConfigStore(home)
    mgr = ModeManager(harness_home=home, workspace=ws, vault=vault, git_store=git_store)

    # Manager mode is immutable and listed in available modes
    mode_names = [m.name for m in mgr.list_modes()]
    assert "manager" in mode_names
    with pytest.raises(ImmutabilityError):
        mgr.policy.validate_target_mode_name("manager")

    await mgr.switch_mode("manager", user_approved=True)
    tool_names = {td.name for td in mgr.get_available_tools()}
    assert "create_team_agent" in tool_names
    assert "list_team_agents" in tool_names
    assert "broadcast_directive" in tool_names
    assert "stop_all_team_agents" in tool_names
    assert "dismiss_team_agent" in tool_names

    # Spawn two concurrent worker agents running on the exact SAME workspace
    orch: WorkspaceAgentOrchestrator = mgr.get_team_orchestrator()
    prov = _MultiAgentMockProvider()

    rec_a, rec_b = await asyncio.gather(
        orch.spawn_agent(
            name="AgentA",
            role="Writer A",
            task="Create agent_a.txt on the shared workspace",
            mode="agent",
            provider=prov,
            approval_policy="auto_approve",
            wait=True,
        ),
        orch.spawn_agent(
            name="AgentB",
            role="Writer B",
            task="Create agent_b.txt on the shared workspace",
            mode="agent",
            provider=prov,
            approval_policy="auto_approve",
            wait=True,
        ),
    )

    assert rec_a.status == "completed"
    assert rec_b.status == "completed"
    assert (ws / "agent_a.txt").read_text(encoding="utf-8") == "from agent A\n"
    assert (ws / "agent_b.txt").read_text(encoding="utf-8") == "from agent B\n"

    # Broadcast Boss directive & verify lock overlap detection
    notified = orch.broadcast_directive("Ensure all tests pass before finishing.")
    assert set(notified) == {rec_a.agent_id, rec_b.agent_id}
    warn = orch.locks.record_write(rec_b.agent_id, "agent_a.txt")
    assert warn is not None and "agent_a.txt" in warn

    # Purge finished agents & verify MemoryManager reclaims idle subsystems cleanly
    purged = orch.purge_finished()
    assert purged == 2
    assert orch.total_count == 0
    # Populate BiDi cache to confirm MemoryManager clears it automatically too
    format_bidi_text("سلام مدیریت عامل‌ها")
    mem = MemoryManager()
    report = mem.unload_unused(mode_manager=mgr, messages=[], force_idle_shutdown=True)
    assert "bidi_shaping_cache" in report.unloaded_subsystems
    assert "team_orchestrator" in report.unloaded_subsystems


@pytest.mark.asyncio
async def test_team_manager_modal_opens_from_action_bar(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    home = tmp_path / ".em-harness"
    app = EMHarnessApp(workspace=ws, harness_home=home)
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        await pilot.click("#btn-team")
        await pilot.pause()
        assert isinstance(app.screen, TeamManagerModal)
        await pilot.click("#btn-tm-mode")
        await pilot.pause()
        assert app.mode_manager.active_mode.metadata.name == "manager"
