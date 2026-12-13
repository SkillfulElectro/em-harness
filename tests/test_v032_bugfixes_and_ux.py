"""Regression tests for v0.3.2 bug fixes, security hardening, and TUI UI/UX improvements."""

from __future__ import annotations

import asyncio
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest
from em_harness.config import HarnessSettings, save_settings
from em_harness.llm.base import LLMProvider, LLMResponse, StreamChunk
from em_harness.security.secrets import SecretVault
from em_harness.tools.fetch import _assert_not_metadata_url
from em_harness.tools.shell import run_shell_tool
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import (
    ApprovalPolicyModal,
    AttachFileModal,
    EditMessageModal,
    ModePickerModal,
    SecretsModal,
    SettingsModal,
    WorkspacePickerModal,
)
from em_harness.tui.widgets import AssistantResponseBox, ClipboardInput, PromptTextArea
from textual.widgets import Button, ListView, Static


def _load_patch_runner():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "apply_patches.py"
    spec = importlib.util.spec_from_file_location("apply_patches_v032", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(shutil.which("git") is None, reason="git binary not available")
def test_apply_patches_check_only_supports_stacked_patches(tmp_path: Path) -> None:
    mod = _load_patch_runner()
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    target = repo / "app.txt"
    target.write_text("alpha\n", encoding="utf-8")

    patches_dir = repo / "patches"
    patches_dir.mkdir()
    (patches_dir / "0001-first.patch").write_text(
        "--- a/app.txt\n+++ b/app.txt\n@@ -1 +1,2 @@\n alpha\n+beta\n",
        encoding="utf-8",
    )
    (patches_dir / "0002-second.patch").write_text(
        "--- a/app.txt\n+++ b/app.txt\n@@ -1,2 +1,3 @@\n alpha\n beta\n+gamma\n",
        encoding="utf-8",
    )

    checked = mod.apply_all_patches(repo, patches_dir, check_only=True)
    assert checked == ["0001-first.patch", "0002-second.patch"]
    # Working tree remains untouched during --check
    assert target.read_text(encoding="utf-8") == "alpha\n"


def test_fetch_blocks_ipv4_mapped_and_link_local_metadata_addresses() -> None:
    with pytest.raises(ValueError, match="blocked"):
        _assert_not_metadata_url("http://[::ffff:169.254.169.254]/latest/meta-data/")
    with pytest.raises(ValueError, match="blocked"):
        _assert_not_metadata_url("http://169.254.1.10/secret")
    with pytest.raises(ValueError, match="blocked"):
        _assert_not_metadata_url("http://[fe80::1]/metadata")
    # Normal URLs remain allowed
    _assert_not_metadata_url("https://example.com/docs")


@pytest.mark.asyncio
async def test_shell_tool_redacts_rootfs_runner_output(tmp_path: Path) -> None:
    vault = SecretVault(fallback_path=tmp_path / "vault.json", use_keyring=False)
    vault.set_secret("DEMO_SECRET", "super-secret-token-9999")

    class _FakeResult:
        command = "echo super-secret-token-9999"
        cwd = "/workspace"
        exit_code = 0
        truncated = False
        stdout = "output: \x1b[31msuper-secret-token-9999\x1b[0m"
        stderr = ""
        image_name = "ubuntu:24.04"
        backend = "fake"

    class _FakeRunner:
        async def execute(self, command: str, cwd: str = ".") -> _FakeResult:
            return _FakeResult()

    res = await run_shell_tool(
        workspace=tmp_path,
        arguments={"command": "echo super-secret-token-9999"},
        vault=vault,
        rootfs_runner=_FakeRunner(),
    )
    assert "super-secret-token-9999" not in res["stdout"]
    assert "super-secret-token-9999" not in res["command"]
    assert "\x1b" not in res["stdout"]
    assert "[REDACTED_SECRET]" in res["stdout"]


@pytest.mark.asyncio
async def test_settings_modal_preserves_oci_and_memory_fields(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    home = tmp_path / "home"
    initial = HarnessSettings(
        workspace_backend="oci",
        workspace_image="alpine:3.20",
        workspace_mount_mode="bind",
        sandbox_idle_timeout_seconds=120.0,
        auto_memory_reclaim_enabled=False,
        auto_memory_reclaim_interval_seconds=60.0,
    )
    save_settings(initial, harness_home=home)

    app = EMHarnessApp(workspace=ws, harness_home=home)
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        app.action_open_settings()
        await pilot.pause()
        assert isinstance(app.screen, SettingsModal)
        await pilot.click("#save")
        await pilot.pause()

        assert app.settings.workspace_backend == "oci"
        assert app.settings.workspace_image == "alpine:3.20"
        assert app.settings.workspace_mount_mode == "bind"
        assert app.settings.sandbox_idle_timeout_seconds == 120.0
        assert app.settings.auto_memory_reclaim_enabled is False
        assert app.settings.auto_memory_reclaim_interval_seconds == 60.0


@pytest.mark.asyncio
async def test_modals_and_action_bar_unclipped_on_80x24_terminal(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "alpha.py").write_text("print('a')\n", encoding="utf-8")
    (ws / "beta.md").write_text("# beta\n", encoding="utf-8")
    home = tmp_path / "home"

    app = EMHarnessApp(workspace=ws, harness_home=home)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()

        # Action bar allows horizontal scrolling so narrow terminals don't lose buttons
        action_bar = app.query_one("#action-bar")
        assert action_bar.styles.overflow_x == "auto"

        # ApprovalPolicyModal Cancel button stays visible inside 80x24
        app.action_open_approval_policy()
        await pilot.pause()
        assert isinstance(app.screen, ApprovalPolicyModal)
        assert app.screen.query_one("#cancel", Button).region.bottom <= 24
        app.screen.dismiss(None)
        await pilot.pause()

        # WorkspacePickerModal Select button stays visible inside 80x24
        app.action_open_workspace()
        await pilot.pause()
        assert isinstance(app.screen, WorkspacePickerModal)
        assert app.screen.query_one("#btn-ws-select", Button).region.bottom <= 24
        app.screen.dismiss(None)
        await pilot.pause()

        # SecretsModal Save button stays visible, focuses #sec-key, and uses semantic error class
        app.action_open_secrets()
        await pilot.pause()
        assert isinstance(app.screen, SecretsModal)
        assert app.screen.query_one("#save", Button).region.bottom <= 24
        assert app.focused is app.screen.query_one("#sec-key", ClipboardInput)
        await pilot.click("#save")
        await pilot.pause()
        assert app.screen.query_one("#sec-status", Static).has_class("status-error")
        app.screen.dismiss(True)
        await pilot.pause()

        # AttachFileModal stays visible AND filters files live as the user types
        app.action_attach_file()
        await pilot.pause()
        assert isinstance(app.screen, AttachFileModal)
        assert app.screen.query_one("#btn-attach-confirm", Button).region.bottom <= 24
        inp = app.screen.query_one("#attach-path-input", ClipboardInput)
        inp.value = "beta"
        await pilot.pause()
        lv = app.screen.query_one("#attach-list", ListView)
        assert len(lv.children) == 1
        app.screen.dismiss(None)
        await pilot.pause()

        # ModePickerModal gives editor pane adequate width on 80-col terminal
        app.action_open_modes()
        await pilot.pause()
        assert isinstance(app.screen, ModePickerModal)
        assert app.screen.query_one("#mode-detail-scroll").region.width >= 35
        app.screen.dismiss(None)
        await pilot.pause()

        # EditMessageModal with selection context keeps Save button visible inside 80x24
        app.push_screen(
            EditMessageModal(role="user", full_text="hello world", selection_start=0, selection_end=5)
        )
        await pilot.pause()
        assert app.screen.query_one("#btn-edit-save", Button).region.bottom <= 24
        app.screen.dismiss(None)
        await pilot.pause()

        # Focus returns to composer after closing modals
        assert app.focused is app.query_one("#prompt-input", PromptTextArea)


@pytest.mark.asyncio
async def test_attachment_only_enter_submits_and_stopped_partial_message_deletable(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "sample.txt").write_text("sample content\n", encoding="utf-8")
    home = tmp_path / "home"

    entered = asyncio.Event()
    release = asyncio.Event()

    class _SlowStreamProvider(LLMProvider):
        def build_request(self, *, system_prompt, messages, tools=None):
            return ("http://localhost/chat", {}, {})

        def parse_response(self, data):
            return LLMResponse(content="done")

        async def complete(self, *, system_prompt, messages, tools=None):
            return LLMResponse(content="done")

        async def stream_complete(
            self, *, system_prompt, messages, tools=None, on_chunk=None
        ):
            if on_chunk is not None:
                on_chunk(StreamChunk(kind="content", text="Partial streamed reply"))
            entered.set()
            await release.wait()
            return LLMResponse(content="Partial streamed reply")

    app = EMHarnessApp(workspace=ws, harness_home=home)
    app.settings.llm.model = "gpt-4o"
    app.settings.llm.stream_enabled = True
    app._create_llm_provider = lambda: _SlowStreamProvider(  # type: ignore[method-assign]
        base_url="http://localhost", model="gpt-4o", api_key=""
    )

    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        # Thinking banner safely disables Rich markup even with brackets in model/phase
        app._set_thinking_banner(True, phase="Running [bold]tool[/bold]")
        await pilot.pause()
        app._set_thinking_banner(False)

        # Stage attachment with empty prompt and press Enter -> should submit!
        att = app.attach_file("sample.txt")
        assert att is not None
        composer = app.query_one("#prompt-input", PromptTextArea)
        composer.focus()
        assert composer.value == ""
        await pilot.press("enter")

        await asyncio.wait_for(entered.wait(), timeout=5.0)
        await pilot.pause()
        # Cancel generation mid-stream
        app.action_stop_generation()
        await pilot.pause()

        # Partial assistant message should have a valid id and be linked to the UI box
        assistant_msgs = [m for m in app.mode_manager.conversation if m.role == "assistant"]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0].id
        boxes = list(app.query(AssistantResponseBox))
        assert len(boxes) == 1
        assert boxes[0].message_id == assistant_msgs[0].id
        assert boxes[0].message_index is not None

        # Deleting that stopped assistant message succeeds cleanly
        assert app.delete_message_at_index(boxes[0].message_index) is True
        assert all(m.role != "assistant" for m in app.mode_manager.conversation)


def test_mode_manager_set_workspace_resets_eval_gate(tmp_path: Path) -> None:
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    home = tmp_path / "home"
    app = EMHarnessApp(workspace=ws1, harness_home=home)
    gate1 = app.mode_manager.get_eval_gate()
    assert gate1.workspace == ws1.resolve()
    app.mode_manager.set_workspace(ws2)
    gate2 = app.mode_manager.get_eval_gate()
    assert gate2.workspace == ws2.resolve()
