"""Comprehensive tests for EM Harness v0.1.2: agent mode, built-in tools, approval policy, Stop button, and scrolling."""

from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path
import sys
from typing import Any

import httpx
import pytest
from textual.widgets import Button

from em_harness import __version__
from em_harness.cli import main as cli_main
from em_harness.config import load_settings
from em_harness.llm.base import (
    LLMProvider,
    LLMResponse,
    Message,
    StreamChunk,
    ToolCall,
    ToolDefinition,
)
from em_harness.modes.manager import ModeManager
from em_harness.security.approval import (
    classify_shell_command,
    requires_user_approval,
)
from em_harness.security.paths import PathSecurityError
from em_harness.security.policy import ImmutabilityError
from em_harness.security.secrets import SecretVault
from em_harness.tools.fetch import run_fetch_tool
from em_harness.tools.filesystem import FilesystemToolkit
from em_harness.tools.shell import run_shell_tool
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import ApprovalPolicyModal, ToolApprovalModal
from em_harness.tui.widgets import AssistantResponseBox, ChatScroll, PromptTextArea, SystemNoticeBox
from em_harness.versioning.git_store import DulwichConfigStore

EXPECTED_MCP_FS_TOOLS = {
    "read_text_file",
    "read_file",
    "read_media_file",
    "read_multiple_files",
    "write_file",
    "append_file",
    "edit_file",
    "create_directory",
    "list_directory",
    "list_directory_with_sizes",
    "directory_tree",
    "move_file",
    "copy_file",
    "search_files",
    "get_file_info",
    "list_allowed_directories",
}


def test_version_is_0_1_2(tmp_path: Path) -> None:
    assert __version__ == "0.4.4"
    pyproject_text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.4.4"' in pyproject_text

    # CLI approval subcommand round-trip
    harness_home = tmp_path / ".em-harness"
    rc = cli_main(["--harness-home", str(harness_home), "approval", "set", "always_review"])
    assert rc == 0
    assert load_settings(harness_home).approval_policy == "always_review"


@pytest.mark.asyncio
async def test_agent_mode_is_builtin_immutable_with_zero_mcp_and_all_tools(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    store = DulwichConfigStore(harness_home)
    manager = ModeManager(harness_home=harness_home, workspace=workspace, vault=vault, git_store=store)

    mode_names = [m.name for m in manager.list_modes()]
    assert "agent" in mode_names

    # Built-in agent mode is immutable against customization tampering
    with pytest.raises(ImmutabilityError):
        manager.staging.stage_write("agent", "system_prompt.md", "tampered")

    bundle = await manager.switch_mode("agent", user_approved=True)
    assert bundle.metadata.name == "agent"
    assert bundle.metadata.immutable is True
    assert bundle.mcp_servers == {}
    assert manager.mcp_manager.active_count == 0

    tool_names = {t.name for t in manager.get_available_tools()}
    assert EXPECTED_MCP_FS_TOOLS.issubset(tool_names)
    assert "shell" in tool_names
    assert "fetch" in tool_names
    assert "request_mode_switch" in tool_names


def test_builtin_filesystem_tools_cover_full_mcp_spec_and_security(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    vault.set_secret("API_TOKEN", "top-secret-xyz")
    fs = FilesystemToolkit(workspace=workspace, vault=vault)

    assert EXPECTED_MCP_FS_TOOLS.issubset(fs.tool_names)

    # list_allowed_directories
    allowed = fs.execute("list_allowed_directories", {})
    assert allowed["allowed_directories"] == [str(Path(os.path.realpath(workspace)))]

    # write_file fails if parent directory does not exist (MCP spec)
    with pytest.raises(FileNotFoundError, match="Parent directory does not exist"):
        fs.execute("write_file", {"path": "missing_dir/a.txt", "content": "hi"})

    # create_directory + write_file + append_file
    fs.execute("create_directory", {"path": "src/pkg"})
    fs.execute("write_file", {"path": "src/pkg/app.py", "content": "def greet():\n    return 'old'\n"})
    fs.execute("append_file", {"path": "src/pkg/app.py", "content": "# token=top-secret-xyz\n"})

    # read_text_file & read_file + head/tail + redaction
    full = fs.execute("read_text_file", {"path": "src/pkg/app.py"})
    assert "def greet():" in full["content"]
    assert "top-secret-xyz" not in full["content"]
    assert "[REDACTED_SECRET]" in full["content"]

    head1 = fs.execute("read_file", {"path": "src/pkg/app.py", "head": 1})
    assert head1["content"] == "def greet():"
    tail1 = fs.execute("read_text_file", {"path": "src/pkg/app.py", "tail": 1})
    assert "[REDACTED_SECRET]" in tail1["content"]
    with pytest.raises(ValueError, match="Cannot specify both"):
        fs.execute("read_text_file", {"path": "src/pkg/app.py", "head": 1, "tail": 1})

    # edit_file dryRun + whitespace-normalized indentation-preserving edit
    dry = fs.execute(
        "edit_file",
        {
            "path": "src/pkg/app.py",
            "edits": [{"oldText": "return 'old'", "newText": "return 'new'"}],
            "dryRun": True,
        },
    )
    assert dry["status"] == "dry_run"
    assert "-    return 'old'" in dry["diff"]
    assert "+    return 'new'" in dry["diff"]
    assert "old" in (workspace / "src/pkg/app.py").read_text(encoding="utf-8")

    applied = fs.execute(
        "edit_file",
        {
            "path": "src/pkg/app.py",
            "edits": [{"oldText": "return 'old'", "newText": "return 'new'"}],
            "dryRun": False,
        },
    )
    assert applied["status"] == "edited"
    assert "    return 'new'" in (workspace / "src/pkg/app.py").read_text(encoding="utf-8")

    # read_media_file
    png_bytes = b"\x89PNG\r\n\x1a\nfake"
    (workspace / "logo.png").write_bytes(png_bytes)
    media = fs.execute("read_media_file", {"path": "logo.png"})
    assert media["type"] == "image"
    assert media["mimeType"] == "image/png"
    assert base64.b64decode(media["data"]) == png_bytes

    # read_multiple_files (one valid, one missing)
    multi = fs.execute("read_multiple_files", {"paths": ["src/pkg/app.py", "does_not_exist.txt"]})
    assert len(multi["files"]) == 2
    assert "content" in multi["files"][0]
    assert "error" in multi["files"][1]

    # copy_file & move_file
    fs.execute("copy_file", {"source": "src/pkg/app.py", "destination": "src/pkg/app_copy.py"})
    assert (workspace / "src/pkg/app_copy.py").is_file()
    fs.execute("move_file", {"source": "src/pkg/app_copy.py", "destination": "src/pkg/app_moved.py"})
    assert not (workspace / "src/pkg/app_copy.py").exists()
    assert (workspace / "src/pkg/app_moved.py").is_file()

    # list_directory & list_directory_with_sizes
    listing = fs.execute("list_directory", {"path": "src/pkg"})
    assert "[FILE] app.py" in listing["entries"]
    sized = fs.execute("list_directory_with_sizes", {"path": "src/pkg", "sortBy": "size"})
    assert sized["total_files"] == 2

    # directory_tree with depth & excludePatterns
    fs.execute("create_directory", {"path": "node_modules/fake"})
    fs.execute("write_file", {"path": "node_modules/fake/index.js", "content": "x"})
    tree = fs.execute("directory_tree", {"path": ".", "excludePatterns": ["node_modules"], "depth": 2})
    top_names = [n["name"] for n in tree["tree"]]
    assert "node_modules" not in top_names
    assert "src" in top_names

    # search_files
    found = fs.execute("search_files", {"path": ".", "pattern": "**/*.py", "excludePatterns": ["node_modules"]})
    assert any(p.endswith("app.py") for p in found["matches"])
    none_found = fs.execute("search_files", {"path": ".", "pattern": "*.rs"})
    assert none_found["matches"] == []
    assert "No matches found" in none_found["message"]

    # get_file_info
    info = fs.execute("get_file_info", {"path": "src/pkg/app.py"})
    assert info["isFile"] is True
    assert info["hardLinks"] >= 1
    assert info["size"] > 0

    # Path traversal blocked
    with pytest.raises(PathSecurityError):
        fs.execute("read_text_file", {"path": "../../etc/passwd"})


@pytest.mark.asyncio
async def test_builtin_shell_tool_executes_redacts_and_cancels(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    vault.set_secret("DB_PASS", "super-secret-db-pass")

    (workspace / "probe.py").write_text("print('hello super-secret-db-pass')\n", encoding="utf-8")
    (workspace / "sleep_probe.py").write_text("import time; time.sleep(30)\n", encoding="utf-8")
    py = f'"{sys.executable}"'

    res = await run_shell_tool(
        workspace=workspace,
        arguments={"command": f"{py} probe.py"},
        vault=vault,
    )
    assert res["exit_code"] == 0
    assert "hello [REDACTED_SECRET]" in res["stdout"]
    assert "super-secret-db-pass" not in res["stdout"]

    # cwd outside workspace is rejected
    with pytest.raises(PathSecurityError):
        await run_shell_tool(
            workspace=workspace,
            arguments={"command": f"{py} --version", "cwd": ".."},
            vault=vault,
        )

    # Task cancellation terminates long-running command cleanly
    task = asyncio.create_task(
        run_shell_tool(
            workspace=workspace,
            arguments={"command": f"{py} sleep_probe.py", "timeout_seconds": 30},
            vault=vault,
        )
    )
    await asyncio.sleep(0.15)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_builtin_fetch_tool_uses_markitdown_backbone(tmp_path: Path) -> None:
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    vault.set_secret("LEAK_KEY", "secret-page-token")

    html = (
        "<html><head><title>EM Docs</title></head>"
        "<body><h1>Guide</h1><p>Use <strong>MarkItDown</strong> safely. secret-page-token</p></body></html>"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            content=html.encode("utf-8"),
        )

    transport = httpx.MockTransport(_handler)
    res = await run_fetch_tool(
        arguments={"url": "https://docs.example.test/guide", "max_length": 5000},
        vault=vault,
        transport=transport,
    )
    assert res["status_code"] == 200
    assert res["converter"] == "markitdown"
    assert res["title"] == "EM Docs"
    assert "# Guide" in res["content"]
    assert "**MarkItDown**" in res["content"]
    assert "secret-page-token" not in res["content"]
    assert "[REDACTED_SECRET]" in res["content"]

    # Non-http(s) schemes are rejected
    with pytest.raises(ValueError, match="http:// or https://"):
        await run_fetch_tool(arguments={"url": "file:///etc/passwd"}, vault=vault, transport=transport)


def test_approval_policy_classification_and_gating() -> None:
    assert classify_shell_command("pytest -v")[0] is True
    assert classify_shell_command("git status && git diff")[0] is True
    assert classify_shell_command("ruff check src")[0] is True
    assert classify_shell_command("rm -rf build")[0] is False
    assert classify_shell_command("echo x > out.txt")[0] is False
    assert classify_shell_command("python3 -c 'import os'")[0] is False
    assert classify_shell_command("git push origin main")[0] is False

    # auto_approve never prompts
    assert requires_user_approval("auto_approve", "write_file", {"path": "a.py"})[0] is False
    assert requires_user_approval("auto_approve", "shell", {"command": "rm -rf tmp"})[0] is False

    # always_review prompts for everything (even read-only)
    assert requires_user_approval("always_review", "read_text_file", {"path": "a.py"})[0] is True
    assert requires_user_approval("always_review", "fetch", {"url": "https://example.com"})[0] is True

    # auto_safe auto-approves safe reads/fetch/tests and prompts for writes/risky shell
    assert requires_user_approval("auto_safe", "read_text_file", {"path": "a.py"})[0] is False
    assert requires_user_approval("auto_safe", "edit_file", {"path": "a.py", "dryRun": True})[0] is False
    assert requires_user_approval("auto_safe", "edit_file", {"path": "a.py", "dryRun": False})[0] is True
    assert requires_user_approval("auto_safe", "write_file", {"path": "a.py"})[0] is True
    assert requires_user_approval("auto_safe", "fetch", {"url": "https://example.com"})[0] is False
    assert requires_user_approval("auto_safe", "shell", {"command": "pytest -q"})[0] is False
    assert requires_user_approval("auto_safe", "shell", {"command": "rm foo.txt"})[0] is True


async def _wait_until(predicate, pilot, *, timeout: float = 5.0) -> None:
    """Poll a TUI condition deterministically without relying on fixed sleeps."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("Timed out waiting for TUI condition")
        await pilot.pause(0.02)


class _SlowStreamingProvider(LLMProvider):
    """Event-gated streaming provider for deterministic Stop and live-scroll tests."""

    def __init__(
        self,
        *,
        initial_chunks: int = 5,
        after_gate_chunks: int = 12,
        delay: float = 0.01,
        hold_until_cancelled: bool = True,
    ) -> None:
        super().__init__(base_url="http://local", model="gpt-4o", api_key="")
        self.initial_chunks = initial_chunks
        self.after_gate_chunks = after_gate_chunks
        self.delay = delay
        self.hold_until_cancelled = hold_until_cancelled
        self.cancelled = False
        self.chunks_emitted = 0
        self.initial_emitted = asyncio.Event()
        self.release_gate = asyncio.Event()
        self.more_emitted = asyncio.Event()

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
        parts: list[str] = []
        try:
            for idx in range(self.initial_chunks):
                piece = f"Line {idx + 1}: streaming output token block for testing.\n\n"
                parts.append(piece)
                self.chunks_emitted += 1
                if on_chunk:
                    on_chunk(StreamChunk(kind="content", text=piece))
                await asyncio.sleep(self.delay)
            self.initial_emitted.set()

            await self.release_gate.wait()

            for offset in range(self.after_gate_chunks):
                idx = self.initial_chunks + offset
                piece = f"Line {idx + 1}: streaming output token block for testing.\n\n"
                parts.append(piece)
                self.chunks_emitted += 1
                if on_chunk:
                    on_chunk(StreamChunk(kind="content", text=piece))
                await asyncio.sleep(self.delay)
            self.more_emitted.set()

            if self.hold_until_cancelled:
                await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return LLMResponse(content="".join(parts), model=self.model)


class _ToolCallingAgentProvider(LLMProvider):
    """Emits a single write_file tool call in round 1 and summarizes in round 2."""

    def __init__(self) -> None:
        super().__init__(base_url="http://local", model="gpt-4o", api_key="")
        self.calls = 0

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
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc_1",
                        name="write_file",
                        arguments={"path": "created_by_agent.txt", "content": "hello agent"},
                    )
                ],
                model=self.model,
            )
        return LLMResponse(content="Finished tool turn.", model=self.model)

    async def stream_complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_chunk=None,
    ) -> LLMResponse:
        return await self.complete(system_prompt=system_prompt, messages=messages, tools=tools)


@pytest.mark.asyncio
async def test_tui_approval_button_switches_all_three_policies(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        assert app.settings.approval_policy == "auto_safe"
        assert "APPROVAL: Auto Safe" in app._format_status_bar()

        # Click Approval button -> select Always Review
        await pilot.click("#btn-approval")
        await pilot.pause()
        assert isinstance(app.screen, ApprovalPolicyModal)
        await pilot.click("#policy-always_review")
        await pilot.pause()
        assert app.settings.approval_policy == "always_review"
        assert "APPROVAL: Review" in app._format_status_bar()
        assert load_settings(harness_home).approval_policy == "always_review"

        # Click Approval button -> select Auto Approval
        await pilot.click("#btn-approval")
        await pilot.pause()
        await pilot.click("#policy-auto_approve")
        await pilot.pause()
        assert app.settings.approval_policy == "auto_approve"
        assert "APPROVAL: Auto" in app._format_status_bar()
        assert load_settings(harness_home).approval_policy == "auto_approve"

        # Slash command back to Auto Safe Approval
        await app._handle_slash_command("/approval safe")
        await pilot.pause()
        assert app.settings.approval_policy == "auto_safe"


@pytest.mark.asyncio
async def test_tui_stop_button_cancels_active_generation_cleanly(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    provider = _SlowStreamingProvider(initial_chunks=4, after_gate_chunks=10, delay=0.01)
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]

    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        stop_btn = app.query_one("#btn-stop", Button)
        assert stop_btn.disabled is True

        inp = app.query_one("#prompt-input", PromptTextArea)
        inp.value = "Generate a long response"
        await pilot.press("enter")
        await asyncio.wait_for(provider.initial_emitted.wait(), timeout=5.0)
        await pilot.pause()

        assert app._busy is True
        assert stop_btn.disabled is False
        assert provider.chunks_emitted >= 2

        # Click Stop button while streaming is deterministically in flight
        await pilot.click("#btn-stop")
        await _wait_until(lambda: not app._busy, pilot, timeout=5.0)
        await pilot.pause()

        assert provider.cancelled is True
        assert app._busy is False
        assert stop_btn.disabled is True
        notices = [n.notice_text for n in app.query(SystemNoticeBox)]
        assert any("[stopped]" in n for n in notices)
        boxes = list(app.query(AssistantResponseBox))
        assert len(boxes) == 1
        assert boxes[0].is_streaming is False


@pytest.mark.asyncio
async def test_tui_scrolling_works_during_active_streaming_without_yanking_back(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    provider = _SlowStreamingProvider(initial_chunks=5, after_gate_chunks=12, delay=0.01)
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home)
    app._create_llm_provider = lambda: provider  # type: ignore[method-assign]

    async with app.run_test(size=(120, 28)) as pilot:
        await pilot.pause()
        chat = app.query_one("#chat-scroll", ChatScroll)

        # Pre-populate enough boxes so vertical overflow exists immediately
        for idx in range(8):
            app._append_assistant_box(f"### Prior Message {idx}\n\n" + ("Line of prior text.\n" * 4))
        await pilot.pause()

        inp = app.query_one("#prompt-input", PromptTextArea)
        inp.value = "Stream lots of lines"
        await pilot.press("enter")
        await asyncio.wait_for(provider.initial_emitted.wait(), timeout=5.0)
        await pilot.pause()

        assert app._busy is True
        assert chat.max_scroll_y > 10.0

        # User scrolls UP while the model is deterministically paused mid-stream
        await pilot.press("pageup")
        await pilot.pause()
        scrolled_y = chat.scroll_y
        assert chat.auto_follow is False
        assert scrolled_y < chat.max_scroll_y - 2.0

        # Release the gate so 12 more streamed chunks arrive while user is reading above
        emitted_before = provider.chunks_emitted
        provider.release_gate.set()
        await asyncio.wait_for(provider.more_emitted.wait(), timeout=5.0)
        await pilot.pause()

        assert provider.chunks_emitted > emitted_before
        assert chat.auto_follow is False
        assert chat.scroll_y == pytest.approx(scrolled_y, abs=1.0)

        # Cleanly stop the stream
        await pilot.click("#btn-stop")
        await _wait_until(lambda: not app._busy, pilot, timeout=5.0)
        await pilot.pause()
        assert app._busy is False


@pytest.mark.asyncio
async def test_tui_agent_mode_tool_approval_modal_approve_and_deny(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    # 1. Approve flow under auto_safe (write_file requires approval)
    provider1 = _ToolCallingAgentProvider()
    app = EMHarnessApp(workspace=workspace, harness_home=harness_home, initial_mode="agent")
    app._create_llm_provider = lambda: provider1  # type: ignore[method-assign]

    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        assert app.mode_manager.active_mode.metadata.name == "agent"

        inp = app.query_one("#prompt-input", PromptTextArea)
        inp.value = "Create a file"
        await pilot.press("enter")
        await _wait_until(
            lambda: isinstance(app.screen, ToolApprovalModal)
            and bool(list(app.screen.query("#approve")))
            and app.screen.query_one("#approve", Button).region.width > 0,
            pilot,
            timeout=5.0,
        )

        assert isinstance(app.screen, ToolApprovalModal)
        await pilot.click("#approve")
        await _wait_until(lambda: not app._busy, pilot, timeout=5.0)
        await pilot.pause()

        assert (workspace / "created_by_agent.txt").read_text(encoding="utf-8") == "hello agent"
        assert app._busy is False

        # 2. Deny flow -> file is NOT modified
        (workspace / "created_by_agent.txt").unlink()
        provider2 = _ToolCallingAgentProvider()
        app._create_llm_provider = lambda: provider2  # type: ignore[method-assign]

        inp.value = "Create the file again"
        await pilot.press("enter")
        await _wait_until(
            lambda: isinstance(app.screen, ToolApprovalModal)
            and bool(list(app.screen.query("#deny")))
            and app.screen.query_one("#deny", Button).region.width > 0,
            pilot,
            timeout=5.0,
        )

        assert isinstance(app.screen, ToolApprovalModal)
        await pilot.click("#deny")
        await _wait_until(lambda: not app._busy, pilot, timeout=5.0)
        await pilot.pause()

        assert not (workspace / "created_by_agent.txt").exists()
        notices = [n.notice_text for n in app.query(SystemNoticeBox)]
        assert any("denied" in n.lower() for n in notices)
