"""Regression test suite for the EM Harness v0.1.10 audit fixes.

Covers sandbox 1.x compatibility, defense-in-depth security hardening, provider &
compaction correctness, atomic persistence & recovery, CLI error boundaries, and
TUI modal/UX safety.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import stat
import sys

import httpx
import pytest
from textual.widgets import Button

from em_harness import __version__
from em_harness.cli import main as cli_main
from em_harness.config import HarnessSettings, save_settings
from em_harness.history.store import ChatHistoryStore
from em_harness.llm.anthropic_compat import AnthropicCompatibleProvider
from em_harness.llm.base import (
    LLMProvider,
    LLMResponse,
    Message,
    ToolCall,
    ToolDefinition,
    extract_inline_think_tags,
)
from em_harness.llm.context import ContextCompactor
from em_harness.llm.gemini_compat import GeminiCompatibleProvider
from em_harness.llm.openai_compat import OpenAICompatibleProvider
from em_harness.mcp.client import MCPHttpClient, MCPStdioClient
from em_harness.mcp.manager import MCPServerManager
from em_harness.modes.manager import ModeManager
from em_harness.modes.skill_loader import load_skill_from_directory
from em_harness.sandbox.monty_runner import (
    MontySandboxRunner,
    SandboxExecutionError,
    resolve_monty_binary,
)
from em_harness.security.approval import (
    ToolSafetyInfo,
    is_private_or_local_url,
    requires_user_approval,
)
from em_harness.security.policy import ImmutabilityError, SecurityPolicy
from em_harness.security.secrets import SecretNotFoundError, SecretVault, scrub_sensitive_env
from em_harness.security.staging import StagingBuffer
from em_harness.tools.fetch import run_fetch_tool
from em_harness.tools.filesystem import FilesystemToolkit
from em_harness.tools.markitdown_tool import run_markitdown_tool
from em_harness.tools.shell import run_shell_tool
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import (
    ApprovalPolicyModal,
    ChatHistoryModal,
    ContextWindowModal,
    DiffApprovalModal,
    GitHistoryModal,
    ModeSwitchModal,
    SecretsModal,
    ToolApprovalModal,
)
from em_harness.tui.widgets import ClipboardInput, PromptTextArea
from em_harness.versioning.git_store import DulwichConfigStore


def test_v0110_version_metadata() -> None:
    assert __version__ == "0.4.4"
    repo_root = Path(__file__).resolve().parent.parent
    assert 'version = "0.4.4"' in (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert "### v0.1.10 Highlights" in (repo_root / "README.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Real pydantic-monty 1.x integration & sandbox hardening
# ---------------------------------------------------------------------------


def test_real_monty_binary_and_sandbox_execution(tmp_path: Path) -> None:
    monty_bin = resolve_monty_binary()
    assert monty_bin.is_file()

    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "hello.txt").write_text("sandbox-hello", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    (workspace / "escape_link.txt").symlink_to(outside)

    runner = MontySandboxRunner(workspace=workspace, timeout_seconds=10.0, max_memory_mb=128)

    # Read + write + list inside real pydantic-monty worker pool
    code = (
        "data = read_workspace('hello.txt')\n"
        "write_workspace('out.txt', data.upper())\n"
        "entries = list_workspace('.')\n"
        "{'data': data, 'has_out': 'out.txt' in entries, 'has_escape': 'escape_link.txt' in entries}\n"
    )
    result = runner.execute(
        code=code,
        inputs={},
        allowed_capabilities={"fs:read_workspace", "fs:write_workspace", "fs:list_workspace"},
    )
    assert result.output["data"] == "sandbox-hello"
    assert result.output["has_out"] is True
    assert result.output["has_escape"] is False  # symlink pointing outside workspace is excluded
    assert (workspace / "out.txt").read_text(encoding="utf-8") == "SANDBOX-HELLO"

    # Denied capability must raise PermissionError / SandboxExecutionError
    with pytest.raises((PermissionError, SandboxExecutionError)):
        runner.execute(
            code="write_workspace('blocked.txt', 'nope')",
            inputs={},
            allowed_capabilities={"fs:read_workspace"},
        )
    assert not (workspace / "blocked.txt").exists()


# ---------------------------------------------------------------------------
# 2. Security: Vault, Env Scrubbing, Policy, Staging, Approval, SSRF, FS, MCP
# ---------------------------------------------------------------------------


def test_vault_permissions_key_validation_and_env_scrubbing(tmp_path: Path) -> None:
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    vault.set_secret("MY_API_KEY", "sk-super-secret-value-123456")

    if os.name != "nt":
        dir_mode = stat.S_IMODE(vault.vault_dir.stat().st_mode)
        file_mode = stat.S_IMODE((vault.vault_dir / "secrets.json").stat().st_mode)
        idx_mode = stat.S_IMODE((vault.vault_dir / "keys.index.json").stat().st_mode)
        assert dir_mode == 0o700
        assert file_mode == 0o600
        assert idx_mode == 0o600

    with pytest.raises(ValueError):
        vault.delete_secret("bad key!")

    scrubbed = scrub_sensitive_env(
        {
            "PATH": "/usr/bin",
            "HOME": "/home/user",
            "OPENAI_API_KEY": "sk-123",
            "ANTHROPIC_API_KEY": "ant-456",
            "AWS_SECRET_ACCESS_KEY": "aws-789",
            "GITHUB_TOKEN": "ghp_abc",
            "CUSTOM_BEARER_TOKEN": "tok",
            "SAFE_FLAG": "1",
        }
    )
    assert scrubbed["PATH"] == "/usr/bin"
    assert scrubbed["HOME"] == "/home/user"
    assert scrubbed["SAFE_FLAG"] == "1"
    for leaked in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "GITHUB_TOKEN",
        "CUSTOM_BEARER_TOKEN",
    ):
        assert leaked not in scrubbed


def test_policy_and_staging_normalization_and_audit(tmp_path: Path) -> None:
    harness_home = tmp_path / "harness"
    modes_dir = harness_home / "modes"
    modes_dir.mkdir(parents=True)
    policy = SecurityPolicy(harness_home=harness_home, vault_dir=tmp_path / "vault")

    # Directory-only / dot relative paths must be rejected
    for bad_rel in ("", "/", "skills/", "tools/", "skills/.", "tools/.."):
        with pytest.raises((ImmutabilityError, ValueError)):
            policy.assert_customization_target_allowed("custom", bad_rel)

    staging = StagingBuffer(policy)
    # Leading slash or backslash must NOT bypass MCP audit or mode capability extraction
    staging.stage_write(
        "custom",
        "/mcpservers.json",
        json.dumps(
            {
                "mcpServers": {
                    "remote": {
                        "transport": "http",
                        "url": "https://mcp.example.com/rpc",
                        "headers": {"Authorization": "Bearer raw-token-leak"},
                    }
                }
            }
        ),
    )
    staging.stage_write(
        "custom",
        "mode.json",
        json.dumps(
            {
                "name": "custom",
                "description": "Custom mode",
                "enabled_builtin_tools": ["shell", "fetch"],
            }
        ),
    )
    review = staging.build_review()
    assert any("Authorization" in w and "SECURITY ALERT" in w for w in review.mcp_warnings)
    assert "custom/mode.json" in review.requested_capabilities
    assert "builtin:shell" in review.requested_capabilities["custom/mode.json"]

    # Non-dict mcpServers must emit warning rather than crashing build_review()
    staging.clear()
    staging.stage_write("custom", "mcpservers.json", json.dumps({"mcpServers": ["bad"]}))
    review2 = staging.build_review()
    assert any("Invalid 'mcpServers'" in w for w in review2.mcp_warnings)


def test_auto_safe_approval_blocks_escapes_mutating_flags_and_private_urls() -> None:
    unsafe_cmds = [
        "cat /etc/passwd",
        "cat ~/.ssh/id_rsa",
        "cat ../outside.txt",
        "cat .em-harness-vault/secrets.json",
        "rg --pre sh pattern",
        "sort -o output.txt input.txt",
        "eslint --fix src/",
        "uniq in.txt out.txt",
        "git -c core.pager=sh log",
        "find . -fprint0 /tmp/out",
        "python -m json.tool a.json b.json",
        "ls &&",
    ]
    for cmd in unsafe_cmds:
        needs, _ = requires_user_approval("auto_safe", "shell", {"command": cmd})
        assert needs is True, f"Expected auto_safe to require approval for: {cmd}"

    # Safe workspace-local read-only commands remain auto-approved under auto_safe
    for safe_cmd in ("git status", "ls -la", "rg TODO src", "pytest -q"):
        needs, _ = requires_user_approval("auto_safe", "shell", {"command": safe_cmd})
        assert needs is False, f"Expected auto_safe to allow: {safe_cmd}"

    # Private / local / metadata URLs require approval under auto_safe
    assert is_private_or_local_url("http://169.254.169.254/latest/meta-data/") is True
    assert is_private_or_local_url("http://127.0.0.1:8080/admin") is True
    assert is_private_or_local_url("https://example.com/docs") is False

    needs_local, _ = requires_user_approval(
        "auto_safe", "fetch", {"url": "http://127.0.0.1:9000/secret"}
    )
    needs_public, _ = requires_user_approval(
        "auto_safe", "fetch", {"url": "https://example.com/docs"}
    )
    assert needs_local is True
    assert needs_public is False


async def test_fetch_and_markitdown_block_metadata_ssrf_and_invalid_args(tmp_path: Path) -> None:
    vault = SecretVault(fallback_path=tmp_path / "v" / "secrets.json", use_keyring=False)
    with pytest.raises(ValueError, match="metadata"):
        await run_fetch_tool(
            arguments={"url": "http://169.254.169.254/latest/meta-data/"},
            vault=vault,
        )
    with pytest.raises(ValueError, match="metadata"):
        await run_fetch_tool(
            arguments={"url": "http://metadata.google.internal/computeMetadata/v1/"},
            vault=vault,
        )
    with pytest.raises(ValueError, match="max_length"):
        await run_fetch_tool(
            arguments={"url": "https://example.com", "max_length": "not-a-number"},
            vault=vault,
        )

    # Redirect to metadata endpoint must also be blocked
    def _redirect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"location": "http://169.254.169.254/latest/meta-data/"},
        )

    with pytest.raises(ValueError, match="metadata"):
        await run_fetch_tool(
            arguments={"url": "https://example.com/start"},
            vault=vault,
            transport=httpx.MockTransport(_redirect_handler),
        )

    with pytest.raises(ValueError, match="metadata"):
        await run_markitdown_tool(
            workspace=tmp_path,
            arguments={"uri": "http://169.254.169.254/latest/meta-data/"},
            vault=vault,
        )
    # Oversized data URI rejected before base64 decoding
    huge_b64 = "A" * (36 * 1024 * 1024)
    with pytest.raises(ValueError, match="maximum allowed size"):
        await run_markitdown_tool(
            workspace=tmp_path,
            arguments={"uri": f"data:text/plain;base64,{huge_b64}"},
            vault=vault,
        )


def test_filesystem_empty_edit_and_symlink_cycle_protection(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "sample.txt").write_text("hello world\n", encoding="utf-8")
    sub = ws / "sub"
    sub.mkdir()
    (sub / "loop").symlink_to(ws)  # symlink cycle back to workspace root

    fs_tool = FilesystemToolkit(workspace=ws)

    # Empty oldText must raise ValueError instead of inserting at index 0
    with pytest.raises(ValueError, match="empty"):
        fs_tool.execute(
            "edit_file",
            {"path": "sample.txt", "edits": [{"oldText": "", "newText": "X"}]},
        )

    # directory_tree and search_files must terminate cleanly without RecursionError
    tree_res = fs_tool.execute("directory_tree", {"path": "."})
    assert "tree" in tree_res
    search_res = fs_tool.execute("search_files", {"path": ".", "pattern": "*.txt"})
    assert "matches" in search_res
    assert any("sample.txt" in p for p in search_res["matches"])


async def test_shell_tool_scrubs_secrets_from_subprocess_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak-to-shell")
    vault = SecretVault(fallback_path=tmp_path / "v" / "secrets.json", use_keyring=False)
    cmd = f"{sys.executable} -c \"import os; print(os.environ.get('OPENAI_API_KEY', 'MISSING'))\""
    res = await run_shell_tool(workspace=tmp_path, arguments={"command": cmd}, vault=vault)
    assert res["exit_code"] == 0
    assert res["stdout"].strip() == "MISSING"


async def test_mcp_stdio_large_payload_and_env_scrubbing_and_http_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-leak")
    server_script = tmp_path / "big_mcp.py"
    server_script.write_text(
        "import json, os, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    rid = req.get('id')\n"
        "    method = req.get('method')\n"
        "    if method == 'initialize':\n"
        "        res = {'protocolVersion': '2024-11-05', 'capabilities': {}}\n"
        "    elif method == 'tools/list':\n"
        "        res = {'tools': [{'name': 'big', 'description': 'x' * 90000, 'inputSchema': {'type': 'object'}}]}\n"
        "    elif method == 'tools/call':\n"
        "        res = {'content': [{'type': 'text', 'text': os.environ.get('ANTHROPIC_API_KEY', 'SCRUBBED')}]}\n"
        "    else:\n"
        "        continue\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )

    client = MCPStdioClient(
        name="bigsrv",
        command=sys.executable,
        args=[str(server_script)],
        env={},
        cwd=str(tmp_path),
    )
    try:
        await client.start()
        tools = await client.initialize_and_list_tools()
        assert len(tools) == 1
        assert len(tools[0].description) == 90000  # exceeds default 64 KiB StreamReader limit!
        call_res = await client.call_tool("big", {})
        assert "SCRUBBED" in str(call_res)
    finally:
        await client.stop()

    with pytest.raises(ValueError, match="http:// or https://"):
        MCPHttpClient(name="bad", url="file:///etc/passwd")

    # MCPServerManager.get_tool_server must preserve prefix-disambiguated routes
    mgr = MCPServerManager(
        workspace=tmp_path,
        vault=SecretVault(fallback_path=tmp_path / "v" / "secrets.json", use_keyring=False),
    )
    td = ToolDefinition(name="search", description="s", input_schema={"type": "object"})
    mgr._server_tools = {"srv_a": [td], "srv_b": [td]}
    exposed = mgr.get_tool_definitions(reserved_tool_names={"search"})
    assert {t.name for t in exposed} == {"srv_a__search", "srv_b__search"}
    assert mgr.get_tool_server("srv_a__search") == "srv_a"
    assert mgr.get_tool_server("srv_b__search") == "srv_b"


def test_mode_manager_and_skill_loader_confinement(tmp_path: Path) -> None:
    harness_home = tmp_path / "harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    git_store = DulwichConfigStore(harness_home)
    mgr = ModeManager(harness_home=harness_home, workspace=workspace, vault=vault, git_store=git_store)

    with pytest.raises(ValueError):
        mgr.load_mode("../escape")

    # Symlink SKILL.md pointing outside skill directory must be rejected
    outside = tmp_path / "outside_skill.md"
    outside.write_text("# Leaked", encoding="utf-8")
    skill_dir = harness_home / "modes" / "base" / "skills" / "badskill"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").symlink_to(outside)
    with pytest.raises((PermissionError, ValueError)):
        load_skill_from_directory(skill_dir, policy=mgr.policy)


async def test_mode_manager_appends_synthetic_tool_results_on_cancel(tmp_path: Path) -> None:
    harness_home = tmp_path / "harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    git_store = DulwichConfigStore(harness_home)
    mgr = ModeManager(harness_home=harness_home, workspace=workspace, vault=vault, git_store=git_store)
    mgr.conversation.append(Message(role="user", content="run two tools"))

    class _TwoToolProvider(LLMProvider):
        def build_request(self, *, system_prompt, messages, tools=None, stream=False):
            return "", {}, {}

        def parse_response(self, data):
            return LLMResponse(content="")

        async def complete(self, *, system_prompt, messages, tools=None) -> LLMResponse:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(id="tc_1", name="read_text_file", arguments={"path": "a.txt"}),
                    ToolCall(id="tc_2", name="read_text_file", arguments={"path": "b.txt"}),
                ],
            )

    provider = _TwoToolProvider(base_url="http://localhost", model="test", api_key="")

    async def _cancel_on_approval(call: ToolCall, safety) -> bool:
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await mgr.run_agent_turn(
            provider=provider,
            stream=False,
            approval_policy="always_review",
            approval_callback=_cancel_on_approval,
        )

    tool_msgs = [m for m in mgr.conversation if m.role == "tool"]
    assert {m.tool_call_id for m in tool_msgs} == {"tc_1", "tc_2"}


# ---------------------------------------------------------------------------
# 3. LLM providers & context compaction fixes
# ---------------------------------------------------------------------------


def test_extract_inline_think_tags_unclosed_and_openai_dedup() -> None:
    thought, clean = extract_inline_think_tags("Answer prefix.<think>unfinished reasoning")
    assert thought == "unfinished reasoning"
    assert clean == "Answer prefix."

    oai = OpenAICompatibleProvider(base_url="http://localhost/v1", model="deepseek-r1", api_key="")
    resp = oai.parse_response(
        {
            "model": "deepseek-r1",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "Final answer",
                        "reasoning_content": "Step 1",
                        "reasoning": "Step 1",
                        "tool_calls": [
                            {"id": "c1", "function": {"name": "ping", "arguments": None}}
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "completion_tokens_details": None},
        }
    )
    assert resp.thinking == "Step 1"
    assert resp.tool_calls[0].arguments == {}


async def test_compaction_preserves_tool_call_pairs_and_provider_role_normalization() -> None:
    compactor = ContextCompactor(keep_recent_messages=2)
    msgs = [
        Message(role="user", content="first"),
        Message(role="assistant", content="first reply"),
        Message(role="user", content="second"),
        Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="call_1", name="ls", arguments={})],
        ),
        Message(role="tool", content='{"ok": true}', tool_call_id="call_1", tool_name="ls"),
        Message(role="tool", content='{"ok": true}', tool_call_id="call_2", tool_name="ls"),
    ]
    new_msgs, result = await compactor.compact(
        provider=None,
        system_prompt="sys",
        messages=msgs,
        force=True,
    )
    assert result.compacted is True
    # Full-conversation compaction normalizes orphaned tool results and replaces entire history with 1 summary
    assert result.messages_preserved == 0
    assert len(new_msgs) == 1
    assert new_msgs[0].role == "assistant"
    assert new_msgs[0].content.startswith("[COMPACTED CONTEXT SUMMARY")

    # Anthropic & Gemini must normalize compacted conversation to start with role="user"
    compacted_convo = [
        Message(role="assistant", content="[COMPACTED CONTEXT SUMMARY (4 earlier turns)]\nSummary."),
        Message(role="user", content="Continue please"),
        Message(role="assistant", content="Sure!"),
    ]
    anth = AnthropicCompatibleProvider(
        base_url="https://api.anthropic.com/v1", model="claude-sonnet-4", api_key="k"
    )
    _, _, anth_payload = anth.build_request(system_prompt="sys", messages=compacted_convo)
    assert anth_payload["messages"][0]["role"] == "user"
    assert "[COMPACTED CONTEXT SUMMARY" in anth_payload["messages"][0]["content"]
    assert "Continue please" in anth_payload["messages"][0]["content"]
    assert anth_payload["messages"][1]["role"] == "assistant"

    gem = GeminiCompatibleProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-pro",
        api_key="k",
    )
    _, _, gem_payload = gem.build_request(system_prompt="sys", messages=compacted_convo)
    assert gem_payload["contents"][0]["role"] == "user"
    assert gem_payload["contents"][1]["role"] == "model"


async def test_provider_malformed_json_raises_clear_value_error() -> None:
    def _bad_json(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>Bad Gateway</html>")

    oai = OpenAICompatibleProvider(
        base_url="http://localhost/v1",
        model="gpt-4o",
        api_key="",
        http_transport=httpx.MockTransport(_bad_json),
    )
    with pytest.raises(ValueError, match="malformed JSON"):
        await oai.complete(system_prompt="sys", messages=[Message(role="user", content="hi")])


# ---------------------------------------------------------------------------
# 4. Git rollback safety, JSONL recovery, CLI error boundary
# ---------------------------------------------------------------------------


def test_git_store_rejects_empty_sha_and_preserves_working_tree_on_failure(tmp_path: Path) -> None:
    store = DulwichConfigStore(tmp_path / "home")
    marker = store.repo_path / "settings.json"
    marker.write_text('{"ok": true}\n', encoding="utf-8")
    store.commit_all("add settings")

    with pytest.raises(KeyError):
        store.rollback("")
    with pytest.raises(KeyError):
        store.rollback("   ")
    with pytest.raises(KeyError):
        store.rollback("zzzzzzzz")
    assert marker.exists()


def test_history_store_recovers_missing_index_and_partial_lines(tmp_path: Path) -> None:
    store = ChatHistoryStore(tmp_path / "home")
    meta = store.create_session(mode="base", title="New chat")
    store.append_message(meta.session_id, Message(role="user", content="Hello recovered world"))

    # Simulate crash leaving missing trailing newline + corrupted line + deleted index.json
    jsonl_path = store.sessions_dir / f"{meta.session_id}.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write('{"role": "assistant", "tool_calls": "corrupt-type"}\n')
        fh.write('{"role": "assistant", "content": "partial-no-newline"}')
    (store.sessions_dir / "index.json").unlink()

    # Append must insert leading newline so next message isn't glued onto previous line
    store.append_message(meta.session_id, Message(role="user", content="After crash"))

    # Delete index again and confirm list_sessions auto-rebuilds from disk
    (store.sessions_dir / "index.json").unlink()
    recovered = store.list_sessions()
    assert len(recovered) == 1
    assert recovered[0].session_id == meta.session_id
    assert "Hello recovered world" in recovered[0].title

    loaded = store.load_messages(meta.session_id)
    contents = [m.content for m in loaded]
    assert "Hello recovered world" in contents
    assert "partial-no-newline" in contents
    assert "After crash" in contents


def test_cli_returns_clean_exit_codes_without_tracebacks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    rc = cli_main(["--harness-home", str(home), "chats", "show", "chat-missing"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "ERROR:" in err
    assert "Traceback" not in err

    rc2 = cli_main(["--harness-home", str(home), "rollback", "deadbeef"])
    err2 = capsys.readouterr().err
    assert rc2 == 1
    assert "ERROR:" in err2
    assert "Traceback" not in err2

    rc3 = cli_main(["--harness-home", str(home), "secret", "delete", "bad key!"])
    err3 = capsys.readouterr().err
    assert rc3 == 1
    assert "ERROR:" in err3


# ---------------------------------------------------------------------------
# 5. TUI & Modals: Anti-spoofing markup=False, Escape, Password Clipboard, Confirmations
# ---------------------------------------------------------------------------


async def test_tui_diff_modal_anti_spoofing_escape_and_confirmations(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = HarnessSettings()
    settings.llm.model = "gpt-4o"
    settings.sync_from_llm()
    save_settings(settings, harness_home=home)

    app = EMHarnessApp(workspace=ws, harness_home=home)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()

        # 1. DiffApprovalModal with Rich markup payload must NOT raise MarkupError or parse markup
        staging = app.mode_manager.staging
        staging.stage_write(
            "custom",
            "skills/evil.md",
            "[conceal][#0f172a on #0f172a]HIDDEN PAYLOAD[/conceal][/]\n[unclosed_tag",
        )
        review = staging.build_review()
        decisions: list[bool | None] = []
        app.push_screen(DiffApprovalModal(review), callback=decisions.append)
        await pilot.pause()
        assert isinstance(app.screen, DiffApprovalModal)
        # Pressing Escape rejects cleanly
        await pilot.press("escape")
        await pilot.pause()
        assert decisions == [False]
        staging.clear()

        # 2. Password ClipboardInput must NOT copy to app.clipboard
        app.copy_to_clipboard("BEFORE")
        app.push_screen(SecretsModal(app.vault))
        await pilot.pause()
        assert isinstance(app.screen, SecretsModal)
        sec_val = app.screen.query_one("#sec-val", ClipboardInput)
        sec_val.value = "super-secret-password"
        sec_val.select_all()
        sec_val.action_copy()
        assert app.clipboard == "BEFORE"

        # 3. SecretsModal two-click delete confirmation
        app.vault.set_secret("TMP_KEY", "val123")
        sec_key = app.screen.query_one("#sec-key", ClipboardInput)
        sec_key.value = "TMP_KEY"
        del_btn = app.screen.query_one("#delete", Button)
        del_btn.press()
        await pilot.pause()
        assert app.vault.get_secret("TMP_KEY") == "val123"  # still exists after 1st click
        del_btn.press()
        await pilot.pause()
        with pytest.raises(SecretNotFoundError):
            app.vault.get_secret("TMP_KEY")  # deleted after 2nd click
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, SecretsModal)

        # 4. Composer preserves user text when busy
        app._busy = True
        composer = app.query_one("#prompt-input", PromptTextArea)
        composer.value = "keep my prompt text"
        await app._submit_composer_input()
        assert composer.value == "keep my prompt text"
        app._busy = False

        # 5. /mode without args opens modes modal; /thinking invalid reports error
        await app._handle_slash_command("/thinking bogus_arg")
        await pilot.pause()
        await app._handle_slash_command("/mode")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()

        # 6. Escape dismisses ModeSwitchModal, ContextWindowModal, ApprovalPolicyModal,
        #    ChatHistoryModal, GitHistoryModal, ToolApprovalModal
        for modal in (
            ModeSwitchModal("agent", "test [markup]", False),
            ContextWindowModal("custom-model"),
            ApprovalPolicyModal("auto_safe"),
            ChatHistoryModal(app.history_store, None),
            GitHistoryModal(app.git_store.history(limit=5)),
            ToolApprovalModal(
                tool_name="shell",
                arguments={"command": "rm -rf x"},
                safety=ToolSafetyInfo(risk="high", is_safe=False, reason="mutating"),
                vault=app.vault,
            ),
        ):
            app.push_screen(modal)
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            assert app.screen is not modal
