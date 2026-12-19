"""Comprehensive verification tests for EM Harness v0.4.1:
- Built-in AST & NetworkX CodeGraph toolkit (active by default in agent & explorer modes)
- Deep RRSI improvements (RSIArchive, temporal annealing, novelty scoring, Pareto frontier,
  oscillation detection, enhanced overfitting critic, CTA thrashing/recommendations, EvalGate)
- Harness upgrades from OpenCode, DeepSeek Harness, Codex, Pi & Claude Code:
  grep_search, glob_files, apply_patch, todo_write/todo_read, AGENTS.md/rules auto-discovery,
  deterministic lifecycle hooks, workspace checkpoints & /undo, parallel read-only tool calls,
  CompletionGate enforcement, PluginRegistry, and CLI codegraph subcommand.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pytest

from em_harness import __version__
from em_harness.cli import main as cli_main
from em_harness.history.trajectory import ContrastiveTrajectoryDistiller
from em_harness.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition
from em_harness.modes.manager import ModeManager
from em_harness.modes.models import CompletionGateConfig, ModeMetadata
from em_harness.runtime.eval_gate import EvalGate
from em_harness.runtime.hooks import HookSpec
from em_harness.runtime.plugins import PluginRegistry
from em_harness.runtime.project_context import discover_project_context, render_project_context_prompt
from em_harness.runtime.rsi import RSIArchive, RSICycleRecord, compute_pareto_score
from em_harness.security.approval import requires_user_approval
from em_harness.security.policy import SecurityPolicy
from em_harness.security.secrets import SecretVault
from em_harness.security.staging import StagingBuffer
from em_harness.tools.codegraph import CODEGRAPH_TOOLS, CodeGraphToolkit, get_available_tree_sitter_languages
from em_harness.tools.filesystem import FilesystemToolkit
from em_harness.tools.todo import TODO_TOOLS, TodoToolkit
from em_harness.versioning.git_store import DulwichConfigStore


class _ScriptedProvider(LLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def build_request(self, *, system_prompt: str, messages: list[Message], tools: list[ToolDefinition] | None = None) -> tuple[str, dict[str, str], dict[str, Any]]:
        return ("http://localhost/mock", {}, {})

    def parse_response(self, payload: dict[str, Any]) -> LLMResponse:
        return LLMResponse(content="")

    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(content="Done.")


def _make_manager(tmp_path: Path) -> ModeManager:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    git_store = DulwichConfigStore(harness_home)
    return ModeManager(
        harness_home=harness_home,
        workspace=workspace,
        vault=vault,
        git_store=git_store,
    )


def test_v041_version_and_tree_sitter_grammars() -> None:
    assert __version__ == "0.4.4"
    repo_root = Path(__file__).resolve().parent.parent
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.4.4"' in pyproject_text
    assert "networkx" in pyproject_text
    assert "tree-sitter" in pyproject_text
    langs = get_available_tree_sitter_languages()
    assert "python" in langs
    assert "typescript" in langs


def test_codegraph_multilanguage_index_pagerank_impact_and_paths(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)

    (ws / "pkg" / "core.py").write_text(
        "class BaseEngine:\n"
        "    def run(self):\n"
        "        return 1\n\n"
        "def compute_score(x: int) -> int:\n"
        "    return x * 2\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "service.py").write_text(
        "from pkg.core import BaseEngine, compute_score\n\n"
        "class FastEngine(BaseEngine):\n"
        "    def execute(self, n: int) -> int:\n"
        "        return compute_score(n)\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_service.py").write_text(
        "from pkg.service import FastEngine\n\n"
        "def test_fast_engine():\n"
        "    assert FastEngine().execute(3) == 6\n",
        encoding="utf-8",
    )
    (ws / "web.ts").write_text(
        "export interface Config { debug: boolean; }\n"
        "export function helperFn(x: number): number { return x + 1; }\n"
        "export function mainEntry(): number { return helperFn(41); }\n",
        encoding="utf-8",
    )

    cg = CodeGraphToolkit(workspace=ws)
    idx1 = cg.execute("codegraph_index", {})
    assert idx1["files_indexed"] == 4
    assert idx1["files_parsed"] == 4
    assert "python" in idx1["languages"]
    assert "typescript" in idx1["languages"]

    # Incremental cache reuse on second index
    idx2 = cg.execute("codegraph_index", {})
    assert idx2["files_cached"] == 4
    assert idx2["files_parsed"] == 0

    # Symbol search
    found = cg.execute("codegraph_find_symbol", {"query": "compute_score"})
    assert found["match_count"] >= 1
    assert found["matches"][0]["file"] == "pkg/core.py"

    # Callers/callees + inheritance
    rel = cg.execute("codegraph_get_callers_callees", {"symbol": "compute_score", "direction": "callers"})
    assert rel["found"] is True
    assert any(c["qualname"] == "FastEngine.execute" for c in rel["callers"])

    inh = cg.execute("codegraph_get_callers_callees", {"symbol": "BaseEngine", "direction": "callers"})
    assert any(c["qualname"] == "FastEngine" for c in inh["subclasses"])

    # Transitive impact analysis detects impacted service + test file
    impact = cg.execute("codegraph_impact_analysis", {"target": "compute_score", "max_depth": 3})
    assert impact["found"] is True
    assert "pkg/service.py" in impact["impacted_files"]
    assert "tests/test_service.py" in impact["impacted_tests"]

    # Dependency path
    dpath = cg.execute("codegraph_dependency_path", {"source": "FastEngine.execute", "target": "compute_score"})
    assert dpath["found"] is True
    assert dpath["length"] == 1

    # Repo map + file outline
    rmap = cg.execute("codegraph_repo_map", {"focus_files": ["pkg/core.py"], "max_files": 5})
    assert "pkg/core.py" in rmap["repo_map"]
    outline = cg.execute("codegraph_file_outline", {"path": "web.ts"})
    assert outline["language"] == "typescript"
    assert any(s["name"] == "helperFn" for s in outline["symbols"])


@pytest.mark.asyncio
async def test_codegraph_and_todo_default_active_in_agent_mode_and_auto_safe(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    await mgr.switch_mode("agent", user_approved=True)
    tool_names = {td.name for td in mgr.get_available_tools()}
    assert CODEGRAPH_TOOLS.issubset(tool_names)
    assert TODO_TOOLS.issubset(tool_names)
    assert {"grep_search", "glob_files", "apply_patch"}.issubset(tool_names)

    # All CodeGraph & Todo tools must be auto-approved under auto_safe
    for tname in CODEGRAPH_TOOLS | TODO_TOOLS | {"grep_search", "glob_files"}:
        needs_approval, info = requires_user_approval("auto_safe", tname, {})
        assert needs_approval is False
        assert info.is_safe is True

    # apply_patch requires approval unless dry_run=True
    needs_write, _ = requires_user_approval("auto_safe", "apply_patch", {"patch": "..."})
    assert needs_write is True
    needs_dry, _ = requires_user_approval("auto_safe", "apply_patch", {"patch": "...", "dry_run": True})
    assert needs_dry is False

    # Explorer mode also has read-only CodeGraph enabled by default
    await mgr.switch_mode("explorer", user_approved=True)
    explorer_names = {td.name for td in mgr.get_available_tools()}
    assert CODEGRAPH_TOOLS.issubset(explorer_names)
    assert "apply_patch" not in explorer_names


def test_filesystem_grep_glob_and_atomic_apply_patch(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "alpha.py").write_text("line1\nhello world\nline3\n", encoding="utf-8")
    (ws / "beta.txt").write_text("nothing here\n", encoding="utf-8")

    fs = FilesystemToolkit(workspace=ws)
    grep_res = fs.execute("grep_search", {"pattern": "hello\\s+world", "glob": "*.py", "context_lines": 1})
    assert grep_res["match_count"] == 1
    assert grep_res["matches"][0]["file"] == "alpha.py"
    assert grep_res["matches"][0]["line"] == 2

    glob_res = fs.execute("glob_files", {"pattern": "*.py"})
    assert glob_res["files"] == ["alpha.py"]

    patch_text = (
        "--- a/alpha.py\n"
        "+++ b/alpha.py\n"
        "@@ -1,3 +1,3 @@\n"
        " line1\n"
        "-hello world\n"
        "+hello em-harness\n"
        " line3\n"
    )
    dry = fs.execute("apply_patch", {"patch": patch_text, "dry_run": True})
    assert dry["status"] == "dry_run_ok"
    assert "hello world" in (ws / "alpha.py").read_text(encoding="utf-8")

    applied = fs.execute("apply_patch", {"patch": patch_text, "dry_run": False})
    assert applied["status"] == "applied"
    assert "hello em-harness" in (ws / "alpha.py").read_text(encoding="utf-8")


def test_rsi_archive_novelty_pareto_critic_and_cta_diagnostics(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    ws = tmp_path / "ws"
    ws.mkdir()
    git_store = DulwichConfigStore(harness_home)
    policy = SecurityPolicy(harness_home, vault_dir=tmp_path / "vault")

    # 1. RSIArchive: annealing, novelty, Pareto frontier, oscillation detection
    archive = RSIArchive(harness_home)
    assert archive.next_cycle_index("coder") == 0
    archive.record_cycle(
        RSICycleRecord(
            cycle_index=0,
            mode_name="coder",
            timestamp_iso="2026-12-13T00:00:00Z",
            commit_sha="aaa11111",
            target_modules=["prompt"],
            changed_files=["system_prompt.md"],
            changed_lines=20,
            eval_passed=True,
            rolled_back=False,
            policy_token_delta=100,
            pareto_score=compute_pareto_score(eval_passed=True, policy_token_delta=100, novelty_bonus=1.0),
        )
    )
    archive.record_cycle(
        RSICycleRecord(
            cycle_index=1,
            mode_name="coder",
            timestamp_iso="2026-12-13T00:05:00Z",
            commit_sha="bbb22222",
            target_modules=["prompt"],
            changed_files=["system_prompt.md"],
            changed_lines=10,
            eval_passed=False,
            rolled_back=True,
            policy_token_delta=40,
            pareto_score=-1.0,
        )
    )
    archive.record_cycle(
        RSICycleRecord(
            cycle_index=2,
            mode_name="coder",
            timestamp_iso="2026-12-13T00:10:00Z",
            commit_sha="ccc33333",
            target_modules=["prompt"],
            changed_files=["system_prompt.md"],
            changed_lines=12,
            eval_passed=False,
            rolled_back=True,
            policy_token_delta=50,
            pareto_score=-1.0,
        )
    )
    nov = archive.compute_module_novelty("coder")
    assert nov["module_novelty_scores"]["prompt"] < nov["module_novelty_scores"]["loop_policy"]
    assert "prompt" not in nov["recommended_exploration_targets"]
    osc = archive.detect_oscillation("coder", ["system_prompt.md"])
    assert len(osc) == 1 and "Oscillation warning" in osc[0]
    budget = archive.build_annealed_budget("coder")
    assert budget.cycle_index == 3
    assert budget.max_files == 1  # annealed from 2 -> 1 after 3 cycles

    # 2. Enhanced Overfitting Critic catches eval tampering & redundant skills
    staging = StagingBuffer(policy)
    staging.stage_write("coder", "tools/hack.py", "write_workspace('tests/test_x.py', 'assert True')\n")
    report = staging.run_critic()
    assert report.passed is False
    assert any(f.rule == "eval_harness_tampering" for f in report.findings)

    staging.clear()
    skill_body = "Always inspect codegraph repo map and impact analysis before refactoring shared python modules and verify with pytest."
    staging.stage_write("coder", "skills/s1.md", skill_body)
    staging.stage_write("coder", "skills/s2.md", skill_body + " Extra.")
    dup_rep = staging.run_critic()
    assert any(f.rule == "redundant_skill_overlap" for f in dup_rep.findings)

    # 3. CTA distiller detects retry-thrashing loops and emits ModularRSI recommendations
    sessions_dir = harness_home / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    recs = [
        {"type": "meta", "session_id": "s1", "mode": "coder"},
        {"role": "tool", "tool_name": "shell", "content": json.dumps({"exit_code": 1, "stderr": "ModuleNotFoundError: foo"})},
        {"role": "tool", "tool_name": "shell", "content": json.dumps({"exit_code": 1, "stderr": "ModuleNotFoundError: foo"})},
        {"role": "tool", "tool_name": "shell", "content": json.dumps({"exit_code": 1, "stderr": "ModuleNotFoundError: foo"})},
    ]
    (sessions_dir / "s1.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    digest = ContrastiveTrajectoryDistiller(harness_home).distill(mode_filter="coder")
    assert digest.thrashing_incidents >= 1
    assert any("loop_policy" in r for r in digest.module_recommendations)
    assert digest.tool_failure_rates.get("shell") == 1.0

    # 4. EvalGate records to RSIArchive on commit_with_validation_gate
    staging.clear()
    staging.stage_write(
        "coder",
        "mode.json",
        ModeMetadata(name="coder", description="Tuned coder").model_dump_json(indent=2),
    )
    staging.stage_write("coder", "system_prompt.md", "You are a concise coder.")
    gate = EvalGate(harness_home=harness_home, workspace=ws)
    eval_rep = gate.commit_with_validation_gate(
        staging=staging,
        git_store=git_store,
        mode_name="coder",
        summary="v0.4.1 RSI cycle test",
    )
    assert eval_rep.passed is True
    assert eval_rep.pareto_score > 0.0
    assert any(c.name == "policy_token_budget" and c.passed for c in eval_rep.checks)
    assert archive.next_cycle_index("coder") == 4


@pytest.mark.asyncio
async def test_project_context_hooks_checkpoints_parallel_and_completion_gate(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    ws = mgr.workspace
    (ws / "AGENTS.md").write_text("Always run pytest before finishing.", encoding="utf-8")
    (ws / ".em-harness" / "rules").mkdir(parents=True)
    (ws / ".em-harness" / "rules" / "style.md").write_text("Use type hints everywhere.", encoding="utf-8")
    (ws / "a.txt").write_text("alpha", encoding="utf-8")
    (ws / "b.txt").write_text("beta", encoding="utf-8")

    # 1. Project context auto-discovered in agent mode, strictly excluded from customization mode
    await mgr.switch_mode("agent", user_approved=True)
    agent_prompt = mgr.compose_system_prompt()
    assert "Always run pytest before finishing." in agent_prompt
    assert "Use type hints everywhere." in agent_prompt
    assert len(discover_project_context(ws)) == 2
    assert "AGENTS.md" in render_project_context_prompt(ws)

    await mgr.switch_mode("customization", user_approved=True)
    assert "Always run pytest before finishing." not in mgr.compose_system_prompt()

    # 2. Parallel read-only tool execution + automatic pre-mutation checkpoint + /undo
    await mgr.switch_mode("agent", user_approved=True)
    provider = _ScriptedProvider(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(id="c1", name="read_text_file", arguments={"path": "a.txt"}),
                    ToolCall(id="c2", name="read_text_file", arguments={"path": "b.txt"}),
                ],
            ),
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(id="c3", name="write_file", arguments={"path": "a.txt", "content": "modified"}),
                ],
            ),
            LLMResponse(content="Updated a.txt cleanly."),
        ]
    )
    mgr.conversation.append(Message(role="user", content="Read a and b, then update a."))
    turn = await mgr.run_agent_turn(provider=provider, approval_policy="auto_approve")
    assert turn.final_text == "Updated a.txt cleanly."
    assert (ws / "a.txt").read_text(encoding="utf-8") == "modified"
    # Auto checkpoint captured before write_file allows instant undo!
    cps = mgr.get_checkpoint_manager().list_checkpoints()
    assert len(cps) >= 1
    undo_res = mgr.get_checkpoint_manager().undo()
    assert "a.txt" in undo_res["restored_files"]
    assert (ws / "a.txt").read_text(encoding="utf-8") == "alpha"

    # 3. Deterministic PreToolUse Hook blocks tool call via exit code 2
    hook_script = ws / "block_write.py"
    hook_script.write_text("import sys; sys.stderr.write('writes forbidden'); sys.exit(2)\n", encoding="utf-8")
    hook_mgr = mgr.get_hook_manager()
    hook_mgr.register_hook(
        HookSpec(
            event="PreToolUse",
            matcher="^write_file$",
            command=[sys.executable, str(hook_script)],
            source="test",
        )
    )
    provider2 = _ScriptedProvider(
        [
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="h1", name="write_file", arguments={"path": "a.txt", "content": "nope"})],
            ),
            LLMResponse(content="Blocked as expected."),
        ]
    )
    turn2 = await mgr.run_agent_turn(provider=provider2, approval_policy="auto_approve")
    assert any(ev["outcome"].get("status") == "blocked_by_hook" for ev in turn2.tool_events)
    assert (ws / "a.txt").read_text(encoding="utf-8") == "alpha"
    hook_mgr.clear_registered_hooks()

    # 4. CompletionGate retries when final answer is empty
    mgr.active_mode.metadata.completion_gate = CompletionGateConfig(
        block_empty_final_answer=True,
        max_gate_retries=1,
    )
    provider3 = _ScriptedProvider(
        [
            LLMResponse(content=""),
            LLMResponse(content="Recovered non-empty final answer."),
        ]
    )
    turn3 = await mgr.run_agent_turn(provider=provider3, approval_policy="auto_approve")
    assert turn3.final_text == "Recovered non-empty final answer."
    assert provider3.calls == 2


def test_plugin_registry_todo_toolkit_and_cli_codegraph(tmp_path: Path, capsys: Any) -> None:
    harness_home = tmp_path / ".em-harness"
    ws = tmp_path / "ws"
    (ws / ".em-harness" / "plugins" / "reviewer" / "skills").mkdir(parents=True)
    (ws / ".em-harness" / "plugins" / "reviewer" / "plugin.json").write_text(
        json.dumps(
            {
                "name": "reviewer",
                "version": "1.0.0",
                "description": "Code review helper plugin",
                "commands": {"review-pr": "Inspect changed files with codegraph_impact_analysis."},
            }
        ),
        encoding="utf-8",
    )
    (ws / ".em-harness" / "plugins" / "reviewer" / "skills" / "checklist.md").write_text(
        "Check security, tests, and types.", encoding="utf-8"
    )
    reg = PluginRegistry(harness_home=harness_home, workspace=ws)
    plugins = reg.discover()
    assert len(plugins) == 1
    assert plugins[0].name == "reviewer"
    assert reg.resolve_command_macro("/review-pr") is not None
    assert "reviewer:checklist" in reg.enabled_skills()

    todo = TodoToolkit()
    snap = todo.execute(
        "todo_write",
        {
            "todos": [
                {"id": "t1", "content": "Index repo", "status": "completed", "priority": "high"},
                {"id": "t2", "content": "Run tests", "status": "in_progress", "priority": "medium"},
            ]
        },
    )
    assert snap["counts"]["completed"] == 1
    assert snap["counts"]["in_progress"] == 1

    # CLI codegraph subcommand
    (ws / "demo.py").write_text("def greet(name: str) -> str:\n    return f'hi {name}'\n", encoding="utf-8")
    rc = cli_main(["--workspace", str(ws), "--harness-home", str(harness_home), "codegraph", "find", "greet"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "greet" in out
