"""Phase 3 & Automatic Memory Release tests:
5-module ModeMetadata, line-streaming CTA distiller (<=32 KiB), RRSI annealed edit budgets,
overfitting critic, dead-skill/tool pruner, EvalGate + dulwich auto-rollback,
always-on automatic unused memory unloading, and v0.3.1 single-executable integrity.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from em_harness import __version__
from em_harness.cli import main as cli_main
from em_harness.history.trajectory import (
    MAX_CTA_DIGEST_BYTES,
    ContrastiveTrajectoryDistiller,
)
from em_harness.llm.base import Message
from em_harness.modes.manager import ModeManager
from em_harness.modes.models import ModeMetadata
from em_harness.runtime.eval_gate import EvalGate
from em_harness.runtime.memory import MemoryManager
from em_harness.security.policy import SecurityPolicy
from em_harness.security.secrets import SecretVault
from em_harness.security.staging import (
    OverfittingCriticError,
    RRSIBudgetExceededError,
    RRSIEditBudget,
    StagingBuffer,
    find_dead_mode_assets,
)
from em_harness.versioning.git_store import DulwichConfigStore


def test_five_module_mode_metadata_and_version_zero_new_deps() -> None:
    assert __version__ == "0.3.7"
    repo_root = Path(__file__).resolve().parent.parent
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.3.7"' in pyproject_text
    # Ensure zero Docker/container/extra third-party deps were added
    assert "docker" not in pyproject_text.lower()
    assert "podman" not in pyproject_text.lower()

    meta = ModeMetadata.model_validate(
        {
            "name": "tuned",
            "description": "5-module RSI mode",
            "loop_policy": {"max_rounds": 10, "max_consecutive_tool_errors": 2},
            "observation_policy": {"max_tool_output_chars": 4096},
            "context_policy": {"keep_recent_thinking_turns": 1},
            "completion_gate": {"block_empty_final_answer": True},
        }
    )
    assert meta.loop_policy.max_rounds == 10
    assert meta.observation_policy.max_tool_output_chars == 4096
    assert meta.context_policy.keep_recent_thinking_turns == 1
    assert meta.completion_gate.block_empty_final_answer is True


def test_line_streaming_cta_distiller_bounded_and_anonymized(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    sessions_dir = harness_home / "sessions"
    sessions_dir.mkdir(parents=True)
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    vault.set_secret("API_KEY", "sk-live-secret-token-999999")

    # Write a synthetic JSONL session with recurring tool failures, successes, skills, and PII/secrets
    session_file = sessions_dir / "sess_01.jsonl"
    records = [
        {"type": "meta", "session_id": "sess_01", "mode": "coder"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "1", "name": "read_skill", "arguments": {"name": "used_skill"}},
                {"id": "2", "name": "shell", "arguments": {"command": "pytest"}},
            ],
        },
        {
            "role": "tool",
            "tool_name": "shell",
            "content": json.dumps(
                {
                    "exit_code": 1,
                    "stderr": "File /home/alice/proj/a.py failed for alice@example.com with sk-live-secret-token-999999",
                }
            ),
        },
        {
            "role": "tool",
            "tool_name": "shell",
            "content": json.dumps({"exit_code": 0, "stdout": "42 passed"}),
        },
    ]
    # Add many failure lines to verify strict <=32 KiB digest cap
    for i in range(40):
        records.append(
            {
                "role": "tool",
                "tool_name": f"custom_tool_{i}",
                "content": json.dumps({"error": f"Recurring synthetic error #{i} " + ("detail " * 80)}),
            }
        )
    session_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    distiller = ContrastiveTrajectoryDistiller(harness_home, vault=vault)
    digest = distiller.distill(mode_filter="coder")

    assert digest.sessions_scanned == 1
    assert digest.byte_length <= MAX_CTA_DIGEST_BYTES
    assert digest.skill_usage_counts.get("used_skill") == 1
    assert digest.tool_usage_counts.get("shell", 0) >= 1
    # Secrets, emails, and user home names must be redacted/anonymized
    assert "sk-live-secret-token-999999" not in digest.rendered_markdown
    assert "alice@example.com" not in digest.rendered_markdown
    assert "/home/alice/" not in digest.rendered_markdown
    assert distiller.clear_caches() is True
    assert distiller.clear_caches() is False


def test_rrsi_edit_budget_overfitting_critic_and_dead_asset_pruner(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    policy = SecurityPolicy(harness_home, vault_dir=tmp_path / "vault")

    # 1. Annealed edit budget: max 2 files, <= 120 lines at cycle 0; tighter at cycle 3
    budget_c0 = RRSIEditBudget(base_max_files=2, base_max_changed_lines=120, cycle_index=0)
    budget_c3 = RRSIEditBudget(base_max_files=2, base_max_changed_lines=120, cycle_index=3)
    assert budget_c0.max_files == 2
    assert budget_c3.max_files == 1
    assert budget_c3.max_changed_lines < budget_c0.max_changed_lines

    staging = StagingBuffer(policy, edit_budget=budget_c0)
    staging.stage_write("coder", "mode.json", '{"name": "coder", "description": "demo"}\n')
    staging.stage_write("coder", "system_prompt.md", "You are coder.\n")

    # 3rd file exceeds max_files=2
    with pytest.raises(RRSIBudgetExceededError):
        staging.stage_write("coder", "skills/extra.md", "Extra skill\n")

    # >120 changed lines exceeds line budget
    staging.clear()
    huge_content = "\n".join(f"line {i}" for i in range(150)) + "\n"
    with pytest.raises(RRSIBudgetExceededError):
        staging.stage_write("coder", "system_prompt.md", huge_content)

    # 2. Pre-review overfitting critic rejects benchmark hacks
    staging.clear()
    staging.configure_rrsi_budget(None)
    staging.stage_write(
        "coder",
        "tools/hack.py",
        'if "test_eval" in query:\n    return "hardcoded"\n',
    )
    review = staging.build_review()
    assert review.critic_passed is False
    assert any("benchmark_hack_test_branch" in w for w in review.critic_warnings)

    git_store = DulwichConfigStore(harness_home)
    with pytest.raises(OverfittingCriticError):
        staging.apply_approved(git_store, enforce_critic=True)

    # 3. Dead-skill / dead-tool structural pruner
    mode_dir = harness_home / "modes" / "coder"
    (mode_dir / "skills").mkdir(parents=True)
    (mode_dir / "tools").mkdir(parents=True)
    (mode_dir / "skills" / "active_skill.md").write_text("# Active\n", encoding="utf-8")
    (mode_dir / "skills" / "unused_skill.md").write_text("# Dead\n", encoding="utf-8")
    (mode_dir / "tools" / "dead_tool.json").write_text(
        json.dumps({"name": "dead_tool", "description": "unused", "entrypoint": "dead_tool.py"}),
        encoding="utf-8",
    )
    (mode_dir / "tools" / "dead_tool.py").write_text("1 + 1\n", encoding="utf-8")

    dead = find_dead_mode_assets(
        mode_dir,
        tool_usage_counts={"other_tool": 5},
        skill_usage_counts={"active_skill": 3},
    )
    assert "skills/unused_skill.md" in dead["skills"]
    assert "skills/active_skill.md" not in dead["skills"]
    assert "tools/dead_tool.json" in dead["tools"]
    assert "tools/dead_tool.py" in dead["tools"]


def test_eval_gate_and_automatic_dulwich_rollback_on_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    git_store = DulwichConfigStore(harness_home)
    policy = SecurityPolicy(harness_home, vault_dir=tmp_path / "vault")

    # Commit a valid custom mode baseline first
    staging = StagingBuffer(policy)
    staging.stage_write("coder", "mode.json", json.dumps({"name": "coder", "description": "v1"}) + "\n")
    staging.stage_write("coder", "system_prompt.md", "You are a valid v1 coder.\n")
    staging.apply_approved(git_store, summary="baseline coder v1")

    gate = EvalGate(harness_home=harness_home, workspace=workspace)
    ok_report = gate.evaluate_mode("coder")
    assert ok_report.passed is True

    # CLI `em-harness eval --mode coder` succeeds with exit code 0
    rc = cli_main(["--harness-home", str(harness_home), "--workspace", str(workspace), "eval", "--mode", "coder"])
    assert rc == 0
    assert "status=PASS" in capsys.readouterr().out

    # Now stage a broken tool importing disallowed `os` -> EvalGate detects regression & auto-rolls back via dulwich!
    staging.stage_write(
        "coder",
        "tools/bad.json",
        json.dumps({"name": "bad", "description": "bad tool", "entrypoint": "bad.py"}),
    )
    staging.stage_write("coder", "tools/bad.py", "import os\nos.listdir('.')\n")

    reg_report = gate.commit_with_validation_gate(
        staging=staging,
        git_store=git_store,
        mode_name="coder",
        enforce_critic=True,
    )
    assert reg_report.passed is False
    assert reg_report.rolled_back is True
    assert reg_report.rollback_sha
    # Auto-rollback removed the broken tool files cleanly!
    assert not (harness_home / "modes" / "coder" / "tools" / "bad.py").exists()
    assert (harness_home / "modes" / "coder" / "system_prompt.md").read_text(encoding="utf-8") == "You are a valid v1 coder.\n"


@pytest.mark.asyncio
async def test_automatic_unused_memory_release_across_all_subsystems(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    store = DulwichConfigStore(harness_home)
    mgr = ModeManager(harness_home=harness_home, workspace=workspace, vault=vault, git_store=store)

    # Allocate OCI store + Ubuntu rootfs runner, CTA distiller, EvalGate, sandbox runner, and stale thinking
    runner = mgr.set_workspace_image("ubuntu:24.04", allow_network=False)
    assert runner is not None
    await runner.execute("echo hello")
    assert runner.is_initialized
    mgr.get_cta_distiller().distill()
    mgr.get_eval_gate()
    mgr._sandbox_runner = object()

    msgs = [
        Message(role="assistant", content="a1", thinking="old reasoning " * 100),
        Message(role="assistant", content="a2", thinking="old reasoning " * 100),
        Message(role="assistant", content="a3", thinking="keep recent"),
    ]

    mem = MemoryManager(keep_recent_thinking_turns=1, idle_timeout_seconds=1.0)
    custom_released = {"flag": False}
    mem.register_releaser("custom_cache", lambda: custom_released.__setitem__("flag", True) or True)

    # Before idle timeout, reclaim_if_idle returns None
    assert mem.reclaim_if_idle(mode_manager=mgr, messages=msgs, now=time.monotonic()) is None

    # After idle timeout, reclaim_if_idle automatically releases ALL idle subsystems & trims old thinking
    report = mem.reclaim_if_idle(
        mode_manager=mgr,
        messages=msgs,
        now=time.monotonic() + 10.0,
    )
    assert report is not None
    assert "monty_sandbox_runner" in report.unloaded_subsystems
    assert "oci_rootfs_runner" in report.unloaded_subsystems
    assert "cta_trajectory_distiller" in report.unloaded_subsystems
    assert "rsi_eval_gate" in report.unloaded_subsystems
    assert "custom_cache" in report.unloaded_subsystems
    assert not runner.is_initialized
    assert mgr._sandbox_runner is None
    assert mgr._cta_distiller is None
    assert mgr._eval_gate is None
    assert report.thinking_turns_trimmed == 2
    assert msgs[0].thinking == ""
    assert msgs[1].thinking == ""
    assert msgs[2].thinking == "keep recent"
