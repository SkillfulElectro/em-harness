"""Tests for staged diff workflow, MCP/capability audit warnings, and dulwich Git rollback."""

from __future__ import annotations

import json
from pathlib import Path

from em_harness.security.policy import SecurityPolicy
from em_harness.security.staging import StagingBuffer
from em_harness.versioning.git_store import DulwichConfigStore


def test_staged_diff_auto_commit_and_dulwich_rollback(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    store = DulwichConfigStore(harness_home)
    initial_history = store.history()
    assert len(initial_history) == 1
    initial_sha = initial_history[0].sha

    policy = SecurityPolicy(harness_home=harness_home)
    staging = StagingBuffer(policy)

    staging.stage_write(
        "coder",
        "mode.json",
        json.dumps(
            {
                "name": "coder",
                "description": "Workspace coding assistant",
                "allowed_capabilities": ["fs:read_workspace", "fs:write_workspace"],
            },
            indent=2,
        ),
    )
    staging.stage_write(
        "coder",
        "mcpservers.json",
        json.dumps(
            {
                "mcpServers": {
                    "filesystem": {
                        "transport": "stdio",
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-filesystem", "${workspace}"],
                    }
                }
            },
            indent=2,
        ),
    )

    # Nothing written to disk before explicit approval
    assert not (harness_home / "modes" / "coder" / "mode.json").exists()

    review = staging.build_review()
    assert len(review.changes) == 2
    assert any("filesystem" in w for w in review.mcp_warnings)
    assert review.requested_capabilities["coder/mode.json"] == [
        "fs:read_workspace",
        "fs:write_workspace",
    ]

    commit_sha = staging.apply_approved(store)
    assert len(commit_sha) == 40
    assert (harness_home / "modes" / "coder" / "mode.json").exists()

    # Rollback via pure-Python dulwich must cleanly remove the newly added mode
    rollback_sha = store.rollback(initial_sha)
    assert len(rollback_sha) == 40
    assert not (harness_home / "modes" / "coder" / "mode.json").exists()
    assert len(store.history()) == 3
