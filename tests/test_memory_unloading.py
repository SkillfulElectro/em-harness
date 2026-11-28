from __future__ import annotations

from pathlib import Path

import pytest

from em_harness.llm.base import Message
from em_harness.modes.manager import ModeManager
from em_harness.runtime.memory import MemoryManager, get_process_rss_mb
from em_harness.security.secrets import SecretVault
from em_harness.versioning.git_store import DulwichConfigStore


@pytest.mark.asyncio
async def test_memory_manager_prunes_old_thinking_and_unloads_idle_sandbox(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    store = DulwichConfigStore(harness_home)
    manager = ModeManager(
        harness_home=harness_home, workspace=workspace, vault=vault, git_store=store
    )

    # Simulate an allocated sandbox runner left over while in base mode (which has 0 tools)
    manager._sandbox_runner = object()
    msgs = [
        Message(role="assistant", content="r1", thinking="long thought 1" * 50),
        Message(role="assistant", content="r2", thinking="long thought 2" * 50),
        Message(role="assistant", content="r3", thinking="recent thought 3"),
        Message(role="assistant", content="r4", thinking="recent thought 4"),
    ]

    mem = MemoryManager(keep_recent_thinking_turns=2)
    report = mem.unload_unused(mode_manager=manager, messages=msgs)

    assert manager._sandbox_runner is None
    assert "monty_sandbox_runner" in report.unloaded_subsystems
    assert report.thinking_turns_trimmed == 2
    assert msgs[0].thinking == ""
    assert msgs[1].thinking == ""
    assert msgs[2].thinking == "recent thought 3"
    assert msgs[3].thinking == "recent thought 4"
    assert get_process_rss_mb() >= 0.0
