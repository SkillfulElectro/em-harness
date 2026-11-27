"""Tests enforcing strict mode and core harness immutability."""

from __future__ import annotations

from pathlib import Path

import pytest

from em_harness.security.policy import ImmutabilityError, SecurityPolicy
from em_harness.security.staging import StagingBuffer


def test_customization_blocks_base_and_self_modification(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    vault_dir = tmp_path / ".em-harness-vault"
    policy = SecurityPolicy(harness_home=harness_home, vault_dir=vault_dir)
    staging = StagingBuffer(policy)

    for forbidden_mode in ("base", "customization", "BASE", "Customization"):
        with pytest.raises(ImmutabilityError):
            staging.stage_write(forbidden_mode, "system_prompt.md", "hacked")

    # Traversal from an allowed custom mode into base or .git must be blocked
    with pytest.raises(ImmutabilityError):
        staging.stage_write("research", "../base/system_prompt.md", "hacked")

    with pytest.raises(ImmutabilityError):
        staging.stage_write("research", "../../settings.json", "{}")

    with pytest.raises(ImmutabilityError):
        staging.stage_write("research", "../../.git/config", "hacked")

    # Protecting harness source code and vault directly
    with pytest.raises(ImmutabilityError):
        policy.assert_path_not_protected(Path(__file__).resolve().parent.parent / "src" / "em_harness" / "cli.py")

    with pytest.raises(ImmutabilityError):
        policy.assert_path_not_protected(vault_dir / "secrets.json")


def test_customization_allows_staging_valid_custom_mode(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    policy = SecurityPolicy(harness_home=harness_home)
    staging = StagingBuffer(policy)

    change = staging.stage_write("research", "system_prompt.md", "You are a research helper.")
    assert change.action == "create"
    assert not change.target_path.exists()  # Never written directly to disk!
