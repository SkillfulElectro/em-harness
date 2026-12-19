"""Verification tests for EM Harness v0.4.4: FreeHand mode picker & RSI TUI visibility."""

from __future__ import annotations

from pathlib import Path

from em_harness import __version__
from em_harness.modes.manager import ModeManager
from em_harness.security.secrets import SecretVault
from em_harness.versioning.git_store import DulwichConfigStore


def test_v044_version_metadata() -> None:
    assert __version__ == "0.4.4"
    repo_root = Path(__file__).resolve().parent.parent
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.4.4"' in pyproject_text


def test_freehand_mode_listed_in_mode_manager(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    git_store = DulwichConfigStore(harness_home)
    manager = ModeManager(
        harness_home=harness_home,
        workspace=workspace,
        vault=vault,
        git_store=git_store,
    )
    mode_names = [m.name for m in manager.list_modes()]
    assert "freehand" in mode_names


def test_tui_wires_rsi_command_and_turn_visibility() -> None:
    app_src = (
        Path(__file__).resolve().parent.parent / "src" / "em_harness" / "tui" / "app.py"
    ).read_text(encoding="utf-8")
    assert 'elif cmd == "/rsi":' in app_src
    assert 'getattr(turn, "meter_snapshot", None)' in app_src
    assert 'getattr(turn, "learning_nudge", "")' in app_src
