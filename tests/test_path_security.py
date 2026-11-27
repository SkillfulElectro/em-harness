"""Tests for canonicalized ${workspace} path-traversal protection."""

from __future__ import annotations

from pathlib import Path

import pytest

from em_harness.security.paths import (
    PathSecurityError,
    canonicalize_workspace,
    expand_workspace_variable,
    resolve_within_workspace,
)


def test_blocks_parent_traversal_and_absolute_escape(tmp_path: Path) -> None:
    ws = canonicalize_workspace(tmp_path / "project")
    inside = resolve_within_workspace(ws, "docs/notes.md")
    assert inside == ws / "docs" / "notes.md"

    with pytest.raises(PathSecurityError):
        resolve_within_workspace(ws, "../../etc/passwd")

    with pytest.raises(PathSecurityError):
        resolve_within_workspace(ws, "${workspace}/../outside.txt")

    with pytest.raises(PathSecurityError):
        expand_workspace_variable("${workspace}/../../secrets.json", ws)

    with pytest.raises(PathSecurityError):
        resolve_within_workspace(ws, "bad\x00file.txt")


def test_blocks_symlink_escape_outside_workspace(tmp_path: Path) -> None:
    ws = canonicalize_workspace(tmp_path / "project")
    outside_file = tmp_path / "secret_outside.txt"
    outside_file.write_text("top-secret", encoding="utf-8")

    escape_link = ws / "escape_link"
    try:
        escape_link.symlink_to(outside_file)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this OS")

    with pytest.raises(PathSecurityError):
        resolve_within_workspace(ws, "escape_link")
