"""Canonical workspace resolution and path-traversal prevention."""

from __future__ import annotations

import os
from pathlib import Path


class PathSecurityError(PermissionError):
    """Raised when a path attempts to escape canonicalized ${workspace} boundaries."""


def canonicalize_workspace(raw_path: str | Path) -> Path:
    """Validate and canonicalize the workspace root directory."""
    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise PathSecurityError("Workspace path cannot contain null bytes.")
    resolved = Path(raw_path).expanduser().resolve(strict=False)
    if resolved.exists() and not resolved.is_dir():
        raise PathSecurityError(f"Workspace path is not a directory: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return Path(os.path.realpath(resolved))


def resolve_within_workspace(workspace: Path, requested: str | Path) -> Path:
    """Resolve a relative or workspace-prefixed path strictly inside canonical ${workspace}.

    Blocks `..` escapes, absolute paths outside workspace, null bytes, and symlink escapes.
    """
    req_str = str(requested)
    if "\x00" in req_str:
        raise PathSecurityError("Path cannot contain null bytes.")

    canon_root = Path(os.path.realpath(workspace))
    expanded_str = req_str.replace("${workspace}", str(canon_root))
    candidate = Path(expanded_str)

    if not candidate.is_absolute():
        candidate = canon_root / candidate

    resolved = Path(os.path.realpath(candidate))
    try:
        resolved.relative_to(canon_root)
    except ValueError as exc:
        raise PathSecurityError(
            f"Blocked path traversal outside ${{workspace}}: {requested!r} -> {resolved}"
        ) from exc
    return resolved


def expand_workspace_variable(text: str, workspace: Path) -> str:
    """Expand ${workspace} safely and reject traversal segments attached to it."""
    if "${workspace}" not in text:
        return text
    canon_root = Path(os.path.realpath(workspace))
    replaced = text.replace("${workspace}", str(canon_root))

    # If the entire string looks like a path anchored at workspace, enforce containment.
    if text.strip().startswith("${workspace}"):
        resolved = resolve_within_workspace(canon_root, text.strip())
        return str(resolved)

    # Also reject obvious traversal patterns like ${workspace}/../
    normalized_parts = Path(replaced).parts
    if ".." in normalized_parts:
        raise PathSecurityError(f"Blocked traversal sequence in workspace variable expression: {text!r}")
    return replaced
