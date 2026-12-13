"""Shared workspace sandbox, atomic write, and safety helpers for built-in document tools."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any

from em_harness.security.paths import resolve_within_workspace
from em_harness.security.policy import SecurityPolicy
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

MAX_DOC_INPUT_BYTES = 50 * 1024 * 1024  # 50 MiB cap for local document processing
DEFAULT_TEXT_CAP = 32_000


def resolve_doc_read_path(
    workspace: Path,
    raw_path: str,
    *,
    policy: SecurityPolicy | None = None,
) -> Path:
    """Resolve and validate an existing file inside `${workspace}`."""
    if not raw_path or not str(raw_path).strip():
        raise ValueError("File path cannot be empty.")
    resolved = resolve_within_workspace(workspace, str(raw_path).strip())
    if policy is not None:
        policy.assert_path_not_protected(resolved)
    if not resolved.exists():
        raise FileNotFoundError(f"Document not found inside workspace: {raw_path}")
    if not resolved.is_file():
        raise IsADirectoryError(f"Path is not a file: {raw_path}")
    size = resolved.stat().st_size
    if size > MAX_DOC_INPUT_BYTES:
        raise ValueError(
            f"File '{resolved.name}' ({size:,} bytes) exceeds maximum allowed size ({MAX_DOC_INPUT_BYTES:,} bytes)."
        )
    return resolved


def resolve_doc_write_path(
    workspace: Path,
    raw_path: str,
    *,
    policy: SecurityPolicy | None = None,
    overwrite: bool = False,
    allow_existing: bool = False,
    expected_ext: str | None = None,
) -> Path:
    """Resolve and validate a target output path inside `${workspace}` with overwrite protection."""
    if not raw_path or not str(raw_path).strip():
        raise ValueError("Output path cannot be empty.")
    resolved = resolve_within_workspace(workspace, str(raw_path).strip())
    if policy is not None:
        policy.assert_path_not_protected(resolved)
    if expected_ext and resolved.suffix.lower() != expected_ext.lower():
        raise ValueError(f"Output path must have extension '{expected_ext}': {raw_path}")
    if resolved.exists():
        if resolved.is_dir():
            raise IsADirectoryError(f"Target output path is a directory: {raw_path}")
        if not overwrite and not allow_existing:
            raise FileExistsError(
                f"Refusing to overwrite existing file '{raw_path}'. "
                "Specify a different 'output_path' for staged output or pass overwrite=true."
            )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def workspace_rel(workspace: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(workspace.resolve()).as_posix()
    except ValueError:
        return path.name


def atomic_save_via_callback(target: Path, save_fn: Any) -> None:
    """Write a document atomically to a sibling temp file and os.replace into ``target``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix or ".tmp"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=suffix, dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_fn(tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def parse_page_selection(pages_spec: Any, total_pages: int) -> list[int]:
    """Parse 1-based page selection (None, int, list[int], or '1-3,5') into sorted 1-based indices."""
    if total_pages <= 0:
        return []
    if pages_spec is None or pages_spec == "":
        return list(range(1, total_pages + 1))
    selected: set[int] = set()
    if isinstance(pages_spec, int):
        if 1 <= pages_spec <= total_pages:
            selected.add(pages_spec)
    elif isinstance(pages_spec, list):
        for item in pages_spec:
            idx = int(item)
            if 1 <= idx <= total_pages:
                selected.add(idx)
    elif isinstance(pages_spec, str):
        for token in pages_spec.split(","):
            part = token.strip()
            if not part:
                continue
            if "-" in part:
                a_str, b_str = part.split("-", 1)
                a, b = int(a_str.strip()), int(b_str.strip())
                lo, hi = min(a, b), max(a, b)
                for p in range(max(1, lo), min(total_pages, hi) + 1):
                    selected.add(p)
            else:
                idx = int(part)
                if 1 <= idx <= total_pages:
                    selected.add(idx)
    else:
        raise ValueError(f"Unsupported pages specification: {pages_spec!r}")
    return sorted(selected)


def clean_output(text: str, vault: SecretVault | None = None) -> str:
    redacted = vault.redact(text) if vault is not None else text
    return sanitize_terminal_text(redacted)
