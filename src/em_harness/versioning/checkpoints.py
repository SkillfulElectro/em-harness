"""Lightweight workspace file snapshot checkpoints and `/undo` rollback (OpenCode / Claude Code style).

Captures targeted pre-edit snapshots of workspace files before mutating tools
run so users can instantaneously revert changes via `/undo` or `/checkpoint`
without altering git history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
import gc
from pathlib import Path
from typing import Any

from em_harness.security.paths import resolve_within_workspace
from em_harness.security.policy import SecurityPolicy

MAX_CHECKPOINTS = 40
MAX_SNAPSHOT_FILE_BYTES = 5 * 1024 * 1024  # 5 MiB per snapshotted file


@dataclass(slots=True)
class FileSnapshot:
    rel_path: str
    existed: bool
    content_bytes: bytes = b""


@dataclass(slots=True)
class WorkspaceCheckpoint:
    checkpoint_id: str
    label: str
    created_at: str
    files: dict[str, FileSnapshot] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.checkpoint_id,
            "label": self.label,
            "created_at": self.created_at,
            "file_count": len(self.files),
            "files": sorted(self.files.keys()),
        }


class WorkspaceCheckpointManager:
    """In-memory bounded stack of pre-mutation workspace file snapshots for instant `/undo`."""

    def __init__(
        self,
        workspace: Path,
        *,
        policy: SecurityPolicy | None = None,
        max_checkpoints: int = MAX_CHECKPOINTS,
    ) -> None:
        self.workspace = workspace.expanduser().resolve()
        self.policy = policy
        self.max_checkpoints = max(1, max_checkpoints)
        self._checkpoints: list[WorkspaceCheckpoint] = []
        self._counter = 0

    def set_workspace(self, workspace: Path) -> None:
        resolved = workspace.expanduser().resolve()
        if resolved != self.workspace:
            self.workspace = resolved
            self.clear()

    def clear(self) -> bool:
        had = bool(self._checkpoints)
        self._checkpoints.clear()
        if had:
            gc.collect()
        return had

    def create_checkpoint(
        self,
        rel_paths: list[str],
        *,
        label: str = "auto",
    ) -> WorkspaceCheckpoint:
        """Snapshot the current on-disk state of *rel_paths* inside `${workspace}`."""
        self._counter += 1
        cp_id = f"cp-{self._counter:03d}"
        snaps: dict[str, FileSnapshot] = {}
        for raw_rel in rel_paths:
            cleaned = str(raw_rel or "").strip()
            if not cleaned:
                continue
            try:
                target = resolve_within_workspace(self.workspace, cleaned)
                if self.policy is not None:
                    self.policy.assert_path_not_protected(target)
                rel_posix = target.relative_to(self.workspace).as_posix()
            except Exception:
                continue
            if target.is_file():
                try:
                    if target.stat().st_size <= MAX_SNAPSHOT_FILE_BYTES:
                        snaps[rel_posix] = FileSnapshot(
                            rel_path=rel_posix,
                            existed=True,
                            content_bytes=target.read_bytes(),
                        )
                except OSError:
                    continue
            elif not target.exists():
                snaps[rel_posix] = FileSnapshot(rel_path=rel_posix, existed=False, content_bytes=b"")

        cp = WorkspaceCheckpoint(
            checkpoint_id=cp_id,
            label=label.strip() or "auto",
            created_at=datetime.now(UTC).isoformat(),
            files=snaps,
        )
        self._checkpoints.append(cp)
        if len(self._checkpoints) > self.max_checkpoints:
            self._checkpoints.pop(0)
        return cp

    def list_checkpoints(self) -> list[dict[str, Any]]:
        return [cp.summary() for cp in reversed(self._checkpoints)]

    def undo(self, checkpoint_id: str | None = None) -> dict[str, Any]:
        """Restore the latest checkpoint (or a specific checkpoint_id) to disk."""
        if not self._checkpoints:
            raise ValueError("No workspace checkpoints available to undo.")
        if checkpoint_id:
            idx = next(
                (i for i, cp in enumerate(self._checkpoints) if cp.checkpoint_id == checkpoint_id),
                None,
            )
            if idx is None:
                raise KeyError(f"Checkpoint not found: {checkpoint_id}")
            to_revert = list(reversed(self._checkpoints[idx:]))
            self._checkpoints = self._checkpoints[:idx]
        else:
            to_revert = [self._checkpoints.pop()]

        restored: list[str] = []
        removed: list[str] = []
        for cp in to_revert:
            for rel_posix, snap in cp.files.items():
                target = resolve_within_workspace(self.workspace, rel_posix)
                if self.policy is not None:
                    self.policy.assert_path_not_protected(target)
                if snap.existed:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(snap.content_bytes)
                    if rel_posix not in restored:
                        restored.append(rel_posix)
                else:
                    if target.exists() and target.is_file():
                        target.unlink(missing_ok=True)
                        if rel_posix not in removed:
                            removed.append(rel_posix)

        return {
            "status": "restored",
            "reverted_checkpoints": [cp.checkpoint_id for cp in to_revert],
            "restored_files": restored,
            "removed_files": removed,
        }
