"""Pure-Python Git repository management for ~/.em-harness/ using dulwich.

Never shells out to the external `git` CLI so standalone single-file binaries work on
machines without Git installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import os
from pathlib import Path
import shutil
import tempfile
import threading

from dulwich import porcelain
from dulwich.objects import Blob, Commit, Tree
from dulwich.repo import Repo

AUTHOR = b"EM Harness <em-harness@local>"


@dataclass(slots=True)
class CommitRecord:
    sha: str
    short_sha: str
    message: str
    timestamp_iso: str


class DulwichConfigStore:
    """Manages automatic Git commits and rollbacks for ~/.em-harness/ via dulwich."""

    def __init__(self, repo_path: Path) -> None:
        self.repo_path = repo_path.expanduser().resolve()
        self.repo_path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._ensure_repo()

    def _ensure_repo(self) -> None:
        with self._lock:
            git_dir = self.repo_path / ".git"
            if not git_dir.exists():
                repo = Repo.init(str(self.repo_path))
                repo.close()
                readme = self.repo_path / ".em-harness-store"
                if not readme.exists():
                    readme.write_text(
                        "EM Harness configuration & mode repository (managed by dulwich).\n",
                        encoding="utf-8",
                    )
                self.commit_all("chore: initialize EM Harness configuration repository")

    def _collect_tracked_relpaths(self) -> list[str]:
        paths: list[str] = []
        for walk_root, dirs, files in os.walk(self.repo_path):
            dirs[:] = [
                d
                for d in dirs
                if d not in (".git", "__pycache__", "sessions")
                and not d.startswith(".rollback-stage-")
            ]
            for fname in files:
                full = Path(walk_root) / fname
                if full.is_symlink():
                    continue
                rel = full.relative_to(self.repo_path).as_posix()
                paths.append(rel)
        return sorted(paths)

    def commit_all(self, message: str) -> str:
        """Stage all workspace files (including deletions) and commit using dulwich."""
        with self._lock:
            repo = Repo(str(self.repo_path))
            try:
                relpaths = self._collect_tracked_relpaths()
                index = repo.open_index()
                existing_indexed = {
                    k.decode("utf-8") if isinstance(k, bytes) else str(k) for k in index
                }
                current_set = set(relpaths)

                # Remove deleted paths from index
                removed = sorted(existing_indexed - current_set)
                if removed:
                    for rel in removed:
                        key = rel.encode("utf-8")
                        if key in index:
                            del index[key]
                    index.write()

                if relpaths:
                    porcelain.add(repo, paths=[str(self.repo_path / rel) for rel in relpaths])

                sha_bytes = porcelain.commit(
                    repo,
                    message=message.encode("utf-8"),
                    author=AUTHOR,
                    committer=AUTHOR,
                )
                return sha_bytes.decode("ascii") if isinstance(sha_bytes, bytes) else str(sha_bytes)
            finally:
                repo.close()

    def head_sha(self) -> str | None:
        """Return the current HEAD commit SHA as an ASCII hex string, or None if unborn."""
        with self._lock:
            repo = Repo(str(self.repo_path))
            try:
                head = repo.head()
                return head.decode("ascii") if isinstance(head, bytes) else str(head)
            except KeyError:
                return None
            finally:
                repo.close()

    def history(self, limit: int = 20) -> list[CommitRecord]:
        with self._lock:
            repo = Repo(str(self.repo_path))
            try:
                try:
                    head = repo.head()
                except KeyError:
                    return []
                records: list[CommitRecord] = []
                for entry in repo.get_walker(include=[head], max_entries=max(1, limit)):
                    commit = entry.commit
                    sha = commit.id.decode("ascii")
                    ts = datetime.fromtimestamp(commit.commit_time, tz=UTC).isoformat()
                    msg = commit.message.decode("utf-8", errors="replace").strip()
                    records.append(
                        CommitRecord(
                            sha=sha,
                            short_sha=sha[:8],
                            message=msg,
                            timestamp_iso=ts,
                        )
                    )
                return records
            finally:
                repo.close()

    def _resolve_commit_sha(self, repo: Repo, target_ref: str) -> bytes:
        ref_lower = target_ref.strip().lower()
        if not ref_lower or not all(ch in "0123456789abcdef" for ch in ref_lower):
            raise KeyError(f"Commit {target_ref!r} not found in ~/.em-harness/ history.")
        matches: list[bytes] = []
        for entry in repo.get_walker():
            sha = entry.commit.id.decode("ascii").lower()
            if sha == ref_lower:
                return entry.commit.id
            if sha.startswith(ref_lower):
                matches.append(entry.commit.id)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous commit prefix {target_ref!r}: matches {len(matches)} commits. "
                "Provide a longer SHA prefix."
            )
        raise KeyError(f"Commit {target_ref!r} not found in ~/.em-harness/ history.")

    def _extract_tree(self, repo: Repo, tree_id: bytes, dest_dir: Path, root_dir: Path) -> None:
        tree = repo[tree_id]
        if not isinstance(tree, Tree):
            raise TypeError(f"Expected Git Tree object for {tree_id!r}, got {type(tree).__name__}")
        root_resolved = root_dir.resolve()
        for item in tree.items():
            name = item.path.decode("utf-8")
            if name in ("", ".", "..") or "/" in name or "\\" in name:
                raise ValueError(f"Unsafe tree entry path in commit snapshot: {name!r}")
            target = (dest_dir / name).resolve()
            if not target.is_relative_to(root_resolved):
                raise ValueError(f"Tree entry escapes repository root: {name!r}")
            obj = repo[item.sha]
            if isinstance(obj, Tree):
                target.mkdir(parents=True, exist_ok=True)
                self._extract_tree(repo, item.sha, target, root_resolved)
            elif isinstance(obj, Blob):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(obj.data)

    @staticmethod
    def _remove_entry_safely(path: Path) -> None:
        if path.is_symlink() or not path.is_dir():
            path.unlink(missing_ok=True)
            return
        for sub_root, sub_dirs, sub_files in os.walk(path, topdown=False):
            for fname in sub_files:
                (Path(sub_root) / fname).unlink(missing_ok=True)
            for dname in sub_dirs:
                sub_dir = Path(sub_root) / dname
                if sub_dir.is_symlink():
                    sub_dir.unlink(missing_ok=True)
                else:
                    sub_dir.rmdir()
        path.rmdir()

    def rollback(self, target_sha: str) -> str:
        """Restore working tree to target_sha and record a rollback commit (non-destructive history)."""
        with self._lock:
            staging_dir = Path(
                tempfile.mkdtemp(prefix=".rollback-stage-", dir=str(self.repo_path))
            )
            try:
                repo = Repo(str(self.repo_path))
                try:
                    commit_id = self._resolve_commit_sha(repo, target_sha)
                    commit_obj = repo[commit_id]
                    if not isinstance(commit_obj, Commit):
                        raise TypeError(f"Object {target_sha!r} is not a Git commit.")
                    tree_id = commit_obj.tree
                    # Stage full snapshot BEFORE mutating working tree so failures leave repo intact
                    self._extract_tree(repo, tree_id, staging_dir, staging_dir)
                finally:
                    repo.close()

                # Clean non-.git / non-sessions working files now that snapshot extraction succeeded
                for child in list(self.repo_path.iterdir()):
                    if child.name in (".git", "sessions", staging_dir.name):
                        continue
                    self._remove_entry_safely(child)

                for staged_item in list(staging_dir.iterdir()):
                    if staged_item.name in (".git", "sessions"):
                        continue
                    shutil.move(str(staged_item), str(self.repo_path / staged_item.name))
            finally:
                shutil.rmtree(staging_dir, ignore_errors=True)

            resolved_short = commit_id.decode("ascii")[:8]
            return self.commit_all(f"rollback: restored configuration to {resolved_short}")
