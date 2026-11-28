"""Pure-Python Git repository management for ~/.em-harness/ using dulwich.

Never shells out to the external `git` CLI so standalone single-file binaries work on
machines without Git installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from dulwich import porcelain
from dulwich.objects import Blob, Tree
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
        self._ensure_repo()

    def _ensure_repo(self) -> None:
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
        for root, dirs, files in os.walk(self.repo_path):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "sessions")]
            for fname in files:
                full = Path(root) / fname
                rel = full.relative_to(self.repo_path).as_posix()
                paths.append(rel)
        return sorted(paths)

    def commit_all(self, message: str) -> str:
        """Stage all workspace files (including deletions) and commit using dulwich."""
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

    def history(self, limit: int = 20) -> list[CommitRecord]:
        repo = Repo(str(self.repo_path))
        try:
            try:
                head = repo.head()
            except KeyError:
                return []
            records: list[CommitRecord] = []
            for entry in repo.get_walker(include=[head], max_entries=limit):
                commit = entry.commit
                sha = commit.id.decode("ascii")
                ts = datetime.fromtimestamp(commit.commit_time, tz=timezone.utc).isoformat()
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
        for entry in repo.get_walker():
            sha = entry.commit.id.decode("ascii")
            if sha.lower().startswith(ref_lower):
                return entry.commit.id
        raise KeyError(f"Commit {target_ref!r} not found in ~/.em-harness/ history.")

    def _extract_tree(self, repo: Repo, tree_id: bytes, dest_dir: Path) -> None:
        tree = repo[tree_id]
        assert isinstance(tree, Tree)
        for item in tree.items():
            name = item.path.decode("utf-8")
            obj = repo[item.sha]
            target = dest_dir / name
            if isinstance(obj, Tree):
                target.mkdir(parents=True, exist_ok=True)
                self._extract_tree(repo, item.sha, target)
            elif isinstance(obj, Blob):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(obj.data)

    def rollback(self, target_sha: str) -> str:
        """Restore working tree to target_sha and record a rollback commit (non-destructive history)."""
        repo = Repo(str(self.repo_path))
        try:
            commit_id = self._resolve_commit_sha(repo, target_sha)
            commit_obj = repo[commit_id]
            tree_id = commit_obj.tree

            # Clean non-.git / non-sessions working files before restoring snapshot
            for child in list(self.repo_path.iterdir()):
                if child.name in (".git", "sessions"):
                    continue
                if child.is_dir():
                    for sub_root, sub_dirs, sub_files in os.walk(child, topdown=False):
                        for f in sub_files:
                            (Path(sub_root) / f).unlink(missing_ok=True)
                        for d in sub_dirs:
                            (Path(sub_root) / d).rmdir()
                    child.rmdir()
                else:
                    child.unlink(missing_ok=True)

            self._extract_tree(repo, tree_id, self.repo_path)
        finally:
            repo.close()

        return self.commit_all(f"rollback: restored configuration to {target_sha[:8]}")
