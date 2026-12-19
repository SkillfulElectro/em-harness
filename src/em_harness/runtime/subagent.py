"""Ephemeral sub-agent runner with pure-dulwich workspace isolation and guaranteed RAM teardown.

Zero extra PyPI dependencies: reuses ModeManager, SecretVault, ApprovalPolicy, dulwich,
and Python stdlib (asyncio, tempfile, difflib, gc, json, shutil).
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
import difflib
import gc
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Awaitable, Callable
import uuid

from dulwich import porcelain
from dulwich.repo import Repo

from em_harness.llm.base import LLMProvider, Message, ToolCall
from em_harness.security.approval import ApprovalPolicy, ToolSafetyInfo
from em_harness.security.sanitizer import sanitize_terminal_text

MAX_SUMMARY_CHARS = 8_192
MAX_DIFF_CHARS = 32_768
_ISOLATION_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "node_modules", ".pytest_cache"})
_SAFE_SESSION_ID_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_SUBAGENT_AUTHOR = b"EM Harness Subagent <subagent@em-harness.local>"


class SubagentNestingError(PermissionError):
    """Raised when a sub-agent exceeds the configured max_nesting_depth."""


@dataclass(slots=True)
class SubagentRequest:
    """Declarative request to launch an ephemeral child ModeManager sub-agent."""

    task: str
    mode: str = "explorer"
    isolate_workspace: bool = False
    max_rounds: int | None = None
    max_tokens: int | None = None
    session_id: str = "ephemeral"


@dataclass(slots=True)
class SubagentResult:
    """Distilled, memory-bounded outcome returned to the parent ModeManager."""

    subagent_id: str
    mode: str
    depth: int
    status: str
    summary: str
    rounds_used: int
    tokens_used: int
    trace_path: Path | None = None
    unified_diff: str = ""
    changed_files: list[str] = field(default_factory=list)
    memory_released: bool = True


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _create_isolated_dulwich_tree(source_workspace: Path) -> tuple[Path, dict[str, str]]:
    """Copy workspace into a temp dir and commit baseline with pure-Python dulwich (zero host git CLI)."""
    temp_dir = Path(tempfile.mkdtemp(prefix="em-subagent-ws-"))
    baseline_texts: dict[str, str] = {}

    src_root = source_workspace.resolve()
    for walk_root, dirnames, filenames in os.walk(src_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _ISOLATION_SKIP_DIRS)
        walk_path = Path(walk_root)
        rel_dir = walk_path.relative_to(src_root)
        dest_dir = temp_dir / rel_dir
        dest_dir.mkdir(parents=True, exist_ok=True)
        for fname in sorted(filenames):
            src_file = walk_path / fname
            if src_file.is_symlink() or not src_file.is_file():
                continue
            dst_file = dest_dir / fname
            shutil.copy2(src_file, dst_file)
            rel_posix = (rel_dir / fname).as_posix().lstrip("./")
            try:
                if src_file.stat().st_size <= 512 * 1024:
                    baseline_texts[rel_posix] = src_file.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                pass

    # Initialize a pure-Python dulwich repository for isolated tracking (zero host git binary needed)
    repo = Repo.init(str(temp_dir))
    try:
        tracked = [
            str(temp_dir / rel)
            for rel in sorted(baseline_texts.keys())
            if (temp_dir / rel).is_file()
        ]
        if tracked:
            porcelain.add(repo, paths=tracked)
        porcelain.commit(
            repo,
            message=b"subagent: isolated baseline snapshot",
            author=_SUBAGENT_AUTHOR,
            committer=_SUBAGENT_AUTHOR,
        )
    finally:
        repo.close()

    return temp_dir, baseline_texts


def _compute_isolated_diff(temp_dir: Path, baseline_texts: dict[str, str]) -> tuple[str, list[str]]:
    """Compute a bounded unified diff between baseline snapshot and modified isolated workspace."""
    current_texts: dict[str, str] = {}
    for walk_root, dirnames, filenames in os.walk(temp_dir, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _ISOLATION_SKIP_DIRS)
        walk_path = Path(walk_root)
        rel_dir = walk_path.relative_to(temp_dir)
        for fname in sorted(filenames):
            fpath = walk_path / fname
            if fpath.is_symlink() or not fpath.is_file():
                continue
            rel_posix = (rel_dir / fname).as_posix().lstrip("./")
            try:
                if fpath.stat().st_size <= 512 * 1024:
                    current_texts[rel_posix] = fpath.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                pass

    changed: list[str] = []
    diff_chunks: list[str] = []
    all_keys = sorted(set(baseline_texts.keys()) | set(current_texts.keys()))
    for rel in all_keys:
        old = baseline_texts.get(rel)
        new = current_texts.get(rel)
        if old == new:
            continue
        changed.append(rel)
        old_lines = (old or "").splitlines(keepends=True)
        new_lines = (new or "").splitlines(keepends=True)
        udiff = "".join(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{rel}" if old is not None else "/dev/null",
                tofile=f"b/{rel}" if new is not None else "/dev/null",
            )
        )
        if udiff:
            diff_chunks.append(udiff)

    combined = "\n".join(diff_chunks)
    if len(combined) > MAX_DIFF_CHARS:
        combined = combined[:MAX_DIFF_CHARS] + "\n... [diff truncated]"
    return combined, changed


class SubagentRunner:
    """Spawns ephemeral blank-context child ModeManagers with guaranteed post-turn RAM teardown."""

    def __init__(self, *, parent_manager: Any) -> None:
        self._parent = parent_manager

    def _trace_file_for_session(self, session_id: str) -> Path:
        safe_id = _SAFE_SESSION_ID_RE.sub("_", session_id.strip() or "ephemeral")[:80]
        sessions_dir = self._parent.harness_home / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        return sessions_dir / f"{safe_id}.subagents.jsonl"

    @staticmethod
    def _append_trace_line(trace_path: Path, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    async def run(
        self,
        request: SubagentRequest,
        *,
        provider: LLMProvider,
        approval_policy: ApprovalPolicy | Callable[[], ApprovalPolicy] = "auto_safe",
        approval_callback: Callable[[ToolCall, ToolSafetyInfo], Awaitable[bool]] | None = None,
        fetch_transport: Any | None = None,
        tool_timeout_seconds: float = 5.0,
        tool_max_memory_mb: int = 64,
    ) -> SubagentResult:
        """Run an isolated ephemeral sub-agent and immediately tear down all RAM & temp state."""
        parent_depth = int(getattr(self._parent, "nesting_depth", 0))
        parent_max_depth = int(getattr(self._parent.active_mode.metadata, "max_nesting_depth", 1))
        child_depth = parent_depth + 1
        if child_depth > parent_max_depth:
            raise SubagentNestingError(
                f"Sub-agent nesting cap exceeded: requested depth {child_depth} > max_nesting_depth={parent_max_depth}."
            )

        target_mode = request.mode.strip().lower() or "explorer"
        if target_mode == "customization":
            raise PermissionError("Sub-agents cannot run in 'customization' mode.")

        max_rounds_cap = int(getattr(self._parent.active_mode.metadata, "max_subagent_rounds", 12))
        effective_rounds = (
            min(max(1, request.max_rounds), max_rounds_cap)
            if request.max_rounds is not None
            else max_rounds_cap
        )
        max_tokens_cap = int(getattr(self._parent.active_mode.metadata, "max_subagent_tokens", 32_000))
        effective_tokens = (
            min(max(1024, request.max_tokens), max_tokens_cap)
            if request.max_tokens is not None
            else max_tokens_cap
        )

        subagent_id = f"sub-{uuid.uuid4().hex[:10]}"
        trace_path = self._trace_file_for_session(request.session_id)
        temp_ws: Path | None = None
        baseline_texts: dict[str, str] = {}
        child_manager: Any | None = None
        rounds_used = 0
        tokens_used = 0
        status = "completed"
        final_summary = ""
        unified_diff = ""
        changed_files: list[str] = []

        self._append_trace_line(
            trace_path,
            {
                "ts": _utc_iso(),
                "event": "start",
                "subagent_id": subagent_id,
                "mode": target_mode,
                "depth": child_depth,
                "isolate_workspace": request.isolate_workspace,
                "task": sanitize_terminal_text(self._parent.vault.redact(request.task))[:1024],
            },
        )

        try:
            child_workspace = self._parent.workspace
            if request.isolate_workspace:
                temp_ws, baseline_texts = await asyncio.to_thread(
                    _create_isolated_dulwich_tree, self._parent.workspace
                )
                child_workspace = temp_ws

            from em_harness.modes.manager import ModeManager

            child_manager = ModeManager(
                harness_home=self._parent.harness_home,
                workspace=child_workspace,
                vault=self._parent.vault,
                git_store=self._parent.git_store,
                nesting_depth=child_depth,
            )
            await child_manager.switch_mode(target_mode, user_approved=True)
            # Enforce blank conversation context (zero parent history leaked!)
            child_manager.conversation.clear()
            child_manager.conversation.append(
                Message(role="user", content=request.task.strip())
            )

            def _on_round_start(r_idx: int) -> None:
                nonlocal rounds_used
                rounds_used = r_idx + 1

            def _on_message_appended(msg: Message) -> None:
                # Stream trace straight to JSONL on disk
                self._append_trace_line(
                    trace_path,
                    {
                        "ts": _utc_iso(),
                        "event": "message",
                        "subagent_id": subagent_id,
                        "role": msg.role,
                        "tool_name": msg.tool_name,
                        "content": sanitize_terminal_text(
                            self._parent.vault.redact(msg.content)
                        )[:2048],
                    },
                )

            def _on_round_metrics(r_idx: int, metrics: dict[str, Any]) -> dict[str, Any] | None:
                nonlocal tokens_used
                usage = metrics.get("usage") or {}
                step_tokens = int(
                    usage.get("total_tokens")
                    or (int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)))
                )
                if step_tokens <= 0:
                    step_tokens = max(
                        1,
                        (len(str(metrics.get("content") or "")) + len(str(metrics.get("thinking") or ""))) // 4,
                    )
                tokens_used += step_tokens
                return {"round": r_idx, "tokens": step_tokens}

            # For read-only explorer mode, auto_safe auto-approves SAFE_FILESYSTEM_TOOLS without prompts
            child_policy: ApprovalPolicy | Callable[[], ApprovalPolicy] = (
                "auto_safe" if target_mode == "explorer" else approval_policy
            )

            child_manager.thermal_guard = getattr(self._parent, "thermal_guard", None)
            turn_result = await child_manager.run_agent_turn(
                provider=provider,
                tool_timeout_seconds=tool_timeout_seconds,
                tool_max_memory_mb=tool_max_memory_mb,
                max_rounds=effective_rounds,
                stream=False,
                approval_policy=child_policy,
                approval_callback=approval_callback,
                fetch_transport=fetch_transport,
                on_round_start=_on_round_start,
                on_round_metrics=_on_round_metrics,
                on_message_appended=_on_message_appended,
                thermal_guard=child_manager.thermal_guard,
            )

            if tokens_used > effective_tokens:
                status = "token_budget_reached"

            raw_summary = (turn_result.final_text or "").strip()
            if not raw_summary:
                raw_summary = f"Sub-agent ({target_mode}) finished in {rounds_used} round(s) with no final text."
            clean_summary = sanitize_terminal_text(self._parent.vault.redact(raw_summary))
            if len(clean_summary) > MAX_SUMMARY_CHARS:
                clean_summary = clean_summary[:MAX_SUMMARY_CHARS] + "\n... [summary truncated]"
            final_summary = clean_summary

            if temp_ws is not None:
                unified_diff, changed_files = await asyncio.to_thread(
                    _compute_isolated_diff, temp_ws, baseline_texts
                )

            return SubagentResult(
                subagent_id=subagent_id,
                mode=target_mode,
                depth=child_depth,
                status=status,
                summary=final_summary,
                rounds_used=rounds_used,
                tokens_used=tokens_used,
                trace_path=trace_path,
                unified_diff=unified_diff,
                changed_files=changed_files,
                memory_released=True,
            )
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except Exception:
            status = "error"
            raise
        finally:
            self._append_trace_line(
                trace_path,
                {
                    "ts": _utc_iso(),
                    "event": "teardown",
                    "subagent_id": subagent_id,
                    "status": status,
                    "rounds_used": rounds_used,
                    "tokens_used": tokens_used,
                },
            )
            # Immediate deterministic memory unloading: zero child messages retained in RAM
            if child_manager is not None:
                with contextlib.suppress(Exception):
                    child_manager.conversation.clear()
                with contextlib.suppress(Exception):
                    await child_manager.mcp_manager.shutdown_all()
                with contextlib.suppress(Exception):
                    child_manager.unload_idle_resources()
                child_manager = None
            if temp_ws is not None:
                shutil.rmtree(temp_ws, ignore_errors=True)
            baseline_texts.clear()
            gc.collect()
