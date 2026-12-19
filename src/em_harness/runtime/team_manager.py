"""Boss / Manager Multi-Agent Orchestrator running multiple agents on the SAME workspace.

Design guarantees:
  - 100% pure Python stdlib + existing EM Harness primitives (standalone binary safe).
  - Multiple worker agents run concurrently or sequentially on the exact same workspace
    (either the active host `${workspace}` directory or the active virtual OCI workspace).
  - Shared-workspace concurrency safety via ``WorkspaceLockTable`` (per-path ``asyncio.Lock``
    and write-conflict tracking) so concurrent writes to the same file never silently race.
  - Boss / Manager controls: spawn named role-based agents, assign follow-up tasks,
    broadcast directives, inspect outputs/changed files, stop individual or all agents,
    and dismiss/purge finished agents.
  - Strict memory unloading: worker traces stream straight to JSONL on disk; every child
    ``ModeManager``, conversation buffer, and MCP server is torn down immediately on
    completion/stop/dismiss followed by ``gc.collect()``.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
import gc
import json
from pathlib import Path
import secrets
from typing import Any, Callable, Literal

from em_harness.llm.base import LLMProvider, Message, ToolCall
from em_harness.security.approval import ApprovalPolicy, ToolSafetyInfo
from em_harness.security.sanitizer import sanitize_terminal_text

AgentStatus = Literal["idle", "running", "completed", "stopped", "error"]

MAX_TEAM_AGENTS = 12
MAX_AGENT_SUMMARY_CHARS = 4000
MAX_AGENT_ROUNDS = 24
MAX_AGENT_TOKENS = 48_000
MAX_AGENT_ACTIVITY_EVENTS = 60


def _utc_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _utc_hms() -> str:
    return datetime.now(UTC).strftime("%H:%M:%S")


def _summarize_tool_args(tool_name: str, arguments: dict[str, Any] | None, *, redact: Callable[[str], str] | None = None) -> str:
    """Return a compact, secret-redacted one-line preview of a tool invocation."""
    args = arguments or {}
    primary = ""
    for key in ("path", "file", "file_path", "destination", "directory", "command", "cmd", "url", "query", "pattern", "agent_id", "name", "task", "message"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            primary = val.strip().replace("\n", " ")
            break
    if not primary and args:
        parts: list[str] = []
        for k, v in list(args.items())[:2]:
            sval = str(v).replace("\n", " ").strip()
            if len(sval) > 36:
                sval = sval[:33] + "..."
            parts.append(f"{k}={sval}")
        primary = ", ".join(parts)
    if redact is not None and primary:
        primary = redact(primary)
    primary = sanitize_terminal_text(primary)
    if len(primary) > 72:
        primary = primary[:69] + "..."
    return f"{sanitize_terminal_text(tool_name)}({primary})" if primary else sanitize_terminal_text(tool_name)


def _summarize_tool_outcome(tool_name: str, outcome: dict[str, Any] | Any, *, redact: Callable[[str], str] | None = None) -> tuple[bool, str]:
    """Return (ok, concise_preview) for a tool execution outcome."""
    if not isinstance(outcome, dict):
        txt = sanitize_terminal_text(str(outcome))[:120]
        return True, txt or "ok"
    err = outcome.get("error")
    if err:
        raw_err = str(err).replace("\n", " ").strip()
        if redact is not None:
            raw_err = redact(raw_err)
        clean_err = sanitize_terminal_text(raw_err)
        if len(clean_err) > 140:
            clean_err = clean_err[:137] + "..."
        return False, f"error: {clean_err}"
    bits: list[str] = []
    status = outcome.get("status")
    if isinstance(status, str) and status.strip():
        bits.append(status.strip())
    if "returncode" in outcome or "exit_code" in outcome:
        rc = outcome.get("returncode", outcome.get("exit_code"))
        bits.append(f"exit={rc}")
    for key in ("path", "destination", "file"):
        val = outcome.get(key)
        if isinstance(val, str) and val.strip():
            bits.append(val.strip())
            break
    if isinstance(outcome.get("matches"), list):
        bits.append(f"{len(outcome['matches'])} match(es)")
    elif isinstance(outcome.get("entries"), list):
        bits.append(f"{len(outcome['entries'])} item(s)")
    elif isinstance(outcome.get("content"), str) and outcome["content"]:
        lines = outcome["content"].count("\n") + 1
        bits.append(f"{lines} line(s)")
    elif isinstance(outcome.get("stdout"), str) and outcome["stdout"].strip():
        first_line = outcome["stdout"].strip().splitlines()[0]
        if redact is not None:
            first_line = redact(first_line)
        bits.append(first_line[:80])
    detail = " · ".join(bits) if bits else "ok"
    if redact is not None:
        detail = redact(detail)
    detail = sanitize_terminal_text(detail)
    if len(detail) > 140:
        detail = detail[:137] + "..."
    return True, detail


def _normalize_rel_path(raw_path: str, workspace_root: Path | None = None) -> str:
    text = str(raw_path or ".").strip()
    if workspace_root is not None and text:
        try:
            candidate = Path(text)
            if candidate.is_absolute():
                rel = candidate.resolve(strict=False).relative_to(workspace_root.resolve(strict=False))
                text = rel.as_posix()
        except Exception:
            pass
    cleaned = text.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/") or "."


class WorkspaceLockTable:
    """Coordinates per-path locks and file-edit ownership across agents on the same workspace."""

    def __init__(self, workspace_root_getter: Callable[[], Path] | None = None) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        self._last_writer: dict[str, str] = {}
        self._write_history: list[dict[str, str]] = []
        self._workspace_root_getter = workspace_root_getter

    def _current_workspace_root(self) -> Path | None:
        if self._workspace_root_getter is None:
            return None
        try:
            return self._workspace_root_getter()
        except Exception:
            return None

    def lock_for(self, rel_path: str) -> asyncio.Lock:
        key = _normalize_rel_path(rel_path, self._current_workspace_root())
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    def record_write(self, agent_id: str, rel_path: str) -> str | None:
        """Record a file write by ``agent_id`` and return a conflict warning if another agent edited it."""
        key = _normalize_rel_path(rel_path, self._current_workspace_root())
        prev = self._last_writer.get(key)
        self._last_writer[key] = agent_id
        self._write_history.append({"ts": _utc_iso(), "agent_id": agent_id, "path": key})
        # Bound history in RAM
        if len(self._write_history) > 256:
            del self._write_history[:-256]
        if prev is not None and prev != agent_id:
            return f"Shared-workspace overlap on '{key}': previously modified by {prev}, now by {agent_id}."
        return None

    def clear_idle_locks(self) -> bool:
        """Release unlocked path lock entries to free memory."""
        removed = False
        for key in list(self._locks.keys()):
            lock = self._locks[key]
            if not lock.locked():
                del self._locks[key]
                removed = True
        if len(self._write_history) > 64:
            del self._write_history[:-64]
            removed = True
        return removed


@dataclass(slots=True)
class ManagedAgentRecord:
    """Lightweight metadata and latest outcome for one managed agent on the shared workspace."""

    agent_id: str
    name: str
    role: str
    mode: str
    task: str
    status: AgentStatus = "idle"
    rounds_used: int = 0
    tokens_used: int = 0
    summary: str = ""
    error: str = ""
    touched_files: list[str] = field(default_factory=list)
    conflict_warnings: list[str] = field(default_factory=list)
    directives: list[str] = field(default_factory=list)
    trace_path: Path | None = None
    started_at: str = ""
    finished_at: str = ""
    current_action: str = ""
    tool_calls_count: int = 0
    activity_log: list[dict[str, Any]] = field(default_factory=list)
    last_updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "role": self.role,
            "mode": self.mode,
            "task": self.task,
            "status": self.status,
            "rounds_used": self.rounds_used,
            "tokens_used": self.tokens_used,
            "tool_calls_count": self.tool_calls_count,
            "current_action": self.current_action,
            "summary": self.summary,
            "error": self.error,
            "touched_files": list(self.touched_files),
            "conflict_warnings": list(self.conflict_warnings),
            "directives_count": len(self.directives),
            "activity_log": [dict(ev) for ev in self.activity_log],
            "trace_path": str(self.trace_path) if self.trace_path else "",
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "last_updated_at": self.last_updated_at,
        }


class WorkspaceAgentOrchestrator:
    """Manages multiple concurrent worker agents collaborating on the same workspace."""

    def __init__(self, parent_manager: Any) -> None:
        self._parent = parent_manager
        self.locks = WorkspaceLockTable(
            workspace_root_getter=lambda: (
                parent_manager.effective_workspace()
                if hasattr(parent_manager, "effective_workspace")
                else parent_manager.workspace
            )
        )
        self._records: dict[str, ManagedAgentRecord] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._on_status_change: Callable[[ManagedAgentRecord], None] | None = None

    def set_status_callback(self, cb: Callable[[ManagedAgentRecord], None] | None) -> None:
        self._on_status_change = cb

    def _notify(self, record: ManagedAgentRecord) -> None:
        if self._on_status_change is not None:
            with contextlib.suppress(Exception):
                self._on_status_change(record)

    @property
    def active_count(self) -> int:
        return sum(1 for r in self._records.values() if r.status == "running")

    @property
    def total_count(self) -> int:
        return len(self._records)

    def list_agents(self) -> list[ManagedAgentRecord]:
        return list(self._records.values())

    def get_agent(self, agent_id: str) -> ManagedAgentRecord | None:
        key = agent_id.strip()
        if key in self._records:
            return self._records[key]
        low = key.lower()
        for rec in self._records.values():
            if rec.name.lower() == low:
                return rec
        return None

    def _trace_file(self, agent_id: str) -> Path:
        traces_dir = self._parent.harness_home / "traces"
        traces_dir.mkdir(parents=True, exist_ok=True)
        return traces_dir / f"team-{agent_id}.jsonl"

    @staticmethod
    def _append_trace(path: Path | None, payload: dict[str, Any]) -> None:
        if path is None:
            return
        with contextlib.suppress(Exception):
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _redact(self, text: str) -> str:
        vault = getattr(self._parent, "vault", None)
        if vault is not None and hasattr(vault, "redact"):
            with contextlib.suppress(Exception):
                return str(vault.redact(text))
        return text

    def _record_activity(
        self,
        record: ManagedAgentRecord,
        kind: str,
        message: str,
        *,
        detail: str = "",
        current_action: str | None = None,
        write_trace: bool = False,
        trace_extra: dict[str, Any] | None = None,
    ) -> None:
        clean_msg = sanitize_terminal_text(self._redact(message)).strip()
        clean_detail = sanitize_terminal_text(self._redact(detail)).strip()
        if len(clean_msg) > 220:
            clean_msg = clean_msg[:217] + "..."
        if len(clean_detail) > 280:
            clean_detail = clean_detail[:277] + "..."
        ts_iso = _utc_iso()
        entry: dict[str, Any] = {
            "ts": _utc_hms(),
            "kind": kind,
            "message": clean_msg,
        }
        if clean_detail:
            entry["detail"] = clean_detail
        record.activity_log.append(entry)
        if len(record.activity_log) > MAX_AGENT_ACTIVITY_EVENTS:
            del record.activity_log[:-MAX_AGENT_ACTIVITY_EVENTS]
        record.last_updated_at = ts_iso
        if current_action is not None:
            clean_act = sanitize_terminal_text(self._redact(current_action)).strip()
            record.current_action = clean_act[:160]
        if write_trace:
            payload: dict[str, Any] = {
                "ts": ts_iso,
                "event": kind,
                "agent_id": record.agent_id,
                "message": clean_msg,
            }
            if clean_detail:
                payload["detail"] = clean_detail
            if trace_extra:
                payload.update(trace_extra)
            self._append_trace(record.trace_path, payload)

    def read_agent_trace(self, agent_id: str, *, limit: int = 80) -> list[dict[str, Any]]:
        """Read recent trace events from an agent's JSONL trace file on disk."""
        record = self.get_agent(agent_id)
        if record is None or record.trace_path is None or not record.trace_path.is_file():
            return []
        events: list[dict[str, Any]] = []
        with contextlib.suppress(Exception):
            with record.trace_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    with contextlib.suppress(Exception):
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            events.append(obj)
        if limit > 0 and len(events) > limit:
            return events[-limit:]
        return events

    def _validate_worker_mode(self, mode_name: str) -> str:
        target = (mode_name or "agent").strip().lower()
        if target in {"customization", "manager"}:
            raise PermissionError(
                f"Worker agents cannot run in {target!r} mode. Use 'agent', 'explorer', 'documents', or a custom mode."
            )
        return target

    async def spawn_agent(
        self,
        *,
        name: str,
        role: str,
        task: str,
        mode: str = "agent",
        provider: LLMProvider | None = None,
        approval_policy: ApprovalPolicy | Callable[[], ApprovalPolicy] = "auto_safe",
        approval_callback: Callable[[ToolCall, ToolSafetyInfo], Any] | None = None,
        fetch_transport: Any | None = None,
        max_rounds: int = 12,
        max_tokens: int = 24_000,
        tool_timeout_seconds: float = 5.0,
        tool_max_memory_mb: int = 64,
        wait: bool = False,
    ) -> ManagedAgentRecord:
        """Create and launch a managed worker agent on the parent's exact same workspace."""
        if len(self._records) >= MAX_TEAM_AGENTS:
            # Automatically purge finished agents if we hit the cap before rejecting
            self.purge_finished()
        if len(self._records) >= MAX_TEAM_AGENTS:
            raise RuntimeError(
                f"Team capacity reached ({MAX_TEAM_AGENTS} active agents). Stop or dismiss an agent first."
            )

        clean_name = sanitize_terminal_text(name).strip()[:40] or f"Agent-{len(self._records) + 1}"
        clean_role = sanitize_terminal_text(role).strip()[:80] or "Workspace Worker"
        clean_task = sanitize_terminal_text(task).strip()
        if not clean_task:
            raise ValueError("Worker agent task cannot be empty.")
        target_mode = self._validate_worker_mode(mode)

        agent_id = f"agt-{secrets.token_hex(3)}"
        trace_path = self._trace_file(agent_id)
        record = ManagedAgentRecord(
            agent_id=agent_id,
            name=clean_name,
            role=clean_role,
            mode=target_mode,
            task=clean_task,
            status="idle",
            trace_path=trace_path,
            current_action="Queued on shared workspace..." if provider is not None else "Idle (no provider configured)",
            last_updated_at=_utc_iso(),
        )
        self._records[agent_id] = record
        self._record_activity(
            record,
            "spawned",
            f"Spawned ({record.mode}): {clean_task[:140]}",
            current_action=record.current_action,
        )
        self._notify(record)

        if provider is not None:
            await self._launch_worker(
                record,
                task_prompt=clean_task,
                provider=provider,
                approval_policy=approval_policy,
                approval_callback=approval_callback,
                fetch_transport=fetch_transport,
                max_rounds=max_rounds,
                max_tokens=max_tokens,
                tool_timeout_seconds=tool_timeout_seconds,
                tool_max_memory_mb=tool_max_memory_mb,
                wait=wait,
            )
        return record

    async def assign_task(
        self,
        agent_id: str,
        task: str,
        *,
        provider: LLMProvider | None = None,
        approval_policy: ApprovalPolicy | Callable[[], ApprovalPolicy] = "auto_safe",
        approval_callback: Callable[[ToolCall, ToolSafetyInfo], Any] | None = None,
        fetch_transport: Any | None = None,
        max_rounds: int = 12,
        max_tokens: int = 24_000,
        tool_timeout_seconds: float = 5.0,
        tool_max_memory_mb: int = 64,
        wait: bool = False,
    ) -> ManagedAgentRecord:
        """Assign a new task or follow-up Boss directive to an existing managed agent."""
        record = self.get_agent(agent_id)
        if record is None:
            raise KeyError(f"Unknown team agent: {agent_id!r}")
        clean_task = sanitize_terminal_text(task).strip()
        if not clean_task:
            raise ValueError("Assigned task cannot be empty.")

        record.directives.append(clean_task)
        if len(record.directives) > 20:
            del record.directives[:-20]

        existing_task = self._tasks.get(record.agent_id)
        if existing_task is not None and not existing_task.done():
            # Agent is currently running: directive is queued & recorded cleanly
            self._record_activity(
                record,
                "directive",
                f"Boss directive queued: {clean_task[:140]}",
                write_trace=True,
                trace_extra={"event": "directive_queued", "directive": clean_task},
            )
            self._notify(record)
            return record

        record.task = clean_task
        if provider is not None:
            await self._launch_worker(
                record,
                task_prompt=clean_task,
                provider=provider,
                approval_policy=approval_policy,
                approval_callback=approval_callback,
                fetch_transport=fetch_transport,
                max_rounds=max_rounds,
                max_tokens=max_tokens,
                tool_timeout_seconds=tool_timeout_seconds,
                tool_max_memory_mb=tool_max_memory_mb,
                wait=wait,
            )
        return record

    def broadcast_directive(self, message: str) -> list[str]:
        """Queue a Boss/Manager directive onto every non-dismissed agent."""
        clean = sanitize_terminal_text(message).strip()
        if not clean:
            raise ValueError("Broadcast directive cannot be empty.")
        notified: list[str] = []
        for rec in self._records.values():
            rec.directives.append(clean)
            if len(rec.directives) > 20:
                del rec.directives[:-20]
            self._record_activity(
                rec,
                "directive",
                f"Boss broadcast: {clean[:140]}",
                write_trace=True,
                trace_extra={"event": "broadcast_directive", "directive": clean},
            )
            notified.append(rec.agent_id)
            self._notify(rec)
        return notified

    async def _launch_worker(
        self,
        record: ManagedAgentRecord,
        *,
        task_prompt: str,
        provider: LLMProvider,
        approval_policy: ApprovalPolicy | Callable[[], ApprovalPolicy],
        approval_callback: Callable[[ToolCall, ToolSafetyInfo], Any] | None,
        fetch_transport: Any | None,
        max_rounds: int,
        max_tokens: int,
        tool_timeout_seconds: float,
        tool_max_memory_mb: int,
        wait: bool,
    ) -> None:
        effective_rounds = max(1, min(int(max_rounds), MAX_AGENT_ROUNDS))
        effective_tokens = max(512, min(int(max_tokens), MAX_AGENT_TOKENS))

        async def _runner() -> None:
            from em_harness.modes.manager import ModeManager

            record.status = "running"
            record.error = ""
            record.started_at = _utc_iso()
            record.finished_at = ""
            ws_img = getattr(self._parent, "_workspace_image", None)
            ws_mode_label = f"VIRTUAL ({ws_img})" if ws_img else f"ACTUAL ({self._parent.workspace.name or self._parent.workspace})"
            self._record_activity(
                record,
                "start",
                f"Started on {ws_mode_label} workspace",
                detail=task_prompt[:220],
                current_action="Starting worker turn...",
            )
            self._notify(record)

            self._append_trace(
                record.trace_path,
                {
                    "ts": record.started_at,
                    "event": "start",
                    "agent_id": record.agent_id,
                    "name": record.name,
                    "role": record.role,
                    "mode": record.mode,
                    "workspace": str(self._parent.workspace),
                    "workspace_image": ws_img or "host",
                    "task": task_prompt,
                },
            )

            child_manager: ModeManager | None = None
            try:
                child_manager = ModeManager(
                    harness_home=self._parent.harness_home,
                    workspace=self._parent.workspace,
                    vault=self._parent.vault,
                    git_store=self._parent.git_store,
                    nesting_depth=int(getattr(self._parent, "nesting_depth", 0)) + 1,
                )
                # Share the exact same virtual OCI workspace runner when active so all team
                # agents operate on the SAME virtual workspace!
                parent_runner = getattr(self._parent, "_rootfs_runner", None)
                if parent_runner is not None:
                    child_manager._rootfs_runner = parent_runner
                    child_manager._workspace_image = getattr(self._parent, "_workspace_image", None)
                child_manager._shared_workspace_locks = self.locks
                child_manager._team_agent_id = record.agent_id

                await child_manager.switch_mode(record.mode, user_approved=True)
                child_manager.conversation.clear()

                boss_context_lines = [
                    f"[TEAM ROLE]: You are '{record.name}' ({record.role}), one of several agents "
                    "managed by the user (Boss/Manager) on the SAME shared workspace.",
                    "Coordinate carefully: only edit files relevant to your assigned task and report "
                    "exact files modified and verification outcomes concisely.",
                ]
                if record.summary:
                    boss_context_lines.append(f"[PREVIOUS SUMMARY]: {record.summary[:1000]}")
                if record.directives:
                    recent_dirs = "\n".join(f"- {d}" for d in record.directives[-3:])
                    boss_context_lines.append(f"[BOSS DIRECTIVES]:\n{recent_dirs}")
                boss_context_lines.append(f"[ASSIGNED TASK]:\n{task_prompt}")

                child_manager.conversation.append(
                    Message(role="user", content="\n\n".join(boss_context_lines))
                )

                def _on_round_start(r_idx: int) -> None:
                    record.rounds_used = r_idx + 1
                    self._record_activity(
                        record,
                        "round",
                        f"Round {record.rounds_used} started",
                        current_action=f"Round {record.rounds_used}: waiting for model...",
                    )
                    self._notify(record)

                def _on_thinking(thinking_text: str) -> None:
                    snippet = " ".join(thinking_text.strip().split())
                    if snippet:
                        self._record_activity(
                            record,
                            "thinking",
                            f"Reasoning: {snippet[:160]}",
                            current_action=f"Round {record.rounds_used}: reasoning...",
                        )
                        self._notify(record)

                def _on_round_complete(r_idx: int, _thinking: str, content: str) -> None:
                    snippet = " ".join((content or "").strip().split())
                    if snippet:
                        self._record_activity(
                            record,
                            "output",
                            f"Round {r_idx + 1} note: {snippet[:180]}",
                            current_action=f"Round {r_idx + 1}: produced response",
                            write_trace=True,
                            trace_extra={"event": "round_output", "round": r_idx + 1},
                        )
                        self._notify(record)

                def _on_round_metrics(r_idx: int, metrics: dict[str, Any]) -> dict[str, Any] | None:
                    usage = metrics.get("usage") or {}
                    step_tokens = int(
                        usage.get("total_tokens")
                        or (
                            int(usage.get("prompt_tokens", 0))
                            + int(usage.get("completion_tokens", 0))
                        )
                    )
                    if step_tokens <= 0:
                        step_tokens = max(
                            1,
                            (
                                len(str(metrics.get("content") or ""))
                                + len(str(metrics.get("thinking") or ""))
                            )
                            // 4,
                        )
                    record.tokens_used += step_tokens
                    return {"round": r_idx, "tokens": step_tokens}

                def _on_tool_start(call: ToolCall) -> None:
                    brief = _summarize_tool_args(call.name, call.arguments, redact=self._redact)
                    self._record_activity(
                        record,
                        "tool_start",
                        f"Running {brief}",
                        current_action=f"Running {brief}",
                        write_trace=True,
                        trace_extra={"event": "tool_start", "tool": call.name},
                    )
                    self._notify(record)

                def _on_tool_event(tool_name: str, outcome: dict[str, Any]) -> None:
                    record.tool_calls_count += 1
                    # Track file writes across agents sharing the workspace
                    write_path = None
                    if tool_name in {"write_file", "append_file", "edit_file", "create_directory", "delete_file"}:
                        write_path = outcome.get("path") or outcome.get("file")
                    elif tool_name in {"move_file", "copy_file"}:
                        write_path = outcome.get("destination") or outcome.get("path")
                    if isinstance(write_path, str) and write_path.strip():
                        ws_root = (
                            child_manager.effective_workspace()
                            if child_manager is not None and hasattr(child_manager, "effective_workspace")
                            else self._parent.workspace
                        )
                        norm = _normalize_rel_path(write_path, ws_root)
                        if norm not in record.touched_files:
                            record.touched_files.append(norm)
                        warn = self.locks.record_write(record.agent_id, norm)
                        if warn and warn not in record.conflict_warnings:
                            record.conflict_warnings.append(warn)
                    ok, preview = _summarize_tool_outcome(tool_name, outcome, redact=self._redact)
                    status_mark = "ok" if ok else "failed"
                    self._record_activity(
                        record,
                        "tool_done" if ok else "tool_error",
                        f"{sanitize_terminal_text(tool_name)} ({status_mark}): {preview}",
                        current_action=f"{sanitize_terminal_text(tool_name)}: {preview}",
                    )
                    self._append_trace(
                        record.trace_path,
                        {
                            "ts": _utc_iso(),
                            "event": "tool",
                            "agent_id": record.agent_id,
                            "tool": tool_name,
                            "ok": ok,
                            "summary": preview,
                        },
                    )
                    self._notify(record)

                child_policy: ApprovalPolicy | Callable[[], ApprovalPolicy] = (
                    "auto_safe" if record.mode == "explorer" else approval_policy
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
                    on_thinking=_on_thinking,
                    on_round_start=_on_round_start,
                    on_round_complete=_on_round_complete,
                    on_round_metrics=_on_round_metrics,
                    on_tool_start=_on_tool_start,
                    on_tool_event=_on_tool_event,
                    thermal_guard=child_manager.thermal_guard,
                )
                raw_summary = (turn_result.final_text or "").strip()
                if not raw_summary:
                    raw_summary = (
                        f"Agent '{record.name}' completed {record.rounds_used} round(s) with no final text."
                    )
                clean_summary = sanitize_terminal_text(self._parent.vault.redact(raw_summary))
                if len(clean_summary) > MAX_AGENT_SUMMARY_CHARS:
                    clean_summary = clean_summary[:MAX_AGENT_SUMMARY_CHARS] + "\n... [truncated]"
                record.summary = clean_summary
                record.status = "completed"
                if record.tokens_used > effective_tokens:
                    record.summary += "\n[token budget reached]"
                self._record_activity(
                    record,
                    "finish",
                    f"Completed in {record.rounds_used} round(s), {record.tool_calls_count} tool call(s), {len(record.touched_files)} file(s) touched",
                    current_action=f"Completed ({record.rounds_used} round(s), {record.tool_calls_count} tool(s))",
                )
            except asyncio.CancelledError:
                record.status = "stopped"
                if not record.summary:
                    record.summary = "Stopped by Boss/Manager."
                self._record_activity(
                    record,
                    "stopped",
                    "Stopped by Boss/Manager.",
                    current_action="Stopped by Boss/Manager",
                )
            except Exception as exc:
                record.status = "error"
                record.error = sanitize_terminal_text(self._parent.vault.redact(str(exc)))[:500]
                if not record.summary:
                    record.summary = f"Error: {record.error}"
                self._record_activity(
                    record,
                    "error",
                    f"Error: {record.error}",
                    current_action=f"Error: {record.error[:120]}",
                )
            finally:
                record.finished_at = _utc_iso()
                self._append_trace(
                    record.trace_path,
                    {
                        "ts": record.finished_at,
                        "event": "finish",
                        "agent_id": record.agent_id,
                        "status": record.status,
                        "rounds_used": record.rounds_used,
                        "tokens_used": record.tokens_used,
                        "touched_files": list(record.touched_files),
                    },
                )
                # Deterministic memory unloading: never close the shared parent OCI runner,
                # but release child conversation, toolkits, sandbox, and MCP servers immediately!
                if child_manager is not None:
                    child_manager._rootfs_runner = None
                    with contextlib.suppress(Exception):
                        child_manager.conversation.clear()
                    with contextlib.suppress(Exception):
                        await child_manager.mcp_manager.shutdown_all()
                    with contextlib.suppress(Exception):
                        child_manager.unload_idle_resources(force_idle_shutdown=False)
                    child_manager = None
                self._tasks.pop(record.agent_id, None)
                gc.collect()
                self._notify(record)

        task = asyncio.create_task(_runner(), name=f"team-agent-{record.agent_id}")
        self._tasks[record.agent_id] = task
        if wait:
            await task

    def stop_agent(self, agent_id: str) -> bool:
        """Stop a single running team agent cleanly."""
        record = self.get_agent(agent_id)
        if record is None:
            return False
        task = self._tasks.get(record.agent_id)
        if task is not None and not task.done():
            task.cancel()
            record.status = "stopped"
            self._notify(record)
            return True
        if record.status == "running":
            record.status = "stopped"
            self._notify(record)
            return True
        return False

    def stop_all(self) -> int:
        """Stop all running team agents."""
        stopped = 0
        for aid, task in list(self._tasks.items()):
            if not task.done():
                task.cancel()
                stopped += 1
            rec = self._records.get(aid)
            if rec is not None and rec.status == "running":
                rec.status = "stopped"
                self._notify(rec)
        return stopped

    def dismiss_agent(self, agent_id: str) -> bool:
        """Stop (if active), remove a managed agent record, and immediately reclaim its memory."""
        record = self.get_agent(agent_id)
        if record is None:
            return False
        self.stop_agent(record.agent_id)
        self._records.pop(record.agent_id, None)
        self._tasks.pop(record.agent_id, None)
        gc.collect()
        return True

    def purge_finished(self) -> int:
        """Remove all non-running agents and reclaim memory immediately."""
        removed = 0
        for aid in list(self._records.keys()):
            rec = self._records[aid]
            if rec.status != "running":
                self._records.pop(aid, None)
                self._tasks.pop(aid, None)
                removed += 1
        if removed > 0:
            self.locks.clear_idle_locks()
            gc.collect()
        return removed

    def unload_idle(self) -> bool:
        """MemoryManager hook: release finished task handles, idle locks, and oversize buffers."""
        freed = False
        for aid in list(self._tasks.keys()):
            if self._tasks[aid].done():
                self._tasks.pop(aid, None)
                freed = True
        for rec in self._records.values():
            if rec.status != "running" and len(rec.summary) > 1500:
                rec.summary = rec.summary[:1500] + "\n... [trimmed to free RAM]"
                freed = True
            if len(rec.directives) > 5 and rec.status != "running":
                del rec.directives[:-5]
                freed = True
            if len(rec.activity_log) > 20 and rec.status != "running":
                del rec.activity_log[:-20]
                freed = True
        if self.locks.clear_idle_locks():
            freed = True
        return freed


__all__ = [
    "AgentStatus",
    "MAX_TEAM_AGENTS",
    "ManagedAgentRecord",
    "WorkspaceAgentOrchestrator",
    "WorkspaceLockTable",
]
