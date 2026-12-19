"""Deterministic lifecycle hooks engine (Claude Code & OpenCode inspired).

Loads optional hook definitions from:
  1. `~/.em-harness/hooks.json` (user-level hooks)
  2. `${workspace}/.em-harness/hooks.json` (project-level hooks)

Supported lifecycle events:
  - `PreToolUse`       (can block tool execution via exit code 2 or JSON `{"decision": "block"}`)
  - `PostToolUse`      (observes tool results, can append deterministic context)
  - `UserPromptSubmit` (can block or annotate user prompts before the LLM runs)
  - `Stop`             (runs when an agent turn is about to finish; can request continuation)
  - `PreCompact`       (runs before context compaction)

All command hooks run with `shell=False` (argv list), bounded timeout, and secret redaction.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import shlex
import subprocess
from typing import Any, Literal

from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

HookEventName = Literal[
    "PreToolUse",
    "PostToolUse",
    "UserPromptSubmit",
    "Stop",
    "PreCompact",
]

VALID_HOOK_EVENTS: frozenset[str] = frozenset(
    {"PreToolUse", "PostToolUse", "UserPromptSubmit", "Stop", "PreCompact"}
)

DEFAULT_HOOK_TIMEOUT_SECONDS = 10.0
MAX_HOOK_OUTPUT_CHARS = 4_096


@dataclass(slots=True)
class HookSpec:
    event: HookEventName
    command: list[str]
    matcher: str = ""  # Optional regex matched against tool_name (for PreToolUse/PostToolUse)
    timeout_seconds: float = DEFAULT_HOOK_TIMEOUT_SECONDS
    source: str = ""
    enabled: bool = True


@dataclass(slots=True)
class HookDecision:
    blocked: bool = False
    reason: str = ""
    additional_context: list[str] = field(default_factory=list)
    executed_count: int = 0
    errors: list[str] = field(default_factory=list)


def _parse_hooks_file(path: Path, *, source_label: str) -> list[HookSpec]:
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, dict):
        return []
    hooks_root = raw.get("hooks", raw)
    if not isinstance(hooks_root, dict):
        return []

    specs: list[HookSpec] = []
    for event_name, entries in hooks_root.items():
        if event_name not in VALID_HOOK_EVENTS or not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if entry.get("enabled") is False:
                continue
            matcher = str(entry.get("matcher") or "").strip()
            timeout = float(entry.get("timeout_seconds") or DEFAULT_HOOK_TIMEOUT_SECONDS)
            timeout = max(0.5, min(timeout, 60.0))
            raw_cmd = entry.get("command")
            cmd_argv: list[str] = []
            if isinstance(raw_cmd, list):
                cmd_argv = [str(x) for x in raw_cmd if str(x)]
            elif isinstance(raw_cmd, str) and raw_cmd.strip():
                try:
                    cmd_argv = shlex.split(raw_cmd.strip())
                except ValueError:
                    continue
            if not cmd_argv:
                continue
            specs.append(
                HookSpec(
                    event=event_name,  # type: ignore[arg-type]
                    command=cmd_argv,
                    matcher=matcher,
                    timeout_seconds=timeout,
                    source=source_label,
                )
            )
    return specs


class HookManager:
    """Loads and executes deterministic lifecycle hooks safely."""

    def __init__(
        self,
        *,
        harness_home: Path,
        workspace: Path,
        vault: SecretVault | None = None,
    ) -> None:
        self.harness_home = harness_home.expanduser().resolve()
        self.workspace = workspace.expanduser().resolve()
        self.vault = vault
        self._extra_hooks: list[HookSpec] = []

    def set_workspace(self, workspace: Path) -> None:
        self.workspace = workspace.expanduser().resolve()

    def register_hook(self, spec: HookSpec) -> None:
        self._extra_hooks.append(spec)

    def clear_registered_hooks(self) -> None:
        self._extra_hooks.clear()

    def load_hooks(self, event: HookEventName | None = None) -> list[HookSpec]:
        specs: list[HookSpec] = []
        specs.extend(_parse_hooks_file(self.harness_home / "hooks.json", source_label="user"))
        specs.extend(
            _parse_hooks_file(self.workspace / ".em-harness" / "hooks.json", source_label="workspace")
        )
        specs.extend(h for h in self._extra_hooks if h.enabled)
        if event is not None:
            return [h for h in specs if h.event == event]
        return specs

    def _sanitize(self, text: str) -> str:
        out = self.vault.redact(text) if self.vault is not None else text
        return sanitize_terminal_text(out)[:MAX_HOOK_OUTPUT_CHARS]

    def run_event_sync(
        self,
        event: HookEventName,
        payload: dict[str, Any],
        *,
        match_target: str = "",
    ) -> HookDecision:
        """Execute all matching hooks for *event* synchronously with JSON stdin."""
        decision = HookDecision()
        hooks = self.load_hooks(event)
        if not hooks:
            return decision

        stdin_json = json.dumps({"event": event, **payload}, ensure_ascii=False)
        for hook in hooks:
            if hook.matcher and match_target:
                try:
                    if not re.search(hook.matcher, match_target):
                        continue
                except re.error:
                    if hook.matcher != match_target:
                        continue
            elif hook.matcher and not match_target:
                continue

            decision.executed_count += 1
            try:
                proc = subprocess.run(
                    hook.command,
                    input=stdin_json,
                    cwd=str(self.workspace),
                    capture_output=True,
                    text=True,
                    timeout=hook.timeout_seconds,
                    shell=False,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                decision.errors.append(f"Hook {hook.command[0]} timed out after {hook.timeout_seconds}s")
                continue
            except OSError as exc:
                decision.errors.append(f"Hook {hook.command[0]} failed to launch: {self._sanitize(str(exc))}")
                continue

            stdout = self._sanitize(proc.stdout.strip())
            stderr = self._sanitize(proc.stderr.strip())

            # Exit code 2 is the canonical Claude Code deterministic block signal
            if proc.returncode == 2:
                decision.blocked = True
                decision.reason = stderr or stdout or f"Blocked by {event} hook ({hook.command[0]})."
                return decision

            if stdout:
                try:
                    parsed = json.loads(stdout)
                    if isinstance(parsed, dict):
                        verdict = str(parsed.get("decision") or "").strip().lower()
                        if verdict in {"block", "deny"}:
                            decision.blocked = True
                            decision.reason = self._sanitize(
                                str(parsed.get("reason") or f"Blocked by {event} hook.")
                            )
                            return decision
                        extra = parsed.get("additional_context") or parsed.get("context")
                        if isinstance(extra, str) and extra.strip():
                            decision.additional_context.append(self._sanitize(extra.strip()))
                        continue
                except json.JSONDecodeError:
                    pass
                if proc.returncode == 0:
                    decision.additional_context.append(stdout)

            if proc.returncode not in (0, 2):
                decision.errors.append(
                    f"Hook {hook.command[0]} exited {proc.returncode}: {stderr or stdout}"
                )

        return decision

    async def run_event(
        self,
        event: HookEventName,
        payload: dict[str, Any],
        *,
        match_target: str = "",
    ) -> HookDecision:
        return await asyncio.to_thread(
            self.run_event_sync,
            event,
            payload,
            match_target=match_target,
        )
