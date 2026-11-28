"""Staging buffer for customization mode: unified diffs, security audits, and atomic apply."""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from em_harness.security.policy import SecurityPolicy
from em_harness.versioning.git_store import DulwichConfigStore

ChangeAction = Literal["create", "modify", "delete"]


@dataclass(slots=True)
class StagedChange:
    mode_name: str
    relative_path: str
    target_path: Path
    action: ChangeAction
    old_content: str
    new_content: str
    unified_diff: str


@dataclass(slots=True)
class StagingReview:
    changes: list[StagedChange] = field(default_factory=list)
    mcp_warnings: list[str] = field(default_factory=list)
    requested_capabilities: dict[str, list[str]] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return len(self.changes) == 0


class StagingBuffer:
    """In-memory staging area ensuring customization mode never writes directly to disk."""

    def __init__(self, policy: SecurityPolicy) -> None:
        self._policy = policy
        self._pending: dict[Path, StagedChange] = {}

    def stage_write(self, mode_name: str, relative_path: str, new_content: str) -> StagedChange:
        target = self._policy.assert_customization_target_allowed(mode_name, relative_path)
        old_content = target.read_text(encoding="utf-8") if target.exists() else ""
        action: ChangeAction = "modify" if target.exists() else "create"
        display_name = f"modes/{mode_name}/{relative_path}"
        diff_lines = list(
            difflib.unified_diff(
                old_content.splitlines(keepends=True),
                new_content.splitlines(keepends=True),
                fromfile=f"a/{display_name}",
                tofile=f"b/{display_name}",
                lineterm="",
            )
        )
        change = StagedChange(
            mode_name=mode_name,
            relative_path=relative_path,
            target_path=target,
            action=action,
            old_content=old_content,
            new_content=new_content,
            unified_diff="\n".join(line.rstrip("\n") for line in diff_lines),
        )
        self._pending[target] = change
        return change

    def stage_delete(self, mode_name: str, relative_path: str) -> StagedChange:
        target = self._policy.assert_customization_target_allowed(mode_name, relative_path)
        if not target.exists():
            raise FileNotFoundError(f"Cannot stage delete; file does not exist: modes/{mode_name}/{relative_path}")
        old_content = target.read_text(encoding="utf-8")
        display_name = f"modes/{mode_name}/{relative_path}"
        diff_lines = list(
            difflib.unified_diff(
                old_content.splitlines(keepends=True),
                [],
                fromfile=f"a/{display_name}",
                tofile="/dev/null",
                lineterm="",
            )
        )
        change = StagedChange(
            mode_name=mode_name,
            relative_path=relative_path,
            target_path=target,
            action="delete",
            old_content=old_content,
            new_content="",
            unified_diff="\n".join(line.rstrip("\n") for line in diff_lines),
        )
        self._pending[target] = change
        return change

    def list_staged(self) -> list[dict[str, str]]:
        return [
            {
                "mode_name": c.mode_name,
                "relative_path": c.relative_path,
                "action": c.action,
            }
            for c in self._pending.values()
        ]

    def clear(self) -> None:
        self._pending.clear()

    def build_review(self) -> StagingReview:
        changes = list(self._pending.values())
        mcp_warnings: list[str] = []
        requested_capabilities: dict[str, list[str]] = {}

        for change in changes:
            if change.action == "delete":
                continue
            if change.relative_path == "mcpservers.json":
                mcp_warnings.extend(self._audit_mcp_change(change))
            elif change.relative_path == "mode.json":
                caps = self._extract_mode_capabilities(change.new_content)
                if caps:
                    requested_capabilities[f"{change.mode_name}/mode.json"] = caps
            elif change.relative_path.startswith("tools/") and change.relative_path.endswith(".json"):
                caps = self._extract_tool_capabilities(change.new_content)
                if caps:
                    requested_capabilities[f"{change.mode_name}/{change.relative_path}"] = caps

        return StagingReview(
            changes=changes,
            mcp_warnings=mcp_warnings,
            requested_capabilities=requested_capabilities,
        )

    def apply_approved(self, git_store: DulwichConfigStore, summary: str | None = None) -> str:
        """Apply all staged changes after explicit HITL approval and create a Dulwich commit."""
        if not self._pending:
            raise ValueError("No staged changes to apply.")

        applied_paths: list[str] = []
        for change in self._pending.values():
            # Re-verify immutability policy right before disk write/delete
            self._policy.assert_customization_target_allowed(change.mode_name, change.relative_path)
            if change.action == "delete":
                change.target_path.unlink(missing_ok=True)
            else:
                change.target_path.parent.mkdir(parents=True, exist_ok=True)
                change.target_path.write_text(change.new_content, encoding="utf-8")
            applied_paths.append(f"modes/{change.mode_name}/{change.relative_path}")

        commit_message = summary or f"customization: approved {len(applied_paths)} file(s): {', '.join(applied_paths)}"
        sha = git_store.commit_all(commit_message)
        self._pending.clear()
        return sha

    @staticmethod
    def _audit_mcp_change(change: StagedChange) -> list[str]:
        warnings: list[str] = []
        try:
            old_data = json.loads(change.old_content) if change.old_content.strip() else {}
        except json.JSONDecodeError:
            old_data = {}
        try:
            new_data = json.loads(change.new_content)
        except json.JSONDecodeError:
            return [f"WARNING: Invalid JSON in {change.mode_name}/mcpservers.json"]

        old_servers = old_data.get("mcpServers", {}) if isinstance(old_data, dict) else {}
        new_servers = new_data.get("mcpServers", {}) if isinstance(new_data, dict) else {}

        for name, cfg in new_servers.items():
            if not isinstance(cfg, dict):
                continue
            prev = old_servers.get(name)
            if prev != cfg:
                if "command" in cfg:
                    cmd = cfg.get("command")
                    args = cfg.get("args", [])
                    warnings.append(
                        f"MCP server '{name}' spawns command: {cmd!r} args={args!r} (shell=False enforced)"
                    )
                if "url" in cfg:
                    warnings.append(f"MCP server '{name}' connects to network URL: {cfg.get('url')!r}")
                env_map = cfg.get("env") or {}
                for env_key, env_val in env_map.items():
                    val_str = str(env_val)
                    if val_str and not val_str.startswith("${secret:") and "KEY" in env_key.upper():
                        warnings.append(
                            f"SECURITY ALERT: MCP server '{name}' env {env_key!r} should use ${{secret:...}} instead of a raw value."
                        )
        return warnings

    @staticmethod
    def _extract_mode_capabilities(raw_json: str) -> list[str]:
        try:
            data = json.loads(raw_json)
            caps = data.get("allowed_capabilities", [])
            return [str(c) for c in caps] if isinstance(caps, list) else []
        except json.JSONDecodeError:
            return []

    @staticmethod
    def _extract_tool_capabilities(raw_json: str) -> list[str]:
        try:
            data = json.loads(raw_json)
            caps = data.get("capabilities", [])
            return [str(c) for c in caps] if isinstance(caps, list) else []
        except json.JSONDecodeError:
            return []
