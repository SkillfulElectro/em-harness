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
            norm_rel = "/".join(
                p for p in change.relative_path.replace("\\", "/").lstrip("/").split("/") if p
            )
            if norm_rel == "mcpservers.json":
                mcp_warnings.extend(self._audit_mcp_change(change))
            elif norm_rel == "mode.json":
                caps = self._extract_mode_capabilities(change.new_content)
                if caps:
                    requested_capabilities[f"{change.mode_name}/mode.json"] = caps
            elif norm_rel.startswith("tools/") and norm_rel.endswith(".json"):
                caps = self._extract_tool_capabilities(change.new_content)
                if caps:
                    requested_capabilities[f"{change.mode_name}/{norm_rel}"] = caps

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
            # Re-verify immutability policy right before disk write/delete and use verified target
            verified_target = self._policy.assert_customization_target_allowed(
                change.mode_name, change.relative_path
            )
            if change.action == "delete":
                verified_target.unlink(missing_ok=True)
            else:
                verified_target.parent.mkdir(parents=True, exist_ok=True)
                verified_target.write_text(change.new_content, encoding="utf-8")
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
        if not isinstance(old_servers, dict):
            old_servers = {}
        new_servers = new_data.get("mcpServers", {}) if isinstance(new_data, dict) else None
        if not isinstance(new_servers, dict):
            return [f"WARNING: Invalid 'mcpServers' object in {change.mode_name}/mcpservers.json"]

        sensitive_markers = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "AUTH", "CREDENTIAL", "COOKIE", "BEARER")
        for name, cfg in new_servers.items():
            if not isinstance(cfg, dict):
                warnings.append(f"WARNING: MCP server '{name}' has non-object configuration.")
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
                if isinstance(env_map, dict):
                    for env_key, env_val in env_map.items():
                        val_str = str(env_val)
                        upper_key = str(env_key).upper()
                        if val_str and "${secret:" not in val_str and any(m in upper_key for m in sensitive_markers):
                            warnings.append(
                                f"SECURITY ALERT: MCP server '{name}' env {env_key!r} should use ${{secret:...}} instead of a raw value."
                            )
                headers_map = cfg.get("headers") or {}
                if isinstance(headers_map, dict):
                    for hdr_key, hdr_val in headers_map.items():
                        val_str = str(hdr_val)
                        upper_key = str(hdr_key).upper()
                        if val_str and "${secret:" not in val_str and any(m in upper_key for m in sensitive_markers):
                            warnings.append(
                                f"SECURITY ALERT: MCP server '{name}' header {hdr_key!r} should use ${{secret:...}} instead of a raw value."
                            )
        return warnings

    @staticmethod
    def _extract_mode_capabilities(raw_json: str) -> list[str]:
        try:
            data = json.loads(raw_json)
            if not isinstance(data, dict):
                return []
            caps: list[str] = []
            raw_caps = data.get("allowed_capabilities", [])
            if isinstance(raw_caps, list):
                caps.extend(str(c) for c in raw_caps)
            raw_builtins = data.get("enabled_builtin_tools", [])
            if isinstance(raw_builtins, list):
                for tool_name in raw_builtins:
                    caps.append(f"builtin:{tool_name}")
            return list(dict.fromkeys(caps))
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
