"""Validation Gates (VG) and automatic bundled-dulwich rollback for ModularRSI.

Evaluates a mode's schemas, 5-module sub-configs, prompt/tool/skill contracts,
and optional deterministic workspace verification command. On regression,
automatically rolls back `~/.em-harness` via `DulwichConfigStore.rollback(previous_sha)`
and releases all temporary objects with `gc.collect()`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
import subprocess
from typing import Callable

from em_harness.modes.models import MCPServerConfig, ModeMetadata, ToolManifest
from em_harness.security.policy import IMMUTABLE_MODES
from em_harness.security.staging import OverfittingCriticError, StagingBuffer
from em_harness.versioning.git_store import DulwichConfigStore

_DISALLOWED_SANDBOX_IMPORTS = frozenset({"os", "sys", "subprocess", "socket", "ctypes", "shutil"})


@dataclass(slots=True)
class EvalCheckResult:
    name: str
    passed: bool
    detail: str


@dataclass(slots=True)
class EvalGateReport:
    mode_name: str
    passed: bool
    checks: list[EvalCheckResult] = field(default_factory=list)
    rolled_back: bool = False
    commit_sha: str = ""
    rollback_sha: str = ""

    @property
    def failed_checks(self) -> list[EvalCheckResult]:
        return [c for c in self.checks if not c.passed]

    def summary_text(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [f"[eval] mode={self.mode_name} status={status} ({len(self.checks)} checks)"]
        for c in self.checks:
            mark = "OK" if c.passed else "FAIL"
            lines.append(f"  [{mark}] {c.name}: {c.detail}")
        if self.rolled_back:
            lines.append(f"  [ROLLBACK] Auto-rolled back via dulwich -> {self.rollback_sha[:8]}")
        return "\n".join(lines)


class EvalGate:
    """Deterministic Validation Gate for verifying mode changes before/after commit."""

    def __init__(self, *, harness_home: Path, workspace: Path) -> None:
        self.harness_home = harness_home.expanduser().resolve()
        self.workspace = workspace.expanduser().resolve()

    def evaluate_mode(
        self,
        mode_name: str,
        *,
        verification_command: str | None = None,
        custom_validator: Callable[[Path, ModeMetadata], tuple[bool, str]] | None = None,
    ) -> EvalGateReport:
        """Run structural, security, and optional workspace verification checks on `mode_name`."""
        cleaned = mode_name.strip().lower()
        checks: list[EvalCheckResult] = []
        mode_meta: ModeMetadata | None = None

        try:
            if cleaned in IMMUTABLE_MODES:
                from em_harness.modes.builtin import (
                    AGENT_MODE,
                    BASE_MODE,
                    CUSTOMIZATION_MODE,
                    DOCUMENTS_MODE,
                    EXPLORER_MODE,
                )

                builtin_map = {
                    "base": BASE_MODE,
                    "agent": AGENT_MODE,
                    "customization": CUSTOMIZATION_MODE,
                    "documents": DOCUMENTS_MODE,
                    "explorer": EXPLORER_MODE,
                }
                bundle = builtin_map[cleaned]
                mode_meta = bundle.metadata
                checks.append(
                    EvalCheckResult(
                        name="builtin_mode_integrity",
                        passed=bool(bundle.system_prompt.strip()),
                        detail=f"Built-in immutable mode '{cleaned}' loaded cleanly.",
                    )
                )
            else:
                mode_dir = self.harness_home / "modes" / cleaned
                if not mode_dir.is_dir():
                    checks.append(
                        EvalCheckResult(
                            name="mode_directory_exists",
                            passed=False,
                            detail=f"Mode directory does not exist: {mode_dir}",
                        )
                    )
                    return EvalGateReport(mode_name=cleaned, passed=False, checks=checks)

                # 1. Validate mode.json + 5-module pydantic sub-configs
                meta_path = mode_dir / "mode.json"
                if not meta_path.is_file():
                    checks.append(
                        EvalCheckResult(
                            name="mode_json_schema",
                            passed=False,
                            detail="Missing mode.json.",
                        )
                    )
                else:
                    try:
                        mode_meta = ModeMetadata.model_validate_json(
                            meta_path.read_text(encoding="utf-8")
                        )
                        checks.append(
                            EvalCheckResult(
                                name="mode_json_schema",
                                passed=True,
                                detail=(
                                    f"Valid ModeMetadata (loop_max_rounds={mode_meta.loop_policy.max_rounds}, "
                                    f"max_nesting_depth={mode_meta.max_nesting_depth})."
                                ),
                            )
                        )
                    except Exception as exc:
                        checks.append(
                            EvalCheckResult(
                                name="mode_json_schema",
                                passed=False,
                                detail=f"Invalid mode.json: {exc}",
                            )
                        )

                # 2. Validate system_prompt.md
                prompt_path = mode_dir / "system_prompt.md"
                if not prompt_path.is_file() or not prompt_path.read_text(encoding="utf-8").strip():
                    checks.append(
                        EvalCheckResult(
                            name="system_prompt_nonempty",
                            passed=False,
                            detail="system_prompt.md is missing or empty.",
                        )
                    )
                else:
                    plen = len(prompt_path.read_text(encoding="utf-8"))
                    checks.append(
                        EvalCheckResult(
                            name="system_prompt_nonempty",
                            passed=True,
                            detail=f"system_prompt.md present ({plen} chars).",
                        )
                    )

                # 3. Validate mcpservers.json (if present)
                mcp_path = mode_dir / "mcpservers.json"
                if mcp_path.is_file():
                    try:
                        parsed = json.loads(mcp_path.read_text(encoding="utf-8"))
                        if not isinstance(parsed, dict) or not isinstance(parsed.get("mcpServers"), dict):
                            raise ValueError("Missing top-level 'mcpServers' object.")
                        for cfg in parsed["mcpServers"].values():
                            MCPServerConfig.model_validate(cfg)
                        checks.append(
                            EvalCheckResult(
                                name="mcp_config_schema",
                                passed=True,
                                detail=f"Valid mcpservers.json ({len(parsed['mcpServers'])} server(s)).",
                            )
                        )
                    except Exception as exc:
                        checks.append(
                            EvalCheckResult(
                                name="mcp_config_schema",
                                passed=False,
                                detail=f"Invalid mcpservers.json: {exc}",
                            )
                        )

                # 4. Validate custom tools/*.json + tools/*.py AST safety
                tools_dir = mode_dir / "tools"
                if tools_dir.is_dir():
                    for manifest_file in sorted(tools_dir.glob("*.json")):
                        try:
                            manifest = ToolManifest.model_validate_json(
                                manifest_file.read_text(encoding="utf-8")
                            )
                            ep_path = (tools_dir / manifest.entrypoint).resolve()
                            ep_path.relative_to(tools_dir.resolve())
                            if not ep_path.is_file():
                                raise FileNotFoundError(f"Entrypoint missing: {manifest.entrypoint}")
                            tree = ast.parse(ep_path.read_text(encoding="utf-8"), filename=str(ep_path))
                            bad_imports: list[str] = []
                            for node in ast.walk(tree):
                                if isinstance(node, ast.Import):
                                    for alias in node.names:
                                        root = alias.name.split(".", 1)[0]
                                        if root in _DISALLOWED_SANDBOX_IMPORTS:
                                            bad_imports.append(root)
                                elif isinstance(node, ast.ImportFrom) and node.module:
                                    root = node.module.split(".", 1)[0]
                                    if root in _DISALLOWED_SANDBOX_IMPORTS:
                                        bad_imports.append(root)
                            if bad_imports:
                                raise ValueError(
                                    f"Disallowed sandbox import(s): {', '.join(sorted(set(bad_imports)))}"
                                )
                            checks.append(
                                EvalCheckResult(
                                    name=f"tool:{manifest.name}",
                                    passed=True,
                                    detail=f"Manifest & Python AST validated ({manifest.entrypoint}).",
                                )
                            )
                        except Exception as exc:
                            checks.append(
                                EvalCheckResult(
                                    name=f"tool:{manifest_file.stem}",
                                    passed=False,
                                    detail=str(exc),
                                )
                            )

                # 5. Validate skills/*.md non-empty
                skills_dir = mode_dir / "skills"
                if skills_dir.is_dir():
                    for skill_file in sorted(skills_dir.glob("*.md")):
                        ok = bool(skill_file.read_text(encoding="utf-8").strip())
                        checks.append(
                            EvalCheckResult(
                                name=f"skill:{skill_file.stem}",
                                passed=ok,
                                detail="Valid skill markdown." if ok else "Skill file is empty.",
                            )
                        )

            # 6. Optional custom deterministic validator callback
            if custom_validator is not None and mode_meta is not None:
                c_ok, c_detail = custom_validator(self.workspace, mode_meta)
                checks.append(
                    EvalCheckResult(
                        name="custom_validator",
                        passed=bool(c_ok),
                        detail=str(c_detail),
                    )
                )

            # 7. Optional deterministic workspace verification command
            cmd = verification_command
            if not cmd and mode_meta is not None and mode_meta.completion_gate.require_verification_command:
                cmd = mode_meta.completion_gate.verification_command.strip()
            if cmd:
                proc = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=str(self.workspace),
                    capture_output=True,
                    text=True,
                    timeout=60.0,
                    check=False,
                )
                ok = proc.returncode == 0
                detail = (
                    f"Command '{cmd}' exited 0."
                    if ok
                    else f"Command '{cmd}' failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()[:240]}"
                )
                checks.append(
                    EvalCheckResult(
                        name="workspace_verification_command",
                        passed=ok,
                        detail=detail,
                    )
                )

            overall = bool(checks) and all(c.passed for c in checks)
            return EvalGateReport(mode_name=cleaned, passed=overall, checks=checks)
        finally:
            gc.collect()

    def commit_with_validation_gate(
        self,
        *,
        staging: StagingBuffer,
        git_store: DulwichConfigStore,
        mode_name: str,
        summary: str | None = None,
        enforce_critic: bool = True,
        verification_command: str | None = None,
        custom_validator: Callable[[Path, ModeMetadata], tuple[bool, str]] | None = None,
    ) -> EvalGateReport:
        """Apply staged changes, validate them inside the active workspace, and auto-rollback via dulwich on failure."""
        previous_sha = git_store.head_sha()
        if enforce_critic:
            critic = staging.run_critic()
            if not critic.passed:
                raise OverfittingCriticError(
                    "Validation gate blocked by RRSI overfitting critic: "
                    + "; ".join(critic.warnings)
                )

        commit_sha = staging.apply_approved(
            git_store, summary=summary, enforce_critic=enforce_critic
        )
        report = self.evaluate_mode(
            mode_name,
            verification_command=verification_command,
            custom_validator=custom_validator,
        )
        report.commit_sha = commit_sha

        if not report.passed and previous_sha:
            rollback_sha = git_store.rollback(previous_sha)
            report.rolled_back = True
            report.rollback_sha = rollback_sha
        gc.collect()
        return report
