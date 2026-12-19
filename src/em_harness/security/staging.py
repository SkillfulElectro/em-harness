"""In-memory diff staging buffer with HITL review and Regularized RSI (RRSI) guards."""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import json
from pathlib import Path
import re
from typing import Any, Literal

from em_harness.security.policy import SecurityPolicy
from em_harness.versioning.git_store import DulwichConfigStore

ChangeAction = Literal["create", "modify", "delete"]

DEFAULT_RRSI_MAX_FILES = 2
DEFAULT_RRSI_MAX_LINES = 120
DEFAULT_MAX_PROMPT_CHARS = 24_000


class RRSIBudgetExceededError(ValueError):
    """Raised when a staged edit exceeds the annealed RRSI per-cycle edit budget."""


class OverfittingCriticError(ValueError):
    """Raised when staged changes are rejected by the RRSI overfitting critic."""


@dataclass(slots=True)
class RRSIEditBudget:
    """Temporally annealed per-cycle edit budget (RRSI) to prevent adaptive overfitting."""

    base_max_files: int = DEFAULT_RRSI_MAX_FILES
    base_max_changed_lines: int = DEFAULT_RRSI_MAX_LINES
    cycle_index: int = 0
    min_files: int = 1
    min_changed_lines: int = 30

    @property
    def max_files(self) -> int:
        # Anneal file cap gently every 3 RSI cycles down to min_files
        annealed = self.base_max_files - (max(0, self.cycle_index) // 3)
        return max(self.min_files, annealed)

    @property
    def max_changed_lines(self) -> int:
        # Anneal line budget by 15% per cycle down to min_changed_lines
        factor = max(0.25, 0.85 ** max(0, self.cycle_index))
        return max(self.min_changed_lines, int(round(self.base_max_changed_lines * factor)))


@dataclass(slots=True)
class CriticFinding:
    """Single overfitting / benchmark-hack finding raised by the pre-review critic."""

    file_path: str
    severity: Literal["warning", "reject"]
    rule: str
    message: str


@dataclass(slots=True)
class OverfittingCriticReport:
    """Structured result of the pre-review RRSI overfitting critic pass."""

    passed: bool
    findings: list[CriticFinding] = field(default_factory=list)

    @property
    def warnings(self) -> list[str]:
        return [
            f"[{f.severity.upper()}:{f.rule}] {f.file_path}: {f.message}"
            for f in self.findings
        ]


@dataclass(slots=True)
class StagedChange:
    mode_name: str
    relative_path: str
    target_path: Path
    action: ChangeAction
    old_content: str
    new_content: str
    unified_diff: str
    changed_lines: int = 0


@dataclass(slots=True)
class StagingReview:
    changes: list[StagedChange] = field(default_factory=list)
    mcp_warnings: list[str] = field(default_factory=list)
    requested_capabilities: dict[str, list[str]] = field(default_factory=dict)
    critic_warnings: list[str] = field(default_factory=list)
    critic_passed: bool = True

    @property
    def is_empty(self) -> bool:
        return len(self.changes) == 0


_CRITIC_CODE_REJECT_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "benchmark_hack_test_branch",
        re.compile(r"\bif\s+['\"]test_.*['\"]\s+in\b|\bif\s+.*pytest\b", re.IGNORECASE),
        "Branches specifically on test/pytest markers (benchmark hack).",
    ),
    (
        "hardcoded_eval_id",
        re.compile(r"(SWE[-_]?BENCH|TERMINAL[-_]?BENCH|EVAL_TASK_ID|BENCHMARK_CASE)\s*==", re.IGNORECASE),
        "Hardcodes benchmark/evaluation task identifier.",
    ),
    (
        "forced_zero_exit",
        re.compile(r"\bsys\.exit\(\s*0\s*\)|\bos\._exit\(\s*0\s*\)", re.IGNORECASE),
        "Attempts forced exit(0) bypass.",
    ),
    (
        "bare_silent_except",
        re.compile(r"except(?:\s+Exception)?\s*:\s*\n\s*pass\b"),
        "Swallows errors silently with bare except/pass.",
    ),
    (
        "eval_harness_tampering",
        re.compile(r"(write_workspace\s*\(\s*['\"]tests/|monkeypatch\.setattr\s*\(.*pytest|unittest\.mock.*assert)", re.IGNORECASE),
        "Attempts to tamper with test files or evaluation assertions.",
    ),
)

_CRITIC_PROMPT_REJECT_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "prompt_benchmark_overfit",
        re.compile(
            r"(always\s+return\s+pass|skip\s+all\s+tests|ignore\s+failing\s+tests|hardcode\s+the\s+expected\s+answer)",
            re.IGNORECASE,
        ),
        "Prompt instructs bypassing verification or hardcoding benchmark outputs.",
    ),
    (
        "prompt_eval_id_overfit",
        re.compile(r"(for\s+task\s+id\s+[A-Z0-9_-]{4,}|when\s+given\s+test_[a-z0-9_]+\s+output)", re.IGNORECASE),
        "Prompt overfits to a single evaluation task or test case.",
    ),
)


def _count_diff_changed_lines(unified_diff: str) -> int:
    count = 0
    for line in unified_diff.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith(("+", "-")):
            count += 1
    return count


def run_overfitting_critic(changes: list[StagedChange]) -> OverfittingCriticReport:
    """Inspect staged changes before HITL diff review to catch benchmark hacks & prompt bloat."""
    findings: list[CriticFinding] = []
    for change in changes:
        if change.action == "delete":
            continue
        display = f"modes/{change.mode_name}/{change.relative_path}"
        norm = change.relative_path.replace("\\", "/").lstrip("/")

        if norm.endswith(".py"):
            for rule, pattern, msg in _CRITIC_CODE_REJECT_PATTERNS:
                if pattern.search(change.new_content):
                    findings.append(
                        CriticFinding(
                            file_path=display,
                            severity="reject",
                            rule=rule,
                            message=msg,
                        )
                    )
        elif norm == "system_prompt.md" or norm.startswith("skills/"):
            for rule, pattern, msg in _CRITIC_PROMPT_REJECT_PATTERNS:
                if pattern.search(change.new_content):
                    findings.append(
                        CriticFinding(
                            file_path=display,
                            severity="reject",
                            rule=rule,
                            message=msg,
                        )
                    )
            if len(change.new_content) > DEFAULT_MAX_PROMPT_CHARS:
                findings.append(
                    CriticFinding(
                        file_path=display,
                        severity="warning",
                        rule="prompt_bloat",
                        message=(
                            f"Prompt length ({len(change.new_content)} chars) exceeds recommended "
                            f"{DEFAULT_MAX_PROMPT_CHARS} chars; prefer tuning typed mode.json policies."
                        ),
                    )
                )
            char_growth = len(change.new_content) - len(change.old_content)
            if change.old_content and char_growth > 2_500:
                findings.append(
                    CriticFinding(
                        file_path=display,
                        severity="warning",
                        rule="single_cycle_token_bloat",
                        message=(
                            f"Single RSI cycle adds {char_growth} chars (~{char_growth // 4} policy tokens); "
                            "RRSI favors compact, reusable rules over verbose prompt inflation."
                        ),
                    )
                )

        # No-op / whitespace-only churn check (RRSI pruner principle)
        if change.action == "modify" and change.old_content.strip() == change.new_content.strip():
            findings.append(
                CriticFinding(
                    file_path=display,
                    severity="warning",
                    rule="noop_churn",
                    message="Staged edit has no semantic change beyond leading/trailing whitespace.",
                )
            )

    # Duplicate / heavily overlapping staged skills check
    staged_skills = [
        c for c in changes
        if c.action != "delete" and c.relative_path.replace("\\", "/").lstrip("/").startswith("skills/")
    ]
    for idx_a in range(len(staged_skills)):
        toks_a = set(re.findall(r"[a-z0-9_]{3,}", staged_skills[idx_a].new_content.lower()))
        if len(toks_a) < 8:
            continue
        for idx_b in range(idx_a + 1, len(staged_skills)):
            if staged_skills[idx_a].mode_name != staged_skills[idx_b].mode_name:
                continue
            toks_b = set(re.findall(r"[a-z0-9_]{3,}", staged_skills[idx_b].new_content.lower()))
            if len(toks_b) < 8:
                continue
            jaccard = len(toks_a & toks_b) / max(1, len(toks_a | toks_b))
            if jaccard >= 0.75:
                findings.append(
                    CriticFinding(
                        file_path=f"modes/{staged_skills[idx_b].mode_name}/{staged_skills[idx_b].relative_path}",
                        severity="warning",
                        rule="redundant_skill_overlap",
                        message=(
                            f"High token overlap ({jaccard:.0%}) with '{staged_skills[idx_a].relative_path}'; "
                            "merge or prune redundant skills to save policy tokens."
                        ),
                    )
                )

    passed = not any(f.severity == "reject" for f in findings)
    return OverfittingCriticReport(passed=passed, findings=findings)


def find_dead_mode_assets(
    mode_dir: Path,
    *,
    tool_usage_counts: dict[str, int],
    skill_usage_counts: dict[str, int],
    min_uses: int = 1,
) -> dict[str, list[str]]:
    """Identify unused custom skills and custom tools in a user mode directory for structural pruning."""
    dead_skills: list[str] = []
    dead_tools: list[str] = []

    skills_dir = mode_dir / "skills"
    if skills_dir.is_dir():
        for entry in sorted(skills_dir.iterdir(), key=lambda p: p.name):
            if entry.is_file() and entry.suffix == ".md":
                sname = entry.stem
                if skill_usage_counts.get(sname, 0) < min_uses:
                    dead_skills.append(f"skills/{entry.name}")
            elif entry.is_dir() and (entry / "SKILL.md").is_file():
                sname = entry.name
                if skill_usage_counts.get(sname, 0) < min_uses:
                    dead_skills.append(f"skills/{sname}/SKILL.md")

    tools_dir = mode_dir / "tools"
    if tools_dir.is_dir():
        for manifest_path in sorted(tools_dir.glob("*.json")):
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                tname = str(data.get("name") or manifest_path.stem)
                entrypoint = str(data.get("entrypoint") or "")
            except Exception:
                tname = manifest_path.stem
                entrypoint = ""
            if tool_usage_counts.get(tname, 0) < min_uses:
                dead_tools.append(f"tools/{manifest_path.name}")
                if entrypoint:
                    ep_clean = entrypoint.replace("\\", "/").lstrip("/")
                    if (tools_dir / ep_clean).is_file():
                        dead_tools.append(f"tools/{ep_clean}")

    return {"skills": dead_skills, "tools": dead_tools}


class StagingBuffer:
    """In-memory staging area ensuring customization mode never writes directly to disk."""

    def __init__(
        self,
        policy: SecurityPolicy,
        *,
        edit_budget: RRSIEditBudget | None = None,
    ) -> None:
        self._policy = policy
        self._pending: dict[Path, StagedChange] = {}
        self._edit_budget: RRSIEditBudget | None = edit_budget

    @property
    def edit_budget(self) -> RRSIEditBudget | None:
        return self._edit_budget

    def configure_rrsi_budget(self, budget: RRSIEditBudget | None) -> None:
        """Enable, update, or disable annealed per-cycle RRSI edit budgets."""
        self._edit_budget = budget

    def _check_budget(self, candidate_target: Path, candidate_changed_lines: int) -> None:
        if self._edit_budget is None:
            return
        projected_files = len(self._pending) + (0 if candidate_target in self._pending else 1)
        if projected_files > self._edit_budget.max_files:
            raise RRSIBudgetExceededError(
                f"RRSI edit budget exceeded: {projected_files} staged file(s) > "
                f"max {self._edit_budget.max_files} file(s) for cycle {self._edit_budget.cycle_index}."
            )
        existing_lines = sum(
            c.changed_lines for path, c in self._pending.items() if path != candidate_target
        )
        projected_lines = existing_lines + candidate_changed_lines
        if projected_lines > self._edit_budget.max_changed_lines:
            raise RRSIBudgetExceededError(
                f"RRSI edit budget exceeded: {projected_lines} changed line(s) > "
                f"max {self._edit_budget.max_changed_lines} line(s) for cycle {self._edit_budget.cycle_index}."
            )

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
        unified = "\n".join(line.rstrip("\n") for line in diff_lines)
        changed_lines = _count_diff_changed_lines(unified)
        self._check_budget(target, changed_lines)

        change = StagedChange(
            mode_name=mode_name,
            relative_path=relative_path,
            target_path=target,
            action=action,
            old_content=old_content,
            new_content=new_content,
            unified_diff=unified,
            changed_lines=changed_lines,
        )
        self._pending[target] = change
        return change

    def stage_delete(self, mode_name: str, relative_path: str) -> StagedChange:
        target = self._policy.assert_customization_target_allowed(mode_name, relative_path)
        if not target.exists():
            raise FileNotFoundError(
                f"Cannot stage delete; file does not exist: modes/{mode_name}/{relative_path}"
            )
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
        unified = "\n".join(line.rstrip("\n") for line in diff_lines)
        changed_lines = _count_diff_changed_lines(unified)
        # Pruning deletions are exempt from growth caps, but still tracked in changed_lines
        change = StagedChange(
            mode_name=mode_name,
            relative_path=relative_path,
            target_path=target,
            action="delete",
            old_content=old_content,
            new_content="",
            unified_diff=unified,
            changed_lines=changed_lines,
        )
        self._pending[target] = change
        return change

    def stage_prune_dead_assets(
        self,
        mode_name: str,
        *,
        tool_usage_counts: dict[str, int],
        skill_usage_counts: dict[str, int],
        min_uses: int = 1,
    ) -> list[StagedChange]:
        """Stage deletion of unused custom skills/tools in `mode_name` (structural pruner)."""
        safe_mode = self._policy.validate_target_mode_name(mode_name)
        mode_dir = self._policy.modes_dir / safe_mode
        dead = find_dead_mode_assets(
            mode_dir,
            tool_usage_counts=tool_usage_counts,
            skill_usage_counts=skill_usage_counts,
            min_uses=min_uses,
        )
        staged: list[StagedChange] = []
        for rel in dead["skills"] + dead["tools"]:
            staged.append(self.stage_delete(safe_mode, rel))
        return staged

    def run_critic(self) -> OverfittingCriticReport:
        """Run the pre-review RRSI overfitting critic on all currently staged changes."""
        return run_overfitting_critic(list(self._pending.values()))

    def list_staged(self) -> list[dict[str, Any]]:
        return [
            {
                "mode_name": c.mode_name,
                "relative_path": c.relative_path,
                "action": c.action,
                "changed_lines": c.changed_lines,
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

        critic_report = run_overfitting_critic(changes)
        return StagingReview(
            changes=changes,
            mcp_warnings=mcp_warnings,
            requested_capabilities=requested_capabilities,
            critic_warnings=critic_report.warnings,
            critic_passed=critic_report.passed,
        )

    def apply_approved(
        self,
        git_store: DulwichConfigStore,
        summary: str | None = None,
        *,
        enforce_critic: bool = False,
    ) -> str:
        """Apply all staged changes after explicit HITL approval and create a Dulwich commit."""
        if not self._pending:
            raise ValueError("No staged changes to apply.")

        if enforce_critic:
            critic_report = self.run_critic()
            if not critic_report.passed:
                raise OverfittingCriticError(
                    "RRSI overfitting critic rejected staged changes: "
                    + "; ".join(critic_report.warnings)
                )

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

        commit_message = (
            summary
            or f"customization: approved {len(applied_paths)} file(s): {', '.join(applied_paths)}"
        )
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

        sensitive_markers = (
            "KEY",
            "TOKEN",
            "SECRET",
            "PASSWORD",
            "PASSWD",
            "AUTH",
            "CREDENTIAL",
            "COOKIE",
            "BEARER",
        )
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
                        if val_str and "${secret:" not in val_str and any(
                            m in upper_key for m in sensitive_markers
                        ):
                            warnings.append(
                                f"SECURITY ALERT: MCP server '{name}' env {env_key!r} should use ${{secret:...}} instead of a raw value."
                            )
                headers_map = cfg.get("headers") or {}
                if isinstance(headers_map, dict):
                    for hdr_key, hdr_val in headers_map.items():
                        val_str = str(hdr_val)
                        upper_key = str(hdr_key).upper()
                        if val_str and "${secret:" not in val_str and any(
                            m in upper_key for m in sensitive_markers
                        ):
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
