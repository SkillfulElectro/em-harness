"""Archive-guided Regularized Recursive Self-Improvement (RRSI) engine.

Implements key mechanisms from RRSI (Regularized Recursive Self-Improvement of
Agent Harnesses) and ModularRSI:
  1. Persistent JSONL Evolution Archive (`~/.em-harness/rsi/archive.jsonl`)
  2. Automatic temporally annealed `RRSIEditBudget` schedule derived from archive cycles
  3. Novelty / Exploration Scoring across the 5 ModularRSI modules to escape local optima
  4. Pareto multi-objective candidate scoring (eval pass rate + failure reduction vs. policy token cost)
  5. Oscillation & rollback-thrashing detection
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import gc
import json
from pathlib import Path
from typing import Any

from em_harness.security.staging import RRSIEditBudget, StagedChange

MODULAR_RSI_MODULES: tuple[str, ...] = (
    "loop_policy",
    "tool_use",
    "observation_policy",
    "context_policy",
    "completion_gate",
    "prompt",
    "skills",
)


def classify_staged_modules(changes: list[StagedChange]) -> list[str]:
    """Infer which ModularRSI harness modules are touched by a set of staged changes."""
    touched: set[str] = set()
    for ch in changes:
        norm = ch.relative_path.replace("\\", "/").lstrip("/")
        if norm == "system_prompt.md":
            touched.add("prompt")
        elif norm.startswith("skills/"):
            touched.add("skills")
        elif norm.startswith("tools/") or norm == "mcpservers.json":
            touched.add("tool_use")
        elif norm == "mode.json":
            try:
                old_obj = json.loads(ch.old_content) if ch.old_content.strip() else {}
            except json.JSONDecodeError:
                old_obj = {}
            try:
                new_obj = json.loads(ch.new_content) if ch.new_content.strip() else {}
            except json.JSONDecodeError:
                new_obj = {}
            for key in ("loop_policy", "observation_policy", "context_policy", "completion_gate"):
                if old_obj.get(key) != new_obj.get(key):
                    touched.add(key)
            for key in ("allowed_capabilities", "disabled_tools", "enabled_builtin_tools", "disabled_mcp_servers"):
                if old_obj.get(key) != new_obj.get(key):
                    touched.add("tool_use")
            if not touched:
                touched.add("loop_policy")
    return sorted(touched)


def estimate_policy_token_delta(changes: list[StagedChange]) -> int:
    """Estimate net policy token delta (~4 chars/token) introduced by staged prompt/skill/config edits."""
    char_delta = 0
    for ch in changes:
        if ch.action == "delete":
            char_delta -= len(ch.old_content)
        else:
            char_delta += len(ch.new_content) - len(ch.old_content)
    return int(round(char_delta / 4.0))


@dataclass(slots=True)
class RSICycleRecord:
    """Single evolution cycle record stored in `~/.em-harness/rsi/archive.jsonl`."""

    cycle_index: int
    mode_name: str
    timestamp_iso: str
    commit_sha: str = ""
    rollback_sha: str = ""
    target_modules: list[str] = field(default_factory=list)
    changed_files: list[str] = field(default_factory=list)
    changed_lines: int = 0
    eval_passed: bool = False
    rolled_back: bool = False
    policy_token_delta: int = 0
    failure_rate_before: float | None = None
    failure_rate_after: float | None = None
    pruned_assets: list[str] = field(default_factory=list)
    pareto_score: float = 0.0
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RSICycleRecord:
        return cls(
            cycle_index=int(data.get("cycle_index", 0)),
            mode_name=str(data.get("mode_name", "")),
            timestamp_iso=str(data.get("timestamp_iso", "")),
            commit_sha=str(data.get("commit_sha", "")),
            rollback_sha=str(data.get("rollback_sha", "")),
            target_modules=[str(x) for x in data.get("target_modules", [])],
            changed_files=[str(x) for x in data.get("changed_files", [])],
            changed_lines=int(data.get("changed_lines", 0)),
            eval_passed=bool(data.get("eval_passed", False)),
            rolled_back=bool(data.get("rolled_back", False)),
            policy_token_delta=int(data.get("policy_token_delta", 0)),
            failure_rate_before=(
                float(data["failure_rate_before"])
                if data.get("failure_rate_before") is not None
                else None
            ),
            failure_rate_after=(
                float(data["failure_rate_after"])
                if data.get("failure_rate_after") is not None
                else None
            ),
            pruned_assets=[str(x) for x in data.get("pruned_assets", [])],
            pareto_score=float(data.get("pareto_score", 0.0)),
            summary=str(data.get("summary", "")),
        )


def compute_pareto_score(
    *,
    eval_passed: bool,
    policy_token_delta: int,
    novelty_bonus: float = 0.0,
    failure_rate_before: float | None = None,
    failure_rate_after: float | None = None,
    pruned_count: int = 0,
) -> float:
    """Compute a regularized multi-objective RRSI candidate score.

    Rewards:
      - Passing deterministic validation gates (+1.0)
      - Lowering tool failure rate (up to +0.5)
      - Compacting / pruning policy tokens (+0.15 cap) and dead assets (+0.05 each)
      - Exploring under-visited ModularRSI modules (+0.20 * novelty)
    Penalizes:
      - Unjustified policy token inflation (RRSI token-efficiency regularization)
    """
    if not eval_passed:
        return -1.0
    score = 1.0
    if failure_rate_before is not None and failure_rate_after is not None:
        score += max(-0.5, min(0.5, (failure_rate_before - failure_rate_after) * 1.5))
    if policy_token_delta < 0:
        # Reward compacting/simplifying prompts or configs
        score += min(0.15, abs(policy_token_delta) / 2000.0)
    elif policy_token_delta > 250:
        # Regularize against policy token bloat
        score -= min(0.40, (policy_token_delta - 250) / 3000.0)
    score += min(0.20, max(0.0, novelty_bonus) * 0.20)
    score += min(0.15, max(0, pruned_count) * 0.05)
    return round(score, 4)


class RSIArchive:
    """Persistent JSONL evolution archive driving RRSI annealing, novelty, and Pareto selection."""

    def __init__(self, harness_home: Path) -> None:
        self.harness_home = harness_home.expanduser().resolve()
        self.rsi_dir = self.harness_home / "rsi"
        self.archive_path = self.rsi_dir / "archive.jsonl"

    def record_cycle(self, record: RSICycleRecord) -> RSICycleRecord:
        self.rsi_dir.mkdir(parents=True, exist_ok=True)
        if not record.timestamp_iso:
            record.timestamp_iso = datetime.now(UTC).isoformat()
        with self.archive_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        return record

    def list_cycles(
        self,
        *,
        mode_name: str | None = None,
        limit: int = 50,
    ) -> list[RSICycleRecord]:
        if not self.archive_path.is_file():
            return []
        wanted = mode_name.strip().lower() if mode_name else None
        records: list[RSICycleRecord] = []
        try:
            with self.archive_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        raw = json.loads(stripped)
                        if not isinstance(raw, dict):
                            continue
                        rec = RSICycleRecord.from_dict(raw)
                    except Exception:
                        continue
                    if wanted and rec.mode_name.lower() != wanted:
                        continue
                    records.append(rec)
        except OSError:
            return []
        if limit > 0 and len(records) > limit:
            return records[-limit:]
        return records

    def next_cycle_index(self, mode_name: str) -> int:
        cycles = self.list_cycles(mode_name=mode_name, limit=0)
        if not cycles:
            return 0
        return max(c.cycle_index for c in cycles) + 1

    def build_annealed_budget(
        self,
        mode_name: str,
        *,
        base_max_files: int = 2,
        base_max_changed_lines: int = 120,
    ) -> RRSIEditBudget:
        """Create a temporally annealed RRSI edit budget calibrated to this mode's evolution cycle."""
        cycle_idx = self.next_cycle_index(mode_name)
        return RRSIEditBudget(
            base_max_files=base_max_files,
            base_max_changed_lines=base_max_changed_lines,
            cycle_index=cycle_idx,
        )

    def compute_module_novelty(self, mode_name: str, *, window: int = 20) -> dict[str, Any]:
        """Compute novelty scores [0.0, 1.0] per ModularRSI module to guide unexplored trajectories."""
        recent = self.list_cycles(mode_name=mode_name, limit=window)
        counts: Counter[str] = Counter()
        rollback_counts: Counter[str] = Counter()
        for rec in recent:
            for mod in rec.target_modules:
                counts[mod] += 1
                if rec.rolled_back:
                    rollback_counts[mod] += 1

        scores: dict[str, float] = {}
        for mod in MODULAR_RSI_MODULES:
            c = counts.get(mod, 0)
            rb = rollback_counts.get(mod, 0)
            # Unexplored modules get 1.0; heavily edited or rollback-prone modules decay smoothly
            raw_novelty = 1.0 / (1.0 + 0.75 * c + 0.5 * rb)
            scores[mod] = round(raw_novelty, 4)

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        recommended = [mod for mod, _ in ranked[:3]]
        return {
            "mode_name": mode_name.strip().lower(),
            "cycles_observed": len(recent),
            "next_cycle_index": self.next_cycle_index(mode_name),
            "module_novelty_scores": scores,
            "recommended_exploration_targets": recommended,
            "module_edit_counts": dict(counts),
            "module_rollback_counts": dict(rollback_counts),
        }

    def detect_oscillation(self, mode_name: str, target_files: list[str], *, window: int = 6) -> list[str]:
        """Detect if staged files were repeatedly rolled back in recent RSI cycles."""
        recent = self.list_cycles(mode_name=mode_name, limit=window)
        rb_files: Counter[str] = Counter()
        for rec in recent:
            if rec.rolled_back:
                for f in rec.changed_files:
                    rb_files[f] += 1
        warnings: list[str] = []
        for tf in target_files:
            if rb_files.get(tf, 0) >= 2:
                warnings.append(
                    f"Oscillation warning: '{tf}' was rolled back {rb_files[tf]} times in the last {window} cycles; "
                    "consider exploring a different ModularRSI module."
                )
        return warnings

    def pareto_frontier(self, mode_name: str, *, limit: int = 10) -> list[RSICycleRecord]:
        """Return the top non-dominated accepted cycles balancing score and compact policy tokens."""
        accepted = [
            c
            for c in self.list_cycles(mode_name=mode_name, limit=200)
            if c.eval_passed and not c.rolled_back
        ]
        if not accepted:
            return []
        frontier: list[RSICycleRecord] = []
        for cand in accepted:
            dominated = False
            for other in accepted:
                if other is cand:
                    continue
                better_or_eq_score = other.pareto_score >= cand.pareto_score
                better_or_eq_tokens = other.policy_token_delta <= cand.policy_token_delta
                strictly_better = (
                    other.pareto_score > cand.pareto_score
                    or other.policy_token_delta < cand.policy_token_delta
                )
                if better_or_eq_score and better_or_eq_tokens and strictly_better:
                    dominated = True
                    break
            if not dominated:
                frontier.append(cand)
        frontier.sort(key=lambda r: (-r.pareto_score, r.policy_token_delta, -r.cycle_index))
        return frontier[:limit]

    def summary_markdown(self, mode_name: str | None = None, *, limit: int = 15) -> str:
        cycles = self.list_cycles(mode_name=mode_name, limit=limit)
        if not cycles:
            return "# RSI Evolution Archive\n- No evolution cycles recorded yet.\n"
        passed = sum(1 for c in cycles if c.eval_passed and not c.rolled_back)
        rolled = sum(1 for c in cycles if c.rolled_back)
        lines = [
            "# RSI Evolution Archive",
            f"- Recorded cycles shown: {len(cycles)} (accepted={passed}, rolled_back={rolled})",
        ]
        for c in reversed(cycles):
            status = "PASS" if (c.eval_passed and not c.rolled_back) else "ROLLBACK" if c.rolled_back else "FAIL"
            mods = ",".join(c.target_modules) or "general"
            lines.append(
                f"- Cycle #{c.cycle_index} [{c.mode_name}] {status} | modules={mods} | "
                f"lines={c.changed_lines} | tok_delta={c.policy_token_delta:+d} | "
                f"pareto={c.pareto_score:.2f} | sha={c.commit_sha[:8] or '-'}"
            )
        return "\n".join(lines) + "\n"

    def clear_caches(self) -> bool:
        gc.collect()
        return False
