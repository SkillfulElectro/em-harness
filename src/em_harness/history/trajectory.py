"""Line-streaming Contrastive Trajectory Analysis (CTA) distiller for ModularRSI.

Strictly streams `sessions/*.jsonl` line-by-line (zero full-file buffering) so RAM
stays flat even with large history folders. Emits an anonymized, secret-redacted
digest capped at <= 32 KiB for `customization` mode without leaking raw user chats.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
import re

from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

MAX_CTA_DIGEST_BYTES = 32 * 1024  # 32 KiB strict upper bound
MAX_JSONL_LINE_BYTES = 256 * 1024  # Skip pathological single lines to bound RAM
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
_PATH_USER_RE = re.compile(r"(/home/|/Users/|C:\\Users\\)[^/\s\\]+", re.IGNORECASE)
_SECRET_LIKE_RE = re.compile(r"(sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_-]{16,})")


@dataclass(slots=True)
class ContrastivePair:
    """Pairs a recurring tool failure signature against a successful invocation."""

    tool_name: str
    failure_signature: str
    failure_count: int
    success_count: int
    sample_error: str
    sample_success: str


@dataclass(slots=True)
class CTADigest:
    """Compact, anonymized trajectory summary (<= 32 KiB) + asset usage telemetry."""

    sessions_scanned: int
    lines_scanned: int
    contrastive_pairs: list[ContrastivePair] = field(default_factory=list)
    tool_usage_counts: dict[str, int] = field(default_factory=dict)
    skill_usage_counts: dict[str, int] = field(default_factory=dict)
    tool_failure_rates: dict[str, float] = field(default_factory=dict)
    thrashing_incidents: int = 0
    module_recommendations: list[str] = field(default_factory=list)
    rendered_markdown: str = ""
    byte_length: int = 0


def _anonymize_snippet(text: str, *, vault: SecretVault | None = None, max_len: int = 180) -> str:
    cleaned = text.strip().replace("\r", " ").replace("\n", " ")
    if vault is not None:
        cleaned = vault.redact(cleaned)
    cleaned = _SECRET_LIKE_RE.sub("[REDACTED_TOKEN]", cleaned)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _PATH_USER_RE.sub(r"\1[USER]", cleaned)
    cleaned = sanitize_terminal_text(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def _normalize_error_signature(error_text: str) -> str:
    sig = re.sub(r"\b\d+\b", "<N>", error_text.strip())
    sig = re.sub(r"'[^']{24,}'", "'<STR>'", sig)
    sig = re.sub(r'"[^"]{24,}"', '"<STR>"', sig)
    sig = re.sub(r"\s+", " ", sig)
    return sig[:120] or "unknown_error"


class ContrastiveTrajectoryDistiller:
    """Zero-buffering line-streaming CTA distiller over `~/.em-harness/sessions/*.jsonl`."""

    def __init__(
        self,
        harness_home: Path,
        *,
        vault: SecretVault | None = None,
        max_digest_bytes: int = MAX_CTA_DIGEST_BYTES,
    ) -> None:
        self.sessions_dir = harness_home.expanduser().resolve() / "sessions"
        self.vault = vault
        self.max_digest_bytes = max(1024, min(max_digest_bytes, MAX_CTA_DIGEST_BYTES))
        self._last_digest: CTADigest | None = None

    def clear_caches(self) -> bool:
        """Drop any retained digest reference so idle RAM stays at 0 MB."""
        had = self._last_digest is not None
        self._last_digest = None
        if had:
            gc.collect()
        return had

    def _iter_session_files(self, *, max_sessions: int = 50) -> list[Path]:
        if not self.sessions_dir.is_dir():
            return []
        files = [
            p
            for p in self.sessions_dir.iterdir()
            if p.is_file()
            and p.suffix == ".jsonl"
            and not p.name.endswith(".subagents.jsonl")
        ]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return files[: max(1, max_sessions)]

    def distill(self, *, max_sessions: int = 50, mode_filter: str | None = None) -> CTADigest:
        """Stream JSONL files line-by-line to pair recurring tool failures with successes."""
        tool_usage: Counter[str] = Counter()
        skill_usage: Counter[str] = Counter()
        failure_counts: Counter[tuple[str, str]] = Counter()
        failure_samples: dict[tuple[str, str], str] = {}
        success_counts: Counter[str] = Counter()
        success_samples: dict[str, str] = {}

        sessions_scanned = 0
        lines_scanned = 0
        thrashing_incidents = 0
        wanted_mode = mode_filter.strip().lower() if mode_filter else None

        for path in self._iter_session_files(max_sessions=max_sessions):
            session_mode: str | None = None
            last_error_key: tuple[str, str] | None = None
            consecutive_same_err = 0
            sessions_scanned += 1
            try:
                with path.open("rb") as fh:
                    for raw_line in fh:
                        if len(raw_line) > MAX_JSONL_LINE_BYTES:
                            continue
                        lines_scanned += 1
                        try:
                            rec = json.loads(raw_line.decode("utf-8", errors="replace"))
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(rec, dict):
                            continue

                        rec_type = rec.get("type")
                        if rec_type == "meta":
                            session_mode = str(rec.get("mode") or "").strip().lower() or None
                            if wanted_mode and session_mode and session_mode != wanted_mode:
                                break
                            continue

                        if wanted_mode and session_mode and session_mode != wanted_mode:
                            break

                        role = str(rec.get("role") or "").lower()
                        # Track assistant tool calls & skill lookups
                        for tc in rec.get("tool_calls") or []:
                            if not isinstance(tc, dict):
                                continue
                            tname = str(tc.get("name") or "").strip()
                            if not tname:
                                continue
                            tool_usage[tname] += 1
                            if tname == "read_skill":
                                tc_args = tc.get("arguments") or {}
                                if isinstance(tc_args, dict):
                                    sname = str(tc_args.get("name") or "").strip()
                                    if sname:
                                        skill_usage[sname] += 1

                        if role == "tool":
                            tname = str(rec.get("tool_name") or rec.get("name") or "unknown").strip()
                            if tname and tname not in tool_usage:
                                tool_usage[tname] += 1
                            content_str = str(rec.get("content") or "")
                            is_error = False
                            err_detail = ""
                            try:
                                parsed = json.loads(content_str)
                                if isinstance(parsed, dict):
                                    if parsed.get("error"):
                                        is_error = True
                                        err_detail = str(parsed["error"])
                                    elif parsed.get("status") in {"error", "failed", "denied_by_user"}:
                                        is_error = True
                                        err_detail = str(
                                            parsed.get("error") or parsed.get("status")
                                        )
                                    elif (
                                        isinstance(parsed.get("exit_code"), int)
                                        and parsed["exit_code"] != 0
                                    ):
                                        is_error = True
                                        err_detail = str(
                                            parsed.get("stderr")
                                            or f"exit_code={parsed['exit_code']}"
                                        )
                            except json.JSONDecodeError:
                                lower = content_str.lower()
                                if "error:" in lower or "traceback" in lower:
                                    is_error = True
                                    err_detail = content_str[:160]

                            if is_error:
                                anon_err = _anonymize_snippet(err_detail, vault=self.vault)
                                sig = _normalize_error_signature(anon_err)
                                key = (tname, sig)
                                failure_counts[key] += 1
                                if key not in failure_samples:
                                    failure_samples[key] = anon_err
                                if key == last_error_key:
                                    consecutive_same_err += 1
                                    if consecutive_same_err == 2:
                                        thrashing_incidents += 1
                                else:
                                    last_error_key = key
                                    consecutive_same_err = 1
                            else:
                                last_error_key = None
                                consecutive_same_err = 0
                                success_counts[tname] += 1
                                if tname not in success_samples:
                                    success_samples[tname] = _anonymize_snippet(
                                        content_str, vault=self.vault, max_len=120
                                    )
            except OSError:
                continue

        pairs: list[ContrastivePair] = []
        for (tname, sig), fcount in failure_counts.most_common(25):
            pairs.append(
                ContrastivePair(
                    tool_name=tname,
                    failure_signature=sig,
                    failure_count=fcount,
                    success_count=success_counts.get(tname, 0),
                    sample_error=failure_samples.get((tname, sig), ""),
                    sample_success=success_samples.get(tname, "(no recorded success yet)"),
                )
            )

        # Compute per-tool failure rates & actionable ModularRSI module recommendations
        tool_fail_totals: Counter[str] = Counter()
        for (tname, _sig), fcount in failure_counts.items():
            tool_fail_totals[tname] += fcount
        failure_rates: dict[str, float] = {}
        for tname in set(tool_fail_totals.keys()) | set(success_counts.keys()):
            tot = tool_fail_totals[tname] + success_counts[tname]
            if tot > 0:
                failure_rates[tname] = round(tool_fail_totals[tname] / tot, 3)

        recommendations: list[str] = []
        if thrashing_incidents > 0:
            recommendations.append(
                f"loop_policy: Detected {thrashing_incidents} retry-thrashing loop(s); "
                "tighten `max_consecutive_tool_errors` or enable `stop_on_repeated_error`."
            )
        high_fail_tools = [
            (t, r) for t, r in sorted(failure_rates.items(), key=lambda kv: -kv[1])
            if r >= 0.4 and tool_fail_totals[t] >= 2
        ]
        if high_fail_tools:
            top_t, top_r = high_fail_tools[0]
            recommendations.append(
                f"tool_use: `{top_t}` has a {top_r:.0%} failure rate; refine its prompt guidance, schema, or fallback."
            )
        if any("truncat" in p.failure_signature.lower() for p in pairs):
            recommendations.append(
                "observation_policy: Truncation-related failures detected; tune `max_tool_output_chars`."
            )
        if not recommendations and pairs:
            recommendations.append(
                "completion_gate: Consider enabling `require_verification_command` to catch regressions before finalizing."
            )

        md = self._render_bounded_markdown(
            sessions_scanned=sessions_scanned,
            lines_scanned=lines_scanned,
            pairs=pairs,
            tool_usage=dict(tool_usage.most_common(40)),
            skill_usage=dict(skill_usage.most_common(40)),
            thrashing_incidents=thrashing_incidents,
            recommendations=recommendations,
        )
        encoded = md.encode("utf-8")
        if len(encoded) > self.max_digest_bytes:
            suffix = b"\n... [CTA digest capped at 32 KiB]\n"
            trimmed = encoded[: self.max_digest_bytes - len(suffix)].decode("utf-8", errors="ignore")
            md = trimmed + suffix.decode("utf-8")
            encoded = md.encode("utf-8")

        digest = CTADigest(
            sessions_scanned=sessions_scanned,
            lines_scanned=lines_scanned,
            contrastive_pairs=pairs,
            tool_usage_counts=dict(tool_usage),
            skill_usage_counts=dict(skill_usage),
            tool_failure_rates=failure_rates,
            thrashing_incidents=thrashing_incidents,
            module_recommendations=recommendations,
            rendered_markdown=md,
            byte_length=len(encoded),
        )
        self._last_digest = digest
        return digest

    def collect_usage_counts(self, *, max_sessions: int = 50) -> tuple[dict[str, int], dict[str, int]]:
        """Convenience helper returning (tool_usage_counts, skill_usage_counts) for dead-asset pruning."""
        digest = self.distill(max_sessions=max_sessions)
        return dict(digest.tool_usage_counts), dict(digest.skill_usage_counts)

    @staticmethod
    def _render_bounded_markdown(
        *,
        sessions_scanned: int,
        lines_scanned: int,
        pairs: list[ContrastivePair],
        tool_usage: dict[str, int],
        skill_usage: dict[str, int],
        thrashing_incidents: int = 0,
        recommendations: list[str] | None = None,
    ) -> str:
        lines: list[str] = [
            "# Contrastive Trajectory Analysis (CTA) Digest",
            f"- Sessions scanned: {sessions_scanned} ({lines_scanned} JSONL events streamed)",
            "- Privacy: anonymized & secret-redacted; no raw user messages included.",
            "",
            "## Recurring Failure vs. Success Patterns",
        ]
        if not pairs:
            lines.append("- No recurring tool failures observed in recent sessions.")
        else:
            for p in pairs:
                lines.append(
                    f"- **{p.tool_name}** (failures={p.failure_count}, successes={p.success_count}): "
                    f"`{p.failure_signature}` | err=`{p.sample_error}` | ok=`{p.sample_success}`"
                )
        if thrashing_incidents > 0 or recommendations:
            lines.append("")
            lines.append("## ModularRSI Diagnostics & Recommendations")
            if thrashing_incidents > 0:
                lines.append(f"- Retry-thrashing loops detected: {thrashing_incidents}")
            for rec in (recommendations or []):
                lines.append(f"- {rec}")
        lines.append("")
        lines.append("## Tool Usage Counts")
        if tool_usage:
            lines.append(
                ", ".join(f"`{k}`: {v}" for k, v in list(tool_usage.items())[:30])
            )
        else:
            lines.append("- No tool invocations recorded.")
        lines.append("")
        lines.append("## Skill Usage Counts")
        if skill_usage:
            lines.append(
                ", ".join(f"`{k}`: {v}" for k, v in list(skill_usage.items())[:30])
            )
        else:
            lines.append("- No skill lookups recorded.")
        return "\n".join(lines) + "\n"
