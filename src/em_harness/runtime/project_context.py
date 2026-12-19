"""Workspace project instruction auto-discovery (AGENTS.md, CLAUDE.md, .em-harness/rules/*.md).

Inspired by OpenCode, Codex CLI, Claude Code, and DeepSeek Harness:
automatically loads repository conventions and path-scoped rule files inside
`${workspace}` with strict workspace confinement, size caps, and secret redaction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
from pathlib import Path
import re

from em_harness.security.paths import resolve_within_workspace
from em_harness.security.policy import SecurityPolicy
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

MAX_PROJECT_CONTEXT_CHARS = 16_384
MAX_SINGLE_RULE_FILE_BYTES = 64 * 1024

PROJECT_INSTRUCTION_CANDIDATES: tuple[str, ...] = (
    "AGENTS.md",
    ".em-harness/AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
)

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)


@dataclass(slots=True)
class ProjectContextFile:
    relative_path: str
    content: str
    path_globs: list[str] = field(default_factory=list)


def _parse_rule_frontmatter(raw: str) -> tuple[list[str], str]:
    """Extract optional `paths:` globs from YAML frontmatter in `.em-harness/rules/*.md`."""
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        return [], raw
    fm = m.group(1)
    body = raw[m.end() :]
    globs: list[str] = []
    in_paths = False
    for line in fm.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("paths:"):
            in_paths = True
            rest = stripped[len("paths:") :].strip()
            if rest.startswith("[") and rest.endswith("]"):
                for item in rest[1:-1].split(","):
                    tok = item.strip().strip("\"'")
                    if tok:
                        globs.append(tok)
                in_paths = False
            elif rest:
                globs.append(rest.strip("\"'"))
                in_paths = False
            continue
        if in_paths:
            if stripped.startswith("- "):
                tok = stripped[2:].strip().strip("\"'")
                if tok:
                    globs.append(tok)
            else:
                in_paths = False
    return globs, body


def _matches_active_paths(globs: list[str], active_paths: list[str] | None) -> bool:
    if not globs:
        return True
    if not active_paths:
        # Include path-scoped rules when no path filter is active only if glob is broad,
        # otherwise keep them loaded if they match any referenced file.
        return False
    for ap in active_paths:
        norm = ap.replace("\\", "/").lstrip("./")
        for g in globs:
            pat = g.replace("\\", "/").lstrip("./")
            if fnmatch.fnmatch(norm, pat) or (pat.startswith("**/") and fnmatch.fnmatch(norm, pat[3:])):
                return True
    return False


def discover_project_context(
    workspace: Path,
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
    active_paths: list[str] | None = None,
    max_chars: int = MAX_PROJECT_CONTEXT_CHARS,
) -> list[ProjectContextFile]:
    """Discover and safely read project instruction files inside *workspace*."""
    ws = workspace.expanduser().resolve()
    found: list[ProjectContextFile] = []
    used_chars = 0

    def _read_safe(rel: str) -> str | None:
        try:
            target = resolve_within_workspace(ws, rel)
            if policy is not None:
                policy.assert_path_not_protected(target)
            if not target.is_file():
                return None
            raw = target.read_bytes()[:MAX_SINGLE_RULE_FILE_BYTES].decode("utf-8", errors="replace").strip()
            if not raw:
                return None
            if vault is not None:
                raw = vault.redact(raw)
            return sanitize_terminal_text(raw)
        except Exception:
            return None

    for rel in PROJECT_INSTRUCTION_CANDIDATES:
        text = _read_safe(rel)
        if not text:
            continue
        remaining = max_chars - used_chars
        if remaining <= 120:
            break
        if len(text) > remaining:
            text = text[: remaining - 24] + "\n... [truncated]"
        found.append(ProjectContextFile(relative_path=rel, content=text))
        used_chars += len(text)

    rules_dir = ws / ".em-harness" / "rules"
    if rules_dir.is_dir():
        try:
            resolved_rules = resolve_within_workspace(ws, ".em-harness/rules")
            if policy is not None:
                policy.assert_path_not_protected(resolved_rules)
            for rule_file in sorted(resolved_rules.glob("*.md"), key=lambda p: p.name):
                rel = rule_file.relative_to(ws).as_posix()
                text = _read_safe(rel)
                if not text:
                    continue
                globs, body = _parse_rule_frontmatter(text)
                body = body.strip()
                if not body:
                    continue
                if globs and not _matches_active_paths(globs, active_paths):
                    continue
                remaining = max_chars - used_chars
                if remaining <= 120:
                    break
                if len(body) > remaining:
                    body = body[: remaining - 24] + "\n... [truncated]"
                found.append(ProjectContextFile(relative_path=rel, content=body, path_globs=globs))
                used_chars += len(body)
        except Exception:
            pass

    return found


def render_project_context_prompt(
    workspace: Path,
    *,
    policy: SecurityPolicy | None = None,
    vault: SecretVault | None = None,
    active_paths: list[str] | None = None,
    max_chars: int = MAX_PROJECT_CONTEXT_CHARS,
) -> str:
    """Render discovered project instructions into a compact system prompt section."""
    files = discover_project_context(
        workspace,
        policy=policy,
        vault=vault,
        active_paths=active_paths,
        max_chars=max_chars,
    )
    if not files:
        return ""
    sections = ["## Project Instructions (Auto-Discovered from Workspace)"]
    for item in files:
        sections.append(f"### {item.relative_path}\n{item.content}")
    return "\n\n".join(sections)
