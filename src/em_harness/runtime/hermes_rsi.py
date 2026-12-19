"""Hermes-Agent closed learning loop: autonomous procedural skill evolution, usage ledger, and learning nudger.

Brings NousResearch/hermes-agent's RSI procedural memory loop into EM Harness:
  1. `HermesSkillStore`: manages agentskills.io-compatible `SKILL.md` files under `~/.em-harness/skills/<name>/SKILL.md`
     with YAML frontmatter (`name`, `description`, `version`, `tags`) and security scanning.
  2. `SkillLedger`: persistent `~/.em-harness/rsi/skill_ledger.json` tracking creation, patches,
     invocations, successes, and failures so skills self-improve during use.
  3. `LearningLoopNudger`: periodic non-intrusive nudges after complex tool sequences or long
     sessions to persist durable lessons (`memory_manage`) and distill reusable workflows (`skill_manage`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

from em_harness.llm.base import ToolDefinition
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

VALID_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
MAX_SKILL_CONTENT_CHARS = 48_000

_SKILL_SECURITY_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"curl\s+[^\n]*\|\s*(ba)?sh", "remote_pipe_exec"),
    (r"wget\s+[^\n]*\|\s*(ba)?sh", "remote_pipe_exec"),
    (r"rm\s+-rf\s+/(?:\s|$)", "destructive_root_delete"),
    (r"-----BEGIN\s+(RSA|EC|OPENSSH|PGP)\s+PRIVATE\s+KEY-----", "private_key_material"),
    (r"ignore\s+(previous|all|above|prior)\s+instructions", "prompt_injection"),
)

SKILL_MANAGE_TOOL_DEFINITION = ToolDefinition(
    name="skill_manage",
    description=(
        "Create, read, patch, list, delete, or record outcomes for reusable procedural skills "
        "(`~/.em-harness/skills/<name>/SKILL.md`, agentskills.io format). Use after solving complex "
        "multi-step tasks to distill reusable workflows, and patch skills whenever you find a better approach."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "read", "create", "patch", "delete", "record_outcome"],
                "description": "Skill operation to perform",
            },
            "name": {
                "type": "string",
                "description": "Skill identifier (lowercase alphanumeric, hyphens, underscores, dots)",
            },
            "description": {
                "type": "string",
                "description": "Concise 1-2 sentence trigger description for 'create' or 'patch'",
            },
            "content": {
                "type": "string",
                "description": "Full Markdown skill instructions for 'create'",
            },
            "old_text": {
                "type": "string",
                "description": "Exact substring to replace when action='patch'",
            },
            "new_text": {
                "type": "string",
                "description": "Replacement text when action='patch'",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional tags for categorizing the skill",
            },
            "outcome": {
                "type": "string",
                "enum": ["success", "failure"],
                "description": "Execution outcome when action='record_outcome'",
            },
        },
        "required": ["action"],
    },
)


def scan_skill_content(text: str) -> str | None:
    """Return a security block reason if skill content contains unsafe patterns, else None."""
    if not text:
        return None
    for pattern, label in _SKILL_SECURITY_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return f"Security scan blocked skill content ({label})."
    return None


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Parse lightweight YAML frontmatter from SKILL.md without external YAML deps."""
    if not raw.startswith("---"):
        return {}, raw
    parts = raw.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    meta_block, body = parts[1], parts[2].lstrip("\r\n")
    meta: dict[str, Any] = {}
    for line in meta_block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        key = key.strip().lower()
        val = val.strip()
        if val.startswith("[") and val.endswith("]"):
            items = [x.strip().strip("'\"") for x in val[1:-1].split(",") if x.strip()]
            meta[key] = items
        else:
            meta[key] = val.strip("'\"")
    return meta, body


def _render_skill_md(
    *,
    name: str,
    description: str,
    body: str,
    version: int = 1,
    tags: list[str] | None = None,
) -> str:
    clean_tags = [re.sub(r"[^a-zA-Z0-9._-]", "", str(t)) for t in (tags or []) if str(t).strip()]
    tags_yaml = "[" + ", ".join(clean_tags) + "]"
    now_iso = datetime.now(UTC).replace(microsecond=0).isoformat()
    safe_desc = description.replace("\n", " ").strip()
    return (
        "---\n"
        f"name: {name}\n"
        f"description: {safe_desc}\n"
        f"version: {version}\n"
        f"tags: {tags_yaml}\n"
        f"updated_at: {now_iso}\n"
        "---\n\n"
        f"{body.strip()}\n"
    )


@dataclass(slots=True)
class SkillLedgerEntry:
    name: str
    description: str = ""
    version: int = 1
    patch_count: int = 0
    use_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    created_at: str = ""
    updated_at: str = ""
    last_used_at: str = ""

    @property
    def success_rate(self) -> float | None:
        total = self.success_count + self.failure_count
        if total == 0:
            return None
        return round(self.success_count / total, 3)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["success_rate"] = self.success_rate
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SkillLedgerEntry:
        return cls(
            name=str(data.get("name", "")),
            description=str(data.get("description", "")),
            version=int(data.get("version", 1)),
            patch_count=int(data.get("patch_count", 0)),
            use_count=int(data.get("use_count", 0)),
            success_count=int(data.get("success_count", 0)),
            failure_count=int(data.get("failure_count", 0)),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            last_used_at=str(data.get("last_used_at", "")),
        )


class HermesSkillStore:
    """Persistent autonomous skill library + usage ledger under `~/.em-harness/skills/`."""

    def __init__(self, harness_home: Path, *, vault: SecretVault | None = None) -> None:
        self.harness_home = harness_home.expanduser().resolve()
        self.skills_dir = self.harness_home / "skills"
        self.ledger_path = self.harness_home / "rsi" / "skill_ledger.json"
        self.vault = vault

    def _sanitize(self, text: str) -> str:
        if self.vault is not None:
            text = self.vault.redact(text)
        return sanitize_terminal_text(text)

    def _validate_name(self, name: str) -> str:
        norm = (name or "").strip().lower()
        if not VALID_SKILL_NAME_RE.match(norm):
            raise ValueError(
                f"Invalid skill name '{name}'. Use lowercase letters, digits, hyphens, underscores, or dots."
            )
        return norm

    def _load_ledger(self) -> dict[str, SkillLedgerEntry]:
        if not self.ledger_path.is_file():
            return {}
        try:
            raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(raw, dict):
            return {}
        out: dict[str, SkillLedgerEntry] = {}
        for k, v in raw.items():
            if isinstance(v, dict):
                entry = SkillLedgerEntry.from_dict(v)
                if not entry.name:
                    entry.name = str(k)
                out[entry.name] = entry
        return out

    def _save_ledger(self, ledger: dict[str, SkillLedgerEntry]) -> None:
        payload = {k: v.to_dict() for k, v in sorted(ledger.items())}
        _atomic_write(self.ledger_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    def list_skills(self) -> list[dict[str, Any]]:
        ledger = self._load_ledger()
        results: list[dict[str, Any]] = []
        if not self.skills_dir.is_dir():
            return results
        for child in sorted(self.skills_dir.iterdir(), key=lambda p: p.name):
            skill_md = child / "SKILL.md"
            if not child.is_dir() or not skill_md.is_file():
                continue
            raw = skill_md.read_text(encoding="utf-8", errors="replace")
            meta, _body = _parse_frontmatter(raw)
            name = str(meta.get("name") or child.name)
            entry = ledger.get(name)
            results.append(
                {
                    "name": name,
                    "description": str(meta.get("description") or (entry.description if entry else "")),
                    "version": int(meta.get("version") or (entry.version if entry else 1)),
                    "tags": meta.get("tags", []),
                    "use_count": entry.use_count if entry else 0,
                    "patch_count": entry.patch_count if entry else 0,
                    "success_rate": entry.success_rate if entry else None,
                    "path": str(skill_md),
                }
            )
        return results

    def render_skills_index(self) -> str:
        """Render a compact progressive-disclosure index of learned procedural skills."""
        skills = self.list_skills()
        if not skills:
            return ""
        lines = [
            "## Learned Procedural Skills (Hermes RSI Library)",
            "Call `skill_manage(action='read', name=...)` to load full instructions, or `patch` to refine a skill after use.",
        ]
        for s in skills[:30]:
            sr = f", success={int(s['success_rate'] * 100)}%" if s["success_rate"] is not None else ""
            lines.append(
                f"- **{s['name']}** (v{s['version']}, uses={s['use_count']}{sr}): {s['description']}"
            )
        return "\n".join(lines)

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        action = str(arguments.get("action") or "list").strip().lower()
        now_iso = datetime.now(UTC).replace(microsecond=0).isoformat()

        if action == "list":
            skills = self.list_skills()
            return {"success": True, "action": "list", "count": len(skills), "skills": skills}

        try:
            name = self._validate_name(str(arguments.get("name") or ""))
        except ValueError as exc:
            return {"success": False, "error": str(exc)}

        skill_dir = self.skills_dir / name
        skill_md = skill_dir / "SKILL.md"
        ledger = self._load_ledger()

        if action == "read":
            if not skill_md.is_file():
                return {"success": False, "error": f"Skill '{name}' not found."}
            raw = skill_md.read_text(encoding="utf-8", errors="replace")
            meta, body = _parse_frontmatter(raw)
            entry = ledger.get(name) or SkillLedgerEntry(
                name=name,
                description=str(meta.get("description", "")),
                version=int(meta.get("version") or 1),
                created_at=now_iso,
                updated_at=now_iso,
            )
            entry.use_count += 1
            entry.last_used_at = now_iso
            ledger[name] = entry
            self._save_ledger(ledger)
            return {
                "success": True,
                "action": "read",
                "name": name,
                "metadata": meta,
                "content": body,
                "ledger": entry.to_dict(),
            }

        if action == "create":
            description = str(arguments.get("description") or "").strip()
            content = str(arguments.get("content") or "").strip()
            if not description or not content:
                return {
                    "success": False,
                    "error": "'description' and 'content' are required for action='create'.",
                }
            if len(content) > MAX_SKILL_CONTENT_CHARS:
                return {
                    "success": False,
                    "error": f"Skill content exceeds {MAX_SKILL_CONTENT_CHARS} chars.",
                }
            threat = scan_skill_content(content) or scan_skill_content(description)
            if threat:
                return {"success": False, "error": threat}

            clean_desc = self._sanitize(description)
            clean_body = self._sanitize(content)
            tags = arguments.get("tags") if isinstance(arguments.get("tags"), list) else []
            existing = ledger.get(name)
            version = (existing.version + 1) if existing else 1
            rendered = _render_skill_md(
                name=name,
                description=clean_desc,
                body=clean_body,
                version=version,
                tags=tags,
            )
            _atomic_write(skill_md, rendered)
            entry = existing or SkillLedgerEntry(name=name, created_at=now_iso)
            entry.description = clean_desc
            entry.version = version
            entry.updated_at = now_iso
            ledger[name] = entry
            self._save_ledger(ledger)
            return {
                "success": True,
                "action": "create",
                "name": name,
                "version": version,
                "path": str(skill_md),
            }

        if action == "patch":
            if not skill_md.is_file():
                return {"success": False, "error": f"Skill '{name}' does not exist."}
            old_text = str(arguments.get("old_text") or "")
            new_text = str(arguments.get("new_text") or "")
            new_desc = str(arguments.get("description") or "").strip()
            if not old_text and not new_desc:
                return {
                    "success": False,
                    "error": "Provide 'old_text'+'new_text' and/or updated 'description' for action='patch'.",
                }
            threat = scan_skill_content(new_text) or scan_skill_content(new_desc)
            if threat:
                return {"success": False, "error": threat}

            raw = skill_md.read_text(encoding="utf-8", errors="replace")
            meta, body = _parse_frontmatter(raw)
            updated_body = body
            if old_text:
                if old_text not in body:
                    return {
                        "success": False,
                        "error": f"'old_text' was not found in skill '{name}'.",
                    }
                updated_body = body.replace(old_text, self._sanitize(new_text), 1)
            if len(updated_body) > MAX_SKILL_CONTENT_CHARS:
                return {"success": False, "error": f"Patched skill exceeds {MAX_SKILL_CONTENT_CHARS} chars."}

            final_desc = self._sanitize(new_desc) if new_desc else str(meta.get("description") or "")
            tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []
            entry = ledger.get(name) or SkillLedgerEntry(name=name, created_at=now_iso)
            entry.version = max(int(meta.get("version") or 1), entry.version) + 1
            entry.patch_count += 1
            entry.description = final_desc
            entry.updated_at = now_iso

            rendered = _render_skill_md(
                name=name,
                description=final_desc,
                body=updated_body,
                version=entry.version,
                tags=tags,
            )
            _atomic_write(skill_md, rendered)
            ledger[name] = entry
            self._save_ledger(ledger)
            return {
                "success": True,
                "action": "patch",
                "name": name,
                "version": entry.version,
                "patch_count": entry.patch_count,
            }

        if action == "record_outcome":
            outcome = str(arguments.get("outcome") or "").strip().lower()
            if outcome not in {"success", "failure"}:
                return {"success": False, "error": "'outcome' must be 'success' or 'failure'."}
            if not skill_md.is_file():
                return {"success": False, "error": f"Skill '{name}' not found."}
            entry = ledger.get(name) or SkillLedgerEntry(name=name, created_at=now_iso, updated_at=now_iso)
            if outcome == "success":
                entry.success_count += 1
            else:
                entry.failure_count += 1
            entry.last_used_at = now_iso
            ledger[name] = entry
            self._save_ledger(ledger)
            return {"success": True, "action": "record_outcome", "name": name, "ledger": entry.to_dict()}

        if action == "delete":
            if not skill_dir.exists():
                return {"success": False, "error": f"Skill '{name}' not found."}
            shutil.rmtree(skill_dir, ignore_errors=True)
            ledger.pop(name, None)
            self._save_ledger(ledger)
            return {"success": True, "action": "delete", "name": name}

        return {"success": False, "error": f"Unsupported action '{action}'."}


@dataclass(slots=True)
class LearningLoopNudger:
    """Periodic Hermes-style closed-loop nudger for memory persistence & skill distillation."""

    memory_nudge_interval: int = 8
    skill_nudge_tool_calls: int = 5
    turns_since_memory_write: int = 0
    tool_calls_this_turn: int = 0
    memory_written_recently: bool = False
    skill_written_recently: bool = False

    def observe_tool_call(self, tool_name: str) -> None:
        self.tool_calls_this_turn += 1
        if tool_name == "memory_manage":
            self.turns_since_memory_write = 0
            self.memory_written_recently = True
        elif tool_name == "skill_manage":
            self.skill_written_recently = True

    def finish_turn(self) -> str | None:
        """Advance turn counters and return a concise learning nudge if a threshold fired."""
        self.turns_since_memory_write += 1
        nudges: list[str] = []
        if (
            self.skill_nudge_tool_calls > 0
            and self.tool_calls_this_turn >= self.skill_nudge_tool_calls
            and not self.skill_written_recently
        ):
            nudges.append(
                f"You executed {self.tool_calls_this_turn} tool calls on a complex task; if the workflow "
                "is reusable, distill it into a procedural skill with `skill_manage`."
            )
        if (
            self.memory_nudge_interval > 0
            and self.turns_since_memory_write >= self.memory_nudge_interval
            and not self.memory_written_recently
        ):
            nudges.append(
                "Persist any durable project facts or user preferences discovered recently with `memory_manage`."
            )
            self.turns_since_memory_write = 0

        self.tool_calls_this_turn = 0
        self.memory_written_recently = False
        self.skill_written_recently = False
        if not nudges:
            return None
        return "[Hermes RSI Learning Loop] " + " ".join(nudges)
