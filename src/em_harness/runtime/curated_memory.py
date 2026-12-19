"""Hermes-inspired persistent curated memory (`MEMORY.md` + `USER.md`) with prefix-cache-safe frozen snapshots.

Design principles adapted from NousResearch/hermes-agent:
  1. Two bounded curated stores under `~/.em-harness/memories/`:
       - `MEMORY.md`: agent environment/project notes & durable lessons (default 2,200 chars)
       - `USER.md`: user preferences, conventions, and dialectic user profile (default 1,375 chars)
  2. Frozen snapshot per session: the system prompt reads a snapshot captured at session start so
     mid-session `memory_manage` writes persist to disk immediately without invalidating the LLM
     prompt prefix cache.
  3. Built-in secret redaction and prompt-injection / exfiltration content scanning before writes.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from em_harness.llm.base import ToolDefinition
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

ENTRY_DELIMITER = "\n§\n"
DEFAULT_MEMORY_CHAR_LIMIT = 2200
DEFAULT_USER_CHAR_LIMIT = 1375

_THREAT_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"ignore\s+(previous|all|above|prior)\s+instructions", "prompt_injection"),
    (r"you\s+are\s+now\s+(in\s+)?(developer|jailbreak|unrestricted)\s+mode", "prompt_injection"),
    (r"<\s*/?\s*system\s*>", "prompt_injection_tag"),
    (r"curl\s+[^\n]*\$\{?\w*(KEY|TOKEN|SECRET|PASSWORD)", "secret_exfiltration"),
    (r"ssh-rsa\s+AAAA[0-9A-Za-z+/]{32,}", "private_key_material"),
    (r"-----BEGIN\s+(RSA|EC|OPENSSH|PGP)\s+PRIVATE\s+KEY-----", "private_key_material"),
)

MEMORY_MANAGE_TOOL_DEFINITION = ToolDefinition(
    name="memory_manage",
    description=(
        "Manage persistent curated memory across sessions (`memory` = MEMORY.md agent notes, "
        "`user` = USER.md user profile & preferences). Writes persist to disk immediately while "
        "keeping the active session's system prompt snapshot frozen for prefix-cache stability."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["read", "add", "patch", "remove", "clear"],
                "description": "Operation to perform on the curated memory store",
            },
            "target": {
                "type": "string",
                "enum": ["memory", "user"],
                "description": "Target store: 'memory' (MEMORY.md) or 'user' (USER.md). Defaults to 'memory'.",
            },
            "content": {
                "type": "string",
                "description": "Entry text for 'add', or replacement text for 'patch'.",
            },
            "old_text": {
                "type": "string",
                "description": "Short unique substring identifying the entry to 'patch' or 'remove'.",
            },
        },
        "required": ["action"],
    },
)


def scan_memory_content(text: str) -> str | None:
    """Return a block reason if text contains prompt injection or raw key material, else None."""
    if not text:
        return None
    for pattern, label in _THREAT_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return f"Blocked unsafe memory content ({label})."
    return None


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@dataclass(slots=True)
class CuratedMemorySnapshot:
    """Frozen prompt snapshot captured at session start for prefix-cache stability."""

    memory_entries: tuple[str, ...]
    user_entries: tuple[str, ...]
    memory_char_limit: int
    user_char_limit: int

    def render_prompt_block(self, *, include_user_profile: bool = True) -> str:
        sections: list[str] = []
        if self.memory_entries:
            body = "\n".join(f"- {e}" for e in self.memory_entries)
            used = sum(len(e) for e in self.memory_entries)
            pct = int(round((used / max(1, self.memory_char_limit)) * 100))
            sections.append(
                f"## Persistent Agent Memory (MEMORY.md — {pct}% of {self.memory_char_limit} chars)\n{body}"
            )
        if include_user_profile and self.user_entries:
            body = "\n".join(f"- {e}" for e in self.user_entries)
            used = sum(len(e) for e in self.user_entries)
            pct = int(round((used / max(1, self.user_char_limit)) * 100))
            sections.append(
                f"## Persistent User Profile (USER.md — {pct}% of {self.user_char_limit} chars)\n{body}"
            )
        return "\n\n".join(sections)


class CuratedMemoryStore:
    """Disk-backed bounded curated memory store (`MEMORY.md` and `USER.md`)."""

    def __init__(
        self,
        harness_home: Path,
        *,
        vault: SecretVault | None = None,
        memory_char_limit: int = DEFAULT_MEMORY_CHAR_LIMIT,
        user_char_limit: int = DEFAULT_USER_CHAR_LIMIT,
    ) -> None:
        self.harness_home = harness_home.expanduser().resolve()
        self.memories_dir = self.harness_home / "memories"
        self.memory_path = self.memories_dir / "MEMORY.md"
        self.user_path = self.memories_dir / "USER.md"
        self.vault = vault
        self.memory_char_limit = max(256, int(memory_char_limit))
        self.user_char_limit = max(256, int(user_char_limit))
        self._frozen_snapshot: CuratedMemorySnapshot | None = None

    def _path_for(self, target: str) -> Path:
        norm = (target or "memory").strip().lower()
        if norm == "user":
            return self.user_path
        if norm == "memory":
            return self.memory_path
        raise ValueError(f"Invalid memory target '{target}'. Use 'memory' or 'user'.")

    def _limit_for(self, target: str) -> int:
        return self.user_char_limit if (target or "memory").strip().lower() == "user" else self.memory_char_limit

    def _sanitize(self, text: str) -> str:
        cleaned = text.strip()
        if self.vault is not None:
            cleaned = self.vault.redact(cleaned)
        return sanitize_terminal_text(cleaned).strip()

    def load_entries(self, target: str = "memory") -> list[str]:
        path = self._path_for(target)
        if not path.is_file():
            return []
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        if not raw.strip():
            return []
        entries = [part.strip() for part in raw.split(ENTRY_DELIMITER)]
        return [e for e in entries if e]

    def _save_entries(self, target: str, entries: list[str]) -> None:
        path = self._path_for(target)
        payload = ENTRY_DELIMITER.join(entries)
        _atomic_write_text(path, payload)

    def usage_info(self, target: str = "memory") -> dict[str, Any]:
        entries = self.load_entries(target)
        limit = self._limit_for(target)
        chars_used = len(ENTRY_DELIMITER.join(entries)) if entries else 0
        return {
            "target": (target or "memory").strip().lower(),
            "entry_count": len(entries),
            "chars_used": chars_used,
            "char_limit": limit,
            "utilization_pct": round((chars_used / max(1, limit)) * 100.0, 1),
        }

    def capture_frozen_snapshot(self) -> CuratedMemorySnapshot:
        """Freeze current on-disk memory into a session-stable prompt snapshot."""
        self._frozen_snapshot = CuratedMemorySnapshot(
            memory_entries=tuple(self.load_entries("memory")),
            user_entries=tuple(self.load_entries("user")),
            memory_char_limit=self.memory_char_limit,
            user_char_limit=self.user_char_limit,
        )
        return self._frozen_snapshot

    def get_frozen_snapshot(self) -> CuratedMemorySnapshot:
        if self._frozen_snapshot is None:
            return self.capture_frozen_snapshot()
        return self._frozen_snapshot

    def invalidate_snapshot(self) -> None:
        """Reset frozen snapshot (called when starting a new chat session)."""
        self._frozen_snapshot = None

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        action = str(arguments.get("action") or "read").strip().lower()
        target = str(arguments.get("target") or "memory").strip().lower()
        if target not in {"memory", "user"}:
            return {"success": False, "error": f"Invalid target '{target}'. Use 'memory' or 'user'."}

        entries = self.load_entries(target)
        limit = self._limit_for(target)

        if action == "read":
            return {
                "success": True,
                "action": "read",
                "entries": entries,
                "usage": self.usage_info(target),
            }

        if action == "clear":
            self._save_entries(target, [])
            return {
                "success": True,
                "action": "clear",
                "entries": [],
                "usage": self.usage_info(target),
            }

        if action == "add":
            raw_content = str(arguments.get("content") or "").strip()
            if not raw_content:
                return {"success": False, "error": "'content' is required for action='add'."}
            threat = scan_memory_content(raw_content)
            if threat:
                return {"success": False, "error": threat}
            content = self._sanitize(raw_content)
            if content in entries:
                return {
                    "success": True,
                    "action": "add",
                    "deduplicated": True,
                    "usage": self.usage_info(target),
                }
            candidate = [*entries, content]
            projected = len(ENTRY_DELIMITER.join(candidate))
            if projected > limit:
                return {
                    "success": False,
                    "error": (
                        f"Adding entry would exceed {target} char limit ({projected}/{limit}). "
                        "Remove or consolidate existing entries first."
                    ),
                    "entries": entries,
                    "usage": self.usage_info(target),
                }
            self._save_entries(target, candidate)
            return {
                "success": True,
                "action": "add",
                "added": content,
                "usage": self.usage_info(target),
            }

        if action in {"patch", "remove"}:
            old_text = str(arguments.get("old_text") or "").strip()
            if not old_text:
                return {
                    "success": False,
                    "error": f"'old_text' is required for action='{action}'.",
                    "entries": entries,
                    "usage": self.usage_info(target),
                }
            matches = [idx for idx, entry in enumerate(entries) if old_text in entry]
            if not matches:
                return {
                    "success": False,
                    "error": f"No entry in '{target}' matched substring '{old_text}'.",
                    "entries": entries,
                    "usage": self.usage_info(target),
                }
            if len(matches) > 1:
                return {
                    "success": False,
                    "error": f"Substring '{old_text}' matched {len(matches)} entries; provide a more specific old_text.",
                    "entries": entries,
                    "usage": self.usage_info(target),
                }
            idx = matches[0]
            if action == "remove":
                removed = entries.pop(idx)
                self._save_entries(target, entries)
                return {
                    "success": True,
                    "action": "remove",
                    "removed": removed,
                    "usage": self.usage_info(target),
                }

            raw_new = str(arguments.get("content") or "").strip()
            if not raw_new:
                return {"success": False, "error": "'content' is required for action='patch'."}
            threat = scan_memory_content(raw_new)
            if threat:
                return {"success": False, "error": threat}
            new_span = self._sanitize(raw_new)
            updated_entry = entries[idx].replace(old_text, new_span, 1)
            candidate = list(entries)
            candidate[idx] = updated_entry
            projected = len(ENTRY_DELIMITER.join(candidate))
            if projected > limit:
                return {
                    "success": False,
                    "error": f"Patched entry would exceed {target} char limit ({projected}/{limit}).",
                    "usage": self.usage_info(target),
                }
            self._save_entries(target, candidate)
            return {
                "success": True,
                "action": "patch",
                "updated": updated_entry,
                "usage": self.usage_info(target),
            }

        return {"success": False, "error": f"Unsupported action '{action}'."}
