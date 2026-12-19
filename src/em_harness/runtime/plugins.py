"""Composable plugin & extension registry (DeepSeek Harness Cordis & Pi inspired).

Discovers lightweight declarative plugins from:
  - `~/.em-harness/plugins/<plugin_name>/plugin.json`
  - `${workspace}/.em-harness/plugins/<plugin_name>/plugin.json`

Each plugin may bundle:
  - `skills/*.md` (reusable prompt/workflow skills)
  - `commands` (named slash-command prompt macros)
  - `hooks` (lifecycle hook specs registered with HookManager)
  - `enabled` flag and metadata (`name`, `version`, `description`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from em_harness.runtime.hooks import HookSpec, VALID_HOOK_EVENTS
from em_harness.security.sanitizer import sanitize_terminal_text


@dataclass(slots=True)
class PluginManifest:
    name: str
    version: str = "0.1.0"
    description: str = ""
    enabled: bool = True
    source: str = "user"  # "user" or "workspace"
    root_dir: Path = field(default_factory=Path)
    skills: dict[str, str] = field(default_factory=dict)
    commands: dict[str, str] = field(default_factory=dict)
    hooks: list[HookSpec] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": sanitize_terminal_text(self.description),
            "enabled": self.enabled,
            "source": self.source,
            "skill_count": len(self.skills),
            "command_count": len(self.commands),
            "hook_count": len(self.hooks),
        }


class PluginRegistry:
    """Discovers and inspects declarative EM Harness plugins."""

    def __init__(self, *, harness_home: Path, workspace: Path) -> None:
        self.harness_home = harness_home.expanduser().resolve()
        self.workspace = workspace.expanduser().resolve()

    def set_workspace(self, workspace: Path) -> None:
        self.workspace = workspace.expanduser().resolve()

    def _scan_dir(self, base_dir: Path, *, source: str) -> list[PluginManifest]:
        if not base_dir.is_dir():
            return []
        found: list[PluginManifest] = []
        for entry in sorted(base_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            manifest_file = entry / "plugin.json"
            if not manifest_file.is_file():
                continue
            try:
                raw = json.loads(manifest_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or entry.name).strip()
            if not name:
                continue
            skills: dict[str, str] = {}
            skills_dir = entry / "skills"
            if skills_dir.is_dir():
                for sf in sorted(skills_dir.glob("*.md"), key=lambda p: p.name):
                    try:
                        body = sf.read_text(encoding="utf-8").strip()
                        if body:
                            skills[f"{name}:{sf.stem}"] = body
                    except OSError:
                        continue

            commands: dict[str, str] = {}
            raw_cmds = raw.get("commands")
            if isinstance(raw_cmds, dict):
                for k, v in raw_cmds.items():
                    if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                        commands[k.strip().lstrip("/")] = v.strip()

            hooks: list[HookSpec] = []
            raw_hooks = raw.get("hooks")
            if isinstance(raw_hooks, list):
                for h in raw_hooks:
                    if not isinstance(h, dict):
                        continue
                    ev = str(h.get("event") or "")
                    cmd = h.get("command")
                    if ev in VALID_HOOK_EVENTS and isinstance(cmd, list) and cmd:
                        hooks.append(
                            HookSpec(
                                event=ev,  # type: ignore[arg-type]
                                command=[str(x) for x in cmd],
                                matcher=str(h.get("matcher") or ""),
                                source=f"plugin:{name}",
                                enabled=bool(h.get("enabled", True)),
                            )
                        )

            found.append(
                PluginManifest(
                    name=name,
                    version=str(raw.get("version") or "0.1.0"),
                    description=str(raw.get("description") or ""),
                    enabled=bool(raw.get("enabled", True)),
                    source=source,
                    root_dir=entry.resolve(),
                    skills=skills,
                    commands=commands,
                    hooks=hooks,
                )
            )
        return found

    def discover(self) -> list[PluginManifest]:
        plugins_by_name: dict[str, PluginManifest] = {}
        for plg in self._scan_dir(self.harness_home / "plugins", source="user"):
            plugins_by_name[plg.name] = plg
        for plg in self._scan_dir(self.workspace / ".em-harness" / "plugins", source="workspace"):
            plugins_by_name[plg.name] = plg
        return list(plugins_by_name.values())

    def enabled_skills(self) -> dict[str, str]:
        merged: dict[str, str] = {}
        for plg in self.discover():
            if plg.enabled:
                merged.update(plg.skills)
        return merged

    def enabled_hooks(self) -> list[HookSpec]:
        hooks: list[HookSpec] = []
        for plg in self.discover():
            if plg.enabled:
                hooks.extend(plg.hooks)
        return hooks

    def resolve_command_macro(self, cmd_name: str) -> str | None:
        key = cmd_name.strip().lstrip("/")
        for plg in self.discover():
            if plg.enabled and key in plg.commands:
                return plg.commands[key]
        return None
