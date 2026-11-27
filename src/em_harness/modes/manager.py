"""Mode workspace manager enforcing hard context isolation and MCP server lifecycles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from em_harness.llm.base import Message, ToolDefinition
from em_harness.mcp.manager import MCPServerManager
from em_harness.modes.builtin import BASE_MODE, CUSTOMIZATION_MODE
from em_harness.modes.models import MCPServerConfig, ModeBundle, ModeMetadata, ToolManifest
from em_harness.security.policy import IMMUTABLE_MODES, SecurityPolicy
from em_harness.security.secrets import SecretVault
from em_harness.security.staging import StagingBuffer
from em_harness.versioning.git_store import DulwichConfigStore


class ModeManager:
    """Manages active mode state, lazy resource loading, context wipes, and staged edits."""

    def __init__(
        self,
        *,
        harness_home: Path,
        workspace: Path,
        vault: SecretVault,
        git_store: DulwichConfigStore,
        mcp_manager: MCPServerManager | None = None,
    ) -> None:
        self.harness_home = harness_home.resolve()
        self.workspace = workspace.resolve()
        self.vault = vault
        self.git_store = git_store
        self.policy = SecurityPolicy(self.harness_home)
        self.staging = StagingBuffer(self.policy)
        self.mcp_manager = mcp_manager or MCPServerManager(workspace=self.workspace, vault=self.vault)

        self.active_mode: ModeBundle = BASE_MODE
        self.conversation: list[Message] = []
        self.context_wipe_count: int = 0

    def list_modes(self) -> list[ModeMetadata]:
        modes: list[ModeMetadata] = [BASE_MODE.metadata, CUSTOMIZATION_MODE.metadata]
        modes_dir = self.harness_home / "modes"
        if not modes_dir.exists():
            return modes
        for child in sorted(modes_dir.iterdir()):
            if not child.is_dir() or child.name in IMMUTABLE_MODES:
                continue
            meta_file = child / "mode.json"
            if meta_file.exists():
                try:
                    meta = ModeMetadata.model_validate_json(meta_file.read_text(encoding="utf-8"))
                    meta.immutable = False
                    modes.append(meta)
                except Exception:
                    modes.append(
                        ModeMetadata(
                            name=child.name,
                            description="Custom mode (invalid mode.json metadata)",
                            immutable=False,
                        )
                    )
        return modes

    def load_mode(self, mode_name: str) -> ModeBundle:
        """Lazy-load mode resources. Hardcoded modes ignore any disk overrides."""
        name = mode_name.strip().lower()
        if name == "base":
            return BASE_MODE
        if name == "customization":
            return CUSTOMIZATION_MODE

        mode_dir = self.harness_home / "modes" / name
        if not mode_dir.is_dir():
            raise FileNotFoundError(f"Mode {name!r} does not exist.")

        meta_path = mode_dir / "mode.json"
        metadata = (
            ModeMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists()
            else ModeMetadata(name=name, description="Custom workspace mode", immutable=False)
        )
        metadata.immutable = False

        prompt_path = mode_dir / "system_prompt.md"
        system_prompt = (
            prompt_path.read_text(encoding="utf-8")
            if prompt_path.exists()
            else f"You are operating in EM Harness mode '{name}'."
        )

        mcp_servers: dict[str, MCPServerConfig] = {}
        mcp_path = mode_dir / "mcpservers.json"
        if mcp_path.exists():
            raw_mcp = json.loads(mcp_path.read_text(encoding="utf-8"))
            for srv_name, srv_cfg in (raw_mcp.get("mcpServers") or {}).items():
                mcp_servers[str(srv_name)] = MCPServerConfig.model_validate(srv_cfg)

        skills: dict[str, str] = {}
        skills_dir = mode_dir / "skills"
        if skills_dir.is_dir():
            for skill_file in sorted(skills_dir.glob("*.md")):
                skills[skill_file.stem] = skill_file.read_text(encoding="utf-8")

        tools: dict[str, tuple[ToolManifest, Path]] = {}
        tools_dir = mode_dir / "tools"
        if tools_dir.is_dir():
            for manifest_file in sorted(tools_dir.glob("*.json")):
                manifest = ToolManifest.model_validate_json(
                    manifest_file.read_text(encoding="utf-8")
                )
                script_path = tools_dir / manifest.entrypoint
                if script_path.is_file():
                    tools[manifest.name] = (manifest, script_path)

        return ModeBundle(
            metadata=metadata,
            system_prompt=system_prompt,
            mcp_servers=mcp_servers,
            skills=skills,
            tools=tools,
        )

    async def switch_mode(self, target_mode_name: str, *, user_approved: bool) -> ModeBundle:
        """Switch active mode ONLY with explicit user approval.

        - Shuts down previous mode's MCP servers cleanly.
        - Enforces HARD CONTEXT ISOLATION (wipes conversation history) on entering customization.
        - Starts only the new mode's MCP servers.
        """
        if not user_approved:
            raise PermissionError("Mode switch requires explicit user approval in the confirmation modal.")

        next_bundle = self.load_mode(target_mode_name)

        # Cleanly shut down outgoing mode's MCP servers
        await self.mcp_manager.shutdown_all()

        # Mandatory Security Rule #1: Hard Context Isolation on entering customization mode
        if next_bundle.metadata.name == "customization":
            self.conversation.clear()
            self.staging.clear()
            self.context_wipe_count += 1
        elif self.active_mode.metadata.name == "customization":
            # Also discard unapplied staging changes when leaving customization mode
            self.staging.clear()

        self.active_mode = next_bundle

        # Start only the incoming mode's MCP servers (base & customization have zero)
        if next_bundle.mcp_servers:
            await self.mcp_manager.start_servers(next_bundle.mcp_servers)

        return next_bundle

    def compose_system_prompt(self) -> str:
        """Assemble active mode system prompt plus any loaded skill markdown docs."""
        sections = [self.active_mode.system_prompt]
        if self.active_mode.skills:
            sections.append("## Mode Skills")
            for skill_name, skill_body in self.active_mode.skills.items():
                sections.append(f"### Skill: {skill_name}\n{skill_body}")
        return "\n\n".join(sections)

    def get_available_tools(self) -> list[ToolDefinition]:
        """Return tool definitions exposed to the LLM for the currently active mode."""
        tools: list[ToolDefinition] = [
            ToolDefinition(
                name="request_mode_switch",
                description="Request switching EM Harness to another mode (requires explicit user modal approval).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "target_mode": {"type": "string", "description": "Name of the target mode"},
                        "reason": {"type": "string", "description": "Short rationale shown to the user"},
                    },
                    "required": ["target_mode", "reason"],
                },
            )
        ]

        if self.active_mode.metadata.name == "base":
            # Base mode has NO built-in tools and NO MCP servers
            return tools

        if self.active_mode.metadata.name == "customization":
            tools.append(
                ToolDefinition(
                    name="stage_mode_file",
                    description=(
                        "Stage a file edit for another mode (never base/customization). "
                        "Changes are reviewed in a protected diff modal before touching disk."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "mode_name": {"type": "string"},
                            "relative_path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["mode_name", "relative_path", "content"],
                    },
                )
            )
            return tools

        # Custom mode tools
        for manifest, _script in self.active_mode.tools.values():
            tools.append(
                ToolDefinition(
                    name=manifest.name,
                    description=manifest.description,
                    input_schema=dict(manifest.input_schema),
                )
            )
        return tools

    def stage_customization_edit(
        self, *, mode_name: str, relative_path: str, content: str
    ) -> dict[str, Any]:
        if self.active_mode.metadata.name != "customization":
            raise PermissionError("Staging edits is only permitted in customization mode.")
        change = self.staging.stage_write(mode_name, relative_path, content)
        return {
            "status": "staged",
            "mode_name": change.mode_name,
            "relative_path": change.relative_path,
            "action": change.action,
        }
