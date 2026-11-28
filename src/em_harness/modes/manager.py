"""Mode workspace manager enforcing hard context isolation, multi-step tools, and idle unloading."""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from em_harness.llm.base import LLMProvider, Message, ToolCall, ToolDefinition
from em_harness.mcp.manager import MCPServerManager
from em_harness.modes.builtin import BASE_MODE, CUSTOMIZATION_MODE
from em_harness.modes.models import MCPServerConfig, ModeBundle, ModeMetadata, ToolManifest
from em_harness.security.policy import IMMUTABLE_MODES, SecurityPolicy
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault
from em_harness.security.staging import StagingBuffer
from em_harness.versioning.git_store import DulwichConfigStore

MAX_AGENT_TOOL_ROUNDS = 12


@dataclass(slots=True)
class AgentTurnResult:
    """Outcome of a complete multi-step agent turn (including tool calls & UI actions)."""

    final_text: str
    thinking_blocks: list[str] = field(default_factory=list)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    requested_mode_switch: tuple[str, str] | None = None
    should_open_diff_review: bool = False
    usage: dict[str, int] = field(default_factory=dict)


class ModeManager:
    """Manages active mode state, lazy resource loading, context wipes, tool execution, and unloading."""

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
        self._sandbox_runner: Any | None = None

    def set_workspace(self, new_workspace: Path) -> None:
        """Update canonical workspace and unload stale sandbox runner."""
        self.workspace = new_workspace.resolve()
        self.mcp_manager.workspace = self.workspace
        self._sandbox_runner = None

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
            else:
                modes.append(
                    ModeMetadata(
                        name=child.name,
                        description="Custom mode",
                        immutable=False,
                    )
                )
        return modes

    def list_mode_files(self, mode_name: str) -> list[str]:
        """List files inside a non-immutable mode directory (guarded by SecurityPolicy)."""
        safe_mode = self.policy.validate_target_mode_name(mode_name)
        mode_dir = self.harness_home / "modes" / safe_mode
        if not mode_dir.is_dir():
            return []
        found: list[str] = []
        for path in sorted(mode_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(mode_dir).as_posix()
                try:
                    self.policy.assert_customization_target_allowed(safe_mode, rel)
                    found.append(rel)
                except Exception:
                    continue
        return found

    def read_mode_file(self, mode_name: str, relative_path: str) -> str:
        """Read a file from a non-immutable mode (strictly blocked for base/customization/vault)."""
        if self.active_mode.metadata.name != "customization":
            raise PermissionError("Reading mode files directly is only permitted in customization mode.")
        target = self.policy.assert_customization_target_allowed(mode_name, relative_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: modes/{mode_name}/{relative_path}")
        return target.read_text(encoding="utf-8")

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

    def unload_idle_resources(self) -> list[str]:
        """Release lazy runtime objects not needed by the currently active mode."""
        unloaded: list[str] = []
        if self._sandbox_runner is not None and not self.active_mode.tools:
            self._sandbox_runner = None
            unloaded.append("monty_sandbox_runner")
        if self.active_mode.metadata.name != "customization" and not self.staging.build_review().is_empty:
            self.staging.clear()
            unloaded.append("stale_staging_buffer")
        return unloaded

    async def switch_mode(self, target_mode_name: str, *, user_approved: bool) -> ModeBundle:
        """Switch active mode ONLY with explicit user approval.

        - Shuts down previous mode's MCP servers cleanly.
        - Unloads outgoing mode bundle & idle sandbox runner.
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
            self.staging.clear()

        # Swap active bundle so outgoing skills/prompts/tools are eligible for GC immediately
        self.active_mode = next_bundle
        if not next_bundle.tools:
            self._sandbox_runner = None

        # Start only the incoming mode's MCP servers (base & customization have zero)
        if next_bundle.mcp_servers:
            await self.mcp_manager.start_servers(next_bundle.mcp_servers)

        gc.collect()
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
            tools.extend(
                [
                    ToolDefinition(
                        name="list_modes",
                        description=(
                            "List all installed agent modes and the files inside non-immutable custom modes."
                        ),
                        input_schema={"type": "object", "properties": {}},
                    ),
                    ToolDefinition(
                        name="read_mode_file",
                        description=(
                            "Read an existing file inside a non-immutable mode "
                            "(mode.json, system_prompt.md, mcpservers.json, skills/*, tools/*)."
                        ),
                        input_schema={
                            "type": "object",
                            "properties": {
                                "mode_name": {"type": "string", "description": "Target custom mode name"},
                                "relative_path": {"type": "string", "description": "Relative file path inside the mode"},
                            },
                            "required": ["mode_name", "relative_path"],
                        },
                    ),
                    ToolDefinition(
                        name="stage_mode_file",
                        description=(
                            "Stage creating or updating a file for a new or existing custom mode "
                            "(never base/customization). Use this to create mode.json, system_prompt.md, "
                            "mcpservers.json, skills/*.md, tools/*.json, and tools/*.py."
                        ),
                        input_schema={
                            "type": "object",
                            "properties": {
                                "mode_name": {"type": "string", "description": "Lowercase mode name (2-32 chars)"},
                                "relative_path": {"type": "string", "description": "Path inside mode directory"},
                                "content": {"type": "string", "description": "Complete UTF-8 file content"},
                            },
                            "required": ["mode_name", "relative_path", "content"],
                        },
                    ),
                    ToolDefinition(
                        name="stage_delete_mode_file",
                        description="Stage deleting an existing file from a non-immutable custom mode.",
                        input_schema={
                            "type": "object",
                            "properties": {
                                "mode_name": {"type": "string"},
                                "relative_path": {"type": "string"},
                            },
                            "required": ["mode_name", "relative_path"],
                        },
                    ),
                    ToolDefinition(
                        name="list_staged_changes",
                        description="List all files currently staged in memory awaiting user diff review.",
                        input_schema={"type": "object", "properties": {}},
                    ),
                    ToolDefinition(
                        name="open_diff_review",
                        description=(
                            "Open the protected TUI Diff Approval modal so the user can inspect and "
                            "approve/commit all staged changes."
                        ),
                        input_schema={"type": "object", "properties": {}},
                    ),
                ]
            )
            return tools

        # Custom mode sandboxed Python tools
        for manifest, _script in self.active_mode.tools.values():
            tools.append(
                ToolDefinition(
                    name=manifest.name,
                    description=manifest.description,
                    input_schema=dict(manifest.input_schema),
                )
            )
        return tools

    def _validate_staged_content(self, relative_path: str, content: str) -> None:
        norm = relative_path.replace("\\", "/").lstrip("/")
        if norm == "mode.json":
            ModeMetadata.model_validate_json(content)
        elif norm == "mcpservers.json":
            parsed = json.loads(content)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("mcpServers"), dict):
                raise ValueError("mcpservers.json must be a JSON object with a top-level 'mcpServers' object.")
            for _name, cfg in parsed["mcpServers"].items():
                MCPServerConfig.model_validate(cfg)
        elif norm.startswith("tools/") and norm.endswith(".json"):
            ToolManifest.model_validate_json(content)

    def stage_customization_edit(
        self, *, mode_name: str, relative_path: str, content: str
    ) -> dict[str, Any]:
        if self.active_mode.metadata.name != "customization":
            raise PermissionError("Staging edits is only permitted in customization mode.")
        self._validate_staged_content(relative_path, content)
        change = self.staging.stage_write(mode_name, relative_path, content)
        return {
            "status": "staged",
            "mode_name": change.mode_name,
            "relative_path": change.relative_path,
            "action": change.action,
        }

    def stage_customization_delete(self, *, mode_name: str, relative_path: str) -> dict[str, Any]:
        if self.active_mode.metadata.name != "customization":
            raise PermissionError("Staging deletions is only permitted in customization mode.")
        change = self.staging.stage_delete(mode_name, relative_path)
        return {
            "status": "staged_delete",
            "mode_name": change.mode_name,
            "relative_path": change.relative_path,
            "action": change.action,
        }

    def _get_sandbox_runner(self, *, timeout_seconds: float, max_memory_mb: int) -> Any:
        if self._sandbox_runner is None:
            from em_harness.sandbox.monty_runner import MontySandboxRunner

            self._sandbox_runner = MontySandboxRunner(
                workspace=self.workspace,
                timeout_seconds=timeout_seconds,
                max_memory_mb=max_memory_mb,
            )
        return self._sandbox_runner

    def execute_tool_call(
        self,
        call: ToolCall,
        *,
        tool_timeout_seconds: float = 5.0,
        tool_max_memory_mb: int = 64,
    ) -> dict[str, Any]:
        """Execute a single normalized tool call under active-mode security boundaries."""
        name = call.name
        args = call.arguments or {}

        if name == "request_mode_switch":
            target = str(args.get("target_mode", "base"))
            reason = str(args.get("reason", "Agent requested mode switch"))
            return {
                "status": "approval_required",
                "target_mode": target,
                "reason": reason,
                "__ui_action__": "mode_switch",
            }

        # Customization mode meta-builder tools
        if self.active_mode.metadata.name == "customization":
            if name == "list_modes":
                modes_payload = []
                for meta in self.list_modes():
                    entry: dict[str, Any] = {
                        "name": meta.name,
                        "description": meta.description,
                        "immutable": meta.immutable,
                        "allowed_capabilities": meta.allowed_capabilities,
                    }
                    if not meta.immutable:
                        entry["files"] = self.list_mode_files(meta.name)
                    modes_payload.append(entry)
                return {"modes": modes_payload}

            if name == "read_mode_file":
                content = self.read_mode_file(
                    str(args.get("mode_name", "")),
                    str(args.get("relative_path", "")),
                )
                return {
                    "mode_name": str(args.get("mode_name", "")),
                    "relative_path": str(args.get("relative_path", "")),
                    "content": self.vault.redact(content),
                }

            if name == "stage_mode_file":
                return self.stage_customization_edit(
                    mode_name=str(args.get("mode_name", "")),
                    relative_path=str(args.get("relative_path", "")),
                    content=str(args.get("content", "")),
                )

            if name == "stage_delete_mode_file":
                return self.stage_customization_delete(
                    mode_name=str(args.get("mode_name", "")),
                    relative_path=str(args.get("relative_path", "")),
                )

            if name == "list_staged_changes":
                return {"staged": self.staging.list_staged()}

            if name == "open_diff_review":
                staged = self.staging.list_staged()
                if not staged:
                    return {"status": "empty", "message": "No files are staged yet."}
                return {
                    "status": "review_modal_requested",
                    "staged_count": len(staged),
                    "__ui_action__": "open_diff_review",
                }

            raise PermissionError(f"Tool {name!r} is not available in customization mode.")

        if self.active_mode.metadata.name == "base":
            raise PermissionError("base mode has zero tools and cannot execute custom tools.")

        # Custom mode sandboxed Python tools
        if name in self.active_mode.tools:
            manifest, script_path = self.active_mode.tools[name]
            mode_caps = set(self.active_mode.metadata.allowed_capabilities)
            tool_caps = set(manifest.capabilities)
            # Least privilege: only capabilities granted by BOTH mode.json and tool manifest
            effective_caps = mode_caps & tool_caps
            runner = self._get_sandbox_runner(
                timeout_seconds=tool_timeout_seconds,
                max_memory_mb=tool_max_memory_mb,
            )
            result = runner.execute(
                code=script_path.read_text(encoding="utf-8"),
                inputs=dict(args),
                allowed_capabilities=effective_caps,
            )
            return {
                "output": sanitize_terminal_text(self.vault.redact(str(result.output))),
                "capabilities_used": result.capabilities_used,
            }

        raise KeyError(f"Unknown tool {name!r} in active mode {self.active_mode.metadata.name!r}.")

    async def run_agent_turn(
        self,
        *,
        provider: LLMProvider,
        tool_timeout_seconds: float = 5.0,
        tool_max_memory_mb: int = 64,
        max_rounds: int = MAX_AGENT_TOOL_ROUNDS,
        on_thinking: Callable[[str], None] | None = None,
        on_tool_event: Callable[[str, dict[str, Any]], None] | None = None,
        on_message_appended: Callable[[Message], None] | None = None,
    ) -> AgentTurnResult:
        """Run a full multi-step LLM + tool-calling loop until completion or HITL pause."""
        result = AgentTurnResult(final_text="")

        for _round in range(max(1, max_rounds)):
            response = await provider.complete(
                system_prompt=self.compose_system_prompt(),
                messages=self.conversation,
                tools=self.get_available_tools(),
            )
            if response.usage:
                result.usage = dict(response.usage)

            clean_thinking = (
                sanitize_terminal_text(self.vault.redact(response.thinking))
                if response.thinking
                else ""
            )
            clean_content = (
                sanitize_terminal_text(self.vault.redact(response.content))
                if response.content
                else ""
            )

            if clean_thinking:
                result.thinking_blocks.append(clean_thinking)
                if on_thinking:
                    on_thinking(clean_thinking)

            # ALWAYS record assistant turn when content OR tool_calls are present
            if clean_content or response.tool_calls:
                assistant_msg = Message(
                    role="assistant",
                    content=clean_content,
                    thinking=clean_thinking,
                    tool_calls=list(response.tool_calls),
                )
                self.conversation.append(assistant_msg)
                if on_message_appended:
                    on_message_appended(assistant_msg)

            if clean_content:
                result.final_text = clean_content

            if not response.tool_calls:
                break

            pause_for_hitl = False
            for call in response.tool_calls:
                try:
                    outcome = self.execute_tool_call(
                        call,
                        tool_timeout_seconds=tool_timeout_seconds,
                        tool_max_memory_mb=tool_max_memory_mb,
                    )
                except Exception as exc:
                    outcome = {
                        "error": sanitize_terminal_text(self.vault.redact(str(exc))),
                    }

                ui_action = outcome.pop("__ui_action__", None)
                if ui_action == "mode_switch":
                    result.requested_mode_switch = (
                        str(outcome.get("target_mode", "base")),
                        str(outcome.get("reason", "Agent requested mode switch")),
                    )
                    pause_for_hitl = True
                elif ui_action == "open_diff_review":
                    result.should_open_diff_review = True
                    pause_for_hitl = True

                result.tool_events.append({"tool": call.name, "outcome": outcome})
                if on_tool_event:
                    on_tool_event(call.name, outcome)

                tool_msg = Message(
                    role="tool",
                    content=json.dumps(outcome, ensure_ascii=False),
                    tool_call_id=call.id,
                    tool_name=call.name,
                )
                self.conversation.append(tool_msg)
                if on_message_appended:
                    on_message_appended(tool_msg)

            if pause_for_hitl:
                break

        # If customization mode staged files in this turn, prompt review automatically
        if (
            self.active_mode.metadata.name == "customization"
            and not self.staging.build_review().is_empty
            and any(ev["tool"] in ("stage_mode_file", "stage_delete_mode_file") for ev in result.tool_events)
        ):
            result.should_open_diff_review = True

        return result
