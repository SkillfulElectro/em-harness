"""Mode workspace manager enforcing hard context isolation, multi-step tools, and idle unloading."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
import re
import shutil
import time
from collections.abc import Awaitable, Callable
from typing import Any

from em_harness.attachments import hydrate_messages_attachments
from em_harness.llm.base import LLMProvider, Message, StreamChunk, ToolCall, ToolDefinition
from em_harness.llm.caching import canonicalize_tool_definitions
from em_harness.llm.conversation import (
    DeleteMessageResult,
    EditMessageResult,
    delete_message_at,
    edit_message_at,
    new_message_id,
)
from em_harness.mcp.manager import MCPServerManager
from em_harness.modes.builtin import (
    AGENT_MODE,
    BASE_MODE,
    CUSTOMIZATION_MODE,
    DOCUMENTS_MODE,
    EXPLORER_MODE,
    FREEHAND_MODE,
    MANAGER_MODE,
)
from em_harness.modes.models import (
    MCPServerConfig,
    ModeBundle,
    ModeMetadata,
    ModeResourceInventory,
    ModeUserOverride,
    ToolManifest,
)
from em_harness.modes.skill_loader import (
    discover_skill_resources,
    ensure_skill_frontmatter,
    extract_skill_spec,
    resolve_skill_input,
    should_auto_activate_skill,
)
from em_harness.security.approval import (
    SAFE_FILESYSTEM_TOOLS,
    ApprovalPolicy,
    ToolSafetyInfo,
    requires_user_approval,
)
from em_harness.security.policy import IMMUTABLE_MODES, VALID_MODE_NAME_RE, SecurityPolicy
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault
from em_harness.security.staging import StagingBuffer
from em_harness.tools.fetch import FETCH_TOOL_DEFINITION, run_fetch_tool
from em_harness.tools.documents import DocumentToolkit
from em_harness.tools.codegraph import CODEGRAPH_TOOLS, CodeGraphToolkit
from em_harness.tools.filesystem import FilesystemToolkit
from em_harness.tools.todo import TODO_TOOLS, TodoToolkit
from em_harness.tools.markitdown_tool import MARKITDOWN_TOOL_DEFINITION, run_markitdown_tool
from em_harness.tools.shell import FREEHAND_SHELL_TOOL_DEFINITION, SHELL_TOOL_DEFINITION, run_shell_tool
from em_harness.tools.subagent import SPAWN_SUBAGENT_TOOL_DEFINITION, run_spawn_subagent_tool
from em_harness.history.session_search import SESSION_SEARCH_TOOL_DEFINITION, SessionSearchIndex
from em_harness.runtime.curated_memory import MEMORY_MANAGE_TOOL_DEFINITION, CuratedMemoryStore
from em_harness.runtime.freehand import CONTEXT_MANAGE_TOOL_DEFINITION, TurnMeter, execute_context_manage
from em_harness.runtime.hermes_rsi import (
    SKILL_MANAGE_TOOL_DEFINITION,
    HermesSkillStore,
    LearningLoopNudger,
)
from em_harness.tools.team import TEAM_TOOL_DEFINITIONS, TEAM_TOOL_NAMES, run_team_tool
from em_harness.versioning.git_store import DulwichConfigStore

MAX_AGENT_TOOL_ROUNDS = 24
_VALID_RESOURCE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")

_BUILTIN_MODE_MAP: dict[str, ModeBundle] = {
    "base": BASE_MODE,
    "agent": AGENT_MODE,
    "documents": DOCUMENTS_MODE,
    "explorer": EXPLORER_MODE,
    "freehand": FREEHAND_MODE,
    "manager": MANAGER_MODE,
    "customization": CUSTOMIZATION_MODE,
}
_DOCUMENTS_FS_HELPER_TOOLS: tuple[str, ...] = (
    "list_directory",
    "search_files",
    "get_file_info",
    "read_text_file",
    "write_file",
)


@dataclass(slots=True)
class AgentTurnResult:
    """Outcome of a complete multi-step agent turn (including tool calls & UI actions)."""

    final_text: str
    thinking_blocks: list[str] = field(default_factory=list)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    requested_mode_switch: tuple[str, str] | None = None
    should_open_diff_review: bool = False
    usage: dict[str, int] = field(default_factory=dict)
    meter_snapshot: dict[str, Any] = field(default_factory=dict)
    learning_nudge: str = ""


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
        nesting_depth: int = 0,
    ) -> None:
        self.harness_home = harness_home.resolve()
        self.workspace = workspace.resolve()
        self.vault = vault
        self.git_store = git_store
        self.nesting_depth = max(0, int(nesting_depth))
        self.policy = SecurityPolicy(self.harness_home, vault_dir=self.vault.vault_dir)
        self.staging = StagingBuffer(self.policy)
        self.mcp_manager = mcp_manager or MCPServerManager(workspace=self.workspace, vault=self.vault)

        self.conversation: list[Message] = []
        self.context_wipe_count: int = 0
        self._sandbox_runner: Any | None = None
        self._fs_toolkit: FilesystemToolkit | None = None
        self._doc_toolkit: DocumentToolkit | None = None
        self._codegraph_toolkit: CodeGraphToolkit | None = None
        self._todo_toolkit: TodoToolkit | None = None
        self._hook_manager: Any | None = None
        self._checkpoint_manager: Any | None = None
        self._plugin_registry: Any | None = None
        self._rsi_archive: Any | None = None
        self._oci_store: Any | None = None
        self._rootfs_runner: Any | None = None
        self._workspace_image: str | None = None
        self._cta_distiller: Any | None = None
        self._eval_gate: Any | None = None
        self._team_orchestrator: Any | None = None
        self._team_status_callback: Callable[[Any], None] | None = None
        self._shared_workspace_locks: Any | None = None
        self._team_agent_id: str | None = None
        self._workspace_session_id: str = "default"
        self._mode_lifecycle_lock: asyncio.Lock | None = None
        self.thermal_guard: Any | None = None
        self._curated_memory: CuratedMemoryStore | None = None
        self._hermes_skills: HermesSkillStore | None = None
        self._session_search: SessionSearchIndex | None = None
        self._turn_meter: TurnMeter | None = None
        self._learning_nudger: LearningLoopNudger = LearningLoopNudger()
        self.active_mode: ModeBundle = self.load_mode("base")

    def _get_mode_lifecycle_lock(self) -> asyncio.Lock:
        if self._mode_lifecycle_lock is None:
            self._mode_lifecycle_lock = asyncio.Lock()
        return self._mode_lifecycle_lock

    @property
    def _overrides_path(self) -> Path:
        return self.harness_home / "mode_overrides.json"

    def _load_builtin_overrides(self) -> dict[str, ModeUserOverride]:
        if not self._overrides_path.is_file():
            return {}
        try:
            raw = json.loads(self._overrides_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(raw, dict):
            return {}
        out: dict[str, ModeUserOverride] = {}
        for mode_name, payload in raw.items():
            key = str(mode_name).strip().lower()
            if key not in IMMUTABLE_MODES or not isinstance(payload, dict):
                continue
            try:
                out[key] = ModeUserOverride.model_validate(payload)
            except Exception:
                continue
        return out

    def _save_builtin_overrides(self, overrides: dict[str, ModeUserOverride]) -> None:
        self.harness_home.mkdir(parents=True, exist_ok=True)
        serialized = {
            name: ov.model_dump(mode="json")
            for name, ov in sorted(overrides.items())
            if name in IMMUTABLE_MODES
        }
        if not serialized:
            if self._overrides_path.exists():
                self._overrides_path.unlink()
            return
        self._overrides_path.write_text(
            json.dumps(serialized, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _customization_tool_definitions(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name="list_modes",
                description="List all installed modes and files inside non-immutable custom modes.",
                input_schema={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="read_mode_file",
                description="Read a file inside a non-immutable custom mode directory.",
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
                name="stage_mode_file",
                description=(
                    "Stage creating or updating a file in a custom mode (mode.json, system_prompt.md, "
                    "mcpservers.json, skills/<name>.md, tools/<name>.json, tools/<name>.py)."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "mode_name": {"type": "string", "description": "Target custom mode name"},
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
            ToolDefinition(
                name="get_cta_digest",
                description=(
                    "Stream sessions/*.jsonl line-by-line to produce a bounded (<=32 KiB) "
                    "anonymized Contrastive Trajectory Analysis digest pairing recurring tool failures "
                    "with successful turns (preserves hard context isolation)."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "max_sessions": {"type": "integer", "minimum": 1, "maximum": 100},
                        "mode_filter": {"type": "string"},
                    },
                },
            ),
            ToolDefinition(
                name="find_dead_mode_assets",
                description=(
                    "Identify unused custom skills and custom tools in a user mode based on "
                    "streamed session usage counts for RRSI structural pruning."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "mode_name": {"type": "string"},
                        "min_uses": {"type": "integer", "minimum": 1, "default": 1},
                    },
                    "required": ["mode_name"],
                },
            ),
            ToolDefinition(
                name="run_mode_eval",
                description=(
                    "Run deterministic ModularRSI Validation Gate checks on a mode inside the active workspace."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "mode_name": {"type": "string"},
                    },
                    "required": ["mode_name"],
                },
            ),
            ToolDefinition(
                name="get_rsi_archive",
                description=(
                    "Inspect the persistent RRSI evolution archive, recent cycle outcomes, and Pareto frontier."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "mode_name": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    },
                },
            ),
            ToolDefinition(
                name="compute_rsi_novelty",
                description=(
                    "Compute ModularRSI module novelty scores and annealed edit budget for a target mode "
                    "to guide unexplored self-improvement trajectories."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "mode_name": {"type": "string"},
                    },
                    "required": ["mode_name"],
                },
            ),
            ToolDefinition(
                name="stage_prune_dead_assets",
                description=(
                    "Stage deletion of unused custom skills and custom tools in a user mode (RRSI structural pruner)."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "mode_name": {"type": "string"},
                        "min_uses": {"type": "integer", "minimum": 1, "default": 1},
                    },
                    "required": ["mode_name"],
                },
            ),
        ]

    def _all_builtin_tool_definitions(self) -> dict[str, ToolDefinition]:
        defs: dict[str, ToolDefinition] = {
            MARKITDOWN_TOOL_DEFINITION.name: MARKITDOWN_TOOL_DEFINITION,
            FETCH_TOOL_DEFINITION.name: FETCH_TOOL_DEFINITION,
            SHELL_TOOL_DEFINITION.name: SHELL_TOOL_DEFINITION,
            SPAWN_SUBAGENT_TOOL_DEFINITION.name: SPAWN_SUBAGENT_TOOL_DEFINITION,
        }
        for td in self._get_fs_toolkit().get_tool_definitions():
            defs[td.name] = td
        for td in self._get_doc_toolkit().get_tool_definitions():
            defs[td.name] = td
        for td in self._get_codegraph_toolkit().get_tool_definitions():
            defs[td.name] = td
        for td in self._get_todo_toolkit().get_tool_definitions():
            defs[td.name] = td
        defs[MEMORY_MANAGE_TOOL_DEFINITION.name] = MEMORY_MANAGE_TOOL_DEFINITION
        defs[SKILL_MANAGE_TOOL_DEFINITION.name] = SKILL_MANAGE_TOOL_DEFINITION
        defs[SESSION_SEARCH_TOOL_DEFINITION.name] = SESSION_SEARCH_TOOL_DEFINITION
        defs[CONTEXT_MANAGE_TOOL_DEFINITION.name] = CONTEXT_MANAGE_TOOL_DEFINITION
        return defs

    def get_curated_memory(self) -> CuratedMemoryStore:
        if self._curated_memory is None:
            self._curated_memory = CuratedMemoryStore(self.harness_home, vault=self.vault)
        return self._curated_memory

    def get_hermes_skills(self) -> HermesSkillStore:
        if self._hermes_skills is None:
            self._hermes_skills = HermesSkillStore(self.harness_home, vault=self.vault)
        return self._hermes_skills

    def get_session_search(self) -> SessionSearchIndex:
        if self._session_search is None:
            self._session_search = SessionSearchIndex(self.harness_home, vault=self.vault)
        return self._session_search

    def get_turn_meter(self) -> TurnMeter:
        if self._turn_meter is None:
            self._turn_meter = TurnMeter()
        return self._turn_meter

    def get_oci_store(self) -> Any:
        if self._oci_store is None:
            from em_harness.sandbox.oci_store import OCIImageStore

            self._oci_store = OCIImageStore(self.harness_home)
        return self._oci_store

    def get_active_rootfs_runner(self) -> Any | None:
        return self._rootfs_runner

    def set_team_status_callback(self, callback: Callable[[Any], None] | None) -> None:
        """Register a live status callback automatically applied to the lazy team orchestrator."""
        self._team_status_callback = callback
        if self._team_orchestrator is not None:
            self._team_orchestrator.set_status_callback(callback)

    def get_team_orchestrator(self) -> Any:
        """Lazily create the Boss/Manager multi-agent orchestrator bound to this workspace."""
        if self._team_orchestrator is None:
            from em_harness.runtime.team_manager import WorkspaceAgentOrchestrator

            self._team_orchestrator = WorkspaceAgentOrchestrator(self)
            if self._team_status_callback is not None:
                self._team_orchestrator.set_status_callback(self._team_status_callback)
        return self._team_orchestrator

    def effective_workspace(self) -> Path:
        """Return active isolated virtual workspace `/workspace` path, or host workspace."""
        if self._rootfs_runner is not None and getattr(self._rootfs_runner, "mount_mode", "isolated") == "isolated":
            return self._rootfs_runner.resolve_workspace_path(".")
        return self.workspace

    def has_virtual_workspace(self) -> bool:
        return self._rootfs_runner is not None and bool(self._workspace_image)

    def set_workspace_image(
        self,
        image_ref: str | None,
        *,
        mount_mode: str = "isolated",
        idle_timeout_seconds: float = 30.0,
        allow_network: bool = False,
        session_id: str | None = None,
        seed_host_workspace: bool = True,
        reuse_existing_upperdir: bool = True,
    ) -> Any | None:
        """Select a daemonless OCI workspace image (or None to return to host directory)."""
        if self._rootfs_runner is not None:
            self._rootfs_runner.close(delete_upperdir=False)
            self._rootfs_runner = None
        # Drop cached toolkits so they re-bind lazily to the newly active workspace & free memory
        self._fs_toolkit = None
        self._doc_toolkit = None
        if not image_ref or image_ref.strip().lower() in {"host", "none"}:
            self._workspace_image = None
            self._workspace_session_id = "default"
            return None

        cleaned_ref = image_ref.strip()
        store = self.get_oci_store()
        meta = store.get_image(cleaned_ref)
        if meta is None and cleaned_ref.startswith("ubuntu"):
            meta = store.ensure_default_ubuntu(allow_network=allow_network)
        if meta is None:
            raise FileNotFoundError(
                f"OCI workspace image {cleaned_ref!r} not found. Import a .tar or pull it first."
            )
        from em_harness.sandbox.rootfs_runner import RootfsRunner

        ws_sid = (session_id or self._workspace_session_id or "default").strip() or "default"
        self._workspace_session_id = ws_sid
        self._workspace_image = meta.full_ref
        self._rootfs_runner = RootfsRunner(
            image_store=store,
            image_ref=meta.full_ref,
            vault=self.vault,
            host_workspace=self.workspace if seed_host_workspace else None,
            mount_mode="bind" if mount_mode == "bind" else "isolated",
            idle_timeout_seconds=idle_timeout_seconds,
            session_id=ws_sid,
            seed_host_workspace=seed_host_workspace,
            reuse_existing_upperdir=reuse_existing_upperdir,
        )
        return self._rootfs_runner

    def create_empty_ubuntu_workspace(
        self,
        *,
        session_id: str | None = None,
        image_ref: str = "ubuntu:24.04",
        idle_timeout_seconds: float = 30.0,
        allow_network: bool = False,
    ) -> tuple[Any, Path]:
        """Create and activate a brand-new, empty Ubuntu Docker/OCI virtual workspace (standalone)."""
        import secrets as _secrets

        ws_sid = (session_id or f"ubuntu-{_secrets.token_hex(3)}").strip()
        store = self.get_oci_store()
        meta, upperdir = store.create_empty_ubuntu_workspace(
            session_id=ws_sid,
            image_ref=image_ref,
            allow_network=allow_network,
        )
        runner = self.set_workspace_image(
            meta.full_ref,
            mount_mode="isolated",
            idle_timeout_seconds=idle_timeout_seconds,
            allow_network=False,
            session_id=ws_sid,
            seed_host_workspace=False,
            reuse_existing_upperdir=True,
        )
        return runner, upperdir

    def attach_virtual_workspace(
        self,
        image_ref: str,
        *,
        workspace_id: str,
        mount_mode: str = "isolated",
        idle_timeout_seconds: float = 30.0,
        allow_network: bool = False,
    ) -> Any:
        """Attach an existing virtual workspace (e.g. from another chat) by image_ref & workspace_id."""
        ws_id = workspace_id.strip()
        if not ws_id:
            raise ValueError("workspace_id cannot be empty when attaching an existing virtual workspace.")
        return self.set_workspace_image(
            image_ref,
            mount_mode=mount_mode,
            idle_timeout_seconds=idle_timeout_seconds,
            allow_network=allow_network,
            session_id=ws_id,
            seed_host_workspace=False,
            reuse_existing_upperdir=True,
        )

    def clone_virtual_workspace(
        self,
        image_ref: str,
        *,
        source_workspace_id: str,
        target_workspace_id: str,
        mount_mode: str = "isolated",
        idle_timeout_seconds: float = 30.0,
    ) -> tuple[Any, Path]:
        """Clone an existing virtual workspace upperdir into a fresh independent workspace_id."""
        src_id = source_workspace_id.strip()
        dst_id = target_workspace_id.strip()
        if not src_id or not dst_id:
            raise ValueError("Both source_workspace_id and target_workspace_id are required.")
        store = self.get_oci_store()
        meta = store.get_image(image_ref)
        resolved_ref = meta.full_ref if meta is not None else image_ref.strip()
        cloned_upper = store.clone_workspace_upperdir(
            resolved_ref,
            source_session_id=src_id,
            target_session_id=dst_id,
            overwrite=True,
        )
        runner = self.set_workspace_image(
            resolved_ref,
            mount_mode=mount_mode,
            idle_timeout_seconds=idle_timeout_seconds,
            allow_network=False,
            session_id=dst_id,
            seed_host_workspace=False,
            reuse_existing_upperdir=True,
        )
        return runner, cloned_upper

    def import_workspace_image(
        self,
        tar_path: Path,
        *,
        image_name: str | None = None,
        activate: bool = True,
        session_id: str | None = None,
        idle_timeout_seconds: float = 30.0,
        seed_host_workspace: bool = False,
    ) -> tuple[Any, Any | None]:
        """Import a user's Docker/OCI .tar/.tar.gz image and optionally activate a virtual workspace."""
        import secrets as _secrets

        store = self.get_oci_store()
        meta = store.import_tar(tar_path, image_name=image_name or None)
        runner = None
        if activate:
            ws_sid = (session_id or f"img-{_secrets.token_hex(3)}").strip()
            runner = self.set_workspace_image(
                meta.full_ref,
                mount_mode="isolated",
                idle_timeout_seconds=idle_timeout_seconds,
                allow_network=False,
                session_id=ws_sid,
                seed_host_workspace=seed_host_workspace,
                reuse_existing_upperdir=False,
            )
        return meta, runner

    def export_virtual_workspace(
        self,
        output_tar: Path,
        *,
        image_ref: str | None = None,
        session_id: str | None = None,
        new_tag: str | None = None,
    ) -> Any:
        """Export the active or specified chat's virtual workspace to a docker-load .tar archive."""
        if image_ref is None and session_id is None:
            if self._rootfs_runner is None:
                raise RuntimeError(
                    "Active chat does not use a virtual workspace. Create or attach one first."
                )
            return self._rootfs_runner.snapshot_export(output_tar, new_tag=new_tag)

        store = self.get_oci_store()
        ref = image_ref or self._workspace_image
        if not ref:
            raise RuntimeError("No virtual workspace image specified for export.")
        upper_path = store.workspace_upperdir_path(ref, session_id=session_id or "default")
        return store.export_docker_tar(
            ref,
            output_tar,
            upperdir=upper_path if upper_path.is_dir() else None,
            new_tag=new_tag,
        )

    def create_named_virtual_workspace(
        self,
        *,
        workspace_id: str,
        image_ref: str = "ubuntu:24.04",
        activate: bool = True,
        mount_mode: str = "isolated",
        idle_timeout_seconds: float = 30.0,
        allow_network: bool = False,
    ) -> tuple[Any | None, Path]:
        """Create a named virtual workspace from an image (default ubuntu:24.04) and optionally activate it."""
        import secrets as _secrets

        clean_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", workspace_id.strip()).strip("_")[:48]
        if not clean_id:
            clean_id = f"ws-{_secrets.token_hex(3)}"
        store = self.get_oci_store()
        target_img = image_ref.strip() or "ubuntu:24.04"
        meta = store.get_image(target_img)
        if meta is None:
            meta, upperdir = store.create_empty_ubuntu_workspace(
                session_id=clean_id,
                image_ref=target_img,
                allow_network=allow_network,
            )
        else:
            upperdir = store.create_workspace_upperdir(
                meta.full_ref,
                session_id=clean_id,
                reuse_existing=False,
            )
            ws_rel = (meta.workdir or "/workspace").lstrip("/") or "workspace"
            (upperdir / ws_rel).mkdir(parents=True, exist_ok=True)
        runner = None
        if activate:
            runner = self.set_workspace_image(
                meta.full_ref,
                mount_mode=mount_mode,
                idle_timeout_seconds=idle_timeout_seconds,
                allow_network=False,
                session_id=clean_id,
                seed_host_workspace=False,
                reuse_existing_upperdir=True,
            )
        return runner, upperdir

    def rename_virtual_workspace(
        self,
        image_ref: str,
        *,
        old_workspace_id: str,
        new_workspace_id: str,
        mount_mode: str = "isolated",
        idle_timeout_seconds: float = 30.0,
    ) -> Path:
        """Rename a persisted virtual workspace and rebind runner if it is currently active."""
        store = self.get_oci_store()
        was_active = (
            self.has_virtual_workspace()
            and (self._workspace_image or "") == image_ref.strip()
            and (self._workspace_session_id or "") == old_workspace_id.strip()
        )
        if was_active and self._rootfs_runner is not None:
            self._rootfs_runner.close(delete_upperdir=False)
            self._rootfs_runner = None
        new_upper = store.rename_workspace_upperdir(
            image_ref,
            old_session_id=old_workspace_id,
            new_session_id=new_workspace_id,
        )
        clean_new = re.sub(r"[^a-zA-Z0-9_-]+", "_", new_workspace_id.strip()).strip("_")[:48]
        if was_active:
            self.set_workspace_image(
                image_ref,
                mount_mode=mount_mode,
                idle_timeout_seconds=idle_timeout_seconds,
                allow_network=False,
                session_id=clean_new,
                seed_host_workspace=False,
                reuse_existing_upperdir=True,
            )
        return new_upper

    def delete_virtual_workspace(
        self,
        image_ref: str,
        *,
        workspace_id: str,
    ) -> bool:
        """Delete a virtual workspace from disk (detaching back to host if currently active)."""
        store = self.get_oci_store()
        clean_img = image_ref.strip()
        clean_ws = workspace_id.strip()
        is_active = (
            self.has_virtual_workspace()
            and (self._workspace_image or "") == clean_img
            and (self._workspace_session_id or "") == clean_ws
        )
        if is_active:
            self.set_workspace_image(None)
        upper = store.workspace_upperdir_path(clean_img, session_id=clean_ws)
        return store.delete_workspace_upperdir(upper)

    def get_cta_distiller(self) -> Any:
        if self._cta_distiller is None:
            from em_harness.history.trajectory import ContrastiveTrajectoryDistiller

            self._cta_distiller = ContrastiveTrajectoryDistiller(
                self.harness_home, vault=self.vault
            )
        return self._cta_distiller

    def get_eval_gate(self) -> Any:
        if self._eval_gate is None:
            from em_harness.runtime.eval_gate import EvalGate

            self._eval_gate = EvalGate(harness_home=self.harness_home, workspace=self.workspace)
        return self._eval_gate

    def get_rsi_archive(self) -> Any:
        if self._rsi_archive is None:
            from em_harness.runtime.rsi import RSIArchive

            self._rsi_archive = RSIArchive(self.harness_home)
        return self._rsi_archive

    def get_hook_manager(self) -> Any:
        if self._hook_manager is None:
            from em_harness.runtime.hooks import HookManager

            self._hook_manager = HookManager(
                harness_home=self.harness_home,
                workspace=self.effective_workspace(),
                vault=self.vault,
            )
        else:
            self._hook_manager.set_workspace(self.effective_workspace())
        return self._hook_manager

    def get_checkpoint_manager(self) -> Any:
        if self._checkpoint_manager is None:
            from em_harness.versioning.checkpoints import WorkspaceCheckpointManager

            self._checkpoint_manager = WorkspaceCheckpointManager(
                self.effective_workspace(),
                policy=self.policy,
            )
        else:
            self._checkpoint_manager.set_workspace(self.effective_workspace())
        return self._checkpoint_manager

    def get_plugin_registry(self) -> Any:
        if self._plugin_registry is None:
            from em_harness.runtime.plugins import PluginRegistry

            self._plugin_registry = PluginRegistry(
                harness_home=self.harness_home,
                workspace=self.effective_workspace(),
            )
        else:
            self._plugin_registry.set_workspace(self.effective_workspace())
        return self._plugin_registry

    def _active_uses_fs_toolkit(self, bundle: ModeBundle | None = None) -> bool:
        target = bundle or self.active_mode
        if target.metadata.name in ("agent", "documents", "explorer", "manager"):
            return True
        if not target.metadata.enabled_builtin_tools:
            return False
        fs_names = self._get_fs_toolkit().tool_names
        disabled = set(target.metadata.disabled_tools)
        return any((t in fs_names and t not in disabled) for t in target.metadata.enabled_builtin_tools)

    def _enabled_mcp_servers(self, bundle: ModeBundle) -> dict[str, MCPServerConfig]:
        disabled = set(bundle.metadata.disabled_mcp_servers)
        return {
            name: cfg
            for name, cfg in bundle.mcp_servers.items()
            if name not in disabled
        }

    def _active_uses_doc_toolkit(self, bundle: ModeBundle | None = None) -> bool:
        target = bundle or self.active_mode
        if target.metadata.name == "documents":
            return True
        if not target.metadata.enabled_builtin_tools:
            return False
        doc_names = self._get_doc_toolkit().tool_names
        disabled = set(target.metadata.disabled_tools)
        return any((t in doc_names and t not in disabled) for t in target.metadata.enabled_builtin_tools)

    def set_workspace(self, new_workspace: Path) -> None:
        """Update canonical workspace and unload stale sandbox/OCI/eval runners."""
        self.workspace = new_workspace.resolve()
        self.mcp_manager.workspace = self.workspace
        self._sandbox_runner = None
        self._eval_gate = None
        if self._rootfs_runner is not None:
            active_img = self._workspace_image
            mount_mode = getattr(self._rootfs_runner, "mount_mode", "isolated")
            idle_timeout = getattr(self._rootfs_runner, "idle_timeout_seconds", 30.0)
            allow_net = getattr(self._rootfs_runner, "allow_network", False)
            try:
                self._rootfs_runner.close(delete_upperdir=True)
            except Exception:
                pass
            self._rootfs_runner = None
            if active_img:
                try:
                    self.set_workspace_image(
                        active_img,
                        mount_mode=mount_mode,
                        idle_timeout_seconds=idle_timeout,
                        allow_network=allow_net,
                    )
                except Exception:
                    self._rootfs_runner = None
        if self._fs_toolkit is not None:
            self._fs_toolkit.set_workspace(self.workspace)
        if self._doc_toolkit is not None:
            self._doc_toolkit.set_workspace(self.workspace)
        if self._codegraph_toolkit is not None:
            self._codegraph_toolkit.set_workspace(self.workspace)
        if self._hook_manager is not None:
            self._hook_manager.set_workspace(self.workspace)
        if self._checkpoint_manager is not None:
            self._checkpoint_manager.set_workspace(self.workspace)
        if self._plugin_registry is not None:
            self._plugin_registry.set_workspace(self.workspace)

    def _get_fs_toolkit(self) -> FilesystemToolkit:
        target_ws = self.effective_workspace()
        if self._fs_toolkit is None:
            self._fs_toolkit = FilesystemToolkit(
                workspace=target_ws,
                policy=self.policy,
                vault=self.vault,
            )
        elif self._fs_toolkit.workspace != target_ws:
            self._fs_toolkit.set_workspace(target_ws)
        return self._fs_toolkit

    def _get_doc_toolkit(self) -> DocumentToolkit:
        target_ws = self.effective_workspace()
        if self._doc_toolkit is None:
            self._doc_toolkit = DocumentToolkit(
                workspace=target_ws,
                policy=self.policy,
                vault=self.vault,
            )
        elif self._doc_toolkit.workspace != target_ws:
            self._doc_toolkit.set_workspace(target_ws)
        return self._doc_toolkit

    def _get_codegraph_toolkit(self) -> CodeGraphToolkit:
        target_ws = self.effective_workspace()
        if self._codegraph_toolkit is None:
            self._codegraph_toolkit = CodeGraphToolkit(
                workspace=target_ws,
                policy=self.policy,
                vault=self.vault,
            )
        elif self._codegraph_toolkit.workspace != target_ws:
            self._codegraph_toolkit.set_workspace(target_ws)
        return self._codegraph_toolkit

    def _get_todo_toolkit(self) -> TodoToolkit:
        if self._todo_toolkit is None:
            self._todo_toolkit = TodoToolkit()
        return self._todo_toolkit

    def _active_uses_codegraph_toolkit(self, bundle: ModeBundle | None = None) -> bool:
        target = bundle or self.active_mode
        if target.metadata.name in ("agent", "explorer"):
            return True
        if not target.metadata.enabled_builtin_tools:
            return False
        disabled = set(target.metadata.disabled_tools)
        return any((t in CODEGRAPH_TOOLS and t not in disabled) for t in target.metadata.enabled_builtin_tools)

    def get_document_tool_names(self) -> list[str]:
        """Return all built-in Document, Presentation, Spreadsheet, PDF & OCR tool names."""
        return [td.name for td in self._get_doc_toolkit().get_tool_definitions()]

    def is_default_builtin_tool_for_mode(self, mode_name: str, tool_name: str) -> bool:
        """Return True when *tool_name* is enabled by default for *mode_name* (controlled via disabled_tools)."""
        name = mode_name.strip().lower()
        if name == "agent":
            return (
                tool_name in {"markitdown", "fetch", "shell"}
                or tool_name in self._get_fs_toolkit().tool_names
                or tool_name in CODEGRAPH_TOOLS
                or tool_name in TODO_TOOLS
            )
        if name == "explorer":
            return tool_name in SAFE_FILESYSTEM_TOOLS or tool_name in CODEGRAPH_TOOLS
        if name == "documents":
            return (
                tool_name in self._get_doc_toolkit().tool_names
                or tool_name == "markitdown"
                or tool_name in _DOCUMENTS_FS_HELPER_TOOLS
            )
        if name == "manager":
            return tool_name in TEAM_TOOL_NAMES or tool_name in SAFE_FILESYSTEM_TOOLS
        if name == "customization":
            return tool_name in {td.name for td in self._customization_tool_definitions()}
        return False

    def delete_conversation_message(self, index: int) -> DeleteMessageResult:
        """Delete an individual message (and dependent tool entries) from active history."""
        res = delete_message_at(self.conversation, index)
        self.conversation = res.messages
        return res

    def edit_conversation_message(
        self,
        index: int,
        new_text: str,
        *,
        selection_start: int | None = None,
        selection_end: int | None = None,
        truncate_downstream: bool = True,
    ) -> EditMessageResult:
        """Edit a message or a selected span, handling downstream consistency cleanly."""
        res = edit_message_at(
            self.conversation,
            index,
            new_text,
            selection_start=selection_start,
            selection_end=selection_end,
            truncate_downstream=truncate_downstream,
        )
        self.conversation = res.messages
        return res

    def list_modes(self) -> list[ModeMetadata]:
        overrides = self._load_builtin_overrides()
        modes: list[ModeMetadata] = []
        for builtin_name in ("base", "agent", "freehand", "manager", "documents", "customization"):
            base_meta = _BUILTIN_MODE_MAP[builtin_name].metadata.model_copy(deep=True)
            ov = overrides.get(builtin_name)
            if ov is not None:
                if ov.description is not None:
                    base_meta.description = ov.description
                base_meta.disabled_tools = list(ov.disabled_tools)
                base_meta.disabled_skills = list(ov.disabled_skills)
                base_meta.disabled_mcp_servers = list(ov.disabled_mcp_servers)
                base_meta.enabled_builtin_tools = list(ov.enabled_builtin_tools)
            base_meta.immutable = True
            modes.append(base_meta)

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
        """Read a file from a non-immutable mode (strictly blocked for base/agent/customization/vault)."""
        if self.active_mode.metadata.name != "customization":
            raise PermissionError("Reading mode files directly is only permitted in customization mode.")
        target = self.policy.assert_customization_target_allowed(mode_name, relative_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: modes/{mode_name}/{relative_path}")
        return target.read_text(encoding="utf-8")

    def load_mode(self, mode_name: str) -> ModeBundle:
        """Lazy-load mode resources. Built-in modes ignore modes/<name> disk tampering."""
        name = mode_name.strip().lower()
        if name in _BUILTIN_MODE_MAP:
            default_bundle = _BUILTIN_MODE_MAP[name]
            overrides = self._load_builtin_overrides()
            ov = overrides.get(name)
            if ov is None:
                return default_bundle
            meta = default_bundle.metadata.model_copy(deep=True)
            meta.immutable = True
            if ov.description is not None:
                meta.description = ov.description
            meta.disabled_tools = list(ov.disabled_tools)
            meta.disabled_skills = list(ov.disabled_skills)
            meta.disabled_mcp_servers = list(ov.disabled_mcp_servers)
            meta.enabled_builtin_tools = list(ov.enabled_builtin_tools)
            return ModeBundle(
                metadata=meta,
                system_prompt=ov.system_prompt if ov.system_prompt is not None else default_bundle.system_prompt,
                mcp_servers=dict(ov.mcp_servers),
                skills=dict(ov.skills),
                tools={},
            )

        if not VALID_MODE_NAME_RE.fullmatch(name):
            raise ValueError(f"Invalid mode name {mode_name!r}. Use lowercase letters, digits, '-' or '_'.")
        modes_root = (self.harness_home / "modes").resolve()
        mode_dir = (modes_root / name).resolve()
        try:
            mode_dir.relative_to(modes_root)
        except ValueError as exc:
            raise ValueError(f"Mode {mode_name!r} escapes modes directory.") from exc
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
            try:
                raw_mcp = json.loads(mcp_path.read_text(encoding="utf-8"))
                servers_obj = raw_mcp.get("mcpServers") if isinstance(raw_mcp, dict) else None
                if isinstance(servers_obj, dict):
                    for srv_name, srv_cfg in servers_obj.items():
                        try:
                            mcp_servers[str(srv_name)] = MCPServerConfig.model_validate(srv_cfg)
                        except Exception:
                            continue
            except Exception:
                pass

        skills: dict[str, str] = {}
        skills_dir = mode_dir / "skills"
        if skills_dir.is_dir():
            real_skills_dir = skills_dir.resolve()
            for child in sorted(skills_dir.iterdir()):
                if child.is_file() and child.suffix.lower() == ".md":
                    resolved_skill = child.resolve()
                    try:
                        resolved_skill.relative_to(real_skills_dir)
                        self.policy.assert_path_not_protected(resolved_skill)
                    except Exception:
                        continue
                    skills[child.stem] = resolved_skill.read_text(encoding="utf-8")
                elif child.is_dir():
                    try:
                        from em_harness.modes.skill_loader import load_skill_from_directory

                        _derived, dir_body = load_skill_from_directory(child, policy=self.policy)
                        skills[child.name] = dir_body
                    except Exception:
                        continue

        tools: dict[str, tuple[ToolManifest, Path]] = {}
        tools_dir = mode_dir / "tools"
        if tools_dir.is_dir():
            real_tools_dir = tools_dir.resolve()
            for manifest_file in sorted(tools_dir.glob("*.json")):
                try:
                    manifest = ToolManifest.model_validate_json(
                        manifest_file.read_text(encoding="utf-8")
                    )
                except Exception:
                    continue
                if Path(manifest.entrypoint).is_absolute():
                    continue
                script_path = (real_tools_dir / manifest.entrypoint).resolve()
                try:
                    script_path.relative_to(real_tools_dir)
                    self.policy.assert_path_not_protected(script_path)
                except Exception:
                    continue
                if script_path.is_file():
                    tools[manifest.name] = (manifest, script_path)

        return ModeBundle(
            metadata=metadata,
            system_prompt=system_prompt,
            mcp_servers=mcp_servers,
            skills=skills,
            tools=tools,
        )

    def get_mode_inventory(self, mode_name: str) -> ModeResourceInventory:
        """Build a complete inspectable/toggleable inventory for the Modes TUI editor."""
        bundle = self.load_mode(mode_name)
        name = bundle.metadata.name
        disabled_tools = set(bundle.metadata.disabled_tools)
        disabled_skills = set(bundle.metadata.disabled_skills)
        disabled_mcps = set(bundle.metadata.disabled_mcp_servers)
        enabled_builtins = set(bundle.metadata.enabled_builtin_tools)
        overrides = self._load_builtin_overrides()

        tool_items: list[tuple[str, str, bool]] = []
        seen_tools: set[str] = set()

        if name == "agent":
            for tname in ("markitdown", "fetch", "shell"):
                tool_items.append((tname, "built-in", tname not in disabled_tools))
                seen_tools.add(tname)
            for td in self._get_fs_toolkit().get_tool_definitions():
                tool_items.append((td.name, "built-in fs", td.name not in disabled_tools))
                seen_tools.add(td.name)
            for td in self._get_codegraph_toolkit().get_tool_definitions():
                tool_items.append((td.name, "built-in codegraph", td.name not in disabled_tools))
                seen_tools.add(td.name)
            for td in self._get_todo_toolkit().get_tool_definitions():
                tool_items.append((td.name, "built-in todo", td.name not in disabled_tools))
                seen_tools.add(td.name)
            # Optional built-in document/presentation/spreadsheet/PDF/OCR tools toggleable on agent mode
            for td in self._get_codegraph_toolkit().get_tool_definitions():
                if td.name not in seen_tools:
                    is_on = (td.name in enabled_builtins) and (td.name not in disabled_tools)
                    tool_items.append((td.name, "built-in codegraph", is_on))
                    seen_tools.add(td.name)
            for td in self._get_todo_toolkit().get_tool_definitions():
                if td.name not in seen_tools:
                    is_on = (td.name in enabled_builtins) and (td.name not in disabled_tools)
                    tool_items.append((td.name, "built-in todo", is_on))
                    seen_tools.add(td.name)
            for td in self._get_doc_toolkit().get_tool_definitions():
                if td.name not in seen_tools:
                    is_on = (td.name in enabled_builtins) and (td.name not in disabled_tools)
                    tool_items.append((td.name, "built-in doc", is_on))
                    seen_tools.add(td.name)
        elif name == "documents":
            for td in self._get_doc_toolkit().get_tool_definitions():
                tool_items.append((td.name, "built-in doc", td.name not in disabled_tools))
                seen_tools.add(td.name)
            tool_items.append(("markitdown", "built-in", "markitdown" not in disabled_tools))
            seen_tools.add("markitdown")
            fs_defs = {td.name: td for td in self._get_fs_toolkit().get_tool_definitions()}
            for tname in _DOCUMENTS_FS_HELPER_TOOLS:
                if tname in fs_defs and tname not in seen_tools:
                    tool_items.append((tname, "built-in fs", tname not in disabled_tools))
                    seen_tools.add(tname)
            # Optional built-in tools (fetch, shell, extra fs) toggleable on documents mode
            for tname in ("fetch", "shell"):
                if tname not in seen_tools:
                    is_on = (tname in enabled_builtins) and (tname not in disabled_tools)
                    tool_items.append((tname, "built-in", is_on))
                    seen_tools.add(tname)
            for td in self._get_fs_toolkit().get_tool_definitions():
                if td.name not in seen_tools:
                    is_on = (td.name in enabled_builtins) and (td.name not in disabled_tools)
                    tool_items.append((td.name, "built-in fs", is_on))
                    seen_tools.add(td.name)
        elif name == "manager":
            for td in TEAM_TOOL_DEFINITIONS:
                tool_items.append((td.name, "built-in team", td.name not in disabled_tools))
                seen_tools.add(td.name)
            for td in self._get_fs_toolkit().get_tool_definitions():
                if td.name in SAFE_FILESYSTEM_TOOLS and td.name not in seen_tools:
                    tool_items.append((td.name, "built-in fs", td.name not in disabled_tools))
                    seen_tools.add(td.name)
        elif name == "customization":
            for td in self._customization_tool_definitions():
                tool_items.append((td.name, "meta-builder", td.name not in disabled_tools))
                seen_tools.add(td.name)
        else:
            # Custom mode Python tools first (enabled unless explicitly disabled)
            for tname in sorted(bundle.tools.keys()):
                tool_items.append((tname, "custom tool", tname not in disabled_tools))
                seen_tools.add(tname)
            # Optional built-in tools (markitdown, fetch, shell, filesystem, documents) toggleable without MCP!
            for tname in ("markitdown", "fetch", "shell"):
                if tname not in seen_tools:
                    is_on = (tname in enabled_builtins) and (tname not in disabled_tools)
                    tool_items.append((tname, "built-in", is_on))
                    seen_tools.add(tname)
            for td in self._get_fs_toolkit().get_tool_definitions():
                if td.name not in seen_tools:
                    is_on = (td.name in enabled_builtins) and (td.name not in disabled_tools)
                    tool_items.append((td.name, "built-in fs", is_on))
                    seen_tools.add(td.name)
            for td in self._get_doc_toolkit().get_tool_definitions():
                if td.name not in seen_tools:
                    is_on = (td.name in enabled_builtins) and (td.name not in disabled_tools)
                    tool_items.append((td.name, "built-in doc", is_on))
                    seen_tools.add(td.name)

        # Active MCP server tools (when inspecting the currently active mode)
        is_inspecting_active = name == self.active_mode.metadata.name
        mcp_server_tools: dict[str, list[tuple[str, str, bool]]] = {}
        if is_inspecting_active and name != "customization":
            for mcp_td in self.mcp_manager.get_tool_definitions(reserved_tool_names=seen_tools):
                srv_owner = self.mcp_manager.get_tool_server(mcp_td.name) or "mcp"
                is_tool_on = mcp_td.name not in disabled_tools
                tool_items.append((mcp_td.name, f"mcp:{srv_owner}", is_tool_on))
                prefix = f"[MCP:{srv_owner}]"
                clean_desc = mcp_td.description
                if clean_desc.startswith(prefix):
                    clean_desc = clean_desc[len(prefix) :].strip()
                mcp_server_tools.setdefault(srv_owner, []).append(
                    (mcp_td.name, clean_desc, is_tool_on)
                )
                seen_tools.add(mcp_td.name)

        skill_items: list[tuple[str, bool]] = [
            (skill_name, skill_name not in disabled_skills)
            for skill_name in sorted(bundle.skills.keys())
        ]

        mcp_items: list[tuple[str, str, bool, list[str]]] = []
        active_statuses = self.mcp_manager.server_statuses if is_inspecting_active else {}
        for srv_name, cfg in sorted(bundle.mcp_servers.items()):
            summary = cfg.url if cfg.transport == "http" and cfg.url else f"{cfg.command or ''} {' '.join(cfg.args)}".strip()
            st = active_statuses.get(srv_name)
            discovered_names = list(st.tool_names) if st is not None else []
            mcp_items.append(
                (srv_name, summary or cfg.transport, srv_name not in disabled_mcps, discovered_names)
            )

        return ModeResourceInventory(
            name=name,
            description=bundle.metadata.description,
            immutable=bundle.metadata.immutable,
            has_override=(name in overrides),
            system_prompt=bundle.system_prompt,
            tools=tool_items,
            skills=skill_items,
            mcp_servers=mcp_items,
            mcp_server_tools=mcp_server_tools,
        )

    def create_mode(
        self,
        name: str,
        *,
        description: str = "",
        system_prompt: str = "",
        allowed_capabilities: list[str] | None = None,
        enabled_builtin_tools: list[str] | None = None,
    ) -> ModeBundle:
        """Create a new custom mode manually from the Modes tab and commit via dulwich."""
        safe_name = self.policy.validate_target_mode_name(name)
        mode_dir = self.harness_home / "modes" / safe_name
        if mode_dir.exists():
            raise FileExistsError(f"Mode {safe_name!r} already exists.")

        clean_desc = description.strip() or f"Custom mode '{safe_name}'."
        clean_prompt = (
            system_prompt.strip()
            or f"You are EM Harness running in custom mode '{safe_name}'."
        )
        builtins = sorted(set(enabled_builtin_tools or []))
        if allowed_capabilities is not None:
            caps = list(allowed_capabilities)
        else:
            caps = [
                "fs:read_workspace",
                "fs:list_workspace",
            ]
            if any(t in self._get_doc_toolkit().tool_names for t in builtins):
                caps.extend(["doc:inspect", "doc:author"])

        mode_dir.mkdir(parents=True, exist_ok=False)
        metadata = ModeMetadata(
            name=safe_name,
            description=clean_desc,
            allowed_capabilities=caps,
            immutable=False,
            enabled_builtin_tools=builtins,
        )
        (mode_dir / "mode.json").write_text(
            metadata.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        (mode_dir / "system_prompt.md").write_text(clean_prompt + "\n", encoding="utf-8")
        self.git_store.commit_all(f"mode: create custom mode '{safe_name}'")
        return self.load_mode(safe_name)

    def update_mode_config(
        self,
        mode_name: str,
        *,
        description: str | None = None,
        system_prompt: str | None = None,
        disabled_tools: list[str] | None = None,
        disabled_skills: list[str] | None = None,
        disabled_mcp_servers: list[str] | None = None,
        enabled_builtin_tools: list[str] | None = None,
    ) -> ModeBundle:
        """Persist human-configured mode prompt and tool/skill/MCP toggle states."""
        name = mode_name.strip().lower()
        if name in IMMUTABLE_MODES:
            overrides = self._load_builtin_overrides()
            ov = overrides.get(name, ModeUserOverride())
            if description is not None:
                ov.description = description.strip() or _BUILTIN_MODE_MAP[name].metadata.description
            if system_prompt is not None:
                ov.system_prompt = system_prompt
            if disabled_tools is not None:
                ov.disabled_tools = sorted(set(disabled_tools))
            if disabled_skills is not None:
                ov.disabled_skills = sorted(set(disabled_skills))
            if disabled_mcp_servers is not None:
                ov.disabled_mcp_servers = sorted(set(disabled_mcp_servers))
            if enabled_builtin_tools is not None:
                ov.enabled_builtin_tools = sorted(set(enabled_builtin_tools))
            overrides[name] = ov
            self._save_builtin_overrides(overrides)
            self.git_store.commit_all(f"mode: update overrides for built-in mode '{name}'")
        else:
            safe_name = self.policy.validate_target_mode_name(name)
            mode_dir = self.harness_home / "modes" / safe_name
            if not mode_dir.is_dir():
                raise FileNotFoundError(f"Mode {safe_name!r} does not exist.")
            bundle = self.load_mode(safe_name)
            meta = bundle.metadata.model_copy(deep=True)
            meta.immutable = False
            if description is not None:
                meta.description = description.strip() or meta.description
            if disabled_tools is not None:
                meta.disabled_tools = sorted(set(disabled_tools))
            if disabled_skills is not None:
                meta.disabled_skills = sorted(set(disabled_skills))
            if disabled_mcp_servers is not None:
                meta.disabled_mcp_servers = sorted(set(disabled_mcp_servers))
            if enabled_builtin_tools is not None:
                meta.enabled_builtin_tools = sorted(set(enabled_builtin_tools))
            (mode_dir / "mode.json").write_text(
                meta.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
            if system_prompt is not None:
                (mode_dir / "system_prompt.md").write_text(system_prompt, encoding="utf-8")
            self.git_store.commit_all(f"mode: update configuration for '{safe_name}'")

        updated = self.load_mode(name)
        if self.active_mode.metadata.name == name:
            self.active_mode = updated
        return updated

    def add_mode_skill(
        self,
        mode_name: str,
        skill_name: str,
        content: str,
        *,
        description: str = "",
    ) -> None:
        """Add or update an Agent Skills (`SKILL.md`) compliant skill for a mode."""
        clean_skill = skill_name.strip()
        if clean_skill.endswith(".md"):
            clean_skill = clean_skill[:-3]
        if not _VALID_RESOURCE_NAME_RE.fullmatch(clean_skill):
            raise ValueError(
                f"Invalid skill name {skill_name!r}. Use letters, digits, '.', '-', or '_'."
            )
        clean_body = content.strip()
        if not clean_body:
            raise ValueError("Skill content cannot be empty.")

        standardized = ensure_skill_frontmatter(
            clean_skill,
            clean_body,
            description=description,
        )

        name = mode_name.strip().lower()
        if name in IMMUTABLE_MODES:
            overrides = self._load_builtin_overrides()
            ov = overrides.get(name, ModeUserOverride())
            ov.skills[clean_skill] = standardized
            ov.disabled_skills = [s for s in ov.disabled_skills if s != clean_skill]
            overrides[name] = ov
            self._save_builtin_overrides(overrides)
        else:
            safe_name = self.policy.validate_target_mode_name(name)
            skills_root = self.harness_home / "modes" / safe_name / "skills"
            skill_dir = skills_root / clean_skill
            skill_dir.mkdir(parents=True, exist_ok=True)
            (skill_dir / "SKILL.md").write_text(standardized + "\n", encoding="utf-8")
            legacy_flat = skills_root / f"{clean_skill}.md"
            if legacy_flat.is_file():
                legacy_flat.unlink()

        self.git_store.commit_all(f"mode: add skill '{clean_skill}' to '{name}'")
        if self.active_mode.metadata.name == name:
            self.active_mode = self.load_mode(name)

    async def add_mode_skill_from_input(
        self,
        mode_name: str,
        skill_name: str,
        source_or_content: str,
        *,
        description: str = "",
        transport: Any | None = None,
    ) -> tuple[str, str]:
        """Resolve a skill from an HTTP(S) URL, local directory/file path, or inline Markdown and save it.

        Returns ``(saved_skill_name, source_kind)``.
        """
        resolved_name, resolved_body, source_kind = await resolve_skill_input(
            skill_name=skill_name,
            source_or_content=source_or_content,
            description=description,
            workspace=self.workspace,
            vault=self.vault,
            policy=self.policy,
            transport=transport,
        )
        self.add_mode_skill(mode_name, resolved_name, resolved_body, description=description)
        return resolved_name, source_kind

    def delete_mode_skill(self, mode_name: str, skill_name: str) -> bool:
        """Delete a skill from a mode."""
        name = mode_name.strip().lower()
        clean_skill = skill_name.strip()
        removed = False
        if name in IMMUTABLE_MODES:
            overrides = self._load_builtin_overrides()
            ov = overrides.get(name)
            if ov and clean_skill in ov.skills:
                del ov.skills[clean_skill]
                ov.disabled_skills = [s for s in ov.disabled_skills if s != clean_skill]
                overrides[name] = ov
                self._save_builtin_overrides(overrides)
                removed = True
        else:
            if not clean_skill or not _VALID_RESOURCE_NAME_RE.fullmatch(clean_skill):
                raise ValueError(f"Invalid skill name {skill_name!r}.")
            safe_name = self.policy.validate_target_mode_name(name)
            skills_root = (self.harness_home / "modes" / safe_name / "skills").resolve()
            skill_file = (skills_root / f"{clean_skill}.md").resolve()
            skill_subdir = (skills_root / clean_skill).resolve()
            try:
                skill_file.relative_to(skills_root)
                skill_subdir.relative_to(skills_root)
            except ValueError as exc:
                raise ValueError(f"Skill path escapes mode skills directory: {skill_name!r}") from exc
            if skill_file.is_file():
                skill_file.unlink()
                removed = True
            elif skill_subdir.is_dir():
                shutil.rmtree(skill_subdir)
                removed = True
        if removed:
            self.git_store.commit_all(f"mode: delete skill '{clean_skill}' from '{name}'")
            if self.active_mode.metadata.name == name:
                self.active_mode = self.load_mode(name)
        return removed

    def replace_mode_mcp_servers(self, mode_name: str, document: Any) -> None:
        """Validate the complete JSON document before replacing a mode's server set."""
        if not isinstance(document, dict) or set(document) != {"mcpServers"}:
            raise ValueError('Expected an object containing only "mcpServers".')
        entries = document["mcpServers"]
        if not isinstance(entries, dict):
            raise ValueError('"mcpServers" must be an object.')
        servers = {}
        for name, value in entries.items():
            if not isinstance(name, str) or not _VALID_RESOURCE_NAME_RE.fullmatch(name):
                raise ValueError(f"Invalid MCP server name {name!r}.")
            if not isinstance(value, dict):
                raise ValueError(f"Server {name!r} must be an object.")
            allowed = {"transport", "command", "args", "env", "url", "headers"}
            if set(value) - allowed:
                raise ValueError(f"Unknown fields for server {name!r}: {set(value) - allowed}")
            value = dict(value)
            if "transport" not in value and value.get("url") and not value.get("command"):
                value["transport"] = "http"
            cfg = MCPServerConfig.model_validate(value)
            if cfg.transport == "stdio" and not (cfg.command and cfg.command.strip()):
                raise ValueError(f"Server {name!r} requires a command.")
            if cfg.transport == "http" and not (cfg.url and cfg.url.startswith(("http://", "https://"))):
                raise ValueError(f"Server {name!r} requires an HTTP(S) URL.")
            servers[name] = cfg
        mode = mode_name.strip().lower()
        if mode in IMMUTABLE_MODES:
            overrides = self._load_builtin_overrides()
            ov = overrides.get(mode, ModeUserOverride())
            ov.mcp_servers = servers
            ov.disabled_mcp_servers = [n for n in ov.disabled_mcp_servers if n in servers]
            overrides[mode] = ov
            self._save_builtin_overrides(overrides)
        else:
            safe = self.policy.validate_target_mode_name(mode)
            directory = self.harness_home / "modes" / safe
            if not directory.is_dir():
                raise FileNotFoundError(f"Mode {safe!r} does not exist.")
            raw = {"mcpServers": {n: c.model_dump(mode="json", exclude_defaults=True, exclude_none=True) for n, c in servers.items()}}
            (directory / "mcpservers.json").write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.git_store.commit_all(f"mode: update MCP servers for '{mode}'")
        if self.active_mode.metadata.name == mode:
            self.active_mode = self.load_mode(mode)

    def add_mode_mcp_server(self, mode_name: str, server_name: str, config: MCPServerConfig) -> None:
        """Add or update an MCP server entry for a mode from the Modes tab."""
        clean_srv = server_name.strip()
        if not _VALID_RESOURCE_NAME_RE.fullmatch(clean_srv):
            raise ValueError(
                f"Invalid MCP server name {server_name!r}. Use letters, digits, '.', '-', or '_'."
            )
        name = mode_name.strip().lower()
        if name in IMMUTABLE_MODES:
            overrides = self._load_builtin_overrides()
            ov = overrides.get(name, ModeUserOverride())
            ov.mcp_servers[clean_srv] = config
            ov.disabled_mcp_servers = [s for s in ov.disabled_mcp_servers if s != clean_srv]
            overrides[name] = ov
            self._save_builtin_overrides(overrides)
        else:
            safe_name = self.policy.validate_target_mode_name(name)
            mode_dir = self.harness_home / "modes" / safe_name
            if not mode_dir.is_dir():
                raise FileNotFoundError(f"Mode {safe_name!r} does not exist.")
            mcp_path = mode_dir / "mcpservers.json"
            raw: dict[str, Any] = {"mcpServers": {}}
            if mcp_path.is_file():
                raw = json.loads(mcp_path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raw = {"mcpServers": {}}
            servers = dict(raw.get("mcpServers") or {})
            servers[clean_srv] = config.model_dump(mode="json", exclude_none=True)
            raw["mcpServers"] = servers
            mcp_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        self.git_store.commit_all(f"mode: add MCP server '{clean_srv}' to '{name}'")
        if self.active_mode.metadata.name == name:
            self.active_mode = self.load_mode(name)

    def delete_mode_mcp_server(self, mode_name: str, server_name: str) -> bool:
        """Delete an MCP server entry from a mode."""
        name = mode_name.strip().lower()
        clean_srv = server_name.strip()
        removed = False
        if name in IMMUTABLE_MODES:
            overrides = self._load_builtin_overrides()
            ov = overrides.get(name)
            if ov and clean_srv in ov.mcp_servers:
                del ov.mcp_servers[clean_srv]
                ov.disabled_mcp_servers = [s for s in ov.disabled_mcp_servers if s != clean_srv]
                overrides[name] = ov
                self._save_builtin_overrides(overrides)
                removed = True
        else:
            safe_name = self.policy.validate_target_mode_name(name)
            mcp_path = self.harness_home / "modes" / safe_name / "mcpservers.json"
            if mcp_path.is_file():
                raw = json.loads(mcp_path.read_text(encoding="utf-8"))
                servers = dict(raw.get("mcpServers") or {})
                if clean_srv in servers:
                    del servers[clean_srv]
                    raw["mcpServers"] = servers
                    mcp_path.write_text(
                        json.dumps(raw, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    removed = True
        if removed:
            self.git_store.commit_all(f"mode: delete MCP server '{clean_srv}' from '{name}'")
            if self.active_mode.metadata.name == name:
                self.active_mode = self.load_mode(name)
        return removed

    def reset_builtin_mode(self, mode_name: str) -> ModeBundle:
        """Clear all user UI overrides for a built-in mode and restore its factory default."""
        name = mode_name.strip().lower()
        if name not in IMMUTABLE_MODES:
            raise ValueError(f"Mode {mode_name!r} is not a built-in mode.")
        overrides = self._load_builtin_overrides()
        if name in overrides:
            del overrides[name]
            self._save_builtin_overrides(overrides)
            self.git_store.commit_all(f"mode: reset built-in mode '{name}' to defaults")
        restored = self.load_mode(name)
        if self.active_mode.metadata.name == name:
            self.active_mode = restored
        return restored

    def delete_mode(self, mode_name: str) -> bool:
        """Delete an unwanted custom mode directory and record the removal in dulwich."""
        safe_name = self.policy.validate_target_mode_name(mode_name)
        mode_dir = self.harness_home / "modes" / safe_name
        if not mode_dir.is_dir():
            return False
        shutil.rmtree(mode_dir)
        self.git_store.commit_all(f"mode: delete custom mode '{safe_name}'")
        if self.active_mode.metadata.name == safe_name:
            self.active_mode = self.load_mode("base")
        return True

    async def reload_active_mode(self) -> ModeBundle:
        """Reload the currently active mode and sync running MCP servers to enabled toggles."""
        async with self._get_mode_lifecycle_lock():
            current_name = self.active_mode.metadata.name
            try:
                reloaded = self.load_mode(current_name)
            except FileNotFoundError:
                reloaded = self.load_mode("base")
            await self.mcp_manager.shutdown_all()
            self.active_mode = reloaded
            if not reloaded.tools:
                self._sandbox_runner = None
            if not self._active_uses_fs_toolkit(reloaded):
                self._fs_toolkit = None
            if not self._active_uses_doc_toolkit(reloaded):
                self._doc_toolkit = None
            enabled_mcps = (
                {} if reloaded.metadata.name == "customization" else self._enabled_mcp_servers(reloaded)
            )
            if enabled_mcps:
                await self.mcp_manager.start_servers(enabled_mcps)
            gc.collect()
            return reloaded

    def unload_idle_resources(self, *, force_idle_shutdown: bool = False) -> list[str]:
        """Release lazy runtime objects, caches, and idle OCI runtimes not needed right now."""
        unloaded: list[str] = []
        if self._sandbox_runner is not None and not self.active_mode.tools:
            self._sandbox_runner = None
            unloaded.append("monty_sandbox_runner")
        if self._fs_toolkit is not None and not self._active_uses_fs_toolkit():
            self._fs_toolkit = None
            unloaded.append("agent_filesystem_toolkit")
        if self._doc_toolkit is not None and not self._active_uses_doc_toolkit():
            self._doc_toolkit = None
            unloaded.append("documents_toolkit")
        if self._codegraph_toolkit is not None and not self._active_uses_codegraph_toolkit():
            self._codegraph_toolkit.clear_caches()
            self._codegraph_toolkit = None
            unloaded.append("codegraph_toolkit")
        if self._rootfs_runner is not None:
            if force_idle_shutdown:
                if self._rootfs_runner.close(delete_upperdir=False):
                    unloaded.append("oci_rootfs_runner")
            elif self._rootfs_runner.shutdown_if_idle():
                unloaded.append("oci_rootfs_runner")
        if self._oci_store is not None and self._oci_store.clear_caches():
            unloaded.append("oci_image_cache")
        if self._team_orchestrator is not None:
            if self._team_orchestrator.unload_idle():
                unloaded.append("team_orchestrator_idle")
            if force_idle_shutdown and self._team_orchestrator.active_count == 0 and self._team_orchestrator.total_count == 0:
                self._team_orchestrator = None
                unloaded.append("team_orchestrator")
        if self.active_mode.metadata.name != "customization":
            if self._cta_distiller is not None:
                self._cta_distiller.clear_caches()
                self._cta_distiller = None
                unloaded.append("cta_trajectory_distiller")
            if self._eval_gate is not None:
                self._eval_gate = None
                unloaded.append("rsi_eval_gate")
            if not self.staging.build_review().is_empty:
                self.staging.clear()
                unloaded.append("stale_staging_buffer")
        return unloaded

    async def switch_mode(self, target_mode_name: str, *, user_approved: bool) -> ModeBundle:
        """Switch active mode ONLY with explicit user approval.

        - Shuts down previous mode's MCP servers cleanly.
        - Unloads outgoing mode bundle & idle sandbox/filesystem runners.
        - Enforces HARD CONTEXT ISOLATION (wipes conversation history) on entering customization.
        - Starts only the new mode's enabled MCP servers.
        """
        if not user_approved:
            raise PermissionError("Mode switch requires explicit user approval in the confirmation modal.")

        async with self._get_mode_lifecycle_lock():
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
            if not self._active_uses_fs_toolkit(next_bundle):
                self._fs_toolkit = None
            if not self._active_uses_doc_toolkit(next_bundle):
                self._doc_toolkit = None
            self.unload_idle_resources(force_idle_shutdown=True)

            # Start only enabled MCP servers for the incoming mode
            enabled_mcps = (
                {} if next_bundle.metadata.name == "customization" else self._enabled_mcp_servers(next_bundle)
            )
            if enabled_mcps:
                await self.mcp_manager.start_servers(enabled_mcps)

            gc.collect()
            return next_bundle

    def _enabled_skill_specs(self) -> list[tuple[str, Any]]:
        disabled_skills = set(self.active_mode.metadata.disabled_skills)
        mode_name = self.active_mode.metadata.name
        specs: list[tuple[str, Any]] = []
        for skill_name, skill_body in sorted(self.active_mode.skills.items()):
            if skill_name in disabled_skills:
                continue
            bundled: dict[str, list[str]] = {}
            if mode_name not in IMMUTABLE_MODES:
                skill_dir = self.harness_home / "modes" / mode_name / "skills" / skill_name
                if skill_dir.is_dir():
                    bundled = discover_skill_resources(skill_dir, policy=self.policy)
            spec = extract_skill_spec(skill_name, skill_body, bundled_resources=bundled)
            specs.append((skill_name, spec))
        return specs

    def _latest_user_query(self) -> str:
        for msg in reversed(self.conversation):
            if msg.role == "user" and msg.content.strip():
                return msg.content.strip()
        return ""

    def read_mode_skill_content(self, skill_name: str, *, reference_path: str = "") -> dict[str, Any]:
        """Load a skill's full SKILL.md body or a bundled reference file on demand (Progressive Disclosure)."""
        disabled_skills = set(self.active_mode.metadata.disabled_skills)
        lookup = skill_name.strip()
        matched_key: str | None = None
        for key in self.active_mode.skills:
            if key in disabled_skills:
                continue
            if key == lookup or key.lower() == lookup.lower():
                matched_key = key
                break
        if matched_key is None:
            raise KeyError(f"Skill {skill_name!r} is not enabled in mode {self.active_mode.metadata.name!r}.")

        mode_name = self.active_mode.metadata.name
        if reference_path.strip():
            rel = reference_path.strip().replace("\\", "/").lstrip("/")
            if mode_name in IMMUTABLE_MODES:
                raise FileNotFoundError(
                    f"Bundled file {rel!r} is only available for directory-backed custom mode skills."
                )
            skill_dir = (self.harness_home / "modes" / mode_name / "skills" / matched_key).resolve()
            target = (skill_dir / rel).resolve()
            try:
                target.relative_to(skill_dir)
            except ValueError as exc:
                raise PermissionError("Skill reference path cannot escape the skill directory.") from exc
            self.policy.assert_path_not_protected(target)
            if not target.is_file():
                raise FileNotFoundError(f"Skill reference not found: {rel}")
            raw_ref = target.read_bytes()[:262144].decode("utf-8", errors="replace")
            return {
                "skill": matched_key,
                "reference": rel,
                "content": sanitize_terminal_text(self.vault.redact(raw_ref)),
            }

        raw = self.active_mode.skills[matched_key]
        spec = extract_skill_spec(matched_key, raw)
        return {
            "skill": matched_key,
            "name": spec.name,
            "description": spec.description,
            "line_count": spec.line_count,
            "content": sanitize_terminal_text(self.vault.redact(raw)),
        }

    def compose_system_prompt(self, *, user_query: str | None = None) -> str:
        """Assemble active mode system prompt using Agent Skills Progressive Disclosure.

        1. Discovery: always lists enabled skills with compact name + trigger description.
        2. Activation: includes concise skills inline and activates large skills when triggered
           by the user query or on demand via the `read_skill` tool.
        """
        sections = [self.active_mode.system_prompt]
        if self.active_mode.metadata.name != "customization":
            from em_harness.runtime.project_context import render_project_context_prompt

            proj_ctx = render_project_context_prompt(
                self.effective_workspace(),
                policy=self.policy,
                vault=self.vault,
            )
            if proj_ctx:
                sections.append(proj_ctx)
            mem_block = self.get_curated_memory().get_frozen_snapshot().render_prompt_block(
                include_user_profile=True
            )
            if mem_block:
                sections.append(mem_block)
            hermes_skills_block = self.get_hermes_skills().render_skills_index()
            if hermes_skills_block:
                sections.append(hermes_skills_block)
        enabled_specs = self._enabled_skill_specs()
        if enabled_specs:
            query = user_query if user_query is not None else self._latest_user_query()
            catalog_lines = [
                "## Available Skills (Agent Skills Catalog)",
                "Use `read_skill` to load full instructions or bundled reference files on demand when a skill matches the user's task.",
            ]
            activated_sections: list[str] = []
            for skill_name, spec in enabled_specs:
                res_parts = [
                    f"{bucket}/ ({len(files)})"
                    for bucket, files in sorted(spec.bundled_resources.items())
                ]
                res_suffix = f" [resources: {', '.join(res_parts)}]" if res_parts else ""
                is_activated = (not spec.is_large) or should_auto_activate_skill(spec, query)
                state_tag = "loaded" if is_activated else "on-demand: call read_skill"
                catalog_lines.append(
                    f"- **{skill_name}** ({spec.line_count} lines, {state_tag}): {spec.description}{res_suffix}"
                )
                if is_activated:
                    activated_sections.append(f"### Skill: {skill_name}\n{self.active_mode.skills[skill_name]}")

            sections.append("\n".join(catalog_lines))
            if activated_sections:
                sections.append("## Mode Skills")
                sections.extend(activated_sections)
        return "\n\n".join(sections)

    def get_available_tools(self) -> list[ToolDefinition]:
        """Return enabled tool definitions exposed to the LLM for the currently active mode."""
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

        active_name = self.active_mode.metadata.name
        disabled_tools = set(self.active_mode.metadata.disabled_tools)
        enabled_builtins = set(self.active_mode.metadata.enabled_builtin_tools)
        seen_names: set[str] = {"request_mode_switch"}

        def _append_if_enabled(td: ToolDefinition) -> None:
            if td.name not in disabled_tools and td.name not in seen_names:
                tools.append(td)
                seen_names.add(td.name)

        if active_name == "customization":
            for td in self._customization_tool_definitions():
                _append_if_enabled(td)
            return canonicalize_tool_definitions(tools)

        if active_name == "agent":
            for td in self._get_fs_toolkit().get_tool_definitions():
                _append_if_enabled(td)
            for td in self._get_codegraph_toolkit().get_tool_definitions():
                _append_if_enabled(td)
            for td in self._get_todo_toolkit().get_tool_definitions():
                _append_if_enabled(td)
            _append_if_enabled(SHELL_TOOL_DEFINITION)
            _append_if_enabled(FETCH_TOOL_DEFINITION)
            _append_if_enabled(MARKITDOWN_TOOL_DEFINITION)
            _append_if_enabled(MEMORY_MANAGE_TOOL_DEFINITION)
            _append_if_enabled(SKILL_MANAGE_TOOL_DEFINITION)
            _append_if_enabled(SESSION_SEARCH_TOOL_DEFINITION)
            _append_if_enabled(CONTEXT_MANAGE_TOOL_DEFINITION)
            if self.nesting_depth < self.active_mode.metadata.max_nesting_depth:
                _append_if_enabled(SPAWN_SUBAGENT_TOOL_DEFINITION)
            if enabled_builtins:
                builtin_defs = self._all_builtin_tool_definitions()
                for tname in sorted(enabled_builtins):
                    if tname in builtin_defs:
                        _append_if_enabled(builtin_defs[tname])
        elif active_name == "freehand":
            _append_if_enabled(FREEHAND_SHELL_TOOL_DEFINITION)
            _append_if_enabled(CONTEXT_MANAGE_TOOL_DEFINITION)
            _append_if_enabled(MEMORY_MANAGE_TOOL_DEFINITION)
            _append_if_enabled(SKILL_MANAGE_TOOL_DEFINITION)
            _append_if_enabled(SESSION_SEARCH_TOOL_DEFINITION)
            if enabled_builtins:
                builtin_defs = self._all_builtin_tool_definitions()
                for tname in sorted(enabled_builtins):
                    if tname in builtin_defs:
                        _append_if_enabled(builtin_defs[tname])
        elif active_name == "explorer":
            for td in self._get_fs_toolkit().get_tool_definitions():
                if td.name in SAFE_FILESYSTEM_TOOLS:
                    _append_if_enabled(td)
            for td in self._get_codegraph_toolkit().get_tool_definitions():
                _append_if_enabled(td)
        elif active_name == "manager":
            for td in TEAM_TOOL_DEFINITIONS:
                _append_if_enabled(td)
            for td in self._get_fs_toolkit().get_tool_definitions():
                if td.name in SAFE_FILESYSTEM_TOOLS:
                    _append_if_enabled(td)
            if enabled_builtins:
                builtin_defs = self._all_builtin_tool_definitions()
                for tname in sorted(enabled_builtins):
                    if tname in builtin_defs:
                        _append_if_enabled(builtin_defs[tname])
        elif active_name == "documents":
            for td in self._get_doc_toolkit().get_tool_definitions():
                _append_if_enabled(td)
            _append_if_enabled(MARKITDOWN_TOOL_DEFINITION)
            fs_defs = {td.name: td for td in self._get_fs_toolkit().get_tool_definitions()}
            for tname in _DOCUMENTS_FS_HELPER_TOOLS:
                if tname in fs_defs:
                    _append_if_enabled(fs_defs[tname])
            if enabled_builtins:
                builtin_defs = self._all_builtin_tool_definitions()
                for tname in sorted(enabled_builtins):
                    if tname in builtin_defs:
                        _append_if_enabled(builtin_defs[tname])
        else:
            # Custom mode sandboxed Python tools
            for manifest, _script in self.active_mode.tools.values():
                _append_if_enabled(
                    ToolDefinition(
                        name=manifest.name,
                        description=manifest.description,
                        input_schema=dict(manifest.input_schema),
                    )
                )

            # Optional built-in tools enabled explicitly for this mode (e.g. markitdown, fetch, shell, fs)
            if enabled_builtins:
                builtin_defs = self._all_builtin_tool_definitions()
                for tname in sorted(enabled_builtins):
                    if tname in builtin_defs:
                        _append_if_enabled(builtin_defs[tname])

        # Agent Skills Progressive Disclosure tool (exposed whenever this mode has enabled skills)
        if self._enabled_skill_specs():
            _append_if_enabled(
                ToolDefinition(
                    name="read_skill",
                    description=(
                        "Load full SKILL.md instructions or a bundled reference/script/asset file "
                        "for an enabled Agent Skill on demand."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": "Skill name from the Available Skills catalog",
                            },
                            "reference": {
                                "type": "string",
                                "description": "Optional relative path inside references/, scripts/, or assets/",
                            },
                        },
                        "required": ["name"],
                    },
                )
            )

        # Discovered tools from active MCP servers configured for this mode
        if self._enabled_mcp_servers(self.active_mode):
            for mcp_td in self.mcp_manager.get_tool_definitions(reserved_tool_names=seen_names):
                _append_if_enabled(mcp_td)

        return tools

    def _validate_staged_content(self, relative_path: str, content: str) -> None:
        norm = relative_path.replace("\\", "/").lstrip("/")
        if norm == "mode.json":
            ModeMetadata.model_validate_json(content)
        elif norm == "mcpservers.json":
            parsed = json.loads(content)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("mcpServers"), dict):
                raise ValueError("mcpservers.json must be a JSON object with a top-level 'mcpServers' object.")
            for cfg in parsed["mcpServers"].values():
                MCPServerConfig.model_validate(cfg)
        elif norm.startswith("tools/") and norm.endswith(".json"):
            manifest = ToolManifest.model_validate_json(content)
            ep_norm = manifest.entrypoint.replace("\\", "/")
            if Path(manifest.entrypoint).is_absolute() or ep_norm.startswith("/") or ".." in ep_norm.split("/"):
                raise ValueError(
                    f"Tool manifest entrypoint must be a relative path inside tools/: {manifest.entrypoint!r}"
                )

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
        if (
            self._sandbox_runner is None
            or self._sandbox_runner.timeout_seconds != timeout_seconds
            or getattr(self._sandbox_runner, "max_memory_mb", None) != max_memory_mb
        ):
            from em_harness.sandbox.monty_runner import MontySandboxRunner

            self._sandbox_runner = MontySandboxRunner(
                workspace=self.workspace,
                timeout_seconds=timeout_seconds,
                max_memory_mb=max_memory_mb,
            )
        return self._sandbox_runner

    def _is_builtin_tool_allowed_in_active_mode(self, tool_name: str) -> bool:
        if tool_name in self.active_mode.metadata.disabled_tools:
            return False
        active_name = self.active_mode.metadata.name
        if active_name == "freehand":
            return (
                tool_name in {"shell", "context_manage", "memory_manage", "skill_manage", "session_search"}
                or tool_name in self.active_mode.metadata.enabled_builtin_tools
            )
        if active_name == "explorer":
            return tool_name in SAFE_FILESYSTEM_TOOLS or tool_name in CODEGRAPH_TOOLS
        if active_name == "manager":
            return (
                tool_name in TEAM_TOOL_NAMES
                or tool_name in SAFE_FILESYSTEM_TOOLS
                or tool_name in self.active_mode.metadata.enabled_builtin_tools
            )
        if active_name == "agent":
            if tool_name == "spawn_subagent":
                return self.nesting_depth < self.active_mode.metadata.max_nesting_depth
            if tool_name in self._get_doc_toolkit().tool_names:
                return tool_name in self.active_mode.metadata.enabled_builtin_tools
            return True
        if active_name == "documents":
            return (
                tool_name in self._get_doc_toolkit().tool_names
                or tool_name == "markitdown"
                or tool_name in _DOCUMENTS_FS_HELPER_TOOLS
                or tool_name in self.active_mode.metadata.enabled_builtin_tools
            )
        if tool_name == "spawn_subagent" and self.nesting_depth >= self.active_mode.metadata.max_nesting_depth:
            return False
        return tool_name in self.active_mode.metadata.enabled_builtin_tools

    def execute_tool_call(
        self,
        call: ToolCall,
        *,
        tool_timeout_seconds: float = 5.0,
        tool_max_memory_mb: int = 64,
    ) -> dict[str, Any]:
        """Execute a single synchronous normalized tool call under active-mode security boundaries."""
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

        active_name = self.active_mode.metadata.name
        if name in self.active_mode.metadata.disabled_tools:
            raise PermissionError(f"Tool {name!r} is disabled in mode {active_name!r}.")

        if active_name != "customization" and name == "read_skill":
            return self.read_mode_skill_content(
                str(args.get("name", "")),
                reference_path=str(args.get("reference", "")),
            )

        # Built-in filesystem / async tools (agent mode or explicitly enabled in custom/base mode)
        if self._is_builtin_tool_allowed_in_active_mode(name):
            if name in {"shell", "fetch", "markitdown"}:
                raise RuntimeError(f"Tool {name!r} requires async execution via execute_tool_call_async().")
            cg = self._get_codegraph_toolkit()
            if name in cg.tool_names:
                return cg.execute(name, args)
            todo = self._get_todo_toolkit()
            if name in todo.tool_names:
                return todo.execute(name, args)
            docs = self._get_doc_toolkit()
            if name in docs.tool_names:
                return docs.execute(name, args)
            if name == "memory_manage":
                return self.get_curated_memory().execute(args)
            if name == "skill_manage":
                return self.get_hermes_skills().execute(args)
            if name == "session_search":
                if active_name == "customization":
                    raise PermissionError("session_search is blocked in customization mode (Hard Context Isolation).")
                return self.get_session_search().search(
                    query=str(args.get("query") or ""),
                    session_id=str(args.get("session_id") or ""),
                    limit=int(args.get("limit") or 5),
                )
            if name == "context_manage":
                return execute_context_manage(self.conversation, args)
            fs = self._get_fs_toolkit()
            if name in fs.tool_names:
                return fs.execute(name, args)

        if active_name != "customization" and self.mcp_manager.has_tool(name):
            raise RuntimeError(
                f"MCP tool {name!r} requires async execution via execute_tool_call_async()."
            )

        if active_name in ("agent", "documents", "explorer", "freehand"):
            raise KeyError(f"Unknown tool {name!r} in active mode {active_name!r}.")

        # Customization mode meta-builder tools
        if active_name == "customization":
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
                    "content": sanitize_terminal_text(self.vault.redact(content)),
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
                critic = self.staging.run_critic()
                return {
                    "status": "review_modal_requested",
                    "staged_count": len(staged),
                    "critic_passed": critic.passed,
                    "critic_warnings": critic.warnings,
                    "__ui_action__": "open_diff_review",
                }

            if name == "get_cta_digest":
                distiller = self.get_cta_distiller()
                max_s = int(args.get("max_sessions") or 50)
                mfilter = str(args.get("mode_filter") or "").strip() or None
                digest = distiller.distill(max_sessions=max_s, mode_filter=mfilter)
                return {
                    "sessions_scanned": digest.sessions_scanned,
                    "lines_scanned": digest.lines_scanned,
                    "byte_length": digest.byte_length,
                    "digest_markdown": digest.rendered_markdown,
                }

            if name == "find_dead_mode_assets":
                from em_harness.security.staging import find_dead_mode_assets

                target_mode = self.policy.validate_target_mode_name(str(args.get("mode_name", "")))
                min_uses = max(1, int(args.get("min_uses") or 1))
                tool_counts, skill_counts = self.get_cta_distiller().collect_usage_counts()
                dead = find_dead_mode_assets(
                    self.policy.modes_dir / target_mode,
                    tool_usage_counts=tool_counts,
                    skill_usage_counts=skill_counts,
                    min_uses=min_uses,
                )
                return {"mode_name": target_mode, "dead_assets": dead}

            if name == "run_mode_eval":
                target_mode = str(args.get("mode_name") or "").strip().lower()
                report = self.get_eval_gate().evaluate_mode(target_mode)
                return {
                    "mode_name": report.mode_name,
                    "passed": report.passed,
                    "checks": [
                        {"name": c.name, "passed": c.passed, "detail": c.detail}
                        for c in report.checks
                    ],
                }

            if name == "get_rsi_archive":
                archive = self.get_rsi_archive()
                tmode = str(args.get("mode_name") or "").strip().lower() or None
                lim = max(1, min(int(args.get("limit") or 20), 100))
                cycles = archive.list_cycles(mode_name=tmode, limit=lim)
                frontier = archive.pareto_frontier(tmode, limit=5) if tmode else []
                return {
                    "cycles": [c.to_dict() for c in cycles],
                    "pareto_frontier": [c.to_dict() for c in frontier],
                    "summary_markdown": archive.summary_markdown(mode_name=tmode, limit=lim),
                }

            if name == "compute_rsi_novelty":
                tmode = str(args.get("mode_name") or "").strip().lower()
                archive = self.get_rsi_archive()
                info = archive.compute_module_novelty(tmode)
                budget = archive.build_annealed_budget(tmode)
                info["annealed_budget"] = {
                    "cycle_index": budget.cycle_index,
                    "max_files": budget.max_files,
                    "max_changed_lines": budget.max_changed_lines,
                }
                return info

            if name == "stage_prune_dead_assets":
                tmode = self.policy.validate_target_mode_name(str(args.get("mode_name", "")))
                min_uses = max(1, int(args.get("min_uses") or 1))
                tool_counts, skill_counts = self.get_cta_distiller().collect_usage_counts()
                staged = self.staging.stage_prune_dead_assets(
                    tmode,
                    tool_usage_counts=tool_counts,
                    skill_usage_counts=skill_counts,
                    min_uses=min_uses,
                )
                return {
                    "mode_name": tmode,
                    "pruned_count": len(staged),
                    "staged_deletions": [c.relative_path for c in staged],
                }

            raise PermissionError(f"Tool {name!r} is not available in customization mode.")

        if active_name == "base":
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

        raise KeyError(f"Unknown tool {name!r} in active mode {active_name!r}.")

    async def execute_tool_call_async(
        self,
        call: ToolCall,
        *,
        tool_timeout_seconds: float = 5.0,
        tool_max_memory_mb: int = 64,
        shell_timeout_seconds: float | None = None,
        fetch_transport: Any | None = None,
    ) -> dict[str, Any]:
        """Execute any tool call asynchronously without blocking the Textual event loop."""
        active_name = self.active_mode.metadata.name
        args = call.arguments or {}

        if call.name != "request_mode_switch" and call.name in self.active_mode.metadata.disabled_tools:
            raise PermissionError(f"Tool {call.name!r} is disabled in mode {active_name!r}.")

        if active_name != "customization" and call.name == "read_skill":
            return self.read_mode_skill_content(
                str(args.get("name", "")),
                reference_path=str(args.get("reference", "")),
            )

        if self._is_builtin_tool_allowed_in_active_mode(call.name):
            if call.name == "shell":
                return await run_shell_tool(
                    workspace=self.workspace,
                    arguments=args,
                    vault=self.vault,
                    policy=self.policy,
                    rootfs_runner=self._rootfs_runner,
                    allow_model_timeout=(active_name == "freehand"),
                )
            if call.name == "fetch":
                return await run_fetch_tool(
                    arguments=args,
                    vault=self.vault,
                    transport=fetch_transport,
                )
            if call.name == "markitdown":
                return await run_markitdown_tool(
                    workspace=self.workspace,
                    arguments=args,
                    vault=self.vault,
                    policy=self.policy,
                    transport=fetch_transport,
                )
            cg = self._get_codegraph_toolkit()
            if call.name in cg.tool_names:
                return await asyncio.to_thread(cg.execute, call.name, args)
            todo = self._get_todo_toolkit()
            if call.name in todo.tool_names:
                return todo.execute(call.name, args)
            docs = self._get_doc_toolkit()
            if call.name in docs.tool_names:
                return await asyncio.to_thread(docs.execute, call.name, args)
            fs = self._get_fs_toolkit()
            if call.name in fs.tool_names:
                lock_table = self._shared_workspace_locks
                write_path = args.get("path") or args.get("destination") or args.get("source")
                if (
                    lock_table is not None
                    and call.name not in SAFE_FILESYSTEM_TOOLS
                    and isinstance(write_path, str)
                ):
                    async with lock_table.lock_for(write_path):
                        return await asyncio.to_thread(fs.execute, call.name, args)
                return await asyncio.to_thread(fs.execute, call.name, args)

        if active_name != "customization" and self.mcp_manager.has_tool(call.name):
            return await self.mcp_manager.call_tool(
                call.name,
                args,
                timeout=max(shell_timeout_seconds, 30.0) if shell_timeout_seconds is not None else 30.0,
            )

        return await asyncio.to_thread(
            self.execute_tool_call,
            call,
            tool_timeout_seconds=tool_timeout_seconds,
            tool_max_memory_mb=tool_max_memory_mb,
        )

    async def run_agent_turn(
        self,
        *,
        provider: LLMProvider,
        tool_timeout_seconds: float = 5.0,
        tool_max_memory_mb: int = 64,
        shell_timeout_seconds: float | None = None,
        max_rounds: int = MAX_AGENT_TOOL_ROUNDS,
        stream: bool = False,
        approval_policy: ApprovalPolicy | Callable[[], ApprovalPolicy] = "auto_safe",
        approval_callback: Callable[[ToolCall, ToolSafetyInfo], Awaitable[bool]] | None = None,
        fetch_transport: Any | None = None,
        on_thinking: Callable[[str], None] | None = None,
        on_stream_chunk: Callable[[StreamChunk], None] | None = None,
        on_round_start: Callable[[int], None] | None = None,
        on_round_complete: Callable[[int, str, str], None] | None = None,
        on_round_metrics: Callable[[int, dict[str, Any]], dict[str, Any] | None] | None = None,
        on_tool_start: Callable[[ToolCall], None] | None = None,
        on_tool_event: Callable[[str, dict[str, Any]], None] | None = None,
        on_message_appended: Callable[[Message], None] | None = None,
        drain_user_messages: Callable[[], list[Message]] | None = None,
        thermal_guard: Any | None = None,
        on_thermal_status: Callable[[Any], None] | None = None,
    ) -> AgentTurnResult:
        """Run a full multi-step LLM + tool-calling loop until completion, stop, or HITL pause."""
        result = AgentTurnResult(final_text="")
        loop_policy = self.active_mode.metadata.loop_policy
        obs_policy = self.active_mode.metadata.observation_policy
        completion_gate = self.active_mode.metadata.completion_gate
        effective_max_rounds = min(max(1, max_rounds), max(1, loop_policy.max_rounds))
        consecutive_tool_errors = 0
        gate_retries_used = 0
        hook_mgr = self.get_hook_manager()
        plugin_hooks = self.get_plugin_registry().enabled_hooks()
        if plugin_hooks:
            hook_mgr.clear_registered_hooks()
            for ph in plugin_hooks:
                hook_mgr.register_hook(ph)

        active_thermal_guard = thermal_guard if thermal_guard is not None else self.thermal_guard

        for round_idx in range(effective_max_rounds):
            if active_thermal_guard is not None:
                await active_thermal_guard.wait_if_overheated(on_status=on_thermal_status)
            if on_round_start:
                on_round_start(round_idx)

            round_started_at = time.monotonic()
            if stream:
                def _safe_chunk(chunk: StreamChunk) -> None:
                    if not on_stream_chunk:
                        return
                    if chunk.kind == "tool_call":
                        safe_text = (
                            sanitize_terminal_text(self.vault.redact(chunk.text))
                            if chunk.text
                            else ""
                        )
                        safe_name = sanitize_terminal_text(chunk.tool_name)
                        safe_id = sanitize_terminal_text(chunk.tool_call_id)
                        on_stream_chunk(
                            StreamChunk(
                                kind="tool_call",
                                text=safe_text,
                                tool_name=safe_name,
                                tool_call_id=safe_id,
                            )
                        )
                        return
                    if not chunk.text:
                        return
                    safe_text = sanitize_terminal_text(self.vault.redact(chunk.text))
                    if safe_text:
                        on_stream_chunk(StreamChunk(kind=chunk.kind, text=safe_text))

                response = await provider.stream_complete(
                    system_prompt=self.compose_system_prompt(),
                    messages=self.conversation,
                    tools=self.get_available_tools(),
                    on_chunk=_safe_chunk,
                )
            else:
                response = await provider.complete(
                    system_prompt=self.compose_system_prompt(),
                    messages=self.conversation,
                    tools=self.get_available_tools(),
                )
            round_elapsed = max(0.001, time.monotonic() - round_started_at)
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

            round_stats: dict[str, Any] = {}
            if on_round_metrics:
                computed_stats = on_round_metrics(
                    round_idx,
                    {
                        "usage": dict(response.usage),
                        "elapsed_seconds": round_elapsed,
                        "thinking": clean_thinking,
                        "content": clean_content,
                        "tool_calls": list(response.tool_calls),
                    },
                )
                if isinstance(computed_stats, dict):
                    round_stats = dict(computed_stats)

            ctx_policy = self.active_mode.metadata.context_policy
            if ctx_policy.enable_turn_meter or self.active_mode.metadata.name == "freehand":
                meter_snap = self.get_turn_meter().record_round(
                    conversation=self.conversation,
                    usage=response.usage,
                )
                round_stats["freehand_meter"] = meter_snap
                result.meter_snapshot = meter_snap

            if on_round_complete:
                on_round_complete(round_idx, clean_thinking, clean_content)

            # ALWAYS record assistant turn when content OR tool_calls are present
            if clean_content or response.tool_calls:
                assistant_msg = Message(
                    role="assistant",
                    content=clean_content,
                    thinking=clean_thinking,
                    tool_calls=list(response.tool_calls),
                    stats=round_stats,
                    id=new_message_id(),
                )
                self.conversation.append(assistant_msg)
                if on_message_appended:
                    on_message_appended(assistant_msg)

            if clean_content:
                result.final_text = clean_content

            if not response.tool_calls:
                if drain_user_messages is not None:
                    queued = drain_user_messages()
                    if queued:
                        for q_msg in queued:
                            self.conversation.append(q_msg)
                            if on_message_appended:
                                on_message_appended(q_msg)
                        continue

                # ModularRSI Module 5 (CompletionGate) + Claude Code Stop Hook
                if gate_retries_used < completion_gate.max_gate_retries:
                    gate_block_reason = ""
                    if completion_gate.block_empty_final_answer and not clean_content.strip():
                        gate_block_reason = "Completion gate: final answer was empty; provide a concise final response."
                    elif (
                        completion_gate.require_verification_command
                        and completion_gate.verification_command.strip()
                        and self.active_mode.metadata.name != "customization"
                    ):
                        import subprocess as _sp

                        vcmd = completion_gate.verification_command.strip()
                        vproc = await asyncio.to_thread(
                            _sp.run,
                            vcmd,
                            shell=True,
                            cwd=str(self.effective_workspace()),
                            capture_output=True,
                            text=True,
                            timeout=60.0,
                            check=False,
                        )
                        if vproc.returncode != 0:
                            err_snip = sanitize_terminal_text(
                                self.vault.redact((vproc.stderr or vproc.stdout).strip()[:400])
                            )
                            gate_block_reason = (
                                f"Completion gate verification command `{vcmd}` failed (exit {vproc.returncode}): "
                                f"{err_snip}. Fix the issue and verify before finishing."
                            )

                    if not gate_block_reason:
                        stop_decision = await hook_mgr.run_event(
                            "Stop",
                            {
                                "mode": self.active_mode.metadata.name,
                                "workspace": str(self.effective_workspace()),
                                "final_text": clean_content[:1000],
                            },
                        )
                        if stop_decision.blocked:
                            gate_block_reason = stop_decision.reason or "Blocked by Stop hook."

                    if gate_block_reason:
                        gate_retries_used += 1
                        gate_msg = Message(
                            role="user",
                            content=f"[Harness Gate] {gate_block_reason}",
                            id=new_message_id(),
                        )
                        self.conversation.append(gate_msg)
                        if on_message_appended:
                            on_message_appended(gate_msg)
                        continue
                break

            pause_for_hitl = False

            # Fast path: if 2+ tool calls in this round are ALL safe read-only calls requiring
            # zero interactive approval and not meta/team/subagent calls, run them concurrently
            # via asyncio.gather while preserving exact response ordering (Claude Code / OpenCode style).
            _parallel_outcomes: dict[int, dict[str, Any]] = {}
            if len(response.tool_calls) >= 2:
                _batch_policy: ApprovalPolicy = (
                    approval_policy() if callable(approval_policy) else approval_policy
                )
                _can_parallel = True
                for _c in response.tool_calls:
                    _msrv = self.mcp_manager.get_tool_server(_c.name)
                    _needs, _sinfo = requires_user_approval(
                        _batch_policy, _c.name, _c.arguments or {}, mcp_server=_msrv
                    )
                    if (
                        _needs
                        or not _sinfo.is_safe
                        or _c.name in TEAM_TOOL_NAMES
                        or _c.name in {"spawn_subagent", "request_mode_switch", "open_diff_review", "shell", "context_manage", "memory_manage", "skill_manage"}
                    ):
                        _can_parallel = False
                        break
                if _can_parallel and not hook_mgr.load_hooks("PreToolUse") and not hook_mgr.load_hooks("PostToolUse"):
                    if active_thermal_guard is not None:
                        await active_thermal_guard.wait_if_overheated(on_status=on_thermal_status)
                    for _c in response.tool_calls:
                        if on_tool_start:
                            on_tool_start(_c)

                    async def _run_one_parallel(_c: ToolCall) -> dict[str, Any]:
                        try:
                            return await self.execute_tool_call_async(
                                _c,
                                tool_timeout_seconds=tool_timeout_seconds,
                                tool_max_memory_mb=tool_max_memory_mb,
                                shell_timeout_seconds=shell_timeout_seconds,
                                fetch_transport=fetch_transport,
                            )
                        except Exception as exc:
                            return {"error": sanitize_terminal_text(self.vault.redact(str(exc)))}

                    _gathered = await asyncio.gather(*(_run_one_parallel(_c) for _c in response.tool_calls))
                    for _idx, _out in enumerate(_gathered):
                        _parallel_outcomes[_idx] = _out

            for _tc in response.tool_calls:
                self._learning_nudger.observe_tool_call(_tc.name)

            for call_idx, call in enumerate(response.tool_calls):
                if call_idx in _parallel_outcomes:
                    outcome = _parallel_outcomes[call_idx]
                    result.tool_events.append({"tool": call.name, "outcome": outcome})
                    if on_tool_event:
                        on_tool_event(call.name, outcome)
                    serialized_outcome = json.dumps(outcome, ensure_ascii=False)
                    if len(serialized_outcome) > obs_policy.max_tool_output_chars:
                        serialized_outcome = (
                            serialized_outcome[: obs_policy.max_tool_output_chars]
                            + "... [truncated by observation_policy]"
                        )
                    if isinstance(outcome, dict) and outcome.get("error"):
                        consecutive_tool_errors += 1
                    else:
                        consecutive_tool_errors = 0
                    tool_msg = Message(
                        role="tool",
                        content=serialized_outcome,
                        tool_call_id=call.id,
                        tool_name=call.name,
                        id=new_message_id(),
                    )
                    self.conversation.append(tool_msg)
                    if on_message_appended:
                        on_message_appended(tool_msg)
                    continue

                # Re-evaluate approval policy dynamically before EVERY tool call so
                # mid-session policy changes take immediate effect within an active turn.
                active_policy: ApprovalPolicy = (
                    approval_policy() if callable(approval_policy) else approval_policy
                )
                mcp_srv = self.mcp_manager.get_tool_server(call.name)
                needs_approval, safety_info = requires_user_approval(
                    active_policy,
                    call.name,
                    call.arguments or {},
                    mcp_server=mcp_srv,
                )

                if active_thermal_guard is not None:
                    await active_thermal_guard.wait_if_overheated(on_status=on_thermal_status)

                # Deterministic PreToolUse lifecycle hook (Claude Code / OpenCode style)
                pre_decision = await hook_mgr.run_event(
                    "PreToolUse",
                    {
                        "tool_name": call.name,
                        "arguments": call.arguments or {},
                        "mode": self.active_mode.metadata.name,
                        "workspace": str(self.effective_workspace()),
                    },
                    match_target=call.name,
                )
                if pre_decision.blocked:
                    outcome = {
                        "status": "blocked_by_hook",
                        "error": f"PreToolUse hook blocked '{call.name}': {pre_decision.reason}",
                    }
                    result.tool_events.append({"tool": call.name, "outcome": outcome})
                    if on_tool_event:
                        on_tool_event(call.name, outcome)
                    tool_msg = Message(
                        role="tool",
                        content=json.dumps(outcome, ensure_ascii=False),
                        tool_call_id=call.id,
                        tool_name=call.name,
                        id=new_message_id(),
                    )
                    self.conversation.append(tool_msg)
                    if on_message_appended:
                        on_message_appended(tool_msg)
                    consecutive_tool_errors += 1
                    continue

                if needs_approval:
                    approved = False
                    if approval_callback is not None:
                        try:
                            approved = bool(await approval_callback(call, safety_info))
                        except asyncio.CancelledError:
                            for remaining_call in response.tool_calls[call_idx:]:
                                cancel_msg = Message(
                                    role="tool",
                                    content=json.dumps(
                                        {"status": "cancelled", "error": "Tool execution cancelled by user."},
                                        ensure_ascii=False,
                                    ),
                                    tool_call_id=remaining_call.id,
                                    tool_name=remaining_call.name,
                                    id=new_message_id(),
                                )
                                self.conversation.append(cancel_msg)
                                if on_message_appended:
                                    on_message_appended(cancel_msg)
                            raise
                    if not approved:
                        final_policy: ApprovalPolicy = (
                            approval_policy() if callable(approval_policy) else approval_policy
                        )
                        outcome: dict[str, Any] = {
                            "status": "denied_by_user",
                            "error": (
                                f"Tool '{call.name}' denied under '{final_policy}' approval policy "
                                f"({safety_info.reason})."
                            ),
                            "risk": safety_info.risk,
                        }
                        result.tool_events.append({"tool": call.name, "outcome": outcome})
                        if on_tool_event:
                            on_tool_event(call.name, outcome)
                        tool_msg = Message(
                            role="tool",
                            content=json.dumps(outcome, ensure_ascii=False),
                            tool_call_id=call.id,
                            tool_name=call.name,
                            id=new_message_id(),
                        )
                        self.conversation.append(tool_msg)
                        if on_message_appended:
                            on_message_appended(tool_msg)
                        continue

                if on_tool_start:
                    on_tool_start(call)

                # Automatic pre-mutation workspace file snapshot checkpoint for `/undo`
                _mut_args = call.arguments or {}
                if call.name in {"write_file", "append_file", "edit_file", "move_file"} and not bool(
                    _mut_args.get("dryRun", False)
                ):
                    _snap_targets = [
                        str(_mut_args[k])
                        for k in ("path", "source", "destination")
                        if isinstance(_mut_args.get(k), str) and _mut_args.get(k)
                    ]
                    if _snap_targets:
                        self.get_checkpoint_manager().create_checkpoint(
                            _snap_targets, label=f"before {call.name}"
                        )
                elif call.name == "apply_patch" and not bool(_mut_args.get("dry_run", False)):
                    _patch_str = str(_mut_args.get("patch") or "")
                    _patch_paths: list[str] = []
                    for _pl in _patch_str.splitlines():
                        if _pl.startswith(("+++ ", "--- ")):
                            _rawp = _pl[4:].split("\t", 1)[0].strip()
                            if _rawp != "/dev/null":
                                _cleanp = _rawp[2:] if _rawp.startswith(("a/", "b/")) else _rawp
                                if _cleanp and _cleanp not in _patch_paths:
                                    _patch_paths.append(_cleanp)
                    if _patch_paths:
                        self.get_checkpoint_manager().create_checkpoint(
                            _patch_paths, label="before apply_patch"
                        )

                try:
                    if call.name in TEAM_TOOL_NAMES and self._is_builtin_tool_allowed_in_active_mode(call.name):
                        outcome = await run_team_tool(
                            parent_manager=self,
                            tool_name=call.name,
                            arguments=call.arguments or {},
                            provider=provider,
                            approval_policy=approval_policy,
                            approval_callback=approval_callback,
                            fetch_transport=fetch_transport,
                            tool_timeout_seconds=tool_timeout_seconds,
                            tool_max_memory_mb=tool_max_memory_mb,
                        )
                    elif call.name == "spawn_subagent" and self._is_builtin_tool_allowed_in_active_mode("spawn_subagent"):
                        outcome = await run_spawn_subagent_tool(
                            parent_manager=self,
                            arguments=call.arguments or {},
                            provider=provider,
                            approval_policy=approval_policy,
                            approval_callback=approval_callback,
                            fetch_transport=fetch_transport,
                            tool_timeout_seconds=tool_timeout_seconds,
                            tool_max_memory_mb=tool_max_memory_mb,
                        )
                    else:
                        outcome = await self.execute_tool_call_async(
                            call,
                            tool_timeout_seconds=tool_timeout_seconds,
                            tool_max_memory_mb=tool_max_memory_mb,
                            shell_timeout_seconds=shell_timeout_seconds,
                            fetch_transport=fetch_transport,
                        )
                except asyncio.CancelledError:
                    # Emit synthetic cancelled tool responses for this and any remaining calls
                    # so conversation history never retains dangling assistant tool_calls (HTTP 400).
                    for remaining_call in response.tool_calls[call_idx:]:
                        cancel_msg = Message(
                            role="tool",
                            content=json.dumps(
                                {"status": "cancelled", "error": "Tool execution cancelled by user."},
                                ensure_ascii=False,
                            ),
                            tool_call_id=remaining_call.id,
                            tool_name=remaining_call.name,
                        )
                        self.conversation.append(cancel_msg)
                        if on_message_appended:
                            on_message_appended(cancel_msg)
                    raise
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

                post_decision = await hook_mgr.run_event(
                    "PostToolUse",
                    {
                        "tool_name": call.name,
                        "arguments": call.arguments or {},
                        "outcome": outcome,
                        "mode": self.active_mode.metadata.name,
                        "workspace": str(self.effective_workspace()),
                    },
                    match_target=call.name,
                )
                if post_decision.additional_context and isinstance(outcome, dict):
                    outcome["hook_context"] = "\n".join(post_decision.additional_context)

                result.tool_events.append({"tool": call.name, "outcome": outcome})
                if on_tool_event:
                    on_tool_event(call.name, outcome)

                serialized_outcome = json.dumps(outcome, ensure_ascii=False)
                if len(serialized_outcome) > obs_policy.max_tool_output_chars:
                    serialized_outcome = (
                        serialized_outcome[: obs_policy.max_tool_output_chars]
                        + "... [truncated by observation_policy]"
                    )
                if isinstance(outcome, dict) and outcome.get("error"):
                    consecutive_tool_errors += 1
                else:
                    consecutive_tool_errors = 0

                tool_msg = Message(
                    role="tool",
                    content=serialized_outcome,
                    tool_call_id=call.id,
                    tool_name=call.name,
                    id=new_message_id(),
                )
                self.conversation.append(tool_msg)
                if on_message_appended:
                    on_message_appended(tool_msg)

            if (
                loop_policy.stop_on_repeated_error
                and consecutive_tool_errors >= loop_policy.max_consecutive_tool_errors
            ):
                break

            if pause_for_hitl:
                break

            if drain_user_messages is not None:
                queued = drain_user_messages()
                for q_msg in queued:
                    self.conversation.append(q_msg)
                    if on_message_appended:
                        on_message_appended(q_msg)

        # If customization mode staged files in this turn, prompt review automatically
        if (
            self.active_mode.metadata.name == "customization"
            and not self.staging.build_review().is_empty
            and any(ev["tool"] in ("stage_mode_file", "stage_delete_mode_file") for ev in result.tool_events)
        ):
            result.should_open_diff_review = True

        if (
            self.active_mode.metadata.name != "customization"
            and self.active_mode.metadata.context_policy.enable_learning_loop_nudges
        ):
            nudge = self._learning_nudger.finish_turn()
            if nudge:
                result.learning_nudge = nudge

        # Automatically release idle/unneeded subsystems at the end of every agent turn
        self.unload_idle_resources(force_idle_shutdown=False)
        return result
