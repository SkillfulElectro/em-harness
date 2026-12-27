"""Main cross-platform Textual TUI for EM Harness (Markdown boxes, streaming, Stop, Approval, lean RAM)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.widgets import Button, Static, TextArea

from em_harness import __version__
from em_harness.config import get_harness_home, load_settings, save_settings
from em_harness.history.store import ChatHistoryStore
from em_harness.attachments import (
    format_attachment_chip_label,
    prepare_attachment,
)
from em_harness.llm.base import (
    FileAttachment,
    Message,
    StreamChunk,
    ToolCall,
    format_api_error,
)
from em_harness.llm.caching import extract_cache_telemetry, format_cache_telemetry
from em_harness.llm.conversation import (
    ensure_message_ids,
    find_dependent_delete_indices,
    new_message_id,
)
from em_harness.llm.titling import (
    clean_generated_title,
    derive_fallback_title,
    generate_chat_title,
)
from em_harness.llm.context import (
    ContextCompactor,
    build_message_stats,
    compute_chat_context_tokens,
    estimate_conversation_tokens,
    estimate_tokens,
    format_chat_context_usage,
    format_message_stats,
    resolve_context_window,
)
from em_harness.llm.factory import create_provider
from em_harness.modes.manager import ModeManager
from em_harness.runtime.memory import MemoryManager, get_process_rss_mb
from em_harness.runtime.thermal import ThermalGuard, ThermalPauseStatus
from em_harness.security.approval import (
    APPROVAL_POLICY_LABELS,
    APPROVAL_POLICY_SHORT_LABELS,
    ApprovalPolicy,
    ToolSafetyInfo,
    requires_user_approval,
)
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault
from em_harness.tui.widgets import (
    AssistantResponseBox,
    AttachmentChip,
    ChatScroll,
    CompactActionButton,
    CompactionActivityBox,
    MarkdownMessageBox,
    NoticeLevel,
    PromptTextArea,
    SPINNER_FRAMES,
    SystemNoticeBox,
    TeamAgentActivityBox,
    ThinkingMessageBox,
    ToolActivityBox,
    ToolExecutionBox,
    UserMessageBox,
)
from em_harness.versioning.git_store import DulwichConfigStore


class EMHarnessApp(App[None]):
    """Lightweight Textual TUI with selectable streaming, Stop control, approval policy, and Markdown boxes."""

    TITLE = f"EM Harness v{__version__}"
    BINDINGS = [
        Binding("f2", "open_settings", "Settings"),
        Binding("f3", "open_secrets", "Secrets"),
        Binding("f4", "open_modes", "Modes"),
        Binding("f5", "open_chats", "Chats"),
        Binding("f6", "open_review", "Review"),
        Binding("f7", "toggle_stream", "Stream"),
        Binding("f8", "open_approval_policy", "Approval"),
        Binding("escape", "stop_generation", "Stop"),
        Binding("pageup", "scroll_chat_up", "Scroll Up", show=False),
        Binding("pagedown", "scroll_chat_down", "Scroll Down", show=False),
        Binding("ctrl+t", "toggle_thinking", "Thinking"),
        Binding("ctrl+g", "open_git_history", "Git"),
        Binding("ctrl+o", "attach_file", "Attach File"),
        Binding("ctrl+u", "unload_memory", "Unload RAM"),
    ]

    CSS = """
    Screen {
        background: #090d16;
        color: #e2e8f0;
    }
    #status-bar {
        height: 1;
        background: #0d1321;
        color: #f1f5f9;
        padding: 0 2;
        text-style: bold;
    }
    #action-bar {
        height: 4;
        background: #0b111e;
        border-bottom: solid #1e293b;
        padding: 0 1;
        align-vertical: middle;
        overflow-x: auto;
        scrollbar-size-horizontal: 0;
    }
    #model-context-bar {
        height: auto;
        min-height: 2;
        background: #0f1729;
        color: #7dd3fc;
        border-bottom: solid #1e293b;
        padding: 0 2;
    }
    #model-context-bar.ctx-warn {
        background: #231b0d;
        color: #fcd34d;
    }
    #model-context-bar.ctx-critical {
        background: #2a1016;
        color: #fda4af;
        text-style: bold;
    }
    #action-bar Button {
        margin-right: 1;
        min-width: 6;
        padding: 0 1;
    }
    #thinking-banner {
        height: auto;
        background: #13203b;
        color: #93c5fd;
        padding: 0 2;
        border-bottom: solid #2563eb;
        display: none;
    }
    #thinking-banner.visible {
        display: block;
    }
    #chat-scroll {
        height: 1fr;
        padding: 1 2;
        background: #090d16;
    }
    #composer-dock {
        dock: bottom;
        height: auto;
        background: #0b111e;
        border-top: solid #1e293b;
        padding: 0;
        margin: 0;
    }
    #composer-meta-bar {
        height: 1;
        width: 100%;
        background: #0d1525;
        color: #94a3b8;
        padding: 0 2;
        align-vertical: middle;
    }
    #composer-meta-text {
        width: 1fr;
        height: 1;
        color: #94a3b8;
    }
    #btn-attach {
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 11;
        padding: 0 1;
        margin-left: 1;
        border: none;
        border-top: none;
        border-bottom: none;
        background: #17253d;
        color: #7dd3fc;
    }
    #btn-attach:hover {
        background: #1d3557;
        color: #e0f2fe;
    }
    #btn-send-queued {
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 10;
        padding: 0 1;
        margin-left: 1;
        border: none;
        background: #1e3a8a;
        color: #e0f2fe;
        display: none;
    }
    #btn-send-queued.visible {
        display: block;
    }
    #btn-send-queued:hover {
        background: #2563eb;
        color: #ffffff;
    }
    #composer-attachments {
        height: auto;
        width: 100%;
        padding: 0 2;
        margin-top: 1;
        background: #0b111e;
        overflow-x: auto;
        scrollbar-size-horizontal: 0;
        display: none;
    }
    #composer-attachments.has-attachments {
        display: block;
    }
    #composer-bar {
        height: auto;
        background: #0b111e;
        padding: 1 1 0 1;
        margin: 0 0 1 0;
        align-vertical: bottom;
    }
    #prompt-input {
        width: 1fr;
        height: 3;
        min-height: 3;
        max-height: 12;
        border: round #2b3b55;
        background: #0f172a;
        color: #f8fafc;
    }
    #prompt-input:focus {
        border: round #38bdf8;
    }
    #btn-stop {
        margin-left: 1;
        min-width: 10;
    }
    #btn-stop.send-inactive {
        color: #64748b;
        background: #1e293b;
        opacity: 0.55;
    }
    #btn-compact {
        margin-left: 1;
        min-width: 10;
    }
    CompactActionButton,
    CompactActionButton.-style-default,
    CompactActionButton.-style-flat,
    MarkdownMessageBox .msg-select-btn,
    MarkdownMessageBox .msg-edit-btn,
    MarkdownMessageBox .msg-copy-btn,
    MarkdownMessageBox .msg-delete-btn,
    SystemNoticeBox .notice-copy-btn,
    ToolActivityBox .activity-copy-btn,
    ToolActivityBox .activity-inspect-btn,
    ToolExecutionBox .tool-inspect-btn {
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 8;
        padding: 0 1;
        margin-left: 1;
        border: none;
        border-top: none;
        border-bottom: none;
        border-left: none;
        border-right: none;
        background: #182234;
        color: #e2e8f0;
        text-style: none;
    }
    CompactActionButton:hover,
    MarkdownMessageBox .msg-select-btn:hover,
    MarkdownMessageBox .msg-edit-btn:hover,
    MarkdownMessageBox .msg-copy-btn:hover,
    SystemNoticeBox .notice-copy-btn:hover,
    ToolActivityBox .activity-copy-btn:hover,
    ToolActivityBox .activity-inspect-btn:hover,
    ToolExecutionBox .tool-inspect-btn:hover {
        background: #28354d;
        color: #f8fafc;
        border: none;
        border-top: none;
        border-bottom: none;
    }
    MarkdownMessageBox .msg-delete-btn,
    TeamAgentActivityBox .team-card-stop-btn {
        background: #231622;
        color: #fda4af;
    }
    MarkdownMessageBox .msg-delete-btn:hover,
    TeamAgentActivityBox .team-card-stop-btn:hover {
        background: #7f1d1d;
        color: #fff1f2;
    }
    CompactActionButton.copied,
    MarkdownMessageBox .msg-copy-btn.copied,
    SystemNoticeBox .notice-copy-btn.copied,
    ToolActivityBox .activity-copy-btn.copied {
        background: #166534;
        color: #dcfce7;
    }
    """

    def __init__(
        self,
        *,
        workspace: Path,
        harness_home: Path | None = None,
        initial_session_id: str | None = None,
        initial_mode: str | None = None,
        initial_workspace_image: str | None = None,
        initial_workspace_mount_mode: str = "isolated",
    ) -> None:
        super().__init__()
        self.workspace = workspace.resolve()
        self.harness_home = get_harness_home(harness_home)
        self.settings = load_settings(self.harness_home)
        self.vault = SecretVault()
        self.git_store = DulwichConfigStore(self.harness_home)
        self.history_store = ChatHistoryStore(self.harness_home)
        self.memory_manager = MemoryManager(
            keep_recent_thinking_turns=self.settings.max_in_memory_thinking_turns,
            idle_timeout_seconds=self.settings.sandbox_idle_timeout_seconds,
        )
        self.thermal_guard = ThermalGuard(get_settings=lambda: self.settings)
        self.mode_manager = ModeManager(
            harness_home=self.harness_home,
            workspace=self.workspace,
            vault=self.vault,
            git_store=self.git_store,
        )
        self.mode_manager.thermal_guard = self.thermal_guard
        self._auto_reclaim_timer: Any | None = None
        self._workspace_image_init_error: str | None = None
        chosen_img = initial_workspace_image
        if chosen_img is None and self.settings.workspace_backend == "oci":
            chosen_img = self.settings.workspace_image
        if chosen_img:
            try:
                self.mode_manager.set_workspace_image(
                    chosen_img,
                    mount_mode=initial_workspace_mount_mode or self.settings.workspace_mount_mode,
                    idle_timeout_seconds=self.settings.sandbox_idle_timeout_seconds,
                    allow_network=False,
                )
            except Exception as exc:
                self._workspace_image_init_error = sanitize_terminal_text(
                    self.vault.redact(f"{chosen_img}: {exc}")
                )
        if initial_mode:
            target = initial_mode.strip().lower()
            if target != self.mode_manager.active_mode.metadata.name:
                self.mode_manager.active_mode = self.mode_manager.load_mode(target)
        self.compactor = ContextCompactor(
            threshold_ratio=self.settings.llm.compaction_threshold
        )
        self.active_session_id: str | None = initial_session_id
        self._active_chat_title: str = ""
        self._pending_title_session_id: str | None = None
        self._pending_title_user_text: str = ""
        self._busy = False
        self._compacting = False
        self._mcp_startup_task: asyncio.Task[None] | None = None
        self._mode_sync_task: asyncio.Task[None] | None = None
        self._active_turn_task: asyncio.Task[None] | None = None
        self._compaction_task: asyncio.Task[None] | None = None
        self._title_task: asyncio.Task[None] | None = None
        self._pending_approval_future: asyncio.Future[bool] | None = None
        self._pending_approval_call: ToolCall | None = None
        self._pending_approval_modal: Any | None = None
        self._thinking_started_at: float | None = None
        self._thinking_timer: Any | None = None
        self._banner_phase: str = ""
        self._banner_frame_idx: int = 0
        self._active_tool_exec_box: ToolActivityBox | None = None
        self._pending_attachments: list[FileAttachment] = []
        self._last_cache_telemetry: dict[str, Any] | None = None
        self._last_round_response_box: AssistantResponseBox | None = None
        self._last_round_thinking_box: ThinkingMessageBox | None = None
        self._mid_loop_user_messages: list[Message] = []
        self._rendered_msg_ids: set[str] = set()
        self._team_agent_boxes: dict[str, TeamAgentActivityBox] = {}
        self.mode_manager.set_team_status_callback(self._on_team_agent_status_change)

    def _stream_button_label(self) -> str:
        return "F7 Stream: ON" if self.settings.llm.stream_enabled else "F7 Stream: OFF"

    def _approval_button_label(self) -> str:
        short = APPROVAL_POLICY_SHORT_LABELS[self.settings.approval_policy]
        return f"F8 Approval: {short}"

    def _approval_button_variant(self) -> str:
        policy = self.settings.approval_policy
        if policy == "auto_approve":
            return "error"
        if policy == "always_review":
            return "warning"
        return "primary"

    def _workspace_mode_info(self) -> dict[str, Any]:
        is_virtual = bool(self.mode_manager.has_virtual_workspace())
        image = sanitize_terminal_text(str(getattr(self.mode_manager, "_workspace_image", "") or "")).strip()
        ws_id = sanitize_terminal_text(str(getattr(self.mode_manager, "_workspace_session_id", "") or "")).strip()
        host_path = str(self.workspace)
        try:
            effective_path = str(self.mode_manager.effective_workspace())
        except Exception:
            effective_path = host_path
        host_name = sanitize_terminal_text(self.workspace.name or host_path)
        return {
            "is_virtual": is_virtual,
            "mode": "VIRTUAL" if is_virtual else "ACTUAL",
            "image": image,
            "workspace_id": ws_id,
            "host_path": host_path,
            "effective_path": effective_path,
            "short_target": image if (is_virtual and image) else host_name,
        }

    def _workspace_button_label(self) -> str:
        info = self._workspace_mode_info()
        return "WS: Virtual" if info["is_virtual"] else "WS: Actual"

    def _workspace_button_variant(self) -> str:
        return "warning" if self._workspace_mode_info()["is_virtual"] else "default"

    def _workspace_button_tooltip(self) -> str:
        info = self._workspace_mode_info()
        if info["is_virtual"]:
            return (
                f"Active workspace: VIRTUAL OCI ({info['image']}, id={info['workspace_id'] or 'default'}, "
                f"isolated={info['effective_path']}) — click to switch Actual / Virtual"
            )
        return f"Active workspace: ACTUAL host directory ({info['host_path']}) — click to switch Actual / Virtual"

    def _team_button_state(self) -> tuple[str, str, str]:
        orch = getattr(self.mode_manager, "_team_orchestrator", None)
        if orch is None or orch.total_count <= 0:
            return (
                "Team",
                "default",
                "Boss / Manager: run & inspect multiple agents on the shared workspace",
            )
        active = orch.active_count
        total = orch.total_count
        has_errors = any(a.status == "error" for a in orch.list_agents())
        if active > 0:
            return (
                f"Team ({active} run)",
                "primary",
                f"{active} running / {total} total team agent(s) on shared workspace — click to monitor & inspect",
            )
        return (
            f"Team ({total})",
            "warning" if has_errors else "success",
            f"{total} team agent(s) on shared workspace — click to inspect outputs & logs",
        )

    def _max_chat_widgets(self) -> int:
        # Derive a bounded widget ceiling from max_scrollback_lines to preserve lean RAM
        return max(40, self.settings.max_scrollback_lines // 4)

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self._format_status_bar(), id="status-bar", markup=False)
            with Horizontal(id="action-bar"):
                yield Button("F2 Settings", id="btn-settings", tooltip="Providers, models, workspace & limits [F2]")
                yield Button(
                    self._workspace_button_label(),
                    id="btn-workspace",
                    variant=self._workspace_button_variant(),  # type: ignore[arg-type]
                    tooltip=self._workspace_button_tooltip(),
                )
                yield Button("F3 Secrets", id="btn-secrets", tooltip="Manage vaulted API keys & secrets [F3]")
                yield Button("F4 Modes", id="btn-modes", tooltip="Switch or configure modes, tools, skills & MCPs [F4]")
                yield Button(
                    self._team_button_state()[0],
                    id="btn-team",
                    variant=self._team_button_state()[1],  # type: ignore[arg-type]
                    tooltip=self._team_button_state()[2],
                )
                yield Button("F5 Chats", id="btn-chats", tooltip="Browse, open, or start chat sessions [F5]")
                yield Button("F6 Review", id="btn-review", tooltip="Review & commit staged customization diffs [F6]")
                yield Button(
                    self._stream_button_label(),
                    id="btn-stream",
                    variant="success" if self.settings.llm.stream_enabled else "default",
                    tooltip="Toggle live response streaming [F7]",
                )
                yield Button(
                    self._approval_button_label(),
                    id="btn-approval",
                    variant=self._approval_button_variant(),  # type: ignore[arg-type]
                    tooltip="Change tool approval policy [F8]",
                )
                yield Button(
                    "Think",
                    id="btn-thinking",
                    variant="success" if self.settings.llm.show_thinking else "default",
                    tooltip="Toggle reasoning block visibility [Ctrl+T]",
                )
                yield Button("Git", id="btn-git", tooltip="View & rollback Dulwich config history [Ctrl+G]")
                yield Button("Unload", id="btn-unload", tooltip="Release idle runtimes & trim RAM [Ctrl+U]")
            yield Static(self._format_model_context_bar(), id="model-context-bar", markup=False)
            yield Static("", id="thinking-banner", markup=False)
            yield ChatScroll(id="chat-scroll")
            with Vertical(id="composer-dock"):
                with Horizontal(id="composer-meta-bar"):
                    yield Static(self._format_composer_meta(), id="composer-meta-text", markup=False)
                    yield CompactActionButton(
                        "Attach File",
                        id="btn-attach",
                        tooltip="Attach workspace files (images, PDF, DOCX, PPTX, XLSX, code) [Ctrl+O]",
                    )
                    yield CompactActionButton(
                        "Send Msg",
                        id="btn-send-queued",
                        tooltip="Send typed message into the running agentic loop",
                    )
                yield Horizontal(id="composer-attachments")
                with Horizontal(id="composer-bar"):
                    yield PromptTextArea(
                        placeholder=(
                            "Message or paste code (Enter send, Shift+Enter / Ctrl+J newline, Ctrl+O attach) or /help"
                        ),
                        id="prompt-input",
                    )
                    yield Button(
                        "Send",
                        id="btn-stop",
                        variant="default",
                        disabled=True,
                        classes="send-inactive",
                    )
                    yield Button("Compact", id="btn-compact", variant="default")

    def _chat_scroll(self) -> ChatScroll:
        return self.query_one("#chat-scroll", ChatScroll)

    def _scroll_chat_to_end(self, chat: ChatScroll, *, force: bool = False) -> None:
        if force:
            chat.enable_auto_follow(scroll_now=True)
        else:
            chat.schedule_follow_scroll()

    def _prune_old_chat_widgets(self, chat: ChatScroll) -> None:
        limit = self._max_chat_widgets()
        children = list(chat.children)
        excess = len(children) - limit
        if excess > 0:
            for widget in children[:excess]:
                widget.remove()

    def _append_chat_widget(self, widget: Any, *, force_scroll: bool = False) -> None:
        chat = self._chat_scroll()
        chat.mount(widget)
        self._prune_old_chat_widgets(chat)
        self._scroll_chat_to_end(chat, force=force_scroll)

    def _append_notice(self, message: str, *, level: NoticeLevel = "info") -> None:
        self._append_chat_widget(
            SystemNoticeBox(
                message,
                level=level,
                text_direction=self.settings.text_direction,
                rtl_shaping=self.settings.rtl_shaping_enabled,
            ),
            force_scroll=False,
        )

    def _append_tool_notice(
        self,
        message: str,
        *,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        outcome: dict[str, Any] | None = None,
        status: str = "completed",
        level: NoticeLevel = "tool",
    ) -> None:
        self._append_chat_widget(
            ToolExecutionBox(
                message,
                tool_name=tool_name,
                arguments=arguments,
                outcome=outcome,
                status=status,
                level=level,
                text_direction=self.settings.text_direction,
                rtl_shaping=self.settings.rtl_shaping_enabled,
            ),
            force_scroll=False,
        )

    @staticmethod
    def _format_attachments_banner(attachments: list[FileAttachment]) -> str:
        if not attachments:
            return ""
        labels = [format_attachment_chip_label(att) for att in attachments]
        return "Attachments: " + "  ·  ".join(labels)

    def _format_composer_meta(self) -> str:
        mode = sanitize_terminal_text(self.mode_manager.active_mode.metadata.name)
        model_id = sanitize_terminal_text(self.settings.llm.model)
        ws_info = self._workspace_mode_info()
        ws_label = (
            f"WS: VIRTUAL ({ws_info['short_target']})"
            if ws_info["is_virtual"]
            else f"WS: ACTUAL ({ws_info['short_target']})"
        )
        att_part = (
            f" · {len(self._pending_attachments)} file(s) attached"
            if self._pending_attachments
            else ""
        )
        return (
            f"Mode: {mode} · {ws_label} · Model: {model_id}{att_part}  "
            f"| Enter: send · Shift+Enter: newline · Ctrl+O: attach"
        )

    def _refresh_composer_meta(self) -> None:
        if not self.is_running:
            return
        try:
            self.query_one("#composer-meta-text", Static).update(self._format_composer_meta())
        except NoMatches:
            pass

    def _refresh_attachment_tray(self) -> None:
        if not self.is_running:
            return
        try:
            tray = self.query_one("#composer-attachments", Horizontal)
        except NoMatches:
            return
        tray.remove_children()
        if self._pending_attachments:
            tray.add_class("has-attachments")
            for att in self._pending_attachments:
                tray.mount(AttachmentChip(att.id, format_attachment_chip_label(att)))
        else:
            tray.remove_class("has-attachments")
        self._refresh_composer_meta()
        self._sync_action_buttons()

    def attach_file(self, path_str: str) -> FileAttachment | None:
        """Validate and stage a workspace file attachment for the next message."""
        try:
            att = prepare_attachment(
                self.workspace,
                path_str,
                policy=self.mode_manager.policy,
                vault=self.vault,
            )
        except Exception as exc:
            self._append_notice(f"[attach] {sanitize_terminal_text(str(exc))}", level="error")
            return None
        if any(existing.path == att.path for existing in self._pending_attachments):
            self._append_notice(
                f"[attach] '{sanitize_terminal_text(att.name)}' is already attached.",
                level="warning",
            )
            return None
        self._pending_attachments.append(att)
        self._refresh_attachment_tray()
        return att

    def remove_pending_attachment(self, attachment_id: str) -> bool:
        before = len(self._pending_attachments)
        self._pending_attachments = [
            a for a in self._pending_attachments if a.id != attachment_id
        ]
        if len(self._pending_attachments) != before:
            self._refresh_attachment_tray()
            return True
        return False

    def clear_pending_attachments(self) -> None:
        if self._pending_attachments:
            self._pending_attachments.clear()
        self._refresh_attachment_tray()

    def action_attach_file(self) -> None:
        from em_harness.tui.modals import AttachFileModal

        def _after_pick(chosen_path: str | None) -> None:
            if chosen_path:
                self.attach_file(chosen_path)
            self._restore_composer_focus()

        self.push_screen(AttachFileModal(self.workspace), callback=_after_pick)

    def on_attachment_chip_removed(self, event: AttachmentChip.Removed) -> None:
        event.stop()
        self.remove_pending_attachment(event.attachment_id)

    def _append_user_box(
        self,
        text: str,
        *,
        stats: str = "",
        message_id: str = "",
        message_index: int | None = None,
        edited: bool = False,
        attachments: list[FileAttachment] | None = None,
    ) -> UserMessageBox:
        box = UserMessageBox(
            text,
            stats=stats,
            message_id=message_id,
            message_index=message_index,
            edited=edited,
            attachments_text=self._format_attachments_banner(attachments or []),
            text_direction=self.settings.text_direction,
            rtl_shaping=self.settings.rtl_shaping_enabled,
        )
        self._append_chat_widget(box, force_scroll=True)
        return box

    def _append_thinking_box(
        self,
        text: str = "",
        *,
        streaming: bool = False,
        subtitle: str = " reasoning ",
        stats: str = "",
        message_id: str = "",
        message_index: int | None = None,
    ) -> ThinkingMessageBox:
        box = ThinkingMessageBox(
            text,
            streaming=streaming,
            subtitle=subtitle,
            stats=stats,
            message_id=message_id,
            message_index=message_index,
            text_direction=self.settings.text_direction,
            rtl_shaping=self.settings.rtl_shaping_enabled,
        )
        box.display = self.settings.llm.show_thinking
        self._append_chat_widget(box, force_scroll=False)
        return box

    def _append_assistant_box(
        self,
        text: str = "",
        *,
        streaming: bool = False,
        subtitle: str = "",
        stats: str = "",
        message_id: str = "",
        message_index: int | None = None,
        edited: bool = False,
    ) -> AssistantResponseBox:
        mode_name = self.mode_manager.active_mode.metadata.name
        box = AssistantResponseBox(
            text,
            mode_name=mode_name,
            streaming=streaming,
            subtitle=subtitle,
            stats=stats,
            message_id=message_id,
            message_index=message_index,
            edited=edited,
            text_direction=self.settings.text_direction,
            rtl_shaping=self.settings.rtl_shaping_enabled,
        )
        self._append_chat_widget(box, force_scroll=False)
        return box

    def _clear_chat_view(self) -> None:
        chat = self._chat_scroll()
        chat.remove_children()
        self._team_agent_boxes.clear()
        self._rendered_msg_ids.clear()
        self._mid_loop_user_messages.clear()
        chat.enable_auto_follow(scroll_now=False)

    def _sync_thinking_box_visibility(self) -> None:
        visible = self.settings.llm.show_thinking
        for box in self._chat_scroll().query(ThinkingMessageBox):
            box.display = visible

    def _sync_action_buttons(self) -> None:
        stream_btn = self.query_one("#btn-stream", Button)
        stream_btn.label = self._stream_button_label()
        stream_btn.variant = "success" if self.settings.llm.stream_enabled else "default"

        approval_btn = self.query_one("#btn-approval", Button)
        approval_btn.label = self._approval_button_label()
        approval_btn.variant = self._approval_button_variant()  # type: ignore[assignment]

        try:
            ws_btn = self.query_one("#btn-workspace", Button)
            ws_btn.label = self._workspace_button_label()
            ws_btn.variant = self._workspace_button_variant()  # type: ignore[assignment]
            ws_btn.tooltip = self._workspace_button_tooltip()
        except NoMatches:
            pass

        try:
            team_btn = self.query_one("#btn-team", Button)
            t_lbl, t_var, t_tip = self._team_button_state()
            team_btn.label = t_lbl
            team_btn.variant = t_var  # type: ignore[assignment]
            team_btn.tooltip = t_tip
        except NoMatches:
            pass

        try:
            think_btn = self.query_one("#btn-thinking", Button)
            think_btn.variant = "success" if self.settings.llm.show_thinking else "default"
        except NoMatches:
            pass

        stop_btn = self.query_one("#btn-stop", Button)
        has_input = False
        try:
            has_input = bool(
                self.query_one("#prompt-input", PromptTextArea).value.strip()
                or self._pending_attachments
            )
        except NoMatches:
            has_input = bool(self._pending_attachments)

        try:
            send_q_btn = self.query_one("#btn-send-queued", Button)
            if self._busy:
                send_q_btn.add_class("visible")
                send_q_btn.disabled = not has_input
            else:
                send_q_btn.remove_class("visible")
                send_q_btn.disabled = True
        except NoMatches:
            pass

        if self._busy:
            stop_btn.label = "Stop"
            stop_btn.variant = "error"
            stop_btn.disabled = False
            # Clear Textual's 200ms `-active` press-effect class from the preceding
            # "Send" click so an immediate "Stop" click is never swallowed.
            stop_btn.remove_class("send-inactive", "send-active", "-active")
        else:
            stop_btn.label = "Send"
            if has_input:
                stop_btn.variant = "primary"
                stop_btn.disabled = False
                stop_btn.remove_class("send-inactive")
                stop_btn.add_class("send-active")
            else:
                stop_btn.variant = "default"
                stop_btn.disabled = True
                stop_btn.remove_class("send-active")
                stop_btn.add_class("send-inactive")

        try:
            compact_btn = self.query_one("#btn-compact", Button)
            if self._compacting:
                compact_btn.label = "Stop Compact"
                compact_btn.variant = "error"
                compact_btn.disabled = False
                # Clear Textual's 200ms `-active` press-effect class from the starting Compact
                # click so an immediate Stop Compact click is never swallowed.
                compact_btn.remove_class("-active")
            else:
                compact_btn.label = "Compact"
                compact_btn.variant = "default"
                compact_btn.disabled = self._busy
        except NoMatches:
            pass

    def _current_context_window(self) -> int | None:
        return resolve_context_window(
            self.settings.llm.model,
            configured_override=self.settings.llm.context_window_tokens,
            custom_registry=self.settings.model_context_windows,
        )

    def _ensure_regular_session(self) -> str | None:
        if self.mode_manager.active_mode.metadata.name == "customization":
            return None
        if not self.active_session_id:
            is_oci = self.mode_manager.has_virtual_workspace()
            meta = self.history_store.create_session(
                mode=self.mode_manager.active_mode.metadata.name,
                workspace_backend="oci" if is_oci else "host",
                workspace_image=str(getattr(self.mode_manager, "_workspace_image", "") or ""),
                workspace_id=str(getattr(self.mode_manager, "_workspace_session_id", "") or ""),
                workspace_path=str(self.workspace),
                provider_profile_id=str(getattr(self.settings, "active_provider_id", "") or ""),
                provider=str(self.settings.llm.provider),
                model=str(self.settings.llm.model),
                approval_policy=str(self.settings.approval_policy),
                thinking_enabled=bool(self.settings.llm.thinking_enabled),
                reasoning_effort=str(self.settings.llm.reasoning_effort),
                streaming=bool(self.settings.llm.stream_enabled),
            )
            self.active_session_id = meta.session_id
        return self.active_session_id

    def _persist_message_if_allowed(self, msg: Message) -> None:
        if self.mode_manager.active_mode.metadata.name == "customization":
            return
        sid = self._ensure_regular_session()
        if sid:
            self.history_store.append_message(
                sid, msg, mode=self.mode_manager.active_mode.metadata.name
            )

    def _on_turn_message_appended(self, msg: Message) -> None:
        if not msg.id:
            msg.id = new_message_id()
        msg_idx = len(self.mode_manager.conversation) - 1
        if msg.role == "assistant":
            if self._last_round_response_box is not None and not self._last_round_response_box.message_id:
                self._last_round_response_box.message_id = msg.id
                self._last_round_response_box.message_index = msg_idx
            if self._last_round_thinking_box is not None and not self._last_round_thinking_box.message_id:
                self._last_round_thinking_box.message_id = msg.id
                self._last_round_thinking_box.message_index = msg_idx
        self._persist_message_if_allowed(msg)
        self._refresh_context_bar()

    def _format_error_notice(
        self,
        exc: BaseException,
        *,
        context: str = "",
        include_provider: bool = False,
    ) -> str:
        """Format an exception into a clear, redacted, non-empty error notice string."""
        provider_name = self.settings.llm.provider if include_provider else ""
        model_name = self.settings.llm.model if include_provider else ""
        base_url = self.settings.llm.base_url if include_provider else ""
        raw_detail = format_api_error(
            exc,
            provider=provider_name,
            model=model_name,
            url=base_url,
        )
        safe_detail = sanitize_terminal_text(self.vault.redact(raw_detail)).strip()
        if not safe_detail:
            safe_detail = f"{type(exc).__name__}: unexpected error"
        if context:
            return f"[error] {context}: {safe_detail}"
        if include_provider:
            return f"[API error] {safe_detail}"
        return f"[error] {safe_detail}"

    async def _generate_and_apply_chat_title(
        self,
        session_id: str,
        first_user_message: str,
        first_assistant_reply: str = "",
        provider: Any | None = None,
    ) -> str:
        """Generate a ChatGPT-style title for a new session and persist it to disk."""
        title_provider = provider
        if title_provider is None:
            try:
                title_provider = self._create_llm_provider()
            except Exception:
                title_provider = None
        title = await generate_chat_title(
            title_provider,
            first_user_message,
            first_assistant_reply,
        )
        if not title:
            return self._active_chat_title
        try:
            updated = self.history_store.update_session_title(session_id, title)
            final_title = updated.title if updated is not None else title
        except Exception:
            final_title = title
        if self.active_session_id == session_id:
            self._active_chat_title = final_title
            self._refresh_context_bar()
        return final_title

    def _prompt_unknown_context_window(self) -> None:
        from em_harness.tui.modals import ContextWindowModal

        model_name = self.settings.llm.model

        def _after_window(tokens: int | None) -> None:
            if tokens is None:
                return
            self.settings.model_context_windows[model_name] = tokens
            active_prof = self.settings.get_active_provider()
            existing_entry = active_prof.get_model_entry(model_name)
            active_prof.upsert_model(
                model_name,
                context_window_tokens=tokens,
                max_tokens=existing_entry.max_tokens if existing_entry else None,
                activate=True,
            )
            self.settings.sync_active_llm()
            save_settings(self.settings, harness_home=self.harness_home)
            self._append_notice(
                f"[context] Saved context window for '{model_name}': {tokens:,} tokens.",
                level="success",
            )
            self._refresh_status_bar()

        self.push_screen(ContextWindowModal(model_name), callback=_after_window)

    def _append_loaded_mcp_notices(self) -> None:
        """Display loaded MCP servers and their discovered tool lists in the chat timeline."""
        disabled_tools = set(self.mode_manager.active_mode.metadata.disabled_tools)
        for line in self.mode_manager.mcp_manager.format_loaded_servers_summary(
            disabled_tools=disabled_tools
        ):
            is_err = "failed to load" in line
            self._append_notice(line, level="error" if is_err else "tool")

    async def _startup_active_mode_mcp(self) -> None:
        enabled_mcps = self.mode_manager._enabled_mcp_servers(self.mode_manager.active_mode)
        if not enabled_mcps:
            return
        try:
            await self.mode_manager.mcp_manager.start_servers(enabled_mcps)
            self._append_loaded_mcp_notices()
            self._refresh_status_bar()
        except Exception as exc:
            self._append_notice(
                f"[mcp] Failed starting MCP servers: {sanitize_terminal_text(str(exc))}",
                level="error",
            )

    def _auto_reclaim_idle_memory(self) -> None:
        """Background timer hook that automatically unloads idle subsystems and trims unused RAM."""
        if self._busy or self._compacting:
            self.memory_manager.touch_activity()
            return
        report = self.memory_manager.reclaim_if_idle(
            mode_manager=self.mode_manager,
            messages=self.mode_manager.conversation,
        )
        if report is not None and (report.unloaded_subsystems or report.thinking_turns_trimmed):
            self._refresh_status_bar()

    def _restore_composer_focus(self) -> None:
        if not self.is_running:
            return
        try:
            self.query_one("#prompt-input", PromptTextArea).focus()
        except NoMatches:
            pass

    def on_mount(self) -> None:
        self._refresh_status_bar()
        if self._workspace_image_init_error:
            self._append_notice(
                f"[oci] Could not initialize workspace image ({self._workspace_image_init_error}). Using host workspace.",
                level="warning",
            )
            self._workspace_image_init_error = None
        if self.active_session_id:
            self._load_chat_session(self.active_session_id)
        if self.mode_manager._enabled_mcp_servers(self.mode_manager.active_mode):
            self._mcp_startup_task = asyncio.create_task(self._startup_active_mode_mcp())
        if self._current_context_window() is None:
            self._prompt_unknown_context_window()
        if self.settings.auto_memory_reclaim_enabled:
            self._auto_reclaim_timer = self.set_interval(
                max(5.0, float(self.settings.auto_memory_reclaim_interval_seconds)),
                self._auto_reclaim_idle_memory,
            )
        self._sync_action_buttons()
        self.query_one("#prompt-input", PromptTextArea).focus()

    async def on_unmount(self) -> None:
        if self._thinking_timer is not None:
            try:
                self._thinking_timer.stop()
            except Exception:
                pass
            self._thinking_timer = None
        if self._pending_approval_future is not None and not self._pending_approval_future.done():
            self._pending_approval_future.set_result(False)
        if self._auto_reclaim_timer is not None:
            try:
                self._auto_reclaim_timer.stop()
            except Exception:
                pass
            self._auto_reclaim_timer = None
        if self._active_turn_task is not None and not self._active_turn_task.done():
            self._active_turn_task.cancel()
        if self._compaction_task is not None and not self._compaction_task.done():
            self._compaction_task.cancel()
        orch = getattr(self.mode_manager, "_team_orchestrator", None)
        if orch is not None:
            try:
                orch.stop_all()
                orch.purge_finished()
            except Exception:
                pass
        if self._mcp_startup_task is not None and not self._mcp_startup_task.done():
            self._mcp_startup_task.cancel()
        if self._mode_sync_task is not None and not self._mode_sync_task.done():
            self._mode_sync_task.cancel()
        if self._title_task is not None and not self._title_task.done():
            self._title_task.cancel()
        try:
            await self.mode_manager.mcp_manager.shutdown_all()
        except Exception:
            pass
        try:
            self.memory_manager.unload_unused(
                mode_manager=self.mode_manager,
                messages=self.mode_manager.conversation,
                force_idle_shutdown=True,
            )
        except Exception:
            pass

    def _current_chat_context(self, *, extra_output_tokens: int = 0) -> tuple[int, int | None, bool]:
        """Return (used_tokens, context_window, is_estimated) for the entire active chat."""
        window = self._current_context_window()
        used, is_estimated = compute_chat_context_tokens(
            self.mode_manager.compose_system_prompt(),
            self.mode_manager.conversation,
            tools=self.mode_manager.get_available_tools(),
            extra_output_tokens=extra_output_tokens,
        )
        return used, window, is_estimated

    @staticmethod
    def _context_meter(used: int, window: int | None, width: int = 12) -> str:
        if window is None or window <= 0:
            return "?" * width
        ratio = max(0.0, min(1.0, used / window))
        filled = int(round(ratio * width))
        return ("█" * filled) + ("░" * (width - filled))

    def _format_model_context_bar(
        self,
        *,
        extra_output_tokens: int = 0,
        chat_context: tuple[int, int | None, bool] | None = None,
    ) -> str:
        """Format the chat header directly below the options buttons (provider/model/mode + tokens/context % filled)."""
        used, window, is_estimated = (
            chat_context
            if chat_context is not None
            else self._current_chat_context(extra_output_tokens=extra_output_tokens)
        )
        prefix = "~" if is_estimated else ""
        if window is not None and window > 0:
            pct = min(100, int((used / window) * 100))
            usage_str = f"{prefix}{used:,}/{window:,} ({pct}% filled)"
        else:
            usage_str = f"{prefix}{used:,}/unknown"
        meter = self._context_meter(used, window)
        active_prof = self.settings.get_active_provider()
        model_id = sanitize_terminal_text(self.settings.llm.model)
        provider_name = sanitize_terminal_text(active_prof.name)
        mode_name = sanitize_terminal_text(self.mode_manager.active_mode.metadata.name)
        stream_label = "on" if self.settings.llm.stream_enabled else "off"
        approval_short = APPROVAL_POLICY_SHORT_LABELS[self.settings.approval_policy]
        chat_part = (
            f"  ·  Chat: {sanitize_terminal_text(self._active_chat_title)}"
            if self._active_chat_title
            else ""
        )
        cache_str = (
            format_cache_telemetry(self._last_cache_telemetry)
            if self._last_cache_telemetry
            else ""
        )
        cache_part = f"  ·  {cache_str}" if cache_str else ""
        return (
            f"{provider_name}: {model_id} [{self.settings.llm.provider}] · Mode: {mode_name} "
            f"· Stream: {stream_label} · Approval: {approval_short}\n"
            f"Context Window Used: {usage_str}  [{meter}]{cache_part}{chat_part}"
        )

    def _refresh_context_bar(
        self,
        *,
        extra_output_tokens: int = 0,
        chat_context: tuple[int, int | None, bool] | None = None,
    ) -> None:
        if not self.is_running:
            return
        try:
            bar = self.query_one("#model-context-bar", Static)
            ctx = (
                chat_context
                if chat_context is not None
                else self._current_chat_context(extra_output_tokens=extra_output_tokens)
            )
            used, window, _ = ctx
            bar.update(
                self._format_model_context_bar(
                    extra_output_tokens=extra_output_tokens,
                    chat_context=ctx,
                )
            )
            bar.remove_class("ctx-warn", "ctx-critical")
            if window is not None and window > 0:
                ratio = used / window
                if ratio >= 0.90:
                    bar.add_class("ctx-critical")
                elif ratio >= 0.70:
                    bar.add_class("ctx-warn")
            self.query_one("#status-bar", Static).update(
                self._format_status_bar(chat_context=ctx)
            )
        except NoMatches:
            pass

    def _format_status_bar(
        self,
        *,
        chat_context: tuple[int, int | None, bool] | None = None,
    ) -> str:
        mode = sanitize_terminal_text(self.mode_manager.active_mode.metadata.name)
        mcp_count = self.mode_manager.mcp_manager.active_count
        disabled_tools = set(self.mode_manager.active_mode.metadata.disabled_tools)
        total_mcp_tools = sum(
            len(tools) for tools in self.mode_manager.mcp_manager.server_tools.values()
        )
        enabled_mcp_tools = sum(
            1
            for srv_name, tools in self.mode_manager.mcp_manager.server_tools.items()
            for td in tools
            if td.name not in disabled_tools and f"{srv_name}__{td.name}" not in disabled_tools
        )
        if mcp_count <= 0:
            mcp_label = "MCP: 0"
        elif enabled_mcp_tools == total_mcp_tools:
            mcp_label = f"MCP: {mcp_count} ({total_mcp_tools}t)"
        else:
            mcp_label = f"MCP: {mcp_count} ({enabled_mcp_tools}/{total_mcp_tools}t)"
        used, window, is_est = (
            chat_context if chat_context is not None else self._current_chat_context()
        )
        ctx_short = format_chat_context_usage(used, window, estimated=is_est)
        active_prof = self.settings.get_active_provider()
        provider = (
            f"{sanitize_terminal_text(active_prof.name)} "
            f"({self.settings.llm.provider}:{sanitize_terminal_text(self.settings.llm.model)})"
        )
        stream_state = "on" if self.settings.llm.stream_enabled else "off"
        approval_short = APPROVAL_POLICY_SHORT_LABELS[self.settings.approval_policy]
        think_state = (
            f"on/{self.settings.llm.reasoning_effort}"
            if self.settings.llm.thinking_enabled
            else "off"
        )
        rss_mb = get_process_rss_mb()
        rss_label = f"RAM: {rss_mb:.1f}MB" if rss_mb > 0 else "RAM: lean"
        ws_info = self._workspace_mode_info()
        ws_part = (
            f" | WS: VIRTUAL (oci:{ws_info['image']})"
            if ws_info["is_virtual"]
            else f" | WS: ACTUAL ({ws_info['short_target']})"
        )
        orch = getattr(self.mode_manager, "_team_orchestrator", None)
        team_part = (
            f" | TEAM: {orch.active_count}/{orch.total_count}"
            if orch is not None and orch.total_count > 0
            else ""
        )
        return (
            f"EM Harness v{__version__} | MODE: {mode}{ws_part}{team_part} | CTX: {ctx_short} | APPROVAL: {approval_short} | "
            f"STREAM: {stream_state} | THINK: {think_state} | {mcp_label} | {rss_label} | {provider}"
        )

    def _refresh_status_bar(self) -> None:
        if not self.is_running:
            return
        self._refresh_composer_meta()
        try:
            ctx = self._current_chat_context()
            self._refresh_context_bar(chat_context=ctx)
            self._sync_action_buttons()
        except NoMatches:
            pass

    def _banner_verb(self) -> str:
        if self._banner_phase:
            return self._banner_phase
        return "Streaming" if self.settings.llm.stream_enabled else "Thinking"

    def _render_banner_text(self) -> str:
        elapsed = (
            max(0.0, time.monotonic() - self._thinking_started_at)
            if self._thinking_started_at is not None
            else 0.0
        )
        frame = SPINNER_FRAMES[self._banner_frame_idx % len(SPINNER_FRAMES)]
        return (
            f"{frame} {self._banner_verb()} ({self.settings.llm.provider}:{self.settings.llm.model})... "
            f"{elapsed:.1f}s" + ("  [Press Esc or click Stop to cancel]" if self._busy else "")
        )

    def _set_banner_phase(self, phase: str) -> None:
        self._banner_phase = sanitize_terminal_text(phase).strip()
        if self._thinking_started_at is not None and self.is_running:
            try:
                self.query_one("#thinking-banner", Static).update(self._render_banner_text())
            except NoMatches:
                pass

    def _set_thinking_banner(self, active: bool, *, phase: str = "") -> None:
        if not active:
            if self._thinking_timer is not None:
                self._thinking_timer.stop()
                self._thinking_timer = None
            self._thinking_started_at = None
            self._banner_phase = ""
            self._banner_frame_idx = 0
            if not self.is_running:
                return
            try:
                banner = self.query_one("#thinking-banner", Static)
                banner.remove_class("visible")
                banner.update("")
            except NoMatches:
                pass
            return

        if not self.is_running:
            return
        try:
            banner = self.query_one("#thinking-banner", Static)
        except NoMatches:
            return
        self._thinking_started_at = time.monotonic()
        self._banner_phase = sanitize_terminal_text(phase).strip()
        self._banner_frame_idx = 0
        banner.update(self._render_banner_text())
        banner.add_class("visible")
        if self._thinking_timer is None:
            self._thinking_timer = self.set_interval(0.15, self._tick_thinking_banner)

    def _tick_thinking_banner(self) -> None:
        if self._thinking_started_at is None or not self.is_running:
            return
        self._banner_frame_idx = (self._banner_frame_idx + 1) % len(SPINNER_FRAMES)
        try:
            self.query_one("#thinking-banner", Static).update(self._render_banner_text())
        except NoMatches:
            pass

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id == "prompt-input":
            self._sync_action_buttons()

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-settings":
            self.action_open_settings()
        elif bid == "btn-workspace":
            self.action_open_workspace()
        elif bid == "btn-secrets":
            self.action_open_secrets()
        elif bid == "btn-modes":
            self.action_open_modes()
        elif bid == "btn-team":
            self.action_open_team_manager()
        elif bid == "btn-chats":
            self.action_open_chats()
        elif bid == "btn-review":
            self.action_open_review()
        elif bid == "btn-stream":
            self.action_toggle_stream()
        elif bid == "btn-approval":
            self.action_open_approval_policy()
        elif bid == "btn-stop":
            if self._busy:
                self.action_stop_generation()
            else:
                await self._submit_composer_input()
        elif bid == "btn-compact":
            if self._compacting:
                self.action_stop_compaction()
            else:
                self.action_compact_context()
        elif bid == "btn-thinking":
            self.action_toggle_thinking()
        elif bid == "btn-git":
            self.action_open_git_history()
        elif bid == "btn-attach":
            self.action_attach_file()
        elif bid == "btn-send-queued":
            await self._submit_composer_input()
        elif bid == "btn-unload":
            self.action_unload_memory()

    def action_scroll_chat_up(self) -> None:
        self._chat_scroll().user_scroll_page_up()

    def action_scroll_chat_down(self) -> None:
        self._chat_scroll().user_scroll_page_down()

    def action_stop_generation(self) -> None:
        """Cancel the currently running LLM stream or tool execution cleanly."""
        if not self._busy or self._active_turn_task is None or self._active_turn_task.done():
            return
        if self._pending_approval_future is not None and not self._pending_approval_future.done():
            self._pending_approval_future.set_result(False)
        if self._pending_approval_modal is not None and self._pending_approval_modal.is_mounted:
            try:
                self._pending_approval_modal.dismiss(False)
            except Exception:
                pass
        self._active_turn_task.cancel()

    def _apply_live_approval_policy_change(self) -> None:
        """Immediately apply approval policy updates to any pending tool approval modal."""
        fut = self._pending_approval_future
        call = self._pending_approval_call
        if fut is None or fut.done() or call is None:
            return
        mcp_srv = self.mode_manager.mcp_manager.get_tool_server(call.name)
        needs_approval, _ = requires_user_approval(
            self.settings.approval_policy,
            call.name,
            call.arguments or {},
            mcp_server=mcp_srv,
        )
        if not needs_approval:
            fut.set_result(True)
            modal = self._pending_approval_modal
            if modal is not None and modal.is_mounted:
                try:
                    modal.dismiss(True)
                except Exception:
                    pass
            label = APPROVAL_POLICY_LABELS[self.settings.approval_policy]
            self._append_notice(
                f"[approval] Policy '{label}' took effect immediately and approved pending tool '{call.name}'.",
                level="info",
            )

    def _set_approval_policy(self, policy: ApprovalPolicy) -> None:
        self.settings.approval_policy = policy
        save_settings(self.settings, harness_home=self.harness_home)
        label = APPROVAL_POLICY_LABELS[policy]
        self._append_notice(
            f"[approval] Tool approval policy set to '{label}' ({policy}).",
            level="warning" if policy == "auto_approve" else "success",
        )
        self._sync_active_session_state()
        self._refresh_status_bar()
        self._apply_live_approval_policy_change()

    def action_stop_compaction(self) -> bool:
        """Cancel an in-progress conversation compaction cleanly without losing messages."""
        if not self._compacting:
            return False
        task = self._compaction_task
        if task is not None and not task.done():
            task.cancel()
            return True
        self._compacting = False
        self._set_thinking_banner(False)
        self._sync_action_buttons()
        return True

    def action_compact_context(self) -> None:
        """Trigger manual conversation compaction (or stop it if already compacting)."""
        if self._compacting:
            self.action_stop_compaction()
            return
        if self._busy:
            self._append_notice(
                "[compact] Wait for active generation to finish or click Stop before compacting.",
                level="warning",
            )
            return
        self._compacting = True
        self._sync_action_buttons()
        self._compaction_task = asyncio.create_task(self._run_manual_compaction_task())

    async def _run_manual_compaction_task(self) -> None:
        self._compacting = True
        self._sync_action_buttons()
        self._set_thinking_banner(True, phase="Compacting conversation")
        try:
            await self._run_compaction(auto=False)
        except asyncio.CancelledError:
            pass
        except Exception:
            pass
        finally:
            self._compacting = False
            self._compaction_task = None
            self._set_thinking_banner(False)
            self.memory_manager.unload_unused(
                mode_manager=self.mode_manager,
                messages=self.mode_manager.conversation,
            )
            self._refresh_status_bar()

    def action_open_approval_policy(self) -> None:
        from em_harness.tui.modals import ApprovalPolicyModal

        def _after_pick(chosen: ApprovalPolicy | None) -> None:
            if chosen is not None and chosen != self.settings.approval_policy:
                self._set_approval_policy(chosen)

        self.push_screen(
            ApprovalPolicyModal(self.settings.approval_policy),
            callback=_after_pick,
        )

    def action_toggle_stream(self) -> None:
        self.settings.llm.stream_enabled = not self.settings.llm.stream_enabled
        self.settings.sync_from_llm()
        save_settings(self.settings, harness_home=self.harness_home)
        self._sync_active_session_state()
        state = "enabled" if self.settings.llm.stream_enabled else "disabled"
        self._append_notice(
            f"[stream] Real-time response streaming is now {state}.",
            level="success" if self.settings.llm.stream_enabled else "info",
        )
        self._refresh_status_bar()

    def action_open_settings(self) -> None:
        from em_harness.tui.modals import SettingsModal

        def _after_save(payload: dict[str, Any] | None) -> None:
            if not payload:
                return
            self.settings = payload["settings"]
            new_ws: Path = payload["workspace"]
            if new_ws != self.workspace:
                self.workspace = new_ws
                self.mode_manager.set_workspace(new_ws)
            self.compactor.threshold_ratio = self.settings.llm.compaction_threshold
            self.memory_manager.keep_recent_thinking_turns = self.settings.max_in_memory_thinking_turns
            save_settings(self.settings, harness_home=self.harness_home)
            self._sync_active_session_state()
            self.git_store.commit_all(
                f"config: updated TUI settings ({self.settings.llm.provider}:{self.settings.llm.model})"
            )
            active_prof = self.settings.get_active_provider()
            self._append_notice(
                f"[settings] Active provider: {sanitize_terminal_text(active_prof.name)} "
                f"({self.settings.llm.provider}:{self.settings.llm.model}) "
                f"| {len(self.settings.providers)} provider(s) configured "
                f"| approval={self.settings.approval_policy} "
                f"| stream={'on' if self.settings.llm.stream_enabled else 'off'} "
                f"| thinking={'on' if self.settings.llm.thinking_enabled else 'off'} "
                f"| thermal={'on (' + str(self.settings.thermal_pause_temp_c) + '->' + str(self.settings.thermal_resume_temp_c) + '°C)' if self.settings.thermal_guard_enabled else 'off'} "
                f"| workspace={self.workspace}",
                level="success",
            )
            self._sync_api_pacer()
            self._sync_thinking_box_visibility()
            self._sync_rtl_boxes()
            self._refresh_status_bar()
            self._apply_live_approval_policy_change()
            if self._current_context_window() is None:
                self._prompt_unknown_context_window()

        self.push_screen(SettingsModal(self.settings, self.workspace, vault=self.vault), callback=_after_save)

    def _apply_workspace(self, new_ws: Path, *, switch_to_host: bool = True) -> None:
        canon = new_ws.resolve()
        was_virtual = self.mode_manager.has_virtual_workspace()
        prev_img = str(getattr(self.mode_manager, "_workspace_image", "") or "")
        if switch_to_host and was_virtual:
            self.mode_manager.set_workspace_image(None)
            self.settings.workspace_backend = "host"
            save_settings(self.settings, harness_home=self.harness_home)

        path_changed = canon != self.workspace
        if not path_changed and not (switch_to_host and was_virtual):
            self._append_notice(
                f"[workspace] Already using ACTUAL (Host) workspace: {sanitize_terminal_text(str(canon))}",
                level="info",
            )
            self._refresh_status_bar()
            return

        if path_changed:
            self.workspace = canon
            self.mode_manager.set_workspace(canon)
            if self._pending_attachments:
                self._pending_attachments.clear()
                self._refresh_attachment_tray()

        self._sync_active_session_workspace()
        if switch_to_host and was_virtual:
            self._append_notice(
                f"[workspace] Switched from VIRTUAL ({sanitize_terminal_text(prev_img)}) to "
                f"ACTUAL (Host) workspace: {sanitize_terminal_text(str(canon))}",
                level="success",
            )
        else:
            self._append_notice(
                f"[workspace] Active workspace: ACTUAL (Host) -> {sanitize_terminal_text(str(canon))}",
                level="success",
            )
        self._refresh_status_bar()

    def _sync_rtl_boxes(self) -> None:
        """Apply updated RTL/BiDi direction & shaping settings to all mounted chat message boxes."""
        from em_harness.tui.widgets import MarkdownMessageBox

        for box in self.query(MarkdownMessageBox):
            box.set_rtl_options(
                text_direction=self.settings.text_direction,
                rtl_shaping=self.settings.rtl_shaping_enabled,
            )

    def _sync_active_session_state(self, *, create_if_missing: bool = False) -> None:
        """Persist active chat's mode, workspace, provider/model, approval, thinking, and streaming."""
        mode_name = self.mode_manager.active_mode.metadata.name
        if mode_name == "customization":
            return
        sid = self._ensure_regular_session() if create_if_missing else self.active_session_id
        if not sid:
            return
        is_oci = self.mode_manager.has_virtual_workspace()
        try:
            self.history_store.update_session_state(
                sid,
                mode=mode_name,
                workspace_backend="oci" if is_oci else "host",
                workspace_image=str(getattr(self.mode_manager, "_workspace_image", "") or ""),
                workspace_id=str(getattr(self.mode_manager, "_workspace_session_id", "") or ""),
                workspace_path=str(self.workspace),
                provider_profile_id=str(getattr(self.settings, "active_provider_id", "") or ""),
                provider=str(self.settings.llm.provider),
                model=str(self.settings.llm.model),
                approval_policy=str(self.settings.approval_policy),
                thinking_enabled=bool(self.settings.llm.thinking_enabled),
                reasoning_effort=str(self.settings.llm.reasoning_effort),
                streaming=bool(self.settings.llm.stream_enabled),
            )
        except Exception:
            pass

    def _sync_active_session_workspace(self) -> None:
        """Persist current host/virtual workspace binding onto the active chat session metadata."""
        self._sync_active_session_state(create_if_missing=True)

    def _create_empty_ubuntu_workspace(self, *, allow_network: bool = False) -> None:
        """Create and attach a fresh empty Ubuntu Docker/OCI virtual workspace to the current chat."""
        sid = self._ensure_regular_session() if self.mode_manager.active_mode.metadata.name != "customization" else None
        ws_id = sid or f"ubuntu-{int(time.time())}"
        try:
            runner, upperdir = self.mode_manager.create_empty_ubuntu_workspace(
                session_id=ws_id,
                idle_timeout_seconds=self.settings.sandbox_idle_timeout_seconds,
                allow_network=allow_network,
            )
            self.settings.workspace_backend = "oci"
            self.settings.workspace_image = runner.image_ref
            save_settings(self.settings, harness_home=self.harness_home)
            self._sync_active_session_workspace()
            self.memory_manager.unload_unused(
                mode_manager=self.mode_manager,
                messages=self.mode_manager.conversation,
            )
            self._append_notice(
                f"[oci] Created empty Ubuntu virtual workspace ({sanitize_terminal_text(runner.image_ref)}) "
                f"at {sanitize_terminal_text(str(upperdir))}. Export anytime via Workspace -> Export or /workspace export.",
                level="success",
            )
            self._refresh_status_bar()
        except Exception as exc:
            self._append_notice(
                f"[oci] Failed to create empty Ubuntu workspace: {sanitize_terminal_text(str(exc))}",
                level="error",
            )

    def _import_workspace_image(
        self, tar_path_str: str, *, image_name: str = "", activate: bool = True
    ) -> None:
        """Import a user's Docker/OCI .tar/.tar.gz image and optionally activate a virtual workspace."""
        sid = self._ensure_regular_session() if (activate and self.mode_manager.active_mode.metadata.name != "customization") else None
        ws_id = sid or f"img-{int(time.time())}"
        try:
            meta, runner = self.mode_manager.import_workspace_image(
                Path(tar_path_str).expanduser().resolve(),
                image_name=image_name.strip() or None,
                activate=activate,
                session_id=ws_id,
                idle_timeout_seconds=self.settings.sandbox_idle_timeout_seconds,
                seed_host_workspace=False,
            )
            if not activate:
                store = self.mode_manager.get_oci_store()
                store.create_workspace_upperdir(meta.full_ref, session_id=ws_id, reuse_existing=True)
                self._append_notice(
                    f"[oci] Imported image '{sanitize_terminal_text(meta.full_ref)}' as virtual workspace '{sanitize_terminal_text(ws_id)}'.",
                    level="success",
                )
                self._refresh_status_bar()
                return
            self.settings.workspace_backend = "oci"
            self.settings.workspace_image = meta.full_ref
            save_settings(self.settings, harness_home=self.harness_home)
            self._sync_active_session_workspace()
            self.memory_manager.unload_unused(
                mode_manager=self.mode_manager,
                messages=self.mode_manager.conversation,
            )
            self._append_notice(
                f"[oci] Imported image '{sanitize_terminal_text(meta.full_ref)}' and activated virtual workspace "
                f"(id={sanitize_terminal_text(ws_id)}).",
                level="success",
            )
            self._refresh_status_bar()
        except Exception as exc:
            self._append_notice(
                f"[oci] Failed to import image: {sanitize_terminal_text(str(exc))}",
                level="error",
            )

    def _collect_all_virtual_workspaces(self) -> list[dict[str, Any]]:
        """Collect all persisted virtual workspaces on disk with active status & file counts."""
        store = self.mode_manager.get_oci_store()
        active_img = str(getattr(self.mode_manager, "_workspace_image", "") or "").strip()
        active_ws_id = str(getattr(self.mode_manager, "_workspace_session_id", "") or "").strip()
        is_active_virtual = self.mode_manager.has_virtual_workspace()
        items: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()
        for rec in store.list_virtual_workspace_records():
            img = rec.image_ref or "ubuntu:24.04"
            pair = (img, rec.workspace_id)
            seen_keys.add(pair)
            is_act = is_active_virtual and img == active_img and rec.workspace_id == active_ws_id
            items.append(
                {
                    "workspace_id": rec.workspace_id,
                    "image_ref": img,
                    "dir_name": rec.dir_name,
                    "upperdir_path": str(rec.upperdir_path),
                    "file_count": int(getattr(rec, "file_count", 0) or 0),
                    "is_active": is_act,
                }
            )
        if is_active_virtual and active_img and active_ws_id and (active_img, active_ws_id) not in seen_keys:
            items.insert(
                0,
                {
                    "workspace_id": active_ws_id,
                    "image_ref": active_img,
                    "dir_name": f"{active_img}_{active_ws_id}",
                    "upperdir_path": str(self.mode_manager.effective_workspace()),
                    "file_count": 0,
                    "is_active": True,
                },
            )
        return items

    def _collect_reusable_virtual_workspaces(self) -> list[dict[str, str]]:
        """List virtual workspaces from other chats (and unassigned on-disk upperdirs) for reuse."""
        items: list[dict[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()
        active_img = str(getattr(self.mode_manager, "_workspace_image", "") or "").strip()
        active_ws_id = str(getattr(self.mode_manager, "_workspace_session_id", "") or "").strip()
        is_active_virtual = self.mode_manager.has_virtual_workspace()
        store = self.mode_manager.get_oci_store()

        for meta in self.history_store.list_virtual_workspace_sessions(limit=200):
            ws_id = (meta.workspace_id or meta.session_id).strip()
            img_ref = meta.workspace_image.strip()
            if not ws_id or not img_ref:
                continue
            if meta.session_id == self.active_session_id:
                continue
            is_same_as_active = is_active_virtual and img_ref == active_img and ws_id == active_ws_id
            on_disk = store.has_workspace_upperdir(img_ref, session_id=ws_id)
            if not on_disk and store.get_image(img_ref) is None:
                continue
            seen_pairs.add((img_ref, ws_id))
            title_clean = sanitize_terminal_text(meta.title).strip() or meta.session_id
            active_tag = " [currently attached]" if is_same_as_active else ""
            state_tag = "" if on_disk else " [lazy/new]"
            label = f"{title_clean} ({meta.session_id}) · {img_ref} · ws={ws_id}{active_tag}{state_tag}"
            items.append(
                {
                    "key": f"chat:{meta.session_id}",
                    "label": label,
                    "source_session_id": meta.session_id,
                    "image_ref": img_ref,
                    "workspace_id": ws_id,
                    "title": title_clean,
                }
            )

        for rec in store.list_virtual_workspace_records():
            if not rec.image_ref:
                continue
            pair = (rec.image_ref, rec.workspace_id)
            if pair in seen_pairs:
                continue
            if is_active_virtual and rec.image_ref == active_img and rec.workspace_id == active_ws_id:
                continue
            seen_pairs.add(pair)
            items.append(
                {
                    "key": f"disk:{rec.dir_name}",
                    "label": f"[on disk] {rec.image_ref} · ws={rec.workspace_id}",
                    "source_session_id": "",
                    "image_ref": rec.image_ref,
                    "workspace_id": rec.workspace_id,
                    "title": rec.dir_name,
                }
            )
        return items

    def _resolve_virtual_workspace_target(self, identifier: str) -> dict[str, str] | None:
        """Resolve a chat session_id, workspace_id, title, or disk dir name into virtual workspace info."""
        needle = identifier.strip()
        if not needle:
            return None
        meta = self.history_store.find_virtual_workspace_session(needle)
        if meta is not None:
            return {
                "source_session_id": meta.session_id,
                "image_ref": meta.workspace_image,
                "workspace_id": meta.workspace_id or meta.session_id,
                "title": meta.title,
            }
        for item in self._collect_reusable_virtual_workspaces():
            if needle in {item["workspace_id"], item["source_session_id"], item["key"], item["title"]}:
                return item
        return None

    def _use_virtual_workspace_from_chat(
        self,
        *,
        source_session_id: str | None = None,
        image_ref: str = "",
        workspace_id: str = "",
        clone: bool = False,
    ) -> bool:
        """Attach (or clone) another chat's virtual workspace onto the currently active chat."""
        source_label = ""
        resolved_image = image_ref.strip()
        resolved_ws_id = workspace_id.strip()
        if source_session_id:
            meta = self.history_store.get_session_meta(source_session_id)
            if meta is None or not meta.has_virtual_workspace:
                self._append_notice(
                    f"[oci] Chat '{sanitize_terminal_text(source_session_id)}' does not have a virtual workspace.",
                    level="warning",
                )
                return False
            resolved_image = meta.workspace_image.strip()
            resolved_ws_id = (meta.workspace_id or meta.session_id).strip()
            source_label = f"chat '{sanitize_terminal_text(meta.title)}' ({meta.session_id})"
        if not resolved_image or not resolved_ws_id:
            self._append_notice("[oci] Missing virtual workspace image or workspace ID.", level="error")
            return False

        cur_sid = (
            self._ensure_regular_session()
            if self.mode_manager.active_mode.metadata.name != "customization"
            else None
        )
        try:
            if clone:
                import secrets as _secrets

                target_ws_id = (
                    cur_sid
                    if (cur_sid and cur_sid != resolved_ws_id)
                    else f"ws-{_secrets.token_hex(3)}"
                )
                runner, cloned_upper = self.mode_manager.clone_virtual_workspace(
                    resolved_image,
                    source_workspace_id=resolved_ws_id,
                    target_workspace_id=target_ws_id,
                    mount_mode=self.settings.workspace_mount_mode,
                    idle_timeout_seconds=self.settings.sandbox_idle_timeout_seconds,
                )
                action_msg = (
                    f"[oci] Cloned virtual workspace from {source_label or resolved_ws_id} "
                    f"({sanitize_terminal_text(runner.image_ref)}) into new workspace id="
                    f"{sanitize_terminal_text(target_ws_id)} at {sanitize_terminal_text(str(cloned_upper))}."
                )
            else:
                runner = self.mode_manager.attach_virtual_workspace(
                    resolved_image,
                    workspace_id=resolved_ws_id,
                    mount_mode=self.settings.workspace_mount_mode,
                    idle_timeout_seconds=self.settings.sandbox_idle_timeout_seconds,
                    allow_network=False,
                )
                action_msg = (
                    f"[oci] Using virtual workspace from {source_label or resolved_ws_id}: "
                    f"{sanitize_terminal_text(runner.image_ref)} (ws={sanitize_terminal_text(resolved_ws_id)})."
                )
            self.settings.workspace_backend = "oci" if runner is not None else "host"
            if runner is not None:
                self.settings.workspace_image = runner.image_ref
            save_settings(self.settings, harness_home=self.harness_home)
            self._sync_active_session_workspace()
            self.memory_manager.unload_unused(
                mode_manager=self.mode_manager,
                messages=self.mode_manager.conversation,
            )
            self._append_notice(action_msg, level="success")
            self._refresh_status_bar()
            self._refresh_context_bar()
            return True
        except Exception as exc:
            self._append_notice(
                f"[oci] Failed to attach virtual workspace: {sanitize_terminal_text(str(exc))}",
                level="error",
            )
            return False

    def _attach_virtual_workspace_image(self, image_ref: str) -> None:
        """Attach an existing local OCI image as this chat's virtual workspace."""
        sid = self._ensure_regular_session() if self.mode_manager.active_mode.metadata.name != "customization" else None
        ws_id = sid or "default"
        try:
            runner = self.mode_manager.set_workspace_image(
                image_ref,
                mount_mode=self.settings.workspace_mount_mode,
                idle_timeout_seconds=self.settings.sandbox_idle_timeout_seconds,
                allow_network=False,
                session_id=ws_id,
                seed_host_workspace=False,
                reuse_existing_upperdir=True,
            )
            self.settings.workspace_backend = "oci" if runner is not None else "host"
            if runner is not None:
                self.settings.workspace_image = runner.image_ref
            save_settings(self.settings, harness_home=self.harness_home)
            self._sync_active_session_workspace()
            self._append_notice(
                f"[oci] Virtual workspace active: {sanitize_terminal_text(runner.image_ref if runner else 'host')}",
                level="success",
            )
            self._refresh_status_bar()
        except Exception as exc:
            self._append_notice(
                f"[oci] Failed to attach virtual workspace image: {sanitize_terminal_text(str(exc))}",
                level="error",
            )

    def _export_virtual_workspace(
        self,
        *,
        output_path: str | Path | None = None,
        session_id: str | None = None,
        image_ref: str | None = None,
    ) -> Any | None:
        """Export the active or specified chat's virtual workspace to a docker-load .tar archive."""
        target_image: str | None = None
        target_ws_id: str | None = None
        if session_id is not None and image_ref is not None:
            target_image = image_ref
            target_ws_id = session_id
            default_name = f"em-workspace-{session_id}.tar"
        elif session_id is not None:
            meta = self.history_store.get_session_meta(session_id)
            if meta is None or not meta.has_virtual_workspace:
                self._append_notice(
                    f"[oci] Chat session '{sanitize_terminal_text(session_id)}' does not have a virtual workspace to export.",
                    level="warning",
                )
                return None
            target_image = meta.workspace_image
            target_ws_id = meta.workspace_id or meta.session_id
            default_name = f"em-workspace-{meta.session_id}.tar"
        else:
            if not self.mode_manager.has_virtual_workspace():
                self._append_notice(
                    "[oci] Current chat does not have an active virtual workspace to export.",
                    level="warning",
                )
                return None
            default_name = f"em-workspace-{self.active_session_id or 'active'}.tar"

        dest = Path(output_path).expanduser() if output_path else (self.workspace / default_name)
        if not dest.is_absolute():
            dest = (self.workspace / dest).resolve()
        try:
            res = self.mode_manager.export_virtual_workspace(
                dest,
                image_ref=target_image,
                session_id=target_ws_id,
            )
            self.memory_manager.unload_unused(
                mode_manager=self.mode_manager,
                messages=self.mode_manager.conversation,
            )
            exported_label = target_image or getattr(self.mode_manager, "_workspace_image", None) or "oci"
            self._append_notice(
                f"[oci] Exported virtual workspace ({sanitize_terminal_text(str(exported_label))}) to "
                f"{sanitize_terminal_text(str(res.tar_path))} "
                f"(+{len(res.added_files)} ~{len(res.modified_files)} -{len(res.deleted_files)}, "
                f"{res.bytes_written:,} bytes, sha256={res.tar_sha256[:12]}...).",
                level="success",
            )
            return res
        except Exception as exc:
            self._append_notice(
                f"[oci] Export failed: {sanitize_terminal_text(str(exc))}",
                level="error",
            )
            return None

    def action_open_workspace(self) -> None:
        from em_harness.tui.modals import WorkspacePickerModal

        active_img = getattr(self.mode_manager, "_workspace_image", None)
        try:
            available_imgs = [m.full_ref for m in self.mode_manager.get_oci_store().list_images()]
        except Exception:
            available_imgs = []
        default_export = str(
            self.workspace / f"em-workspace-{self.active_session_id or 'active'}.tar"
        )

        def _after_pick(picked: Path | dict[str, Any] | None) -> None:
            if picked is None:
                if not self.mode_manager.has_virtual_workspace() and self.settings.workspace_backend == "oci":
                    self.settings.workspace_backend = "host"
                    save_settings(self.settings, harness_home=self.harness_home)
                self._sync_active_session_workspace()
                self._refresh_status_bar()
                self._restore_composer_focus()
                return
            if isinstance(picked, Path):
                self._apply_workspace(picked)
            elif isinstance(picked, dict):
                act = picked.get("action")
                if act == "create_ubuntu":
                    self._create_empty_ubuntu_workspace(allow_network=False)
                elif act == "create_virtual":
                    ws_name = str(picked.get("workspace_id") or "").strip()
                    img_ref = str(picked.get("image_ref") or "ubuntu:24.04").strip()
                    sid = self._ensure_regular_session() if self.mode_manager.active_mode.metadata.name != "customization" else None
                    target_id = ws_name or sid or f"ws-{int(time.time())}"
                    try:
                        runner, upperdir = self.mode_manager.create_named_virtual_workspace(
                            workspace_id=target_id,
                            image_ref=img_ref,
                            activate=True,
                            mount_mode=self.settings.workspace_mount_mode,
                            idle_timeout_seconds=self.settings.sandbox_idle_timeout_seconds,
                            allow_network=False,
                        )
                        self.settings.workspace_backend = "oci"
                        if runner is not None:
                            self.settings.workspace_image = runner.image_ref
                        save_settings(self.settings, harness_home=self.harness_home)
                        self._sync_active_session_workspace()
                        self._append_notice(
                            f"[oci] Created & attached virtual workspace '{sanitize_terminal_text(target_id)}' "
                            f"({sanitize_terminal_text(runner.image_ref if runner else img_ref)}) at {sanitize_terminal_text(str(upperdir))}.",
                            level="success",
                        )
                        self._refresh_status_bar()
                    except Exception as exc:
                        self._append_notice(
                            f"[oci] Failed to create virtual workspace: {sanitize_terminal_text(str(exc))}",
                            level="error",
                        )
                elif act == "attach_virtual":
                    self._use_virtual_workspace_from_chat(
                        image_ref=str(picked.get("image_ref") or ""),
                        workspace_id=str(picked.get("workspace_id") or ""),
                        clone=False,
                    )
                elif act == "export_virtual_target":
                    self._export_virtual_workspace(
                        output_path=str(picked.get("output_path") or ""),
                        session_id=str(picked.get("workspace_id") or ""),
                        image_ref=str(picked.get("image_ref") or ""),
                    )
                elif act == "delete_virtual":
                    ok = self.mode_manager.delete_virtual_workspace(
                        str(picked.get("image_ref") or ""),
                        workspace_id=str(picked.get("workspace_id") or ""),
                    )
                    if ok:
                        if not self.mode_manager.has_virtual_workspace():
                            self.settings.workspace_backend = "host"
                            save_settings(self.settings, harness_home=self.harness_home)
                            self._sync_active_session_workspace()
                        self._append_notice(
                            f"[oci] Removed virtual workspace '{sanitize_terminal_text(str(picked.get('workspace_id') or ''))}'.",
                            level="warning",
                        )
                        self._refresh_status_bar()
                elif act == "import_image":
                    self._import_workspace_image(
                        str(picked.get("tar_path") or ""),
                        image_name=str(picked.get("image_name") or ""),
                        activate=bool(picked.get("activate", True)),
                    )
                elif act == "attach_chat_workspace":
                    self._use_virtual_workspace_from_chat(
                        source_session_id=str(picked.get("source_session_id") or "") or None,
                        image_ref=str(picked.get("image_ref") or ""),
                        workspace_id=str(picked.get("workspace_id") or ""),
                        clone=False,
                    )
                elif act == "clone_chat_workspace":
                    self._use_virtual_workspace_from_chat(
                        source_session_id=str(picked.get("source_session_id") or "") or None,
                        image_ref=str(picked.get("image_ref") or ""),
                        workspace_id=str(picked.get("workspace_id") or ""),
                        clone=True,
                    )
                elif act == "use_image":
                    self._attach_virtual_workspace_image(str(picked.get("image_ref") or ""))
                elif act == "export_workspace":
                    self._export_virtual_workspace(output_path=str(picked.get("output_path") or ""))
                elif act == "use_host":
                    self.mode_manager.set_workspace_image(None)
                    self.settings.workspace_backend = "host"
                    save_settings(self.settings, harness_home=self.harness_home)
                    self._sync_active_session_workspace()
                    ws_raw = str(picked.get("workspace") or "")
                    if ws_raw:
                        try:
                            from em_harness.security.paths import canonicalize_workspace

                            canon = canonicalize_workspace(ws_raw)
                            if canon != self.workspace:
                                self._apply_workspace(canon)
                        except Exception:
                            pass
                    self._append_notice("[oci] Switched back to host directory workspace.", level="info")
                    self._refresh_status_bar()
            self._restore_composer_focus()

        ws_info = self._workspace_mode_info()
        chat_workspaces = self._collect_reusable_virtual_workspaces()
        all_vws = self._collect_all_virtual_workspaces()
        self.push_screen(
            WorkspacePickerModal(
                self.workspace,
                active_oci_image=active_img,
                available_oci_images=available_imgs,
                available_chat_workspaces=chat_workspaces,
                virtual_workspaces=all_vws,
                oci_store=self.mode_manager.get_oci_store(),
                mode_manager=self.mode_manager,
                can_export_virtual=self.mode_manager.has_virtual_workspace(),
                default_export_path=default_export,
                effective_workspace=Path(ws_info["effective_path"]),
                workspace_session_id=str(ws_info["workspace_id"]),
            ),
            callback=_after_pick,
        )

    def _on_team_agent_status_change(self, record: Any) -> None:
        """Live callback fired whenever any spawned team agent starts, runs a tool, updates, or finishes."""
        if not self.is_running:
            return
        try:
            data = record.to_dict()
        except Exception:
            return
        aid = str(data.get("agent_id") or "")
        if not aid:
            return
        try:
            box = self._team_agent_boxes.get(aid)
            if box is not None and (box.is_mounted or box.parent is not None):
                box.update_from_record(data)
            else:
                new_box = TeamAgentActivityBox(
                    data,
                    text_direction=self.settings.text_direction,
                    rtl_shaping=self.settings.rtl_shaping_enabled,
                )
                self._team_agent_boxes[aid] = new_box
                self._append_chat_widget(new_box, force_scroll=False)
        except Exception:
            pass
        self._refresh_status_bar()
        # Push live updates into TeamManagerModal if it is currently open
        try:
            from em_harness.tui.modals import TeamManagerModal

            if isinstance(self.screen, TeamManagerModal):
                orch = getattr(self.mode_manager, "_team_orchestrator", None)
                if orch is not None:
                    self.screen.refresh_agents([a.to_dict() for a in orch.list_agents()])
        except Exception:
            pass

    def on_team_agent_activity_box_stop_requested(
        self, event: TeamAgentActivityBox.StopRequested
    ) -> None:
        event.stop()
        orch = self.mode_manager.get_team_orchestrator()
        ok = orch.stop_agent(event.agent_id)
        self._append_notice(
            f"[team] {'Stopped' if ok else 'Could not stop'} agent '{sanitize_terminal_text(event.agent_id)}'.",
            level="warning" if ok else "info",
        )
        self._refresh_status_bar()

    def _format_team_agent_inspection(self, record: Any, trace_events: list[dict[str, Any]]) -> str:
        data = record.to_dict() if hasattr(record, "to_dict") else dict(record)
        name = sanitize_terminal_text(str(data.get("name") or data.get("agent_id") or ""))
        aid = sanitize_terminal_text(str(data.get("agent_id") or ""))
        status = sanitize_terminal_text(str(data.get("status") or "idle")).upper()
        role = sanitize_terminal_text(str(data.get("role") or ""))
        mode = sanitize_terminal_text(str(data.get("mode") or "agent"))
        rounds = int(data.get("rounds_used") or 0)
        tools = int(data.get("tool_calls_count") or 0)
        tokens = int(data.get("tokens_used") or 0)
        cur_act = sanitize_terminal_text(str(data.get("current_action") or "-"))
        touched = list(data.get("touched_files") or [])
        conflicts = list(data.get("conflict_warnings") or [])
        events = list(data.get("activity_log") or [])
        summary = sanitize_terminal_text(str(data.get("summary") or "")).strip()
        err = sanitize_terminal_text(str(data.get("error") or "")).strip()
        lines = [
            f"[team:inspect] {name} ({aid}) [{status}] | mode={mode} | role={role} | rounds={rounds} | tools={tools} | tokens={tokens}",
            f"  Task: {sanitize_terminal_text(str(data.get('task') or ''))}",
            f"  Now:  {cur_act}",
            f"  Files ({len(touched)}): {', '.join(sanitize_terminal_text(str(p)) for p in touched) if touched else '(none)'}",
        ]
        if conflicts:
            lines.append(f"  Conflicts: {' | '.join(sanitize_terminal_text(str(c)) for c in conflicts)}")
        if events:
            lines.append(f"  Activity Log ({len(events)} event(s)):")
            for ev in events[-25:]:
                lines.append(
                    f"    [{sanitize_terminal_text(str(ev.get('ts', '')))}] "
                    f"({sanitize_terminal_text(str(ev.get('kind', '')))}) "
                    f"{sanitize_terminal_text(str(ev.get('message', '')))}"
                )
        elif trace_events:
            lines.append(f"  Trace Events ({len(trace_events)}):")
            for tev in trace_events[-25:]:
                lines.append(
                    f"    [{sanitize_terminal_text(str(tev.get('ts', '')))}] "
                    f"{sanitize_terminal_text(str(tev.get('event', '')))}: "
                    f"{sanitize_terminal_text(str(tev.get('summary') or tev.get('tool') or tev.get('message') or ''))}"
                )
        if err:
            lines.append(f"  Error: {err}")
        if summary:
            lines.append(f"  Output:\n{summary}")
        trace_path = sanitize_terminal_text(str(data.get("trace_path") or ""))
        if trace_path:
            lines.append(f"  Trace file: {trace_path}")
        return "\n".join(lines)

    def action_open_team_manager(self) -> None:
        """Open the Boss / Manager modal for orchestrating multiple agents on the same workspace."""
        from em_harness.tui.modals import TeamManagerModal

        orch = self.mode_manager.get_team_orchestrator()
        ws_info = self._workspace_mode_info()
        ws_label = (
            f"VIRTUAL (oci:{ws_info['image']})"
            if ws_info["is_virtual"]
            else f"ACTUAL ({ws_info['host_path']})"
        )
        agents_snapshot = [a.to_dict() for a in orch.list_agents()]

        async def _after_team_action(res: dict[str, Any] | None) -> None:
            if not res:
                self._restore_composer_focus()
                return
            act = res.get("action")
            if act == "switch_manager_mode":
                await self.mode_manager.switch_mode("manager", user_approved=True)
                self._sync_active_session_state()
                self._append_notice(
                    "[manager] Switched to Boss / Manager mode. Spawn and coordinate multiple agents on the same workspace.",
                    level="success",
                )
            elif act == "spawn_agent":
                try:
                    provider = self._create_llm_provider()
                except Exception:
                    provider = None
                try:
                    rec = await orch.spawn_agent(
                        name=str(res.get("name") or "Worker"),
                        role=str(res.get("role") or "Workspace Worker"),
                        task=str(res.get("task") or ""),
                        mode=str(res.get("mode") or "agent"),
                        provider=provider,
                        approval_policy=lambda: self.settings.approval_policy,
                        approval_callback=self._request_tool_approval,
                        tool_timeout_seconds=self.settings.tool_timeout_seconds,
                        tool_max_memory_mb=self.settings.tool_max_memory_mb,
                        wait=False,
                    )
                    self._append_notice(
                        f"[team] Spawned agent '{sanitize_terminal_text(rec.name)}' ({rec.agent_id}, mode={rec.mode}) "
                        f"on shared workspace ({sanitize_terminal_text(ws_label)}).",
                        level="success",
                    )
                except Exception as exc:
                    self._append_notice(
                        f"[team] Could not spawn agent: {sanitize_terminal_text(str(exc))}",
                        level="error",
                    )
            elif act == "assign_task":
                try:
                    provider = self._create_llm_provider()
                except Exception:
                    provider = None
                try:
                    rec = await orch.assign_task(
                        str(res.get("agent_id") or ""),
                        str(res.get("task") or ""),
                        provider=provider,
                        approval_policy=lambda: self.settings.approval_policy,
                        approval_callback=self._request_tool_approval,
                        tool_timeout_seconds=self.settings.tool_timeout_seconds,
                        tool_max_memory_mb=self.settings.tool_max_memory_mb,
                        wait=False,
                    )
                    self._append_notice(
                        f"[team] Assigned directive to '{sanitize_terminal_text(rec.name)}' ({rec.agent_id}).",
                        level="info",
                    )
                except Exception as exc:
                    self._append_notice(
                        f"[team] Directive failed: {sanitize_terminal_text(str(exc))}",
                        level="error",
                    )
            elif act == "broadcast":
                try:
                    ids = orch.broadcast_directive(str(res.get("message") or ""))
                    self._append_notice(
                        f"[team] Broadcast Boss directive to {len(ids)} agent(s).",
                        level="info",
                    )
                except Exception as exc:
                    self._append_notice(
                        f"[team] Broadcast failed: {sanitize_terminal_text(str(exc))}",
                        level="error",
                    )
            elif act == "stop_agent":
                aid = str(res.get("agent_id") or "")
                ok = orch.stop_agent(aid)
                self._append_notice(
                    f"[team] {'Stopped' if ok else 'Could not stop'} agent '{sanitize_terminal_text(aid)}'.",
                    level="warning" if ok else "info",
                )
            elif act == "stop_all":
                cnt = orch.stop_all()
                self._append_notice(f"[team] Stopped {cnt} running agent(s).", level="warning")
            elif act == "dismiss_agent":
                aid = str(res.get("agent_id") or "")
                ok = orch.dismiss_agent(aid)
                report = self.memory_manager.unload_unused(
                    mode_manager=self.mode_manager, messages=self.mode_manager.conversation
                )
                self._append_notice(
                    f"[team] {'Dismissed' if ok else 'Unknown'} agent '{sanitize_terminal_text(aid)}' (RAM {report.rss_mb:.1f}MB).",
                    level="info",
                )
            elif act == "purge_finished":
                cnt = orch.purge_finished()
                report = self.memory_manager.unload_unused(
                    mode_manager=self.mode_manager, messages=self.mode_manager.conversation
                )
                self._append_notice(
                    f"[team] Purged {cnt} finished agent(s) and freed RAM ({report.rss_mb:.1f}MB).",
                    level="success",
                )
            self._refresh_status_bar()
            self._restore_composer_focus()

        self.push_screen(
            TeamManagerModal(
                workspace_label=ws_label,
                agents=agents_snapshot,
                active_mode=self.mode_manager.active_mode.metadata.name,
                agents_provider=lambda: [a.to_dict() for a in orch.list_agents()],
                trace_provider=lambda aid: orch.read_agent_trace(aid, limit=60),
            ),
            callback=lambda res: asyncio.create_task(_after_team_action(res)),
        )

    def action_open_secrets(self) -> None:
        from em_harness.tui.modals import SecretsModal

        self.push_screen(
            SecretsModal(self.vault),
            callback=lambda _res: self._restore_composer_focus(),
        )

    async def _sync_after_mode_changes(self, result: dict[str, Any]) -> None:
        if result.get("active_modified") or result.get("deleted_active"):
            try:
                bundle = await self.mode_manager.reload_active_mode()
                if result.get("deleted_active"):
                    self._append_notice(
                        f"[modes] Active mode was deleted; switched safely to '{bundle.metadata.name}'.",
                        level="warning",
                    )
                else:
                    self._append_notice(
                        f"[modes] Reloaded active mode '{bundle.metadata.name}' with updated configuration.",
                        level="success",
                    )
                    self._append_loaded_mcp_notices()
            except Exception as exc:
                self._append_notice(
                    self._format_error_notice(exc, context="Failed reloading mode configuration"),
                    level="error",
                )
        self._refresh_status_bar()

    def action_open_modes(self) -> None:
        from em_harness.tui.modals import ModePickerModal

        def _restore_composer_focus() -> None:
            if not self.is_running:
                return
            try:
                self.query_one("#prompt-input", PromptTextArea).focus()
            except NoMatches:
                pass

        def _after_pick(result: dict[str, Any] | str | None) -> None:
            if not result:
                _restore_composer_focus()
                return
            if isinstance(result, str):
                self._prompt_mode_switch(result, "Selected from TUI Modes menu")
                return
            action = result.get("action")
            if result.get("changed") or action == "changed":
                self._mode_sync_task = asyncio.create_task(self._sync_after_mode_changes(result))
            if action == "switch" and result.get("target_mode"):
                self._prompt_mode_switch(str(result["target_mode"]), "Selected from TUI Modes menu")
            else:
                _restore_composer_focus()

        self.push_screen(
            ModePickerModal(
                self.mode_manager.list_modes(),
                self.mode_manager.active_mode.metadata.name,
                mode_manager=self.mode_manager,
            ),
            callback=_after_pick,
        )

    def _open_tool_inspector(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        outcome: dict[str, Any] | None = None,
        status: str = "completed",
    ) -> None:
        from em_harness.tui.modals import ToolInspectionModal

        self.push_screen(
            ToolInspectionModal(
                tool_name=tool_name,
                arguments=arguments,
                outcome=outcome,
                status=status,
                vault=self.vault,
            )
        )

    def on_tool_activity_box_inspect_requested(
        self, event: ToolActivityBox.InspectRequested
    ) -> None:
        event.stop()
        self._open_tool_inspector(
            tool_name=event.tool_name,
            arguments=event.arguments,
            outcome=event.outcome,
            status=event.status,
        )

    def on_tool_execution_box_inspect_requested(
        self, event: ToolExecutionBox.InspectRequested
    ) -> None:
        event.stop()
        self._open_tool_inspector(
            tool_name=event.tool_name,
            arguments=event.arguments,
            outcome=event.outcome,
            status=event.status,
        )

    def _rebuild_chat_timeline(self, *, notice: str | None = None, notice_level: NoticeLevel = "info") -> None:
        """Re-render chat widgets cleanly from self.mode_manager.conversation."""
        msgs = ensure_message_ids(self.mode_manager.conversation)
        self._clear_chat_view()
        if notice:
            self._append_notice(notice, level=notice_level)
        sys_prompt = self.mode_manager.compose_system_prompt()
        ctx_window = self._current_context_window()
        running_msgs: list[Message] = []
        for idx, msg in enumerate(msgs):
            running_msgs.append(msg)
            msg_stats = msg.stats
            if not msg_stats and msg.role in ("user", "assistant"):
                running_ctx = estimate_conversation_tokens(sys_prompt, running_msgs)
                msg_stats = build_message_stats(
                    role=msg.role,
                    content=msg.content,
                    thinking=msg.thinking,
                    context_used=running_ctx,
                    context_window=ctx_window,
                )
            stats_line = format_message_stats(msg_stats) if msg_stats else ""
            if msg.role == "user":
                self._append_user_box(
                    msg.content,
                    stats=stats_line,
                    message_id=msg.id,
                    message_index=idx,
                    edited=msg.edited,
                    attachments=msg.attachments,
                )
            elif msg.role == "assistant":
                if msg.thinking and not msg.content:
                    self._append_thinking_box(
                        msg.thinking,
                        streaming=False,
                        stats=stats_line,
                        message_id=msg.id,
                        message_index=idx,
                    )
                elif msg.thinking:
                    self._append_thinking_box(
                        msg.thinking,
                        streaming=False,
                        message_id=msg.id,
                        message_index=idx,
                    )
                if msg.content:
                    self._append_assistant_box(
                        msg.content,
                        streaming=False,
                        stats=stats_line,
                        message_id=msg.id,
                        message_index=idx,
                        edited=msg.edited,
                    )
            elif msg.role == "tool":
                tname = sanitize_terminal_text(msg.tool_name or "tool")
                preview = sanitize_terminal_text(msg.content[:140])
                matched_args: dict[str, Any] = {}
                if msg.tool_call_id:
                    for prev_msg in reversed(running_msgs[:-1]):
                        if prev_msg.role == "assistant" and prev_msg.tool_calls:
                            for tc in prev_msg.tool_calls:
                                if getattr(tc, "id", "") == msg.tool_call_id:
                                    matched_args = dict(getattr(tc, "arguments", {}) or {})
                                    break
                            if matched_args:
                                break
                try:
                    parsed_out = json.loads(msg.content)
                    if not isinstance(parsed_out, dict):
                        parsed_out = {"result": parsed_out}
                except Exception:
                    parsed_out = {"raw_output": msg.content}
                self._append_tool_notice(
                    f"[tool:{tname}] {preview}",
                    tool_name=tname,
                    arguments=matched_args,
                    outcome=parsed_out,
                    status="error" if "error" in parsed_out else "completed",
                    level="error" if "error" in parsed_out else "tool",
                )
        self._refresh_context_bar()
        self._refresh_status_bar()

    def _resolve_conversation_index(
        self,
        *,
        message_id: str = "",
        message_index: int | None = None,
    ) -> int | None:
        conv = self.mode_manager.conversation
        if message_id:
            for idx, msg in enumerate(conv):
                if msg.id == message_id:
                    return idx
        if message_index is not None and 0 <= message_index < len(conv):
            return message_index
        return None

    def _persist_rewritten_conversation(self) -> None:
        if self.active_session_id and self.mode_manager.active_mode.metadata.name != "customization":
            self.history_store.rewrite_session(
                self.active_session_id,
                self.mode_manager.conversation,
                mode=self.mode_manager.active_mode.metadata.name,
            )

    def delete_message_at_index(self, index: int) -> bool:
        """Delete message at index (plus linked tool dependencies), persist, and refresh timeline."""
        if self._busy or self._compacting:
            self._append_notice(
                "[context] Wait for generation/compaction to finish before deleting messages.",
                level="warning",
            )
            return False
        try:
            res = self.mode_manager.delete_conversation_message(index)
        except Exception as exc:
            self._append_notice(f"[delete] {sanitize_terminal_text(str(exc))}", level="error")
            return False
        self._persist_rewritten_conversation()
        removed_total = res.deleted_count
        extra = (
            f" (including {removed_total - 1} linked tool entry/entries)"
            if removed_total > 1
            else ""
        )
        self._rebuild_chat_timeline(
            notice=f"[context] Deleted {removed_total} message(s){extra}. Future model context updated.",
            notice_level="warning",
        )
        return True

    def edit_message_at_index(
        self,
        index: int,
        new_text: str,
        *,
        selection_start: int | None = None,
        selection_end: int | None = None,
        truncate_downstream: bool = True,
    ) -> bool:
        """Edit full message or selected substring, persist, truncate stale downstream turns, and refresh."""
        if self._busy or self._compacting:
            self._append_notice(
                "[context] Wait for generation/compaction to finish before editing messages.",
                level="warning",
            )
            return False
        try:
            res = self.mode_manager.edit_conversation_message(
                index,
                sanitize_terminal_text(new_text),
                selection_start=selection_start,
                selection_end=selection_end,
                truncate_downstream=truncate_downstream,
            )
        except Exception as exc:
            self._append_notice(f"[edit] {sanitize_terminal_text(str(exc))}", level="error")
            return False
        self._persist_rewritten_conversation()
        trunc_note = (
            f" Truncated {res.truncated_downstream_count} stale downstream message(s)."
            if res.truncated_downstream_count > 0
            else ""
        )
        kind = "selection" if selection_start is not None and selection_end is not None else "message"
        self._rebuild_chat_timeline(
            notice=f"[context] Updated {kind} in conversation history.{trunc_note}",
            notice_level="success",
        )
        return True

    def on_markdown_message_box_delete_requested(
        self, event: MarkdownMessageBox.DeleteRequested
    ) -> None:
        event.stop()
        if self._busy or self._compacting:
            self._append_notice(
                "[context] Wait for generation/compaction to finish before deleting messages.",
                level="warning",
            )
            return
        idx = self._resolve_conversation_index(
            message_id=event.message_id,
            message_index=event.message_index,
        )
        if idx is None:
            self._append_notice("[delete] Message is no longer in active conversation.", level="warning")
            return
        from em_harness.tui.modals import ConfirmDeleteMessageModal

        conv = self.mode_manager.conversation
        target = conv[idx]
        dep_indices = find_dependent_delete_indices(conv, idx)
        dependent_count = max(0, len(dep_indices) - 1)

        target_id = target.id

        def _after_confirm(confirmed: bool | None) -> None:
            if confirmed:
                resolved = self._resolve_conversation_index(
                    message_id=target_id, message_index=idx
                )
                if resolved is not None:
                    self.delete_message_at_index(resolved)
            self._restore_composer_focus()

        self.push_screen(
            ConfirmDeleteMessageModal(
                role=target.role,
                preview=target.content or target.thinking,
                dependent_count=dependent_count,
            ),
            callback=_after_confirm,
        )

    def on_markdown_message_box_edit_requested(
        self, event: MarkdownMessageBox.EditRequested
    ) -> None:
        event.stop()
        if self._busy or self._compacting:
            self._append_notice(
                "[context] Wait for generation/compaction to finish before editing messages.",
                level="warning",
            )
            return
        idx = self._resolve_conversation_index(
            message_id=event.message_id,
            message_index=event.message_index,
        )
        if idx is None:
            self._append_notice("[edit] Message is no longer in active conversation.", level="warning")
            return
        from em_harness.tui.modals import EditMessageModal

        conv = self.mode_manager.conversation
        target = conv[idx]
        downstream_count = max(0, len(conv) - idx - 1)

        target_id = target.id

        def _after_edit(result: dict[str, Any] | None) -> None:
            if result:
                resolved = self._resolve_conversation_index(
                    message_id=target_id, message_index=idx
                )
                if resolved is not None:
                    self.edit_message_at_index(
                        resolved,
                        str(result.get("text", "")),
                        selection_start=result.get("selection_start"),
                        selection_end=result.get("selection_end"),
                        truncate_downstream=bool(result.get("truncate_downstream", True)),
                    )
            self._restore_composer_focus()

        self.push_screen(
            EditMessageModal(
                role=target.role,
                full_text=target.content,
                selection_start=event.selection_start,
                selection_end=event.selection_end,
                downstream_count=downstream_count,
            ),
            callback=_after_edit,
        )

    async def _sync_restored_mode_mcp(self) -> None:
        try:
            await self.mode_manager.mcp_manager.shutdown_all()
            enabled_mcps = self.mode_manager._enabled_mcp_servers(self.mode_manager.active_mode)
            if enabled_mcps:
                await self.mode_manager.mcp_manager.start_servers(enabled_mcps)
        except Exception:
            pass

    def _restore_session_runtime_state(self, meta: Any) -> list[str]:
        """Restore remembered mode, workspace, provider/model, and runtime settings for a loaded chat."""
        restored: list[str] = []
        if meta is None:
            return restored

        # 1. Restore mode (never auto-enter customization mode)
        saved_mode = str(getattr(meta, "mode", "") or "").strip()
        cur_mode = self.mode_manager.active_mode.metadata.name
        if saved_mode and saved_mode.lower() != "customization" and saved_mode != cur_mode:
            try:
                next_bundle = self.mode_manager.load_mode(saved_mode)
                self.mode_manager.active_mode = next_bundle
                if not next_bundle.tools:
                    self.mode_manager._sandbox_runner = None
                if not self.mode_manager._active_uses_fs_toolkit(next_bundle):
                    self.mode_manager._fs_toolkit = None
                if not self.mode_manager._active_uses_doc_toolkit(next_bundle):
                    self.mode_manager._doc_toolkit = None
                try:
                    loop = asyncio.get_running_loop()
                    if self._mode_sync_task is not None and not self._mode_sync_task.done():
                        self._mode_sync_task.cancel()
                    self._mode_sync_task = loop.create_task(self._sync_restored_mode_mcp())
                except RuntimeError:
                    pass
                restored.append(f"mode: {sanitize_terminal_text(next_bundle.metadata.name)}")
            except Exception:
                pass

        # 2. Restore host workspace path (if remembered and still exists on disk)
        saved_ws_path = str(getattr(meta, "workspace_path", "") or "").strip()
        if saved_ws_path:
            try:
                cand_ws = Path(saved_ws_path).expanduser().resolve()
                if cand_ws.is_dir() and cand_ws != self.workspace:
                    self.workspace = cand_ws
                    self.mode_manager.set_workspace(cand_ws)
                    if not meta.has_virtual_workspace:
                        restored.append(f"ws: {sanitize_terminal_text(cand_ws.name or str(cand_ws))}")
            except Exception:
                pass

        # 3. Restore virtual OCI workspace vs host mode
        if meta.has_virtual_workspace:
            try:
                self.mode_manager.set_workspace_image(
                    meta.workspace_image,
                    mount_mode=self.settings.workspace_mount_mode,
                    idle_timeout_seconds=self.settings.sandbox_idle_timeout_seconds,
                    allow_network=False,
                    session_id=meta.workspace_id or meta.session_id,
                    seed_host_workspace=False,
                    reuse_existing_upperdir=True,
                )
                self.settings.workspace_backend = "oci"
                self.settings.workspace_image = meta.workspace_image
                restored.append(f"virtual ws: {sanitize_terminal_text(meta.workspace_image)}")
            except Exception as exc:
                restored.append(f"virtual ws unavailable: {sanitize_terminal_text(str(exc))}")
        else:
            if self.mode_manager.has_virtual_workspace():
                # Detach previous chat's virtual workspace to free RAM immediately
                self.mode_manager.set_workspace_image(None)
            self.settings.workspace_backend = "host"

        # 4. Restore provider profile & model
        settings_changed = False
        saved_prof_id = str(getattr(meta, "provider_profile_id", "") or "").strip()
        saved_model = str(getattr(meta, "model", "") or "").strip()
        if saved_prof_id and any(p.id == saved_prof_id for p in self.settings.providers):
            if self.settings.active_provider_id != saved_prof_id:
                try:
                    self.settings.set_active_provider(saved_prof_id, model=saved_model or None)
                    settings_changed = True
                except Exception:
                    pass
        if saved_model and self.settings.llm.model != saved_model:
            self.settings.llm.model = saved_model
            self.settings.sync_from_llm()
            settings_changed = True
            restored.append(f"model: {sanitize_terminal_text(saved_model)}")

        # 5. Restore approval policy, thinking, reasoning effort, streaming
        saved_approval = str(getattr(meta, "approval_policy", "") or "").strip()
        if saved_approval in APPROVAL_POLICY_LABELS and self.settings.approval_policy != saved_approval:
            self.settings.approval_policy = saved_approval  # type: ignore[assignment]
            settings_changed = True
            restored.append(f"approval: {saved_approval}")

        saved_thinking = getattr(meta, "thinking_enabled", None)
        if isinstance(saved_thinking, bool) and self.settings.llm.thinking_enabled != saved_thinking:
            self.settings.llm.thinking_enabled = saved_thinking
            settings_changed = True

        saved_effort = str(getattr(meta, "reasoning_effort", "") or "").strip()
        if saved_effort in {"off", "low", "medium", "high"} and self.settings.llm.reasoning_effort != saved_effort:
            self.settings.llm.reasoning_effort = saved_effort  # type: ignore[assignment]
            settings_changed = True

        saved_streaming = getattr(meta, "streaming", None)
        if isinstance(saved_streaming, bool) and self.settings.llm.stream_enabled != saved_streaming:
            self.settings.llm.stream_enabled = saved_streaming
            settings_changed = True

        if settings_changed:
            self.settings.sync_from_llm()
            try:
                save_settings(self.settings, harness_home=self.harness_home)
            except Exception:
                pass
        return restored

    def _load_chat_session(self, session_id: str) -> None:
        if self.mode_manager.active_mode.metadata.name == "customization":
            self._append_notice(
                "[isolated] Chat history cannot be loaded inside customization mode. Switch to base or agent mode first.",
                level="warning",
            )
            return
        try:
            msgs = self.history_store.load_messages(session_id)
        except Exception as exc:
            self._append_notice(self._format_error_notice(exc), level="error")
            return
        self.active_session_id = session_id
        meta = self.history_store.get_session_meta(session_id)
        self._active_chat_title = meta.title if meta is not None else ""
        self._pending_title_session_id = None
        self._pending_title_user_text = ""
        self._last_cache_telemetry = None
        restored_notes = self._restore_session_runtime_state(meta)
        self.mode_manager.conversation = ensure_message_ids(msgs)
        self.memory_manager.unload_unused(
            mode_manager=self.mode_manager, messages=self.mode_manager.conversation
        )
        suffix = f" [{' · '.join(restored_notes)}]" if restored_notes else ""
        self._rebuild_chat_timeline(
            notice=f"[history] Loaded chat session '{session_id}' ({len(msgs)} message(s)).{suffix}",
            notice_level="info",
        )
        self._refresh_status_bar()

    def action_open_chats(self) -> None:
        from em_harness.tui.modals import ChatHistoryModal

        def _after_chat_action(result: dict[str, str] | None) -> None:
            if not result:
                return
            action = result.get("action")
            if action == "new":
                self._start_new_chat()
            elif action == "open" and result.get("session_id"):
                self._load_chat_session(result["session_id"])
            elif action == "use_workspace" and result.get("session_id"):
                self._use_virtual_workspace_from_chat(
                    source_session_id=result["session_id"],
                    clone=False,
                )
            elif action == "export_workspace" and result.get("session_id"):
                self._export_virtual_workspace(session_id=result["session_id"])
            elif action == "delete" and result.get("session_id"):
                sid = result["session_id"]
                try:
                    self.history_store.delete_session(sid)
                    if self.active_session_id == sid:
                        self.active_session_id = None
                        self._active_chat_title = ""
                        self._pending_title_session_id = None
                        self._pending_title_user_text = "" 
                    self._append_notice(
                        f"[history] Deleted chat session '{sanitize_terminal_text(sid)}'.",
                        level="warning",
                    )
                except Exception as exc:
                    self._append_notice(
                        self._format_error_notice(exc),
                        level="error",
                    )

        self.push_screen(
            ChatHistoryModal(self.history_store, self.active_session_id),
            callback=_after_chat_action,
        )

    def _start_new_chat(self) -> None:
        self.mode_manager.conversation.clear()
        self.active_session_id = None
        self._active_chat_title = ""
        self._pending_title_session_id = None
        self._pending_title_user_text = ""
        self._last_cache_telemetry = None
        detached_ws = False
        if self.mode_manager.has_virtual_workspace():
            self.mode_manager.set_workspace_image(None)
            detached_ws = True
        self.clear_pending_attachments()
        self._clear_chat_view()
        report = self.memory_manager.unload_unused(
            mode_manager=self.mode_manager, messages=self.mode_manager.conversation
        )
        ws_hint = (
            " Detached previous virtual workspace (use Workspace or F5 Chats -> Use WS to reuse it)."
            if detached_ws
            else ""
        )
        self._append_notice(
            f"[new chat] Started a fresh conversation (unloaded memory; RAM {report.rss_mb:.1f}MB).{ws_hint}",
            level="info",
        )
        self._append_loaded_mcp_notices()
        self._refresh_status_bar()

    def action_open_review(self) -> None:
        from em_harness.tui.modals import DiffApprovalModal

        review = self.mode_manager.staging.build_review()
        if review.is_empty:
            self._append_notice("No staged customization changes pending.", level="info")
            return

        def _after_diff(approved: bool | None) -> None:
            if approved:
                try:
                    sha = self.mode_manager.staging.apply_approved(self.git_store)
                    self._append_notice(
                        f"[committed] Applied staged changes (dulwich commit {sha[:8]}). "
                        "Use F4 Modes or /mode <name> to switch into your new/updated mode.",
                        level="success",
                    )
                except Exception as exc:
                    self._append_notice(
                        self._format_error_notice(exc, context="Failed to apply staged changes"),
                        level="error",
                    )
            else:
                self.mode_manager.staging.clear()
                self._append_notice(
                    "[rejected] Discarded staged customization changes.",
                    level="warning",
                )

        self.push_screen(DiffApprovalModal(review), callback=_after_diff)

    def action_toggle_thinking(self) -> None:
        self.settings.llm.show_thinking = not self.settings.llm.show_thinking
        self.settings.sync_from_llm()
        save_settings(self.settings, harness_home=self.harness_home)
        self._sync_thinking_box_visibility()
        state = "visible" if self.settings.llm.show_thinking else "hidden"
        self._append_notice(
            f"[thinking] Model reasoning display is now {state} "
            f"(model thinking={'on' if self.settings.llm.thinking_enabled else 'off'}).",
            level="info",
        )
        self._refresh_status_bar()

    def _apply_git_rollback(self, target_sha: str) -> None:
        """Roll back ~/.em-harness to target_sha and reload in-memory settings/mode state."""
        sha = self.git_store.rollback(target_sha)
        try:
            self.settings = load_settings(self.harness_home)
            self.compactor.threshold_ratio = self.settings.llm.compaction_threshold
            self.memory_manager.keep_recent_thinking_turns = self.settings.max_in_memory_thinking_turns
        except Exception:
            pass
        try:
            current_mode = self.mode_manager.active_mode.metadata.name
            available = {m.name for m in self.mode_manager.list_modes()}
            target_mode = current_mode if current_mode in available else "base"
            self.mode_manager.active_mode = self.mode_manager.load_mode(target_mode)
        except Exception:
            pass
        self._append_notice(
            f"[rollback] Restored ~/.em-harness to {sanitize_terminal_text(target_sha[:8])} "
            f"(commit {sha[:8]}) and reloaded configuration.",
            level="success",
        )
        self._refresh_status_bar()

    def action_open_git_history(self) -> None:
        from em_harness.tui.modals import GitHistoryModal

        def _after_git(target_sha: str | None) -> None:
            if not target_sha:
                return
            try:
                self._apply_git_rollback(target_sha)
            except Exception as exc:
                self._append_notice(
                    self._format_error_notice(exc),
                    level="error",
                )

        self.push_screen(GitHistoryModal(self.git_store.history(limit=25)), callback=_after_git)

    def action_unload_memory(self) -> None:
        report = self.memory_manager.unload_unused(
            mode_manager=self.mode_manager,
            messages=self.mode_manager.conversation,
            force_idle_shutdown=True,
        )
        parts = [f"RAM={report.rss_mb:.1f}MB", f"gc={report.gc_collected} objs"]
        if report.thinking_turns_trimmed:
            parts.append(f"pruned_thinking={report.thinking_turns_trimmed}")
        if report.unloaded_subsystems:
            parts.append(f"unloaded={','.join(report.unloaded_subsystems)}")
        self._append_notice(f"[memory] Released unused resources ({', '.join(parts)}).", level="info")
        self._refresh_status_bar()

    async def _request_tool_approval(self, call: ToolCall, safety: ToolSafetyInfo) -> bool:
        from em_harness.tui.modals import ToolApprovalModal

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        modal = ToolApprovalModal(
            tool_name=call.name,
            arguments=call.arguments or {},
            safety=safety,
            vault=self.vault,
        )
        self._pending_approval_future = fut
        self._pending_approval_call = call
        self._pending_approval_modal = modal

        def _on_decision(approved: bool | None) -> None:
            if not fut.done():
                fut.set_result(bool(approved))

        self._set_banner_phase(f"Awaiting approval: {call.name}")
        self.push_screen(modal, callback=_on_decision)
        try:
            return await fut
        finally:
            if self._pending_approval_future is fut:
                self._pending_approval_future = None
                self._pending_approval_call = None
                self._pending_approval_modal = None

    async def _run_compaction(self, *, auto: bool) -> None:
        activity_box = CompactionActivityBox(auto=auto)
        self._append_chat_widget(activity_box, force_scroll=True)
        self._set_banner_phase("Compacting · Analyzing conversation")
        # Yield once so the animated compaction card mounts and renders immediately
        await asyncio.sleep(0)

        def _on_compact_progress(phase: str, detail: str) -> None:
            activity_box.set_phase(phase, detail)
            phase_title = {
                "analyzing": "Compacting · Analyzing history",
                "summarizing": "Compacting · Summarizing earlier turns",
                "applying": "Compacting · Applying summary & freeing RAM",
            }.get(phase, "Compacting conversation")
            self._set_banner_phase(phase_title)

        provider = None
        try:
            provider = self._create_llm_provider()
        except Exception:
            provider = None

        try:
            new_messages, result = await self.compactor.compact(
                provider=provider,
                system_prompt=self.mode_manager.compose_system_prompt(),
                messages=self.mode_manager.conversation,
                vault=self.vault,
                force=not auto,
                tools=self.mode_manager.get_available_tools(),
                on_progress=_on_compact_progress,
            )
        except asyncio.CancelledError:
            activity_box.mark_failed("[compact] Stopped by user — original conversation preserved.")
            raise
        except Exception as exc:
            err_msg = sanitize_terminal_text(
                self.vault.redact(
                    format_api_error(
                        exc,
                        provider=self.settings.llm.provider,
                        model=self.settings.llm.model,
                        url=self.settings.llm.base_url,
                    )
                )
            )
            activity_box.mark_failed(f"[compact] Failed: {err_msg}")
            raise

        if not result.compacted:
            if result.error:
                activity_box.mark_failed(
                    f"[compact] Failed (original conversation preserved): {sanitize_terminal_text(result.error)}"
                )
            elif not auto:
                activity_box.mark_noop("[compact] No conversation messages to compact yet.")
            elif activity_box.is_mounted:
                try:
                    await activity_box.remove()
                except Exception:
                    pass
            return

        activity_box.set_phase("applying", "Replacing conversation with compacted summary & freeing RAM...")
        self.mode_manager.conversation = ensure_message_ids(new_messages)
        if self.active_session_id and self.mode_manager.active_mode.metadata.name != "customization":
            self.history_store.rewrite_session(
                self.active_session_id,
                self.mode_manager.conversation,
                mode=self.mode_manager.active_mode.metadata.name,
            )
        self.memory_manager.unload_unused(
            mode_manager=self.mode_manager, messages=self.mode_manager.conversation
        )
        kind = "auto-compacted" if auto else "compacted"
        saved = max(0, result.tokens_saved)
        saved_pct = (
            int(round((saved / result.tokens_before) * 100))
            if result.tokens_before > 0 and saved > 0
            else 0
        )
        saved_part = f"saved {saved:,} tokens / -{saved_pct}%, " if saved > 0 else ""
        summary_line = (
            f"[{kind}] Replaced {result.messages_compacted} message(s) with 1 structured summary "
            f"({result.tokens_before:,} -> {result.tokens_after:,} tokens, "
            f"{saved_part}0 raw messages retained)."
        )
        activity_box.mark_complete(summary_line)
        chat = self._chat_scroll()
        for child in list(chat.children):
            if child is not activity_box:
                child.remove()
        if self.mode_manager.conversation:
            summary_msg = self.mode_manager.conversation[0]
            summary_box = AssistantResponseBox(
                summary_msg.content,
                mode_name=self.mode_manager.active_mode.metadata.name,
                streaming=False,
                subtitle=" compacted summary ",
                message_id=summary_msg.id,
                message_index=0,
            )
            if activity_box.is_mounted:
                chat.mount(summary_box, before=activity_box)
            else:
                chat.mount(summary_box)
        self._scroll_chat_to_end(chat, force=True)
        self._refresh_context_bar()
        self._refresh_status_bar()

    def _sync_api_pacer(self) -> Any:
        from em_harness.llm.base import get_shared_api_pacer

        def _on_api_wait(seconds: float) -> None:
            if self._busy:
                self._set_banner_phase(f"API break ({seconds:.1f}s cooldown before send)")

        eff_min, eff_max = self.settings.effective_api_delay_bounds()
        return get_shared_api_pacer(
            self.settings.llm.base_url or "default",
            min_delay_seconds=eff_min,
            max_delay_seconds=eff_max,
            on_wait=_on_api_wait,
        )

    def _create_llm_provider(self) -> Any:
        eff_min, eff_max = self.settings.effective_api_delay_bounds()
        pacer = self._sync_api_pacer()
        return create_provider(
            self.settings.llm,
            self.vault,
            api_delay_min_seconds=eff_min,
            api_delay_max_seconds=eff_max,
            api_pacer=pacer,
        )

    async def _submit_composer_input(self) -> None:
        try:
            inp = self.query_one("#prompt-input", PromptTextArea)
        except NoMatches:
            return
        raw_value = inp.value
        accepted = await self._submit_prompt_text(raw_value)
        if accepted:
            inp.value = ""
        self._sync_action_buttons()

    async def on_prompt_text_area_submitted(self, event: PromptTextArea.Submitted) -> None:
        raw_value = event.value
        accepted = await self._submit_prompt_text(raw_value)
        if accepted:
            event.prompt.value = ""
        self._sync_action_buttons()

    async def _submit_prompt_text(self, raw_text: str) -> bool:
        text = raw_text.strip()
        if not text and not self._pending_attachments:
            return True

        is_slash_command = (
            "\n" not in text
            and text.startswith("/")
            and not text.startswith("//")
            and not text.startswith("/*")
        )
        if is_slash_command:
            await self._handle_slash_command(text)
            return True

        if self._compacting:
            self._append_notice("[compact] Please wait until compaction finishes.", level="warning")
            return False
        has_active_turn = (
            self._active_turn_task is not None and not self._active_turn_task.done()
        )
        if self._busy and not has_active_turn:
            self._append_notice(
                "[busy] Model is still generating. Press Esc or click Stop to cancel first.",
                level="warning",
            )
            return False
        # Allow user to send messages in the middle of an active agentic loop!

        if self._current_context_window() is None:
            self._append_notice(
                f"[context] Please specify the context window size for "
                f"'{sanitize_terminal_text(self.settings.llm.model)}' before sending.",
                level="warning",
            )
            self._prompt_unknown_context_window()
            return False

        attached_files = list(self._pending_attachments)
        safe_user_text = sanitize_terminal_text(text)
        if not safe_user_text and attached_files:
            names = ", ".join(a.name for a in attached_files)
            safe_user_text = f"Attached file(s): {names}"
        user_msg = Message(
            id=new_message_id(),
            role="user",
            content=safe_user_text,
            attachments=attached_files,
        )
        self.clear_pending_attachments()
        if self._busy:
            ctx_used, _, _ = self._current_chat_context()
            user_stats = build_message_stats(
                role="user",
                content=safe_user_text,
                context_used=ctx_used,
                context_window=self._current_context_window(),
            )
            user_msg.stats = user_stats
            self._rendered_msg_ids.add(user_msg.id)
            self._mid_loop_user_messages.append(user_msg)
            self._append_user_box(
                safe_user_text,
                stats=format_message_stats(user_stats),
                message_id=user_msg.id,
                message_index=len(self.mode_manager.conversation) + len(self._mid_loop_user_messages) - 1,
                attachments=attached_files,
            )
            self._append_notice(
                "[queued] Sent message into running agentic loop (will be delivered on next step).",
                level="info",
            )
            self._refresh_context_bar()
            return True

        self.mode_manager.conversation.append(user_msg)
        user_idx = len(self.mode_manager.conversation) - 1
        ctx_used, _, _ = self._current_chat_context()
        user_stats = build_message_stats(
            role="user",
            content=safe_user_text,
            context_used=ctx_used,
            context_window=self._current_context_window(),
        )
        user_msg.stats = user_stats
        was_new_session = (
            self.active_session_id is None
            and self.mode_manager.active_mode.metadata.name != "customization"
        )
        self._append_user_box(
            safe_user_text,
            stats=format_message_stats(user_stats),
            message_id=user_msg.id,
            message_index=user_idx,
            attachments=attached_files,
        )
        self._persist_message_if_allowed(user_msg)
        if was_new_session and self.active_session_id:
            initial_title = derive_fallback_title(safe_user_text)
            self.history_store.update_session_title(self.active_session_id, initial_title)
            self._active_chat_title = initial_title
            self._pending_title_session_id = self.active_session_id
            self._pending_title_user_text = safe_user_text
        self._refresh_context_bar()

        # Spawn generation in a non-blocking asyncio Task so scrolling, Stop button,
        # and approval modals stay 100% responsive while the model is streaming.
        self._busy = True
        self._sync_action_buttons()
        self._set_thinking_banner(True)
        self._active_turn_task = asyncio.create_task(self._execute_active_turn())
        return True

    def _drain_mid_loop_user_messages(self) -> list[Message]:
        if not self._mid_loop_user_messages:
            return []
        drained = list(self._mid_loop_user_messages)
        self._mid_loop_user_messages.clear()
        return drained

    def _clear_active_tool_exec_box(self) -> None:
        if self._active_tool_exec_box is not None:
            try:
                self._active_tool_exec_box.mark_complete()
                if self._active_tool_exec_box.is_mounted:
                    self._active_tool_exec_box.remove()
            except Exception:
                pass
            self._active_tool_exec_box = None

    async def _execute_active_turn(self) -> None:
        stream_mode = self.settings.llm.stream_enabled
        round_thinking_box: ThinkingMessageBox | None = None
        round_response_box: AssistantResponseBox | None = None
        round_tool_box: ToolActivityBox | None = None
        round_started_at = time.monotonic()
        round_base_ctx_tokens = 0
        round_stream_thinking_chars = 0
        round_stream_content_chars = 0
        round_stream_tool_chars = 0
        round_final_stats_text = ""
        pending_tool_args_queue: dict[str, list[dict[str, Any]]] = {}
        active_tool_args_by_name: dict[str, dict[str, Any]] = {}

        try:
            if self._mcp_startup_task and not self._mcp_startup_task.done():
                self._set_banner_phase("Loading MCP servers and discovering tools")
                await asyncio.shield(self._mcp_startup_task)
                self._set_banner_phase("")
            if self.compactor.needs_compaction(
                system_prompt=self.mode_manager.compose_system_prompt(),
                messages=self.mode_manager.conversation,
                context_window=self._current_context_window(),
                tools=self.mode_manager.get_available_tools(),
            ):
                self._set_banner_phase("Compacting conversation")
                await self._run_compaction(auto=True)
                self._set_banner_phase("")

            provider = self._create_llm_provider()

            def _live_stats_line() -> str:
                est_out = (
                    ((round_stream_content_chars + 3) // 4 if round_stream_content_chars else 0)
                    + ((round_stream_thinking_chars + 3) // 4 if round_stream_thinking_chars else 0)
                    + ((round_stream_tool_chars + 3) // 4 if round_stream_tool_chars else 0)
                )
                elapsed = max(0.01, time.monotonic() - round_started_at)
                stats = build_message_stats(
                    role="assistant",
                    content="x" * round_stream_content_chars,
                    thinking="x" * round_stream_thinking_chars,
                    tool_call_chars=round_stream_tool_chars,
                    elapsed_seconds=elapsed,
                    context_used=round_base_ctx_tokens + est_out,
                    context_window=self._current_context_window(),
                )
                self._refresh_context_bar(extra_output_tokens=est_out)
                return format_message_stats(stats, live=True)

            def _on_round_start(_round_idx: int) -> None:
                nonlocal round_thinking_box, round_response_box, round_tool_box, round_started_at
                nonlocal round_base_ctx_tokens, round_stream_thinking_chars
                nonlocal round_stream_content_chars, round_stream_tool_chars, round_final_stats_text
                round_thinking_box = None
                round_response_box = None
                round_tool_box = None
                round_started_at = time.monotonic()
                round_stream_thinking_chars = 0
                round_stream_content_chars = 0
                round_stream_tool_chars = 0
                round_final_stats_text = ""
                pending_tool_args_queue.clear()
                active_tool_args_by_name.clear()
                round_base_ctx_tokens, _, _ = self._current_chat_context()
                self._set_banner_phase("")

            def _on_stream_chunk(chunk: StreamChunk) -> None:
                nonlocal round_thinking_box, round_response_box, round_tool_box
                nonlocal round_stream_thinking_chars, round_stream_content_chars, round_stream_tool_chars
                chat = self._chat_scroll()
                if chunk.kind == "thinking":
                    round_stream_thinking_chars += len(chunk.text)
                    if round_thinking_box is None:
                        round_thinking_box = self._append_thinking_box(
                            "",
                            streaming=True,
                            subtitle=" reasoning · live ",
                        )
                    round_thinking_box.append_chunk(chunk.text)
                    round_thinking_box.set_stats(_live_stats_line())
                    chat.schedule_follow_scroll()
                elif chunk.kind == "content":
                    round_stream_content_chars += len(chunk.text)
                    if round_thinking_box is not None and round_thinking_box.is_streaming:
                        elapsed = time.monotonic() - round_started_at
                        round_thinking_box.mark_complete(
                            subtitle=f" reasoning · {elapsed:.1f}s ",
                            stats="",
                        )
                    if round_response_box is None:
                        round_response_box = self._append_assistant_box(
                            "",
                            streaming=True,
                            subtitle=" stream ",
                        )
                    round_response_box.append_chunk(chunk.text)
                    round_response_box.set_stats(_live_stats_line())
                    chat.schedule_follow_scroll()
                elif chunk.kind == "tool_call":
                    round_stream_tool_chars += len(chunk.tool_name) + len(chunk.text)
                    if round_thinking_box is not None and round_thinking_box.is_streaming:
                        elapsed = time.monotonic() - round_started_at
                        round_thinking_box.mark_complete(subtitle=f" reasoning · {elapsed:.1f}s ")
                    if round_response_box is not None and round_response_box.is_streaming:
                        elapsed = time.monotonic() - round_started_at
                        round_response_box.mark_complete(
                            subtitle=f" stream · {elapsed:.1f}s ",
                            stats=_live_stats_line(),
                        )
                    if round_tool_box is None:
                        round_tool_box = ToolActivityBox(
                            phase="generating",
                            tool_name=chunk.tool_name,
                        )
                        self._append_chat_widget(round_tool_box, force_scroll=False)
                    round_tool_box.record_tool_chunk(chunk.tool_name, chunk.text)
                    active_names = ", ".join(round_tool_box.tool_names) or "tool"
                    self._set_banner_phase(f"Generating tool call: {active_names}")
                    chat.schedule_follow_scroll()

            def _on_round_metrics(_round_idx: int, info: dict[str, Any]) -> dict[str, Any]:
                nonlocal round_final_stats_text
                content = str(info.get("content", "") or "")
                thinking = str(info.get("thinking", "") or "")
                tool_calls = info.get("tool_calls") or []
                for tc in tool_calls:
                    tc_name = str(getattr(tc, "name", "") or "")
                    tc_args = dict(getattr(tc, "arguments", {}) or {})
                    pending_tool_args_queue.setdefault(tc_name, []).append(tc_args)
                if round_tool_box is not None and tool_calls:
                    round_tool_box._tool_calls_meta = [
                        {
                            "name": str(getattr(tc, "name", "") or ""),
                            "arguments": dict(getattr(tc, "arguments", {}) or {}),
                        }
                        for tc in tool_calls
                    ]
                    if len(tool_calls) == 1:
                        round_tool_box._tool_arguments = dict(
                            getattr(tool_calls[0], "arguments", {}) or {}
                        )
                tool_chars = sum(
                    len(getattr(tc, "name", "")) + len(str(getattr(tc, "arguments", "")))
                    for tc in tool_calls
                )
                est_reply_tokens = estimate_tokens(content) + 8
                for tc in tool_calls:
                    est_reply_tokens += (
                        estimate_tokens(getattr(tc, "name", ""))
                        + estimate_tokens(str(getattr(tc, "arguments", "")))
                        + 8
                    )
                ctx_after = round_base_ctx_tokens + est_reply_tokens
                stats = build_message_stats(
                    role="assistant",
                    content=content,
                    thinking=thinking,
                    tool_call_chars=tool_chars,
                    usage=info.get("usage") or {},
                    elapsed_seconds=float(info.get("elapsed_seconds", 0.0) or 0.0),
                    context_used=ctx_after,
                    context_window=self._current_context_window(),
                )
                cache_info = extract_cache_telemetry(info.get("usage") or {})
                self._last_cache_telemetry = cache_info if cache_info else None
                round_final_stats_text = format_message_stats(stats, live=False)
                return stats

            def _on_round_complete(
                _round_idx: int,
                clean_thinking: str,
                clean_content: str,
            ) -> None:
                nonlocal round_thinking_box, round_response_box, round_tool_box
                elapsed = time.monotonic() - round_started_at
                if round_tool_box is not None:
                    round_tool_box.mark_complete()
                thinking_stats = "" if clean_content else round_final_stats_text
                if clean_thinking:
                    if round_thinking_box is None:
                        round_thinking_box = self._append_thinking_box(
                            clean_thinking,
                            streaming=False,
                            subtitle=f" reasoning · {elapsed:.1f}s ",
                            stats=thinking_stats,
                        )
                    else:
                        round_thinking_box.mark_complete(
                            final_text=clean_thinking,
                            subtitle=f" reasoning · {elapsed:.1f}s ",
                            stats=thinking_stats,
                        )
                elif round_thinking_box is not None and round_thinking_box.is_streaming:
                    round_thinking_box.mark_complete(
                        subtitle=f" reasoning · {elapsed:.1f}s ",
                        stats=thinking_stats,
                    )

                if clean_content:
                    mode_tag = "stream" if stream_mode else "batch"
                    subtitle = f" {mode_tag} · {elapsed:.1f}s "
                    if round_response_box is None:
                        round_response_box = self._append_assistant_box(
                            clean_content,
                            streaming=False,
                            subtitle=subtitle,
                            stats=round_final_stats_text,
                        )
                    else:
                        round_response_box.mark_complete(
                            final_text=clean_content,
                            subtitle=subtitle,
                            stats=round_final_stats_text,
                        )
                elif round_response_box is not None and round_response_box.is_streaming:
                    round_response_box.mark_complete(
                        subtitle="",
                        stats=round_final_stats_text,
                    )

                self._last_round_response_box = round_response_box
                self._last_round_thinking_box = round_thinking_box
                self._refresh_context_bar()
                self._chat_scroll().schedule_follow_scroll()

            def _on_tool_start(call: ToolCall) -> None:
                self._clear_active_tool_exec_box()
                self._set_banner_phase(f"Running tool: {call.name}")
                call_args = dict(getattr(call, "arguments", {}) or {})
                active_tool_args_by_name[call.name] = call_args
                q = pending_tool_args_queue.get(call.name)
                if q:
                    q.pop(0)
                box = ToolActivityBox(phase="running", tool_name=call.name, tool_arguments=call_args)
                self._active_tool_exec_box = box
                self._append_chat_widget(box, force_scroll=False)

            def _safe_text(val: Any, max_len: int | None = None) -> str:
                cleaned = sanitize_terminal_text(self.vault.redact(str(val)))
                return cleaned[:max_len] if max_len is not None else cleaned

            def _on_tool_event(tool_name: str, outcome: dict[str, Any]) -> None:
                self._clear_active_tool_exec_box()
                self._set_banner_phase("")
                safe_tool = _safe_text(tool_name)
                call_args = active_tool_args_by_name.pop(tool_name, None)
                if call_args is None:
                    q = pending_tool_args_queue.get(tool_name)
                    call_args = q.pop(0) if q else {}
                if outcome.get("status") == "denied_by_user":
                    self._append_tool_notice(
                        f"[tool:{safe_tool} denied] {_safe_text(outcome.get('error', 'Denied by user'))}",
                        tool_name=safe_tool,
                        arguments=call_args,
                        outcome=outcome,
                        status="denied",
                        level="warning",
                    )
                elif "error" in outcome:
                    self._append_tool_notice(
                        f"[tool:{safe_tool} blocked/error] {_safe_text(outcome['error'])}",
                        tool_name=safe_tool,
                        arguments=call_args,
                        outcome=outcome,
                        status="error",
                        level="error",
                    )
                elif tool_name == "shell":
                    exit_code = outcome.get("exit_code", 0)
                    cmd_preview = _safe_text(outcome.get("command", ""), 80)
                    lvl: NoticeLevel = "tool" if exit_code == 0 and not outcome.get("timed_out") else "warning"
                    self._append_tool_notice(
                        f"[tool:shell] exit={exit_code} | {cmd_preview}",
                        tool_name=safe_tool,
                        arguments=call_args,
                        outcome=outcome,
                        status=f"exit={exit_code}",
                        level=lvl,
                    )
                elif tool_name == "fetch":
                    status_code = outcome.get("status_code", 200)
                    conv = _safe_text(outcome.get("converter", "markitdown"))
                    url_preview = _safe_text(outcome.get("url", ""), 80)
                    self._append_tool_notice(
                        f"[tool:fetch] HTTP {status_code} ({conv}) | {url_preview}",
                        tool_name=safe_tool,
                        arguments=call_args,
                        outcome=outcome,
                        status=f"HTTP {status_code}",
                        level="tool",
                    )
                elif tool_name == "markitdown":
                    conv = _safe_text(outcome.get("converter", "markitdown"))
                    src_preview = _safe_text(outcome.get("source", ""), 80)
                    self._append_tool_notice(
                        f"[tool:markitdown] ({conv}) | {src_preview}",
                        tool_name=safe_tool,
                        arguments=call_args,
                        outcome=outcome,
                        status="completed",
                        level="tool",
                    )
                elif tool_name == "stage_mode_file":
                    self._append_tool_notice(
                        f"[staged] {_safe_text(outcome.get('action', 'write'))}: "
                        f"modes/{_safe_text(outcome.get('mode_name'))}/{_safe_text(outcome.get('relative_path'))}",
                        tool_name=safe_tool,
                        arguments=call_args,
                        outcome=outcome,
                        status="staged",
                        level="tool",
                    )
                elif tool_name == "stage_delete_mode_file":
                    self._append_tool_notice(
                        f"[staged delete] modes/{_safe_text(outcome.get('mode_name'))}/{_safe_text(outcome.get('relative_path'))}",
                        tool_name=safe_tool,
                        arguments=call_args,
                        outcome=outcome,
                        status="staged",
                        level="tool",
                    )
                elif outcome.get("mcp_server"):
                    srv_label = _safe_text(outcome.get("mcp_server"))
                    self._append_tool_notice(
                        f"[mcp:{srv_label} -> {safe_tool}] completed.",
                        tool_name=safe_tool,
                        arguments=call_args,
                        outcome=outcome,
                        status="completed",
                        level="tool",
                    )
                else:
                    self._append_tool_notice(
                        f"[tool:{safe_tool}] completed.",
                        tool_name=safe_tool,
                        arguments=call_args,
                        outcome=outcome,
                        status="completed",
                        level="tool",
                    )

            thermal_paused_active = False

            def _on_thermal_status(status: ThermalPauseStatus) -> None:
                nonlocal thermal_paused_active
                hottest = status.hottest_reading
                if status.paused:
                    label = hottest.label if hottest is not None else "CPU/GPU"
                    temp_txt = f"{hottest.temp_c:.1f}°C" if hottest is not None else "hot"
                    self._set_banner_phase(
                        f"Thermal pause: {label} {temp_txt} -> waiting for <= {status.resume_temp_c:.1f}°C"
                    )
                    if not thermal_paused_active:
                        thermal_paused_active = True
                        self._append_notice(
                            f"[thermal] Paused: {sanitize_terminal_text(label)} reached {temp_txt} "
                            f"(>= {status.pause_temp_c:.1f}°C). Waiting until all CPUs/GPUs cool to "
                            f"<= {status.resume_temp_c:.1f}°C.",
                            level="warning",
                        )
                elif thermal_paused_active:
                    thermal_paused_active = False
                    self._set_banner_phase("")
                    if hottest is not None:
                        self._append_notice(
                            f"[thermal] Cooled to {hottest.temp_c:.1f}°C (<= {status.resume_temp_c:.1f}°C) "
                            f"after {status.elapsed_seconds:.1f}s; resuming execution.",
                            level="success",
                        )
                    else:
                        self._append_notice(
                            f"[thermal] Thermal pause cleared after {status.elapsed_seconds:.1f}s; resuming execution.",
                            level="success",
                        )

            turn = await self.mode_manager.run_agent_turn(
                provider=provider,
                tool_timeout_seconds=self.settings.tool_timeout_seconds,
                tool_max_memory_mb=self.settings.tool_max_memory_mb,
                stream=stream_mode,
                approval_policy=lambda: self.settings.approval_policy,
                approval_callback=self._request_tool_approval,
                on_stream_chunk=_on_stream_chunk if stream_mode else None,
                on_round_start=_on_round_start,
                on_round_complete=_on_round_complete,
                on_round_metrics=_on_round_metrics,
                on_tool_start=_on_tool_start,
                on_tool_event=_on_tool_event,
                on_message_appended=self._on_turn_message_appended,
                drain_user_messages=self._drain_mid_loop_user_messages,
                thermal_guard=self.thermal_guard,
                on_thermal_status=_on_thermal_status,
            )
        except asyncio.CancelledError:
            partial_thinking = ""
            partial_content = ""
            elapsed = max(0.01, time.monotonic() - round_started_at)
            if round_thinking_box is not None and round_thinking_box.is_streaming:
                partial_thinking = round_thinking_box.markdown_text
            if round_response_box is not None and round_response_box.is_streaming:
                partial_content = round_response_box.markdown_text
            partial_stats = build_message_stats(
                role="assistant",
                content=partial_content,
                thinking=partial_thinking,
                tool_call_chars=round_stream_tool_chars,
                elapsed_seconds=elapsed,
                context_used=round_base_ctx_tokens + estimate_tokens(partial_content) + 8,
                context_window=self._current_context_window(),
            )
            partial_stats_text = format_message_stats(partial_stats, live=False)
            if round_thinking_box is not None and round_thinking_box.is_streaming:
                round_thinking_box.mark_complete(
                    subtitle=" stopped ",
                    stats="" if partial_content else partial_stats_text,
                )
            if round_response_box is not None and round_response_box.is_streaming:
                round_response_box.mark_complete(
                    subtitle=" stopped ",
                    stats=partial_stats_text,
                )
            if round_tool_box is not None and round_tool_box.phase != "done":
                round_tool_box.mark_complete("✗ Tool call preparation stopped by user.")
            self._clear_active_tool_exec_box()
            if partial_content:
                partial_msg = Message(
                    role="assistant",
                    content=partial_content,
                    thinking=partial_thinking,
                    stats=partial_stats,
                    id=new_message_id(),
                )
                self.mode_manager.conversation.append(partial_msg)
                partial_idx = len(self.mode_manager.conversation) - 1
                if round_response_box is not None:
                    round_response_box.message_id = partial_msg.id
                    round_response_box.message_index = partial_idx
                if round_thinking_box is not None:
                    round_thinking_box.message_id = partial_msg.id
                    round_thinking_box.message_index = partial_idx
                self._persist_message_if_allowed(partial_msg)
            for q_msg in self._drain_mid_loop_user_messages():
                self.mode_manager.conversation.append(q_msg)
                self._persist_message_if_allowed(q_msg)
            if self.is_running:
                try:
                    self._append_notice("[stopped] Generation stopped by user.", level="warning")
                except NoMatches:
                    pass
            return
        except Exception as exc:
            if round_thinking_box is not None and round_thinking_box.is_streaming:
                round_thinking_box.mark_complete(subtitle=" interrupted ")
            if round_response_box is not None and round_response_box.is_streaming:
                round_response_box.mark_complete(subtitle=" interrupted ")
            if round_tool_box is not None and round_tool_box.phase != "done":
                round_tool_box.mark_complete("✗ Tool call preparation interrupted.")
            self._clear_active_tool_exec_box()
            if self.is_running:
                try:
                    self._append_notice(
                        self._format_error_notice(exc, include_provider=True),
                        level="error",
                    )
                except NoMatches:
                    pass
            return
        finally:
            self._clear_active_tool_exec_box()
            self._busy = False
            self._active_turn_task = None
            self._set_thinking_banner(False)
            # Always automatically release unused memory & prune older thinking traces after every turn
            self.memory_manager.touch_activity()
            if self.settings.auto_memory_reclaim_enabled:
                self.memory_manager.auto_reclaim_after_turn(
                    mode_manager=self.mode_manager,
                    messages=self.mode_manager.conversation,
                )
            else:
                self.memory_manager.prune_old_thinking(self.mode_manager.conversation)
            self._refresh_status_bar()

        if (
            self._pending_title_session_id
            and self._pending_title_session_id == self.active_session_id
            and self.mode_manager.active_mode.metadata.name != "customization"
        ):
            title_sid = self._pending_title_session_id
            title_user_text = self._pending_title_user_text
            self._pending_title_session_id = None
            self._pending_title_user_text = ""
            reply_preview = getattr(turn, "final_text", "") or ""
            if self._title_task is not None and not self._title_task.done():
                self._title_task.cancel()
            self._title_task = asyncio.create_task(
                self._generate_and_apply_chat_title(
                    title_sid,
                    title_user_text,
                    reply_preview,
                    provider=provider,
                )
            )
        if turn.usage:
            reasoning_tok = turn.usage.get("reasoning_tokens")
            if reasoning_tok:
                self._append_notice(f"[usage] reasoning_tokens={reasoning_tok:,}", level="info")
        if getattr(turn, "meter_snapshot", None):
            try:
                meter_line = self.mode_manager.get_turn_meter().format_line()
            except Exception:
                meter_line = str(turn.meter_snapshot)
            if meter_line:
                self._append_notice(f"[freehand] {sanitize_terminal_text(meter_line)}", level="info")
        learning_nudge = getattr(turn, "learning_nudge", "")
        if learning_nudge:
            self._append_notice(sanitize_terminal_text(learning_nudge), level="info")
        self._refresh_status_bar()

        if turn.requested_mode_switch:
            target, reason = turn.requested_mode_switch
            self._prompt_mode_switch(target, reason, from_tool_call=True)
        elif turn.should_open_diff_review:
            self.action_open_review()
        elif self._mid_loop_user_messages and not self._busy:
            leftover = self._drain_mid_loop_user_messages()
            if leftover:
                for q_msg in leftover:
                    self.mode_manager.conversation.append(q_msg)
                    self._persist_message_if_allowed(q_msg)
                self._busy = True
                self._sync_action_buttons()
                self._set_thinking_banner(True)
                self._active_turn_task = asyncio.create_task(self._execute_active_turn())

    def _update_pending_mode_switch_tool_result(
        self, *, approved: bool, active_mode: str, target_mode: str
    ) -> bool:
        """Update the trailing `request_mode_switch` tool result in conversation after user decision."""
        for msg in reversed(self.mode_manager.conversation):
            if msg.role == "tool" and msg.tool_name == "request_mode_switch":
                if approved:
                    payload = {
                        "status": "approved",
                        "target_mode": target_mode,
                        "active_mode": active_mode,
                        "message": (
                            f"Mode switch to '{active_mode}' approved and now active. "
                            f"Proceed with your work using '{active_mode}' mode tools."
                        ),
                    }
                else:
                    payload = {
                        "status": "denied_by_user",
                        "target_mode": target_mode,
                        "active_mode": self.mode_manager.active_mode.metadata.name,
                        "message": "User rejected the mode switch request. Continue in the current mode.",
                    }
                msg.content = json.dumps(payload, ensure_ascii=False)
                return True
        return False

    def _prompt_mode_switch(
        self, target_mode: str, reason: str, *, from_tool_call: bool = False
    ) -> None:
        from em_harness.tui.modals import ModeSwitchModal

        will_wipe = target_mode.strip().lower() == "customization"

        async def _after_decision(approved: bool | None) -> None:
            if not approved:
                if from_tool_call:
                    self._update_pending_mode_switch_tool_result(
                        approved=False,
                        active_mode=self.mode_manager.active_mode.metadata.name,
                        target_mode=target_mode,
                    )
                    self._persist_rewritten_conversation()
                self._append_notice(
                    f"[denied] Mode switch to '{sanitize_terminal_text(target_mode)}' rejected.",
                    level="warning",
                )
                return
            try:
                bundle = await self.mode_manager.switch_mode(target_mode, user_approved=True)
                if will_wipe:
                    self.active_session_id = None
                    self._active_chat_title = ""
                    self._pending_title_session_id = None
                    self._pending_title_user_text = ""
                    if self._pending_attachments:
                        self.clear_pending_attachments()
                    self._clear_chat_view()
                    self._append_notice(
                        "[isolated] Conversation history wiped upon entering customization mode.",
                        level="warning",
                    )
                if not will_wipe:
                    self._sync_active_session_state()
                self._append_notice(
                    f"[switched] Active mode is now '{bundle.metadata.name}'.",
                    level="success",
                )
                self._append_loaded_mcp_notices()
                self.memory_manager.unload_unused(
                    mode_manager=self.mode_manager, messages=self.mode_manager.conversation
                )
                self._refresh_status_bar()
                if from_tool_call and not will_wipe and not self._busy:
                    updated = self._update_pending_mode_switch_tool_result(
                        approved=True,
                        active_mode=bundle.metadata.name,
                        target_mode=target_mode,
                    )
                    if updated:
                        self._persist_rewritten_conversation()
                    self._busy = True
                    self._sync_action_buttons()
                    self._set_thinking_banner(
                        True, phase=f"Working in {bundle.metadata.name} mode"
                    )
                    self._active_turn_task = asyncio.create_task(self._execute_active_turn())
            except Exception as exc:
                self._append_notice(self._format_error_notice(exc), level="error")

        self.push_screen(
            ModeSwitchModal(target_mode=target_mode, reason=reason, will_wipe_context=will_wipe),
            callback=_after_decision,
        )

    async def _handle_slash_command(self, cmd_line: str) -> None:
        parts = cmd_line.split()
        cmd = parts[0].lower()

        if cmd == "/help":
            self._append_notice(
                "Commands: /stop | /approval [auto|safe|review] | /stream [on|off|toggle] | "
                "/settings | /thermal [status|on|off|<pause_c> <resume_c> [poll_s]] | /workspace [status|list|use <id>|clone <id>|path|create ubuntu|import <tar> [tag]|export [tar]|host] | /workspace-image [image|host] | /rtl [auto|rtl|ltr|shape on|off] | /manager | /agents | /agent [list|inspect <id>|spawn|stop|broadcast|purge] | /provider [list|use <id> [model]] | "
                "/model [model_id] | /secrets | /modes | /mode <base|agent|documents|explorer|customization|...> | "
                "/codegraph [index|map|find <q>|impact <t>] | /undo [id] | /checkpoints | /rsi [status|archive|novelty <m>|cta] | /todo | /plugins | /hooks | /init | /eval [mode] | /attach [path] | /detach [idx|all] | /attachments | /edit <idx> <new text> | /delete <idx> | "
                "/chats | /new | /rename <title> | /thinking [on|off|show|hide|low|medium|high] | /compact | "
                "/context <tokens> | /review | /history | /rollback <sha> | /unload | /clear | /quit",
                level="info",
            )
        elif cmd == "/stop":
            if self._compacting:
                self.action_stop_compaction()
            elif self._busy:
                self.action_stop_generation()
            else:
                self._append_notice("[stop] No active generation or compaction is running.", level="info")
        elif cmd == "/approval":
            if len(parts) < 2:
                self.action_open_approval_policy()
                return
            raw_policy = parts[1].lower()
            aliases: dict[str, ApprovalPolicy] = {
                "auto": "auto_approve",
                "auto_approve": "auto_approve",
                "auto-approval": "auto_approve",
                "safe": "auto_safe",
                "auto_safe": "auto_safe",
                "auto-safe": "auto_safe",
                "review": "always_review",
                "always": "always_review",
                "always_review": "always_review",
                "always-review": "always_review",
            }
            resolved = aliases.get(raw_policy)
            if resolved is None:
                self._append_notice(
                    "[error] Usage: /approval [auto|safe|review]",
                    level="error",
                )
                return
            self._set_approval_policy(resolved)
        elif cmd == "/stream":
            arg = parts[1].lower() if len(parts) >= 2 else "toggle"
            if arg == "on":
                self.settings.llm.stream_enabled = True
            elif arg == "off":
                self.settings.llm.stream_enabled = False
            elif arg == "toggle":
                self.settings.llm.stream_enabled = not self.settings.llm.stream_enabled
            else:
                self._append_notice("[error] Usage: /stream [on|off|toggle]", level="error")
                return
            self.settings.sync_from_llm()
            save_settings(self.settings, harness_home=self.harness_home)
            self._sync_active_session_state()
            self._append_notice(
                f"[stream] Real-time streaming is now {'on' if self.settings.llm.stream_enabled else 'off'}.",
                level="success" if self.settings.llm.stream_enabled else "info",
            )
            self._refresh_status_bar()
        elif cmd == "/settings":
            self.action_open_settings()
        elif cmd == "/thermal":
            sub = parts[1].lower() if len(parts) > 1 else "status"
            if sub in {"status", "show"}:
                snap = self.thermal_guard.read_snapshot()
                state = "ON" if self.settings.thermal_guard_enabled else "OFF"
                lines = [
                    f"[thermal] Thermal Guard: {state} | pause >= {self.settings.thermal_pause_temp_c:.1f}°C | "
                    f"resume <= {self.settings.thermal_resume_temp_c:.1f}°C | poll every {self.settings.thermal_poll_interval_seconds:.1f}s",
                    f"  Live sensors: {sanitize_terminal_text(snap.format_summary())}",
                ]
                for r in snap.readings[:12]:
                    lines.append(
                        f"  - [{r.kind.upper()}] {sanitize_terminal_text(r.label)}: {r.temp_c:.1f}°C ({r.source})"
                    )
                self._append_notice("\n".join(lines), level="info")
            elif sub in {"on", "enable", "off", "disable"}:
                enable = sub in {"on", "enable"}
                self.settings = self.settings.model_copy(
                    update={"thermal_guard_enabled": enable}
                )
                save_settings(self.settings, harness_home=self.harness_home)
                self._sync_api_pacer()
                delay_note = (
                    "; random API break deactivated"
                    if enable
                    else f"; random API break active ({self.settings.api_delay_min_seconds:.1f}-{self.settings.api_delay_max_seconds:.1f}s)"
                )
                self._append_notice(
                    f"[thermal] Thermal Guard {'ENABLED' if enable else 'DISABLED'} "
                    f"(pause >= {self.settings.thermal_pause_temp_c:.1f}°C, "
                    f"resume <= {self.settings.thermal_resume_temp_c:.1f}°C{delay_note}).",
                    level="success",
                )
            elif len(parts) >= 3:
                try:
                    pause_c = float(parts[1])
                    resume_c = float(parts[2])
                    poll_s = (
                        float(parts[3])
                        if len(parts) >= 4
                        else self.settings.thermal_poll_interval_seconds
                    )
                    if not (20.0 <= pause_c <= 120.0):
                        raise ValueError("Pause threshold must be between 20 and 120 °C.")
                    if not (10.0 <= resume_c <= 115.0):
                        raise ValueError("Resume temperature must be between 10 and 115 °C.")
                    if resume_c >= pause_c:
                        raise ValueError("Resume temperature must be lower than pause threshold (°C).")
                    if not (0.5 <= poll_s <= 60.0):
                        raise ValueError("Poll interval must be between 0.5 and 60 seconds.")
                    self.settings = self.settings.model_copy(
                        update={
                            "thermal_guard_enabled": True,
                            "thermal_pause_temp_c": pause_c,
                            "thermal_resume_temp_c": resume_c,
                            "thermal_poll_interval_seconds": poll_s,
                        }
                    )
                    save_settings(self.settings, harness_home=self.harness_home)
                    self._sync_api_pacer()
                    self._append_notice(
                        f"[thermal] Thermal Guard ENABLED: pause >= {pause_c:.1f}°C, "
                        f"resume <= {resume_c:.1f}°C, poll every {poll_s:.1f}s (random API break deactivated).",
                        level="success",
                    )
                except ValueError as exc:
                    self._append_notice(
                        f"[thermal] Invalid arguments: {sanitize_terminal_text(str(exc))}",
                        level="error",
                    )
            else:
                self._append_notice(
                    "[thermal] Usage: /thermal [status | on | off | <pause_temp_c> <resume_temp_c> [poll_seconds]]",
                    level="error",
                )
        elif cmd == "/workspace":
            raw_ws = cmd_line[len(parts[0]) :].strip()
            if not raw_ws:
                self.action_open_workspace()
                return
            sub = parts[1].lower()
            if sub in {"status", "info", "which"}:
                ws_info = self._workspace_mode_info()
                if ws_info["is_virtual"]:
                    self._append_notice(
                        f"[workspace] Active Mode: VIRTUAL (Docker / OCI Container)\n"
                        f"  Image:          {ws_info['image']}\n"
                        f"  Workspace ID:   {ws_info['workspace_id'] or 'default'}\n"
                        f"  Isolated Path:  {sanitize_terminal_text(ws_info['effective_path'])}\n"
                        f"  Host Fallback:  {sanitize_terminal_text(ws_info['host_path'])}",
                        level="info",
                    )
                else:
                    self._append_notice(
                        f"[workspace] Active Mode: ACTUAL (Host Directory)\n"
                        f"  Host Directory: {sanitize_terminal_text(ws_info['host_path'])}\n"
                        f"  Virtual OCI:    inactive (use Workspace -> Create Empty Ubuntu Workspace or /workspace create ubuntu)",
                        level="info",
                    )
                return
            if sub in {"list", "chats"}:
                items = self._collect_reusable_virtual_workspaces()
                if not items:
                    self._append_notice(
                        "[workspace] No other virtual workspaces found across saved chats or on disk.",
                        level="info",
                    )
                else:
                    lines = ["[workspace] Available virtual workspaces from other chats / disk:"]
                    for item in items:
                        lines.append(f"  - {item['label']}")
                    lines.append("Use `/workspace use <session_or_ws_id>` or `/workspace clone <session_or_ws_id>`.")
                    self._append_notice("\n".join(lines), level="info")
                return
            if sub in {"use", "attach", "clone"}:
                if len(parts) < 3:
                    self._append_notice(
                        f"[error] Usage: /workspace {sub} <session_id_or_workspace_id>",
                        level="error",
                    )
                    return
                target_id = cmd_line.split(None, 2)[2].strip()
                resolved = self._resolve_virtual_workspace_target(target_id)
                if resolved is None:
                    self._append_notice(
                        f"[oci] No virtual workspace found matching '{sanitize_terminal_text(target_id)}'. Run `/workspace list` to inspect available IDs.",
                        level="warning",
                    )
                    return
                self._use_virtual_workspace_from_chat(
                    source_session_id=resolved.get("source_session_id") or None,
                    image_ref=resolved.get("image_ref", ""),
                    workspace_id=resolved.get("workspace_id", ""),
                    clone=(sub == "clone"),
                )
                return
            if sub == "create":
                target_kind = parts[2].lower() if len(parts) >= 3 else "ubuntu"
                if target_kind in {"ubuntu", "empty", "docker"}:
                    self._create_empty_ubuntu_workspace(allow_network=False)
                else:
                    self._attach_virtual_workspace_image(parts[2])
                return
            if sub == "import":
                if len(parts) < 3:
                    self._append_notice(
                        "[error] Usage: /workspace import <path-to-image.tar[.gz]> [image:tag]",
                        level="error",
                    )
                    return
                tar_arg = parts[2]
                name_arg = parts[3] if len(parts) >= 4 else ""
                self._import_workspace_image(tar_arg, image_name=name_arg)
                return
            if sub == "export":
                out_arg = cmd_line.split(None, 2)[2].strip() if len(parts) >= 3 else None
                self._export_virtual_workspace(output_path=out_arg)
                return
            if sub == "host":
                self.mode_manager.set_workspace_image(None)
                self.settings.workspace_backend = "host"
                save_settings(self.settings, harness_home=self.harness_home)
                self._sync_active_session_workspace()
                if len(parts) >= 3:
                    try:
                        from em_harness.security.paths import canonicalize_workspace

                        self._apply_workspace(canonicalize_workspace(cmd_line.split(None, 2)[2].strip()))
                    except Exception as exc:
                        self._append_notice(
                            f"[workspace] Invalid directory: {sanitize_terminal_text(str(exc))}",
                            level="error",
                        )
                else:
                    self._append_notice("[oci] Switched back to host directory workspace.", level="info")
                    self._refresh_status_bar()
                return
            try:
                from em_harness.security.paths import canonicalize_workspace

                self._apply_workspace(canonicalize_workspace(raw_ws))
            except Exception as exc:
                self._append_notice(
                    f"[workspace] Invalid directory: {sanitize_terminal_text(str(exc))}",
                    level="error",
                )
        elif cmd == "/workspace-image":
            raw_img = cmd_line[len(parts[0]) :].strip()
            if not raw_img:
                active_img = getattr(self.mode_manager, "_workspace_image", None) or "host"
                self._append_notice(
                    f"[oci] Active workspace image: {sanitize_terminal_text(active_img)}. "
                    "Usage: /workspace-image ubuntu:24.04 | host | <image:tag>",
                    level="info",
                )
                return
            try:
                runner = self.mode_manager.set_workspace_image(
                    None if raw_img.lower() in {"host", "none"} else raw_img,
                    mount_mode=self.settings.workspace_mount_mode,
                    idle_timeout_seconds=self.settings.sandbox_idle_timeout_seconds,
                    allow_network=False,
                )
                self.settings.workspace_backend = "oci" if runner is not None else "host"
                if runner is not None:
                    self.settings.workspace_image = runner.image_ref
                save_settings(self.settings, harness_home=self.harness_home)
                self._append_notice(
                    f"[oci] Workspace runtime set to: {sanitize_terminal_text(runner.image_ref if runner else 'host directory')}",
                    level="success",
                )
                self._refresh_status_bar()
            except Exception as exc:
                self._append_notice(
                    f"[oci] Failed to set workspace image: {sanitize_terminal_text(str(exc))}",
                    level="error",
                )
        elif cmd == "/eval":
            target_mode = parts[1].strip().lower() if len(parts) >= 2 else self.mode_manager.active_mode.metadata.name
            report = self.mode_manager.get_eval_gate().evaluate_mode(target_mode)
            self._append_notice(
                sanitize_terminal_text(report.summary_text()),
                level="success" if report.passed else "error",
            )
            self.memory_manager.auto_reclaim_after_turn(
                mode_manager=self.mode_manager,
                messages=self.mode_manager.conversation,
            )
        elif cmd == "/rsi":
            active_name = self.mode_manager.active_mode.metadata.name
            lines = [f"[RSI & FreeHand Status] active_mode={active_name}"]
            try:
                meter_line = self.mode_manager.get_turn_meter().format_line()
                lines.append(f"  Meter: {meter_line}")
            except Exception:
                pass
            try:
                mem_info = self.mode_manager.get_curated_memory().usage_info()
                lines.append(f"  Curated Memory: {mem_info}")
            except Exception:
                pass
            try:
                skill_store = self.mode_manager.get_hermes_skills()
                skills = skill_store.list_skills()
                ledger = skill_store._load_ledger()
                skill_names = ", ".join(
                    s.get("name", str(s)) if isinstance(s, dict) else getattr(s, "name", str(s))
                    for s in skills
                ) or "(none)"
                lines.append(
                    f"  Hermes Skills ({len(skills)}): {skill_names} | ledger_entries={len(ledger)}"
                )
            except Exception:
                pass
            self._append_notice(sanitize_terminal_text("\n".join(lines)), level="info")
        elif cmd == "/provider":
            if len(parts) < 2:
                self.action_open_settings()
                return
            sub = parts[1].lower()
            if sub == "list":
                lines = ["Configured AI provider profiles:"]
                for prof in self.settings.providers:
                    active_tag = " [ACTIVE]" if prof.id == self.settings.active_provider_id else ""
                    models_desc = ", ".join(
                        f"{m.model_id} ({m.context_window_tokens:,} ctx)"
                        if m.context_window_tokens
                        else m.model_id
                        for m in prof.models
                    )
                    lines.append(
                        f"  - {prof.id} ({prof.name}) [{prof.provider}]{active_tag}: {models_desc}"
                    )
                self._append_notice("\n".join(lines), level="info")
                return
            if sub == "use" and len(parts) >= 3:
                target_profile = parts[2]
                target_model = parts[3] if len(parts) >= 4 else None
                try:
                    prof = self.settings.set_active_provider(target_profile, model_id=target_model)
                    save_settings(self.settings, harness_home=self.harness_home)
                    self.git_store.commit_all(
                        f"config: switch active provider to {prof.id} ({self.settings.llm.model})"
                    )
                    self._append_notice(
                        f"[provider] Switched to {sanitize_terminal_text(prof.name)} "
                        f"({self.settings.llm.provider}:{self.settings.llm.model}).",
                        level="success",
                    )
                    self._refresh_status_bar()
                    if self._current_context_window() is None:
                        self._prompt_unknown_context_window()
                except KeyError as exc:
                    self._append_notice(self._format_error_notice(exc), level="error")
                return
            self._append_notice(
                "[error] Usage: /provider | /provider list | /provider use <profile_id> [model_id]",
                level="error",
            )
        elif cmd == "/model":
            active_prof = self.settings.get_active_provider()
            if len(parts) < 2:
                models_desc = ", ".join(
                    f"{'*' if m.model_id == active_prof.active_model else ''}{m.model_id}"
                    f"({m.context_window_tokens:,} ctx)"
                    if m.context_window_tokens
                    else f"{'*' if m.model_id == active_prof.active_model else ''}{m.model_id}"
                    for m in active_prof.models
                )
                self._append_notice(
                    f"[model] Active provider '{sanitize_terminal_text(active_prof.name)}' models: {models_desc}",
                    level="info",
                )
                return
            chosen = parts[1]
            try:
                entry = self.settings.set_active_model(chosen)
                save_settings(self.settings, harness_home=self.harness_home)
                self.git_store.commit_all(
                    f"config: switch active model to {entry.model_id} on {active_prof.id}"
                )
                ctx_w = self._current_context_window()
                ctx_txt = f"{ctx_w:,} tokens" if ctx_w is not None else "unknown"
                self._append_notice(
                    f"[model] Switched to '{sanitize_terminal_text(entry.model_id)}' "
                    f"on '{sanitize_terminal_text(active_prof.name)}' (context={ctx_txt}).",
                    level="success",
                )
                self._refresh_status_bar()
                if ctx_w is None:
                    self._prompt_unknown_context_window()
            except KeyError as exc:
                self._append_notice(self._format_error_notice(exc), level="error")
        elif cmd in ("/secrets", "/secret"):
            self.action_open_secrets()
        elif cmd == "/modes":
            self.action_open_modes()
        elif cmd in ("/chats", "/sessions"):
            self.action_open_chats()
        elif cmd == "/new":
            self._start_new_chat()
        elif cmd == "/rename":
            if self.mode_manager.active_mode.metadata.name == "customization":
                self._append_notice(
                    "[isolated] Chat naming is disabled in customization mode.",
                    level="warning",
                )
                return
            raw_title = cmd_line[len(parts[0]) :].strip()
            new_title = clean_generated_title(raw_title, max_len=80)
            if not new_title:
                self._append_notice("[error] Usage: /rename <new chat title>", level="error")
                return
            sid = self._ensure_regular_session()
            if sid:
                self.history_store.update_session_title(sid, new_title)
            self._active_chat_title = new_title
            self._pending_title_session_id = None
            self._append_notice(f"[chat] Renamed chat to '{new_title}'.", level="success")
            self._refresh_status_bar()
        elif cmd == "/thinking":
            arg = parts[1].lower() if len(parts) >= 2 else "toggle"
            if arg == "on":
                self.settings.llm.thinking_enabled = True
            elif arg == "off":
                self.settings.llm.thinking_enabled = False
            elif arg == "show":
                self.settings.llm.show_thinking = True
            elif arg == "hide":
                self.settings.llm.show_thinking = False
            elif arg in ("low", "medium", "high"):
                self.settings.llm.thinking_enabled = True
                self.settings.llm.reasoning_effort = arg  # type: ignore[assignment]
            elif arg == "toggle":
                self.settings.llm.show_thinking = not self.settings.llm.show_thinking
            else:
                self._append_notice(
                    "[error] Usage: /thinking [on|off|show|hide|toggle|low|medium|high]",
                    level="error",
                )
                return
            self.settings.sync_from_llm()
            save_settings(self.settings, harness_home=self.harness_home)
            self._sync_active_session_state()
            self._sync_thinking_box_visibility()
            self._append_notice(
                f"[thinking] enabled={self.settings.llm.thinking_enabled}, "
                f"effort={self.settings.llm.reasoning_effort}, "
                f"budget={self.settings.llm.thinking_budget_tokens}, "
                f"visible={self.settings.llm.show_thinking}",
                level="info",
            )
            self._refresh_status_bar()
        elif cmd in ("/unload", "/memory"):
            self.action_unload_memory()
        elif cmd == "/clear":
            self._clear_chat_view()
        elif cmd == "/quit":
            if self._active_turn_task is not None and not self._active_turn_task.done():
                self._active_turn_task.cancel()
            await self.mode_manager.mcp_manager.shutdown_all()
            self.exit()
        elif cmd == "/attach":
            arg = cmd_line[len(parts[0]) :].strip()
            if not arg:
                self.action_attach_file()
            else:
                att = self.attach_file(arg)
                if att is not None:
                    self._append_notice(
                        f"[attach] Staged {format_attachment_chip_label(att)}.",
                        level="success",
                    )
        elif cmd == "/detach":
            if not self._pending_attachments:
                self._append_notice("[attach] No pending attachments.", level="info")
                return
            arg = parts[1].lower() if len(parts) >= 2 else "all"
            if arg == "all":
                self.clear_pending_attachments()
                self._append_notice("[attach] Cleared all pending attachments.", level="info")
            else:
                try:
                    pos = int(arg) - 1
                    if 0 <= pos < len(self._pending_attachments):
                        removed = self._pending_attachments[pos]
                        self.remove_pending_attachment(removed.id)
                        self._append_notice(
                            f"[attach] Removed '{sanitize_terminal_text(removed.name)}'.",
                            level="info",
                        )
                    else:
                        raise ValueError("index out of range")
                except ValueError:
                    self._append_notice("[error] Usage: /detach [all|<1-based index>]", level="error")
        elif cmd == "/attachments":
            if not self._pending_attachments:
                self._append_notice("[attach] No pending attachments.", level="info")
            else:
                listing = ", ".join(
                    f"#{i + 1} {format_attachment_chip_label(a)}"
                    for i, a in enumerate(self._pending_attachments)
                )
                self._append_notice(f"[attach] Pending: {listing}", level="info")
        elif cmd == "/delete":
            if len(parts) < 2:
                self._append_notice("[error] Usage: /delete <1-based message index>", level="error")
                return
            try:
                idx = int(parts[1]) - 1
            except ValueError:
                self._append_notice("[error] Usage: /delete <1-based message index>", level="error")
                return
            self.delete_message_at_index(idx)
        elif cmd == "/edit":
            if len(parts) < 3:
                self._append_notice(
                    "[error] Usage: /edit <1-based message index> <replacement text>",
                    level="error",
                )
                return
            try:
                idx = int(parts[1]) - 1
            except ValueError:
                self._append_notice(
                    "[error] Usage: /edit <1-based message index> <replacement text>",
                    level="error",
                )
                return
            new_text = cmd_line.split(None, 2)[2]
            self.edit_message_at_index(idx, new_text, truncate_downstream=True)
        elif cmd == "/compact":
            self.action_compact_context()
        elif cmd == "/rtl":
            if len(parts) < 2:
                self._append_notice(
                    f"[rtl] Direction: {self.settings.text_direction} | Shaping: {'on' if self.settings.rtl_shaping_enabled else 'off'}. "
                    "Usage: /rtl [auto|rtl|ltr|shape on|shape off]",
                    level="info",
                )
                return
            sub = parts[1].lower()
            if sub in {"auto", "rtl", "ltr"}:
                self.settings.text_direction = sub  # type: ignore[assignment]
            elif sub == "shape" and len(parts) >= 3 and parts[2].lower() in {"on", "off"}:
                self.settings.rtl_shaping_enabled = parts[2].lower() == "on"
            else:
                self._append_notice("[error] Usage: /rtl [auto|rtl|ltr|shape on|shape off]", level="error")
                return
            save_settings(self.settings, harness_home=self.harness_home)
            self._sync_rtl_boxes()
            self._append_notice(
                f"[rtl] Updated TUI text direction={self.settings.text_direction}, "
                f"shaping={'on' if self.settings.rtl_shaping_enabled else 'off'}.",
                level="success",
            )
        elif cmd in {"/manager", "/agents", "/team"}:
            if cmd == "/manager" and len(parts) >= 2 and parts[1].lower() == "mode":
                self._prompt_mode_switch("manager", "User switched to Boss / Manager mode")
            else:
                self.action_open_team_manager()
        elif cmd == "/agent":
            orch = self.mode_manager.get_team_orchestrator()
            if len(parts) < 2:
                self.action_open_team_manager()
                return
            sub = parts[1].lower()
            if sub == "list":
                agents = orch.list_agents()
                if not agents:
                    self._append_notice("[team] No worker agents on this workspace yet.", level="info")
                else:
                    ws_info = self._workspace_mode_info()
                    ws_tag = f"VIRTUAL ({ws_info['image']})" if ws_info["is_virtual"] else f"ACTUAL ({ws_info['short_target']})"
                    lines = [f"Managed Agents on {ws_tag} workspace ({len(agents)}):"]
                    for a in agents:
                        now_part = f" | now={a.current_action}" if a.current_action else ""
                        lines.append(
                            f"  - {a.agent_id} | {a.name} ({a.role}) [{a.status}] "
                            f"mode={a.mode} rounds={a.rounds_used} tools={a.tool_calls_count} "
                            f"files={len(a.touched_files)}{now_part}"
                        )
                    lines.append("Tip: run '/agent inspect <agent_id|name>' or open Team to inspect full logs and output.")
                    self._append_notice("\n".join(lines), level="info")
            elif sub in {"inspect", "log", "logs", "show"}:
                if len(parts) < 3:
                    self._append_notice(
                        "[error] Usage: /agent inspect <agent_id|name>",
                        level="error",
                    )
                    return
                target = cmd_line.split(None, 2)[2].strip()
                rec = orch.get_agent(target)
                if rec is None:
                    self._append_notice(
                        f"[team] Unknown agent '{sanitize_terminal_text(target)}'. Run '/agent list' to see IDs.",
                        level="error",
                    )
                    return
                trace_events = orch.read_agent_trace(rec.agent_id, limit=60)
                self._append_notice(
                    self._format_team_agent_inspection(rec, trace_events),
                    level="success" if rec.status == "completed" else ("error" if rec.status == "error" else "info"),
                )
            elif sub == "spawn":
                rest = cmd_line.split(None, 2)[2] if len(parts) >= 3 else ""
                segs = [s.strip() for s in rest.split("|")]
                if len(segs) < 2:
                    self._append_notice(
                        "[error] Usage: /agent spawn <name> | <role> | <task> (or <name> | <task>)",
                        level="error",
                    )
                    return
                name_s = segs[0]
                role_s = segs[1] if len(segs) >= 3 else "Workspace Worker"
                task_s = segs[2] if len(segs) >= 3 else segs[1]
                try:
                    provider = self._create_llm_provider()
                except Exception:
                    provider = None
                try:
                    rec = await orch.spawn_agent(
                        name=name_s,
                        role=role_s,
                        task=task_s,
                        provider=provider,
                        approval_policy=lambda: self.settings.approval_policy,
                        approval_callback=self._request_tool_approval,
                        wait=False,
                    )
                    self._append_notice(
                        f"[team] Spawned '{sanitize_terminal_text(rec.name)}' ({rec.agent_id}) on shared workspace.",
                        level="success",
                    )
                    self._refresh_status_bar()
                except Exception as exc:
                    self._append_notice(f"[team] Failed to spawn agent: {sanitize_terminal_text(str(exc))}", level="error")
            elif sub == "stop":
                target = parts[2] if len(parts) >= 3 else "all"
                if target.lower() == "all":
                    cnt = orch.stop_all()
                    self._append_notice(f"[team] Stopped {cnt} running agent(s).", level="warning")
                else:
                    ok = orch.stop_agent(target)
                    self._append_notice(
                        f"[team] {'Stopped' if ok else 'Could not stop'} agent '{sanitize_terminal_text(target)}'.",
                        level="warning" if ok else "info",
                    )
                self._refresh_status_bar()
            elif sub == "purge":
                cnt = orch.purge_finished()
                rep = self.memory_manager.unload_unused(
                    mode_manager=self.mode_manager, messages=self.mode_manager.conversation
                )
                self._append_notice(
                    f"[team] Purged {cnt} finished agent(s) (RAM {rep.rss_mb:.1f}MB).",
                    level="success",
                )
                self._refresh_status_bar()
            elif sub == "broadcast" and len(parts) >= 3:
                msg = cmd_line.split(None, 2)[2].strip()
                ids = orch.broadcast_directive(msg)
                self._append_notice(f"[team] Broadcast directive to {len(ids)} agent(s).", level="info")
            else:
                self._append_notice(
                    "[error] Usage: /agent [list | inspect <id|name> | spawn <name> | <role> | <task> | stop <id|all> | broadcast <msg> | purge]",
                    level="error",
                )
        elif cmd == "/context":
            if len(parts) < 2:
                self._prompt_unknown_context_window()
                return
            try:
                tokens = int(parts[1].replace(",", "").replace("_", ""))
                if tokens < 1024:
                    raise ValueError("too small")
                self.settings.model_context_windows[self.settings.llm.model] = tokens
                active_prof = self.settings.get_active_provider()
                existing_entry = active_prof.get_model_entry(self.settings.llm.model)
                active_prof.upsert_model(
                    self.settings.llm.model,
                    context_window_tokens=tokens,
                    max_tokens=existing_entry.max_tokens if existing_entry else None,
                    activate=True,
                )
                self.settings.sync_active_llm()
                save_settings(self.settings, harness_home=self.harness_home)
                self._append_notice(
                    f"[context] Set context window for '{self.settings.llm.model}' to {tokens:,} tokens.",
                    level="success",
                )
                self._refresh_status_bar()
            except ValueError:
                self._append_notice("[error] Usage: /context <integer >= 1024>", level="error")
        elif cmd == "/mode":
            if len(parts) < 2:
                self.action_open_modes()
            else:
                self._prompt_mode_switch(parts[1], "User requested mode switch")
        elif cmd == "/review":
            self.action_open_review()
        elif cmd == "/history":
            self.action_open_git_history()
        elif cmd == "/rollback":
            if len(parts) < 2:
                self.action_open_git_history()
            else:
                try:
                    self._apply_git_rollback(parts[1])
                except Exception as exc:
                    self._append_notice(
                        self._format_error_notice(exc),
                        level="error",
                    )
        elif cmd == "/codegraph":
            sub = parts[1].lower() if len(parts) >= 2 else "index"
            cg = self.mode_manager._get_codegraph_toolkit()
            if sub == "index":
                res = cg.execute("codegraph_index", {"force_rebuild": "--force" in parts})
                if res.get("error"):
                    self._append_notice(f"[codegraph] {res['error']}", level="error")
                else:
                    self._append_notice(
                        f"[codegraph] Indexed {res['files_indexed']} file(s), {res['symbols_indexed']} symbol(s), "
                        f"{res['edges']} edge(s) across {res['languages']} (cycles={len(res['circular_imports'])}).",
                        level="success",
                    )
            elif sub == "map":
                res = cg.execute("codegraph_repo_map", {"max_files": 15, "max_symbols_per_file": 8})
                self._append_notice(f"[codegraph map]\n{res.get('repo_map', '')}", level="info")
            elif sub == "find" and len(parts) >= 3:
                q = cmd_line.split(None, 2)[2].strip()
                res = cg.execute("codegraph_find_symbol", {"query": q, "limit": 10})
                lines = [f"[codegraph] Found {res.get('match_count', 0)} match(es) for '{q}':"]
                for m in res.get("matches", []):
                    lines.append(f"  - [{m['kind']}] {m['qualname']} ({m['file']}:L{m['start_line']})")
                self._append_notice("\n".join(lines), level="info")
            elif sub == "impact" and len(parts) >= 3:
                tgt = cmd_line.split(None, 2)[2].strip()
                res = cg.execute("codegraph_impact_analysis", {"target": tgt})
                if not res.get("found"):
                    self._append_notice(f"[codegraph] {res.get('error', 'Target not found.')}", level="warning")
                else:
                    self._append_notice(
                        f"[codegraph impact] target={tgt} -> {res['impacted_file_count']} file(s), "
                        f"{res['impacted_symbol_count']} symbol(s), tests={res['impacted_tests'][:8]}",
                        level="info",
                    )
            else:
                self._append_notice(
                    "[error] Usage: /codegraph [index [--force] | map | find <query> | impact <symbol_or_file>]",
                    level="error",
                )
        elif cmd == "/undo":
            cp_id = parts[1].strip() if len(parts) >= 2 else None
            try:
                res = self.mode_manager.get_checkpoint_manager().undo(cp_id)
                self._append_notice(
                    f"[undo] Reverted {', '.join(res['reverted_checkpoints'])}: "
                    f"restored={len(res['restored_files'])}, removed={len(res['removed_files'])}.",
                    level="success",
                )
            except Exception as exc:
                self._append_notice(f"[undo] {sanitize_terminal_text(str(exc))}", level="warning")
        elif cmd == "/checkpoints":
            cps = self.mode_manager.get_checkpoint_manager().list_checkpoints()
            if not cps:
                self._append_notice("[checkpoints] No workspace checkpoints recorded yet.", level="info")
            else:
                lines = ["[checkpoints] Workspace snapshot checkpoints (newest first):"]
                for cp in cps[:15]:
                    lines.append(f"  - {cp['id']} ({cp['label']}): {cp['file_count']} file(s) [{', '.join(cp['files'][:5])}]")
                self._append_notice("\n".join(lines), level="info")
        elif cmd == "/rsi":
            sub = parts[1].lower() if len(parts) >= 2 else "status"
            archive = self.mode_manager.get_rsi_archive()
            if sub in {"status", "archive"}:
                mode_arg = parts[2].strip().lower() if len(parts) >= 3 else None
                self._append_notice(archive.summary_markdown(mode_name=mode_arg, limit=12), level="info")
            elif sub == "novelty":
                mode_arg = parts[2].strip().lower() if len(parts) >= 3 else self.mode_manager.active_mode.metadata.name
                nov = archive.compute_module_novelty(mode_arg)
                budget = archive.build_annealed_budget(mode_arg)
                self._append_notice(
                    f"[rsi novelty:{mode_arg}] cycle={budget.cycle_index} "
                    f"(budget: {budget.max_files} file(s), {budget.max_changed_lines} lines) | "
                    f"recommended={nov['recommended_exploration_targets']}",
                    level="info",
                )
            elif sub == "cta":
                digest = self.mode_manager.get_cta_distiller().distill()
                self._append_notice(digest.rendered_markdown[:2400], level="info")
            else:
                self._append_notice(
                    "[error] Usage: /rsi [status|archive [mode]|novelty [mode]|cta]",
                    level="error",
                )
        elif cmd == "/todo":
            snap = self.mode_manager._get_todo_toolkit().execute("todo_read", {})
            if snap["total"] == 0:
                self._append_notice("[todo] No session tasks recorded yet.", level="info")
            else:
                lines = [
                    f"[todo] Tasks ({snap['counts']['completed']}/{snap['total']} completed, "
                    f"{snap['counts']['in_progress']} in progress):"
                ]
                for t in snap["todos"]:
                    lines.append(f"  [{t['status']}] ({t['priority']}) {t['id']}: {t['content']}")
                self._append_notice("\n".join(lines), level="info")
        elif cmd == "/plugins":
            plugins = self.mode_manager.get_plugin_registry().discover()
            if not plugins:
                self._append_notice(
                    "[plugins] No plugins installed (add ~/.em-harness/plugins/<name>/plugin.json or .em-harness/plugins/<name>/plugin.json).",
                    level="info",
                )
            else:
                lines = [f"[plugins] Discovered {len(plugins)} plugin(s):"]
                for plg in plugins:
                    s = plg.summary()
                    lines.append(
                        f"  - {s['name']} v{s['version']} [{s['source']}] "
                        f"skills={s['skill_count']} hooks={s['hook_count']} cmds={s['command_count']}"
                    )
                self._append_notice("\n".join(lines), level="info")
        elif cmd == "/hooks":
            hooks = self.mode_manager.get_hook_manager().load_hooks()
            if not hooks:
                self._append_notice(
                    "[hooks] No lifecycle hooks configured (add ~/.em-harness/hooks.json or .em-harness/hooks.json).",
                    level="info",
                )
            else:
                lines = [f"[hooks] Active lifecycle hooks ({len(hooks)}):"]
                for h in hooks:
                    lines.append(
                        f"  - {h.event} [{h.source}] matcher={h.matcher or '*'} cmd={' '.join(h.command)}"
                    )
                self._append_notice("\n".join(lines), level="info")
        elif cmd == "/init":
            ws = self.mode_manager.effective_workspace()
            agents_md = ws / "AGENTS.md"
            if agents_md.exists():
                self._append_notice(f"[init] AGENTS.md already exists at {sanitize_terminal_text(str(agents_md))}.", level="info")
            else:
                cg = self.mode_manager._get_codegraph_toolkit()
                idx = cg.execute("codegraph_index", {})
                langs = ", ".join(idx.get("languages", {}).keys()) or "general"
                scaffold = (
                    "# AGENTS.md\n\n"
                    "## Repository Overview\n"
                    f"- Detected languages: {langs}\n"
                    f"- Indexed source files: {idx.get('files_indexed', 0)}\n\n"
                    "## Engineering Rules\n"
                    "- Inspect symbols and blast radius with `codegraph_repo_map` and `codegraph_impact_analysis` before major refactors.\n"
                    "- Run the project's test suite and linter before finishing any task.\n"
                )
                agents_md.write_text(scaffold, encoding="utf-8")
                self._append_notice(f"[init] Created starter AGENTS.md at {sanitize_terminal_text(str(agents_md))}.", level="success")
        else:
            macro = self.mode_manager.get_plugin_registry().resolve_command_macro(cmd)
            if macro is not None:
                extra_arg = cmd_line[len(parts[0]) :].strip()
                expanded = f"{macro}\n\n{extra_arg}".strip() if extra_arg else macro
                self._append_notice(f"[plugin macro {cmd}] Expanded plugin command.", level="info")
                self._start_agent_prompt(expanded)
            else:
                self._append_notice(
                    f"Unknown command: {sanitize_terminal_text(cmd_line)}. Type /help.",
                    level="error",
                )
