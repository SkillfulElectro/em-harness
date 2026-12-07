"""Main cross-platform Textual TUI for EM Harness (Markdown boxes, streaming, Stop, Approval, lean RAM)."""

from __future__ import annotations

import asyncio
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
from em_harness.llm.base import Message, StreamChunk, ToolCall, format_api_error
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
    ChatScroll,
    CompactionActivityBox,
    NoticeLevel,
    PromptTextArea,
    SPINNER_FRAMES,
    SystemNoticeBox,
    ThinkingMessageBox,
    ToolActivityBox,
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
        Binding("ctrl+u", "unload_memory", "Unload RAM"),
    ]

    CSS = """
    Screen {
        background: #090e1a;
        color: #e2e8f0;
    }
    #status-bar {
        height: 1;
        background: #0f172a;
        color: #f8fafc;
        padding: 0 2;
        text-style: bold;
    }
    #action-bar {
        height: 4;
        background: #0c1424;
        border-bottom: solid #1e293b;
        padding: 0 1;
        align-vertical: middle;
    }
    #model-context-bar {
        height: auto;
        min-height: 2;
        background: #131d33;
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
        min-width: 8;
    }
    #thinking-banner {
        height: auto;
        background: #172554;
        color: #93c5fd;
        padding: 0 2;
        border-bottom: solid #1d4ed8;
        display: none;
    }
    #thinking-banner.visible {
        display: block;
    }
    #chat-scroll {
        height: 1fr;
        padding: 1 2;
        background: #090e1a;
    }
    #composer-bar {
        dock: bottom;
        height: auto;
        background: #0c1424;
        border-top: solid #1e293b;
        padding: 1 1 0 1;
        margin: 0 0 1 0;
        align-vertical: bottom;
    }
    #prompt-input {
        width: 1fr;
        height: 3;
        min-height: 3;
        max-height: 12;
        border: round #334155;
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
    MarkdownMessageBox .msg-copy-btn,
    SystemNoticeBox .notice-copy-btn,
    ToolActivityBox .activity-copy-btn {
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 10;
        padding: 0 1;
        margin-left: 1;
        border: none;
        border-top: none;
        border-bottom: none;
        border-left: none;
        border-right: none;
        background: #1e293b;
        color: #e2e8f0;
        text-style: none;
    }
    CompactActionButton:hover,
    MarkdownMessageBox .msg-select-btn:hover,
    MarkdownMessageBox .msg-copy-btn:hover,
    SystemNoticeBox .notice-copy-btn:hover,
    ToolActivityBox .activity-copy-btn:hover {
        background: #334155;
        color: #f8fafc;
        border: none;
        border-top: none;
        border-bottom: none;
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
    ) -> None:
        super().__init__()
        self.workspace = workspace.resolve()
        self.harness_home = get_harness_home(harness_home)
        self.settings = load_settings(self.harness_home)
        self.vault = SecretVault()
        self.git_store = DulwichConfigStore(self.harness_home)
        self.history_store = ChatHistoryStore(self.harness_home)
        self.memory_manager = MemoryManager(
            keep_recent_thinking_turns=self.settings.max_in_memory_thinking_turns
        )
        self.mode_manager = ModeManager(
            harness_home=self.harness_home,
            workspace=self.workspace,
            vault=self.vault,
            git_store=self.git_store,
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
        self._active_turn_task: asyncio.Task[None] | None = None
        self._title_task: asyncio.Task[None] | None = None
        self._pending_approval_future: asyncio.Future[bool] | None = None
        self._pending_approval_call: ToolCall | None = None
        self._pending_approval_modal: Any | None = None
        self._thinking_started_at: float | None = None
        self._thinking_timer: Any | None = None
        self._banner_phase: str = ""
        self._banner_frame_idx: int = 0
        self._active_tool_exec_box: ToolActivityBox | None = None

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

    def _max_chat_widgets(self) -> int:
        # Derive a bounded widget ceiling from max_scrollback_lines to preserve lean RAM
        return max(40, self.settings.max_scrollback_lines // 4)

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self._format_status_bar(), id="status-bar", markup=False)
            with Horizontal(id="action-bar"):
                yield Button("F2 Settings", id="btn-settings")
                yield Button("F3 Secrets", id="btn-secrets")
                yield Button("F4 Modes", id="btn-modes")
                yield Button("F5 Chats", id="btn-chats")
                yield Button("F6 Review", id="btn-review")
                yield Button(
                    self._stream_button_label(),
                    id="btn-stream",
                    variant="success" if self.settings.llm.stream_enabled else "default",
                )
                yield Button(
                    self._approval_button_label(),
                    id="btn-approval",
                    variant=self._approval_button_variant(),  # type: ignore[arg-type]
                )
                yield Button("Think", id="btn-thinking")
                yield Button("Git", id="btn-git")
                yield Button("Unload", id="btn-unload")
            yield Static(self._format_model_context_bar(), id="model-context-bar", markup=False)
            yield Static("", id="thinking-banner")
            yield ChatScroll(id="chat-scroll")
            with Horizontal(id="composer-bar"):
                yield PromptTextArea(
                    placeholder=(
                        "Message or paste code (Enter send, Shift+Enter / Ctrl+J newline) or /help"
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
        self._append_chat_widget(SystemNoticeBox(message, level=level), force_scroll=False)

    def _append_user_box(self, text: str, *, stats: str = "") -> UserMessageBox:
        box = UserMessageBox(text, stats=stats)
        self._append_chat_widget(box, force_scroll=True)
        return box

    def _append_thinking_box(
        self,
        text: str = "",
        *,
        streaming: bool = False,
        subtitle: str = " reasoning ",
        stats: str = "",
    ) -> ThinkingMessageBox:
        box = ThinkingMessageBox(text, streaming=streaming, subtitle=subtitle, stats=stats)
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
    ) -> AssistantResponseBox:
        mode_name = self.mode_manager.active_mode.metadata.name
        box = AssistantResponseBox(
            text,
            mode_name=mode_name,
            streaming=streaming,
            subtitle=subtitle,
            stats=stats,
        )
        self._append_chat_widget(box, force_scroll=False)
        return box

    def _clear_chat_view(self) -> None:
        chat = self._chat_scroll()
        chat.remove_children()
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

        stop_btn = self.query_one("#btn-stop", Button)
        has_input = False
        try:
            has_input = bool(self.query_one("#prompt-input", PromptTextArea).value.strip())
        except NoMatches:
            has_input = False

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
            compact_btn.disabled = self._busy or self._compacting
            if self._compacting:
                compact_btn.label = "Compacting..."
                compact_btn.variant = "warning"
            else:
                compact_btn.label = "Compact"
                compact_btn.variant = "default"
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
            meta = self.history_store.create_session(
                mode=self.mode_manager.active_mode.metadata.name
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

    def on_mount(self) -> None:
        self._refresh_status_bar()
        if self.active_session_id:
            self._load_chat_session(self.active_session_id)
        if self.mode_manager._enabled_mcp_servers(self.mode_manager.active_mode):
            self._mcp_startup_task = asyncio.create_task(self._startup_active_mode_mcp())
        if self._current_context_window() is None:
            self._prompt_unknown_context_window()
        self._sync_action_buttons()
        self.query_one("#prompt-input", PromptTextArea).focus()

    async def on_unmount(self) -> None:
        if self._active_turn_task is not None and not self._active_turn_task.done():
            self._active_turn_task.cancel()
        if self._mcp_startup_task is not None and not self._mcp_startup_task.done():
            self._mcp_startup_task.cancel()
        if self._title_task is not None and not self._title_task.done():
            self._title_task.cancel()
        try:
            await self.mode_manager.mcp_manager.shutdown_all()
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

    def _format_model_context_bar(self, *, extra_output_tokens: int = 0) -> str:
        """Format the chat header directly below the options buttons (provider/model/mode + tokens/context % filled)."""
        used, window, is_estimated = self._current_chat_context(
            extra_output_tokens=extra_output_tokens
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
        return (
            f"{provider_name}: {model_id} [{self.settings.llm.provider}] · Mode: {mode_name} "
            f"· Stream: {stream_label} · Approval: {approval_short}\n"
            f"Context Window Used: {usage_str}  [{meter}]{chat_part}"
        )

    def _refresh_context_bar(self, *, extra_output_tokens: int = 0) -> None:
        if not self.is_running:
            return
        try:
            bar = self.query_one("#model-context-bar", Static)
            used, window, _ = self._current_chat_context(extra_output_tokens=extra_output_tokens)
            bar.update(self._format_model_context_bar(extra_output_tokens=extra_output_tokens))
            bar.remove_class("ctx-warn", "ctx-critical")
            if window is not None and window > 0:
                ratio = used / window
                if ratio >= 0.90:
                    bar.add_class("ctx-critical")
                elif ratio >= 0.70:
                    bar.add_class("ctx-warn")
            self.query_one("#status-bar", Static).update(self._format_status_bar())
        except NoMatches:
            pass

    def _format_status_bar(self) -> str:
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
        used, window, is_est = self._current_chat_context()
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
        return (
            f"EM Harness v{__version__} | MODE: {mode} | CTX: {ctx_short} | APPROVAL: {approval_short} | "
            f"STREAM: {stream_state} | THINK: {think_state} | {mcp_label} | {rss_label} | {provider}"
        )

    def _refresh_status_bar(self) -> None:
        if not self.is_running:
            return
        try:
            self.query_one("#status-bar", Static).update(self._format_status_bar())
            self._refresh_context_bar()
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
        elif bid == "btn-secrets":
            self.action_open_secrets()
        elif bid == "btn-modes":
            self.action_open_modes()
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
            self.action_compact_context()
        elif bid == "btn-thinking":
            self.action_toggle_thinking()
        elif bid == "btn-git":
            self.action_open_git_history()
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
        self._refresh_status_bar()
        self._apply_live_approval_policy_change()

    def action_compact_context(self) -> None:
        """Trigger manual conversation compaction from the Compact button."""
        if self._busy:
            self._append_notice(
                "[compact] Wait for active generation to finish or click Stop before compacting.",
                level="warning",
            )
            return
        if self._compacting:
            return
        self._compacting = True
        asyncio.create_task(self._run_manual_compaction_task())

    async def _run_manual_compaction_task(self) -> None:
        self._compacting = True
        self._sync_action_buttons()
        self._set_thinking_banner(True, phase="Compacting conversation")
        try:
            await self._run_compaction(auto=False)
        except Exception:
            pass
        finally:
            self._compacting = False
            self._set_thinking_banner(False)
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
                f"| workspace={self.workspace}",
                level="success",
            )
            self._sync_thinking_box_visibility()
            self._refresh_status_bar()
            self._apply_live_approval_policy_change()
            if self._current_context_window() is None:
                self._prompt_unknown_context_window()

        self.push_screen(SettingsModal(self.settings, self.workspace, vault=self.vault), callback=_after_save)

    def action_open_secrets(self) -> None:
        from em_harness.tui.modals import SecretsModal

        self.push_screen(SecretsModal(self.vault))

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
                asyncio.create_task(self._sync_after_mode_changes(result))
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
        self.mode_manager.conversation = msgs
        self._clear_chat_view()
        self._append_notice(
            f"[history] Loaded chat session '{session_id}' ({len(msgs)} message(s)).",
            level="info",
        )
        sys_prompt = self.mode_manager.compose_system_prompt()
        ctx_window = self._current_context_window()
        running_msgs: list[Message] = []
        for msg in msgs:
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
                self._append_user_box(msg.content, stats=stats_line)
            elif msg.role == "assistant":
                if msg.thinking and not msg.content:
                    self._append_thinking_box(msg.thinking, streaming=False, stats=stats_line)
                elif msg.thinking:
                    self._append_thinking_box(msg.thinking, streaming=False)
                if msg.content:
                    self._append_assistant_box(msg.content, streaming=False, stats=stats_line)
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
        self._clear_chat_view()
        report = self.memory_manager.unload_unused(
            mode_manager=self.mode_manager, messages=self.mode_manager.conversation
        )
        self._append_notice(
            f"[new chat] Started a fresh conversation (unloaded memory; RAM {report.rss_mb:.1f}MB).",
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
            self.memory_manager.keep_recent_thinking_turns = self.settings.keep_recent_thinking_turns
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
            if not auto:
                activity_box.mark_noop("[compact] No conversation messages to compact yet.")
            elif activity_box.is_mounted:
                try:
                    await activity_box.remove()
                except Exception:
                    pass
            return

        activity_box.set_phase("applying", "Rewriting session history & unloading unused RAM...")
        self.mode_manager.conversation = new_messages
        if self.active_session_id and self.mode_manager.active_mode.metadata.name != "customization":
            self.history_store.rewrite_session(
                self.active_session_id,
                new_messages,
                mode=self.mode_manager.active_mode.metadata.name,
            )
        self.memory_manager.unload_unused(
            mode_manager=self.mode_manager, messages=self.mode_manager.conversation
        )
        kind = "auto-compacted" if auto else "compacted"
        saved = max(0, result.tokens_before - result.tokens_after)
        saved_pct = (
            int(round((saved / result.tokens_before) * 100))
            if result.tokens_before > 0 and saved > 0
            else 0
        )
        saved_part = f"-{saved_pct}% saved, " if saved_pct > 0 else ""
        activity_box.mark_complete(
            f"[{kind}] Summarized {result.messages_compacted} earlier turn(s) "
            f"({result.tokens_before:,} -> {result.tokens_after:,} tokens, "
            f"{saved_part}kept {result.messages_preserved} recent turn(s))."
        )
        self._refresh_status_bar()

    def _create_llm_provider(self) -> Any:
        return create_provider(self.settings.llm, self.vault)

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
        if not text:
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
        if self._busy:
            self._append_notice(
                "[busy] Model is still generating. Press Esc or click Stop to cancel first.",
                level="warning",
            )
            return False

        if self._current_context_window() is None:
            self._append_notice(
                f"[context] Please specify the context window size for "
                f"'{sanitize_terminal_text(self.settings.llm.model)}' before sending.",
                level="warning",
            )
            self._prompt_unknown_context_window()
            return False

        safe_user_text = sanitize_terminal_text(text)
        user_msg = Message(role="user", content=safe_user_text)
        self.mode_manager.conversation.append(user_msg)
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
        self._append_user_box(safe_user_text, stats=format_message_stats(user_stats))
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

                self._refresh_context_bar()
                self._chat_scroll().schedule_follow_scroll()

            def _on_tool_start(call: ToolCall) -> None:
                self._clear_active_tool_exec_box()
                self._set_banner_phase(f"Running tool: {call.name}")
                box = ToolActivityBox(phase="running", tool_name=call.name)
                self._active_tool_exec_box = box
                self._append_chat_widget(box, force_scroll=False)

            def _safe_text(val: Any, max_len: int | None = None) -> str:
                cleaned = sanitize_terminal_text(self.vault.redact(str(val)))
                return cleaned[:max_len] if max_len is not None else cleaned

            def _on_tool_event(tool_name: str, outcome: dict[str, Any]) -> None:
                self._clear_active_tool_exec_box()
                self._set_banner_phase("")
                safe_tool = _safe_text(tool_name)
                if outcome.get("status") == "denied_by_user":
                    self._append_notice(
                        f"[tool:{safe_tool} denied] {_safe_text(outcome.get('error', 'Denied by user'))}",
                        level="warning",
                    )
                elif "error" in outcome:
                    self._append_notice(
                        f"[tool:{safe_tool} blocked/error] {_safe_text(outcome['error'])}",
                        level="error",
                    )
                elif tool_name == "shell":
                    exit_code = outcome.get("exit_code", 0)
                    cmd_preview = _safe_text(outcome.get("command", ""), 80)
                    lvl: NoticeLevel = "tool" if exit_code == 0 and not outcome.get("timed_out") else "warning"
                    self._append_notice(
                        f"[tool:shell] exit={exit_code} | {cmd_preview}",
                        level=lvl,
                    )
                elif tool_name == "fetch":
                    status_code = outcome.get("status_code", 200)
                    conv = _safe_text(outcome.get("converter", "markitdown"))
                    url_preview = _safe_text(outcome.get("url", ""), 80)
                    self._append_notice(
                        f"[tool:fetch] HTTP {status_code} ({conv}) | {url_preview}",
                        level="tool",
                    )
                elif tool_name == "markitdown":
                    conv = _safe_text(outcome.get("converter", "markitdown"))
                    src_preview = _safe_text(outcome.get("source", ""), 80)
                    self._append_notice(
                        f"[tool:markitdown] ({conv}) | {src_preview}",
                        level="tool",
                    )
                elif tool_name == "stage_mode_file":
                    self._append_notice(
                        f"[staged] {_safe_text(outcome.get('action', 'write'))}: "
                        f"modes/{_safe_text(outcome.get('mode_name'))}/{_safe_text(outcome.get('relative_path'))}",
                        level="tool",
                    )
                elif tool_name == "stage_delete_mode_file":
                    self._append_notice(
                        f"[staged delete] modes/{_safe_text(outcome.get('mode_name'))}/{_safe_text(outcome.get('relative_path'))}",
                        level="tool",
                    )
                elif outcome.get("mcp_server"):
                    srv_label = _safe_text(outcome.get("mcp_server"))
                    self._append_notice(
                        f"[mcp:{srv_label} -> {safe_tool}] completed.",
                        level="tool",
                    )
                else:
                    self._append_notice(f"[tool:{safe_tool}] completed.", level="tool")

            turn = await self.mode_manager.run_agent_turn(
                provider=provider,
                tool_timeout_seconds=self.settings.tool_timeout_seconds,
                tool_max_memory_mb=self.settings.tool_max_memory_mb,
                shell_timeout_seconds=self.settings.shell_timeout_seconds,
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
                )
                self.mode_manager.conversation.append(partial_msg)
                self._persist_message_if_allowed(partial_msg)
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
            # Prune verbose thinking traces from older turns in RAM (still saved on disk)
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
        self._refresh_status_bar()

        if turn.requested_mode_switch:
            target, reason = turn.requested_mode_switch
            self._prompt_mode_switch(target, reason)
        elif turn.should_open_diff_review:
            self.action_open_review()

    def _prompt_mode_switch(self, target_mode: str, reason: str) -> None:
        from em_harness.tui.modals import ModeSwitchModal

        will_wipe = target_mode.strip().lower() == "customization"

        async def _after_decision(approved: bool | None) -> None:
            if not approved:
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
                    self._clear_chat_view()
                    self._append_notice(
                        "[isolated] Conversation history wiped upon entering customization mode.",
                        level="warning",
                    )
                self._append_notice(
                    f"[switched] Active mode is now '{bundle.metadata.name}'.",
                    level="success",
                )
                self._append_loaded_mcp_notices()
                self.memory_manager.unload_unused(
                    mode_manager=self.mode_manager, messages=self.mode_manager.conversation
                )
                self._refresh_status_bar()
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
                "/settings | /provider [list|use <id> [model]] | /model [model_id] | /secrets | /modes | /mode <base|agent|customization|...> | "
                "/chats | /new | /rename <title> | /thinking [on|off|show|hide|low|medium|high] | /compact | "
                "/context <tokens> | /review | /history | /rollback <sha> | /unload | /clear | /quit",
                level="info",
            )
        elif cmd == "/stop":
            if self._busy:
                self.action_stop_generation()
            else:
                self._append_notice("[stop] No active generation is running.", level="info")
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
            self._append_notice(
                f"[stream] Real-time streaming is now {'on' if self.settings.llm.stream_enabled else 'off'}.",
                level="success" if self.settings.llm.stream_enabled else "info",
            )
            self._refresh_status_bar()
        elif cmd == "/settings":
            self.action_open_settings()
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
        elif cmd == "/compact":
            self.action_compact_context()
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
        else:
            self._append_notice(
                f"Unknown command: {sanitize_terminal_text(cmd_line)}. Type /help.",
                level="error",
            )
