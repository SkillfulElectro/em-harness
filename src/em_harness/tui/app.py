"""Main Textual TUI application for EM Harness."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Input, RichLog, Static

from em_harness import __version__
from em_harness.config import get_harness_home, load_settings, save_settings
from em_harness.history.store import ChatHistoryStore
from em_harness.llm.base import Message
from em_harness.llm.context import (
    ContextCompactor,
    estimate_conversation_tokens,
    resolve_context_window,
)
from em_harness.llm.factory import create_provider
from em_harness.modes.manager import ModeManager
from em_harness.runtime.memory import MemoryManager, get_process_rss_mb
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault
from em_harness.versioning.git_store import DulwichConfigStore


class EMHarnessApp(App[None]):
    """Low-resource cross-platform TUI with 100% configuration parity and memory unloading."""

    TITLE = f"EM Harness v{__version__}"
    BINDINGS = [
        Binding("f2", "open_settings", "Settings"),
        Binding("f3", "open_secrets", "Secrets"),
        Binding("f4", "open_modes", "Modes"),
        Binding("f5", "open_chats", "Chats"),
        Binding("f6", "open_review", "Review"),
        Binding("ctrl+t", "toggle_thinking", "Thinking"),
        Binding("ctrl+g", "open_git_history", "Git"),
        Binding("ctrl+u", "unload_memory", "Unload RAM"),
    ]
    CSS = """
    Screen {
        background: #0b1120;
        color: #e2e8f0;
    }
    #status-bar {
        dock: top;
        height: 1;
        background: #1e293b;
        color: #f8fafc;
        padding: 0 2;
    }
    #action-bar {
        dock: top;
        height: 3;
        background: #0f172a;
        padding: 0 1;
        align-vertical: middle;
    }
    #action-bar Button {
        margin-right: 1;
        min-width: 10;
    }
    #thinking-banner {
        height: auto;
        background: #172554;
        color: #93c5fd;
        padding: 0 2;
        display: none;
    }
    #thinking-banner.visible {
        display: block;
    }
    #chat-log {
        height: 1fr;
        padding: 1 2;
        background: #0b1120;
    }
    #prompt-input {
        dock: bottom;
        margin: 0 1 1 1;
    }
    """

    def __init__(
        self,
        *,
        workspace: Path,
        harness_home: Path | None = None,
        initial_session_id: str | None = None,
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
        self.compactor = ContextCompactor(
            threshold_ratio=self.settings.llm.compaction_threshold
        )
        self.active_session_id: str | None = initial_session_id
        self._busy = False
        self._thinking_started_at: float | None = None
        self._thinking_timer: Any | None = None

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self._format_status_bar(), id="status-bar")
            with Horizontal(id="action-bar"):
                yield Button("F2 Settings", id="btn-settings")
                yield Button("F3 Secrets", id="btn-secrets")
                yield Button("F4 Modes", id="btn-modes")
                yield Button("F5 Chats", id="btn-chats")
                yield Button("F6 Review", id="btn-review")
                yield Button("Think", id="btn-thinking")
                yield Button("Git", id="btn-git")
                yield Button("Unload RAM", id="btn-unload")
            yield Static("", id="thinking-banner")
            yield RichLog(
                id="chat-log",
                wrap=True,
                markup=False,
                max_lines=self.settings.max_scrollback_lines,
            )
            yield Input(
                placeholder="Message or /settings /secrets /modes /chats /new /thinking /unload /review /compact /help",
                id="prompt-input",
            )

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

    def _prompt_unknown_context_window(self, log: RichLog) -> None:
        from em_harness.tui.modals import ContextWindowModal

        model_name = self.settings.llm.model

        def _after_window(tokens: int | None) -> None:
            if tokens is None:
                return
            self.settings.model_context_windows[model_name] = tokens
            save_settings(self.settings, harness_home=self.harness_home)
            log.write(f"[context] Saved context window for '{model_name}': {tokens:,} tokens.")
            self._refresh_status_bar()

        self.push_screen(ContextWindowModal(model_name), callback=_after_window)

    def on_mount(self) -> None:
        log = self.query_one("#chat-log", RichLog)
        log.write(
            f"EM Harness v{__version__} ready. Mode: {self.mode_manager.active_mode.metadata.name} "
            f"| Provider: {self.settings.llm.provider} ({self.settings.llm.model})"
        )
        log.write(
            f"Workspace: {self.workspace} | Press F2 Settings, F3 Secrets, F4 Modes, F5 Chats, Ctrl+T Thinking"
        )
        if self.active_session_id:
            self._load_chat_session(self.active_session_id, log)
        if self._current_context_window() is None:
            log.write(
                f"[context] Unknown context window for model '{self.settings.llm.model}'. Asking user..."
            )
            self._prompt_unknown_context_window(log)

    def _format_status_bar(self) -> str:
        mode = self.mode_manager.active_mode.metadata.name
        mcp_count = self.mode_manager.mcp_manager.active_count
        provider = f"{self.settings.llm.provider}:{self.settings.llm.model}"
        think_state = (
            f"on/{self.settings.llm.reasoning_effort}"
            if self.settings.llm.thinking_enabled
            else "off"
        )
        window = self._current_context_window()
        used = estimate_conversation_tokens(
            self.mode_manager.compose_system_prompt(),
            self.mode_manager.conversation,
        )
        if window is None:
            ctx_label = "CTX: unknown"
        else:
            pct = min(100, int((used / window) * 100))
            ctx_label = f"CTX: {pct}% ({used:,}/{window:,})"
        rss_mb = get_process_rss_mb()
        rss_label = f"RAM: {rss_mb:.1f}MB" if rss_mb > 0 else "RAM: lean"
        return (
            f"MODE: {mode} | MCP: {mcp_count} | THINK: {think_state} | "
            f"{ctx_label} | {rss_label} | {provider}"
        )

    def _refresh_status_bar(self) -> None:
        self.query_one("#status-bar", Static).update(self._format_status_bar())

    def _set_thinking_banner(self, active: bool) -> None:
        banner = self.query_one("#thinking-banner", Static)
        if active:
            self._thinking_started_at = time.monotonic()
            banner.update(
                f"Thinking ({self.settings.llm.provider}:{self.settings.llm.model})... 0.0s"
            )
            banner.add_class("visible")
            if self._thinking_timer is None:
                self._thinking_timer = self.set_interval(0.5, self._tick_thinking_banner)
        else:
            if self._thinking_timer is not None:
                self._thinking_timer.stop()
                self._thinking_timer = None
            self._thinking_started_at = None
            banner.remove_class("visible")
            banner.update("")

    def _tick_thinking_banner(self) -> None:
        if self._thinking_started_at is None:
            return
        elapsed = time.monotonic() - self._thinking_started_at
        self.query_one("#thinking-banner", Static).update(
            f"Thinking ({self.settings.llm.provider}:{self.settings.llm.model})... {elapsed:.1f}s"
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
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
        elif bid == "btn-thinking":
            self.action_toggle_thinking()
        elif bid == "btn-git":
            self.action_open_git_history()
        elif bid == "btn-unload":
            self.action_unload_memory()

    def action_open_settings(self) -> None:
        from em_harness.tui.modals import SettingsModal

        log = self.query_one("#chat-log", RichLog)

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
            log.max_lines = self.settings.max_scrollback_lines
            save_settings(self.settings, harness_home=self.harness_home)
            self.git_store.commit_all(
                f"config: updated TUI settings ({self.settings.llm.provider}:{self.settings.llm.model})"
            )
            log.write(
                f"[settings] Saved {self.settings.llm.provider}:{self.settings.llm.model} "
                f"| thinking={'on' if self.settings.llm.thinking_enabled else 'off'} | workspace={self.workspace}"
            )
            self._refresh_status_bar()
            if self._current_context_window() is None:
                self._prompt_unknown_context_window(log)

        self.push_screen(SettingsModal(self.settings, self.workspace), callback=_after_save)

    def action_open_secrets(self) -> None:
        from em_harness.tui.modals import SecretsModal

        self.push_screen(SecretsModal(self.vault))

    def action_open_modes(self) -> None:
        from em_harness.tui.modals import ModePickerModal

        log = self.query_one("#chat-log", RichLog)

        def _after_pick(target: str | None) -> None:
            if target:
                self._prompt_mode_switch(target, "Selected from TUI Modes menu", log)

        self.push_screen(
            ModePickerModal(self.mode_manager.list_modes(), self.mode_manager.active_mode.metadata.name),
            callback=_after_pick,
        )

    def _load_chat_session(self, session_id: str, log: RichLog) -> None:
        if self.mode_manager.active_mode.metadata.name == "customization":
            log.write(
                "[isolated] Chat history cannot be loaded inside customization mode. Switch to base or a custom mode first."
            )
            return
        try:
            msgs = self.history_store.load_messages(session_id)
        except Exception as exc:
            log.write(f"[error] {sanitize_terminal_text(str(exc))}")
            return
        self.active_session_id = session_id
        self.mode_manager.conversation = msgs
        log.clear()
        log.write(f"[history] Loaded chat session '{session_id}' ({len(msgs)} message(s)).")
        for msg in msgs:
            if msg.thinking and self.settings.llm.show_thinking:
                log.write(f"[thinking] {sanitize_terminal_text(msg.thinking)}")
            if msg.role == "user":
                log.write(f"You: {sanitize_terminal_text(msg.content)}")
            elif msg.role == "assistant" and msg.content:
                log.write(f"Agent: {sanitize_terminal_text(msg.content)}")
        self._refresh_status_bar()

    def action_open_chats(self) -> None:
        from em_harness.tui.modals import ChatHistoryModal

        log = self.query_one("#chat-log", RichLog)

        def _after_chat_action(result: dict[str, str] | None) -> None:
            if not result:
                return
            action = result.get("action")
            if action == "new":
                self._start_new_chat(log)
            elif action == "open" and result.get("session_id"):
                self._load_chat_session(result["session_id"], log)
            elif action == "delete" and result.get("session_id"):
                sid = result["session_id"]
                self.history_store.delete_session(sid)
                if self.active_session_id == sid:
                    self.active_session_id = None
                log.write(f"[history] Deleted chat session '{sid}'.")

        self.push_screen(
            ChatHistoryModal(self.history_store, self.active_session_id),
            callback=_after_chat_action,
        )

    def _start_new_chat(self, log: RichLog) -> None:
        self.mode_manager.conversation.clear()
        self.active_session_id = None
        log.clear()
        report = self.memory_manager.unload_unused(
            mode_manager=self.mode_manager, messages=self.mode_manager.conversation
        )
        log.write(f"[new chat] Started a fresh conversation (unloaded memory; RAM {report.rss_mb:.1f}MB).")
        self._refresh_status_bar()

    def action_open_review(self) -> None:
        from em_harness.tui.modals import DiffApprovalModal

        log = self.query_one("#chat-log", RichLog)
        review = self.mode_manager.staging.build_review()
        if review.is_empty:
            log.write("No staged customization changes pending.")
            return

        def _after_diff(approved: bool | None) -> None:
            if approved:
                sha = self.mode_manager.staging.apply_approved(self.git_store)
                log.write(
                    f"[committed] Applied staged changes (dulwich commit {sha[:8]}). "
                    "Use F4 Modes or /mode <name> to switch into your new/updated mode."
                )
            else:
                self.mode_manager.staging.clear()
                log.write("[rejected] Discarded staged customization changes.")

        self.push_screen(DiffApprovalModal(review), callback=_after_diff)

    def action_toggle_thinking(self) -> None:
        log = self.query_one("#chat-log", RichLog)
        self.settings.llm.show_thinking = not self.settings.llm.show_thinking
        save_settings(self.settings, harness_home=self.harness_home)
        state = "visible" if self.settings.llm.show_thinking else "hidden"
        log.write(f"[thinking] Model reasoning display is now {state} (model thinking={'on' if self.settings.llm.thinking_enabled else 'off'}).")
        self._refresh_status_bar()

    def action_open_git_history(self) -> None:
        from em_harness.tui.modals import GitHistoryModal

        log = self.query_one("#chat-log", RichLog)

        def _after_git(target_sha: str | None) -> None:
            if not target_sha:
                return
            try:
                sha = self.git_store.rollback(target_sha)
                log.write(f"[rollback] Restored ~/.em-harness to {target_sha} (commit {sha[:8]}).")
                self._refresh_status_bar()
            except Exception as exc:
                log.write(f"[error] {sanitize_terminal_text(str(exc))}")

        self.push_screen(GitHistoryModal(self.git_store.history(limit=25)), callback=_after_git)

    def action_unload_memory(self) -> None:
        log = self.query_one("#chat-log", RichLog)
        report = self.memory_manager.unload_unused(
            mode_manager=self.mode_manager,
            messages=self.mode_manager.conversation,
        )
        parts = [f"RAM={report.rss_mb:.1f}MB", f"gc={report.gc_collected} objs"]
        if report.thinking_turns_trimmed:
            parts.append(f"pruned_thinking={report.thinking_turns_trimmed}")
        if report.unloaded_subsystems:
            parts.append(f"unloaded={','.join(report.unloaded_subsystems)}")
        log.write(f"[memory] Released unused resources ({', '.join(parts)}).")
        self._refresh_status_bar()

    async def _run_compaction(self, log: RichLog, *, auto: bool) -> None:
        provider = None
        try:
            provider = create_provider(self.settings.llm, self.vault)
        except Exception:
            provider = None

        new_messages, result = await self.compactor.compact(
            provider=provider,
            system_prompt=self.mode_manager.compose_system_prompt(),
            messages=self.mode_manager.conversation,
            vault=self.vault,
        )
        if not result.compacted:
            if not auto:
                log.write("[compact] Conversation is already compact; nothing to summarize.")
            return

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
        log.write(
            f"[{kind}] Summarized {result.messages_compacted} earlier turn(s) "
            f"({result.tokens_before:,} -> {result.tokens_after:,} tokens, "
            f"kept {result.messages_preserved} recent turn(s))."
        )
        self._refresh_status_bar()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        log = self.query_one("#chat-log", RichLog)

        if text.startswith("/"):
            await self._handle_slash_command(text, log)
            return

        if self._busy:
            log.write("[busy] Still waiting for the current response...")
            return

        if self._current_context_window() is None:
            log.write(
                f"[context] Please specify the context window size for '{self.settings.llm.model}' before sending."
            )
            self._prompt_unknown_context_window(log)
            return

        safe_user_text = sanitize_terminal_text(text)
        log.write(f"You: {safe_user_text}")
        user_msg = Message(role="user", content=safe_user_text)
        self.mode_manager.conversation.append(user_msg)
        self._persist_message_if_allowed(user_msg)

        if self.compactor.needs_compaction(
            system_prompt=self.mode_manager.compose_system_prompt(),
            messages=self.mode_manager.conversation,
            context_window=self._current_context_window(),
        ):
            await self._run_compaction(log, auto=True)

        self._busy = True
        self._set_thinking_banner(True)
        try:
            provider = create_provider(self.settings.llm, self.vault)

            def _on_thinking(thought: str) -> None:
                if self.settings.llm.show_thinking and thought:
                    log.write(f"[thinking]\n{thought}")

            def _on_tool_event(tool_name: str, outcome: dict[str, Any]) -> None:
                if "error" in outcome:
                    log.write(f"[tool:{tool_name} blocked/error] {outcome['error']}")
                elif tool_name == "stage_mode_file":
                    log.write(
                        f"[staged] {outcome.get('action', 'write')}: "
                        f"modes/{outcome.get('mode_name')}/{outcome.get('relative_path')}"
                    )
                elif tool_name == "stage_delete_mode_file":
                    log.write(
                        f"[staged delete] modes/{outcome.get('mode_name')}/{outcome.get('relative_path')}"
                    )
                else:
                    log.write(f"[tool:{tool_name}] completed.")

            turn = await self.mode_manager.run_agent_turn(
                provider=provider,
                tool_timeout_seconds=self.settings.tool_timeout_seconds,
                tool_max_memory_mb=self.settings.tool_max_memory_mb,
                on_thinking=_on_thinking,
                on_tool_event=_on_tool_event,
                on_message_appended=self._persist_message_if_allowed,
            )
        except Exception as exc:
            log.write(f"[error] {sanitize_terminal_text(self.vault.redact(str(exc)))}")
            self._refresh_status_bar()
            return
        finally:
            self._busy = False
            self._set_thinking_banner(False)
            # Prune verbose thinking traces from older turns in RAM (still saved on disk)
            self.memory_manager.prune_old_thinking(self.mode_manager.conversation)

        if turn.final_text:
            log.write(f"Agent ({self.mode_manager.active_mode.metadata.name}): {turn.final_text}")
        if turn.usage:
            reasoning_tok = turn.usage.get("reasoning_tokens")
            if reasoning_tok:
                log.write(f"[usage] reasoning_tokens={reasoning_tok:,}")

        self._refresh_status_bar()

        if turn.requested_mode_switch:
            target, reason = turn.requested_mode_switch
            self._prompt_mode_switch(target, reason, log)
        elif turn.should_open_diff_review:
            self.action_open_review()

    def _prompt_mode_switch(self, target_mode: str, reason: str, log: RichLog) -> None:
        from em_harness.tui.modals import ModeSwitchModal

        will_wipe = target_mode.strip().lower() == "customization"

        async def _after_decision(approved: bool | None) -> None:
            if not approved:
                log.write(f"[denied] Mode switch to '{sanitize_terminal_text(target_mode)}' rejected.")
                return
            try:
                bundle = await self.mode_manager.switch_mode(target_mode, user_approved=True)
                if will_wipe:
                    self.active_session_id = None
                    log.clear()
                    log.write("[isolated] Conversation history wiped upon entering customization mode.")
                log.write(f"[switched] Active mode is now '{bundle.metadata.name}'.")
                self.memory_manager.unload_unused(
                    mode_manager=self.mode_manager, messages=self.mode_manager.conversation
                )
                self._refresh_status_bar()
            except Exception as exc:
                log.write(f"[error] {sanitize_terminal_text(str(exc))}")

        self.push_screen(
            ModeSwitchModal(target_mode=target_mode, reason=reason, will_wipe_context=will_wipe),
            callback=_after_decision,
        )

    async def _handle_slash_command(self, cmd_line: str, log: RichLog) -> None:
        parts = cmd_line.split()
        cmd = parts[0].lower()

        if cmd == "/help":
            log.write(
                "Commands: /settings | /provider | /secrets | /modes | /mode <name> | /chats | /new | "
                "/thinking [on|off|show|hide|low|medium|high] | /compact | /context <tokens> | "
                "/review | /history | /rollback <sha> | /unload | /clear | /quit"
            )
        elif cmd in ("/settings", "/provider"):
            self.action_open_settings()
        elif cmd in ("/secrets", "/secret"):
            self.action_open_secrets()
        elif cmd == "/modes":
            self.action_open_modes()
        elif cmd in ("/chats", "/sessions"):
            self.action_open_chats()
        elif cmd == "/new":
            self._start_new_chat(log)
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
            else:
                self.settings.llm.show_thinking = not self.settings.llm.show_thinking
            save_settings(self.settings, harness_home=self.harness_home)
            log.write(
                f"[thinking] enabled={self.settings.llm.thinking_enabled}, "
                f"effort={self.settings.llm.reasoning_effort}, "
                f"budget={self.settings.llm.thinking_budget_tokens}, "
                f"visible={self.settings.llm.show_thinking}"
            )
            self._refresh_status_bar()
        elif cmd in ("/unload", "/memory"):
            self.action_unload_memory()
        elif cmd == "/clear":
            log.clear()
        elif cmd == "/quit":
            await self.mode_manager.mcp_manager.shutdown_all()
            self.exit()
        elif cmd == "/compact":
            await self._run_compaction(log, auto=False)
        elif cmd == "/context":
            if len(parts) < 2:
                self._prompt_unknown_context_window(log)
                return
            try:
                tokens = int(parts[1].replace(",", "").replace("_", ""))
                if tokens < 1024:
                    raise ValueError("too small")
                self.settings.model_context_windows[self.settings.llm.model] = tokens
                save_settings(self.settings, harness_home=self.harness_home)
                log.write(
                    f"[context] Set context window for '{self.settings.llm.model}' to {tokens:,} tokens."
                )
                self._refresh_status_bar()
            except ValueError:
                log.write("[error] Usage: /context <integer >= 1024>")
        elif cmd == "/mode" and len(parts) >= 2:
            self._prompt_mode_switch(parts[1], "User requested mode switch", log)
        elif cmd == "/review":
            self.action_open_review()
        elif cmd == "/history":
            self.action_open_git_history()
        elif cmd == "/rollback" and len(parts) >= 2:
            try:
                sha = self.git_store.rollback(parts[1])
                log.write(f"[rollback] Restored ~/.em-harness to {parts[1]} (commit {sha[:8]}).")
                self._refresh_status_bar()
            except Exception as exc:
                log.write(f"[error] {sanitize_terminal_text(str(exc))}")
        else:
            log.write(f"Unknown command: {sanitize_terminal_text(cmd_line)}. Type /help.")
