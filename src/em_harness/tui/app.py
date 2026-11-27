"""Main Textual TUI application for EM Harness."""

from __future__ import annotations

from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widgets import Input, RichLog, Static

from em_harness import __version__
from em_harness.config import get_harness_home, load_settings, save_settings
from em_harness.llm.base import Message
from em_harness.llm.context import (
    ContextCompactor,
    estimate_conversation_tokens,
    resolve_context_window,
)
from em_harness.llm.factory import create_provider
from em_harness.modes.manager import ModeManager
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault
from em_harness.tui.modals import ContextWindowModal, DiffApprovalModal, ModeSwitchModal
from em_harness.versioning.git_store import DulwichConfigStore


class EMHarnessApp(App[None]):
    """Low-resource cross-platform TUI for EM Harness."""

    TITLE = f"EM Harness v{__version__}"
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

    def __init__(self, *, workspace: Path, harness_home: Path | None = None) -> None:
        super().__init__()
        self.workspace = workspace.resolve()
        self.harness_home = get_harness_home(harness_home)
        self.settings = load_settings(self.harness_home)
        self.vault = SecretVault()
        self.git_store = DulwichConfigStore(self.harness_home)
        self.mode_manager = ModeManager(
            harness_home=self.harness_home,
            workspace=self.workspace,
            vault=self.vault,
            git_store=self.git_store,
        )
        self.compactor = ContextCompactor(
            threshold_ratio=self.settings.llm.compaction_threshold
        )

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self._format_status_bar(), id="status-bar")
            yield RichLog(id="chat-log", wrap=True, markup=False)
            yield Input(
                placeholder="Type a message or command (/mode <name>, /compact, /context <tokens>, /review, /history, /help)",
                id="prompt-input",
            )

    def _current_context_window(self) -> int | None:
        return resolve_context_window(
            self.settings.llm.model,
            configured_override=self.settings.llm.context_window_tokens,
            custom_registry=self.settings.model_context_windows,
        )

    def _prompt_unknown_context_window(self, log: RichLog) -> None:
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
            f"EM Harness v{__version__} ready. Active mode: {self.mode_manager.active_mode.metadata.name}"
        )
        log.write(
            f"Provider: {self.settings.llm.provider} ({self.settings.llm.model}) | Workspace: {self.workspace}"
        )
        if self._current_context_window() is None:
            log.write(
                f"[context] Unknown context window for model '{self.settings.llm.model}'. Asking user..."
            )
            self._prompt_unknown_context_window(log)

    def _format_status_bar(self) -> str:
        mode = self.mode_manager.active_mode.metadata.name
        mcp_count = self.mode_manager.mcp_manager.active_count
        provider = f"{self.settings.llm.provider}:{self.settings.llm.model}"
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
        return (
            f"MODE: {mode}  |  WORKSPACE: {self.workspace}  |  MCP: {mcp_count}  |  "
            f"{ctx_label}  |  LLM: {provider}"
        )

    def _refresh_status_bar(self) -> None:
        self.query_one("#status-bar", Static).update(self._format_status_bar())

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

        if self._current_context_window() is None:
            log.write(
                f"[context] Please specify the context window size for '{self.settings.llm.model}' before sending."
            )
            self._prompt_unknown_context_window(log)
            return

        safe_user_text = sanitize_terminal_text(text)
        log.write(f"You: {safe_user_text}")
        self.mode_manager.conversation.append(Message(role="user", content=safe_user_text))

        # Auto-compact before calling the LLM if usage crosses threshold
        if self.compactor.needs_compaction(
            system_prompt=self.mode_manager.compose_system_prompt(),
            messages=self.mode_manager.conversation,
            context_window=self._current_context_window(),
        ):
            await self._run_compaction(log, auto=True)

        try:
            provider = create_provider(self.settings.llm, self.vault)
            response = await provider.complete(
                system_prompt=self.mode_manager.compose_system_prompt(),
                messages=self.mode_manager.conversation,
                tools=self.mode_manager.get_available_tools(),
            )
        except Exception as exc:
            log.write(f"[error] {sanitize_terminal_text(self.vault.redact(str(exc)))}")
            self._refresh_status_bar()
            return

        if response.content:
            clean_reply = sanitize_terminal_text(self.vault.redact(response.content))
            log.write(f"Agent ({self.mode_manager.active_mode.metadata.name}): {clean_reply}")
            self.mode_manager.conversation.append(
                Message(role="assistant", content=clean_reply, tool_calls=response.tool_calls)
            )
        self._refresh_status_bar()

        for call in response.tool_calls:
            if call.name == "request_mode_switch":
                target = str(call.arguments.get("target_mode", "base"))
                reason = str(call.arguments.get("reason", "Agent requested mode switch"))
                await self._prompt_mode_switch(target, reason, log)
            elif call.name == "stage_mode_file":
                try:
                    self.mode_manager.stage_customization_edit(
                        mode_name=str(call.arguments.get("mode_name", "")),
                        relative_path=str(call.arguments.get("relative_path", "")),
                        content=str(call.arguments.get("content", "")),
                    )
                    log.write("[staged] Change added to staging buffer. Run /review to inspect diff.")
                except Exception as exc:
                    log.write(f"[blocked] {sanitize_terminal_text(str(exc))}")

    async def _prompt_mode_switch(self, target_mode: str, reason: str, log: RichLog) -> None:
        will_wipe = target_mode.strip().lower() == "customization"

        async def _after_decision(approved: bool | None) -> None:
            if not approved:
                log.write(f"[denied] Mode switch to '{sanitize_terminal_text(target_mode)}' rejected.")
                return
            try:
                bundle = await self.mode_manager.switch_mode(target_mode, user_approved=True)
                if will_wipe:
                    log.clear()
                    log.write("[isolated] Conversation history wiped upon entering customization mode.")
                log.write(f"[switched] Active mode is now '{bundle.metadata.name}'.")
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
                "Commands: /mode <name> | /compact | /context <tokens> | /review | /history | /rollback <sha> | /clear | /quit"
            )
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
            await self._prompt_mode_switch(parts[1], "User requested mode switch", log)
        elif cmd == "/review":
            review = self.mode_manager.staging.build_review()
            if review.is_empty:
                log.write("No staged customization changes pending.")
                return

            def _after_diff(approved: bool | None) -> None:
                if approved:
                    sha = self.mode_manager.staging.apply_approved(self.git_store)
                    log.write(f"[committed] Applied staged changes (dulwich commit {sha[:8]}).")
                else:
                    self.mode_manager.staging.clear()
                    log.write("[rejected] Discarded staged customization changes.")

            self.push_screen(DiffApprovalModal(review), callback=_after_diff)
        elif cmd == "/history":
            for rec in self.git_store.history(limit=10):
                log.write(f"{rec.short_sha}  {rec.timestamp_iso}  {sanitize_terminal_text(rec.message)}")
        elif cmd == "/rollback" and len(parts) >= 2:
            try:
                sha = self.git_store.rollback(parts[1])
                log.write(f"[rollback] Restored ~/.em-harness to {parts[1]} (commit {sha[:8]}).")
            except Exception as exc:
                log.write(f"[error] {sanitize_terminal_text(str(exc))}")
        else:
            log.write(f"Unknown command: {sanitize_terminal_text(cmd_line)}. Type /help.")
