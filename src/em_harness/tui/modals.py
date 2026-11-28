"""Lazy-mounted Textual modals providing 100% TUI configuration parity and HITL guardrails."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Select, Static, Switch

from em_harness.config import (
    DEFAULT_ENDPOINTS,
    DEFAULT_MODELS,
    DEFAULT_SECRETS,
    HarnessSettings,
    ProviderSettings,
)
from em_harness.history.store import ChatHistoryStore
from em_harness.modes.models import ModeMetadata
from em_harness.security.paths import canonicalize_workspace
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault
from em_harness.security.staging import StagingReview
from em_harness.versioning.git_store import CommitRecord


class ModeSwitchModal(ModalScreen[bool]):
    """Protected modal requiring explicit user approval before switching modes."""

    DEFAULT_CSS = """
    ModeSwitchModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.85);
    }
    #modal-box {
        width: 72;
        max-height: 85%;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #wipe-warning {
        background: #451a03;
        color: #fef08a;
        padding: 1;
        margin: 1 0;
    }
    #actions {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    """

    def __init__(self, target_mode: str, reason: str, will_wipe_context: bool) -> None:
        super().__init__()
        self.target_mode = sanitize_terminal_text(target_mode)
        self.reason = sanitize_terminal_text(reason)
        self.will_wipe_context = will_wipe_context

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box"):
            yield Label(f"PROTECTED MODE SWITCH REQUEST -> {self.target_mode}")
            yield Static(f"Requested reason: {self.reason}")
            if self.will_wipe_context:
                yield Static(
                    "SECURITY ISOLATION NOTICE: Entering 'customization' mode immediately wipes "
                    "the active conversation history so untrusted context cannot inject edits.",
                    id="wipe-warning",
                )
            with Horizontal(id="actions"):
                yield Button("Reject", id="reject", variant="error")
                yield Button("Approve Switch", id="approve", variant="success")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "approve")


class DiffApprovalModal(ModalScreen[bool]):
    """Protected modal displaying unified diffs, MCP warnings, and tool capabilities."""

    DEFAULT_CSS = """
    DiffApprovalModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #diff-box {
        width: 96;
        height: 85%;
        background: #0f172a;
        border: heavy #f59e0b;
        padding: 1 2;
    }
    #diff-scroll {
        height: 1fr;
        margin: 1 0;
        border: solid #334155;
        padding: 1;
    }
    #actions {
        height: auto;
        align-horizontal: right;
    }
    """

    def __init__(self, review: StagingReview) -> None:
        super().__init__()
        self.review = review

    def compose(self) -> ComposeResult:
        with Vertical(id="diff-box"):
            yield Label(
                f"PROTECTED CUSTOMIZATION DIFF REVIEW ({len(self.review.changes)} staged file(s))"
            )
            with VerticalScroll(id="diff-scroll"):
                if self.review.mcp_warnings:
                    yield Static("MCP SECURITY WARNINGS:")
                    for warning in self.review.mcp_warnings:
                        yield Static(f"  [!] {sanitize_terminal_text(warning)}")
                if self.review.requested_capabilities:
                    yield Static("REQUESTED HOST CAPABILITIES:")
                    for source, caps in self.review.requested_capabilities.items():
                        yield Static(f"  - {source}: {', '.join(caps)}")
                for change in self.review.changes:
                    yield Static(
                        f"\n--- {change.action.upper()}: modes/{change.mode_name}/{change.relative_path} ---"
                    )
                    yield Static(sanitize_terminal_text(change.unified_diff))
            with Horizontal(id="actions"):
                yield Button("Reject Changes", id="reject", variant="error")
                yield Button("Approve & Auto-Commit", id="approve", variant="success")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "approve")


class ContextWindowModal(ModalScreen[int | None]):
    """Protected modal asking the user for the context window size of an unknown model."""

    DEFAULT_CSS = """
    ContextWindowModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #ctx-box {
        width: 72;
        height: auto;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #ctx-error {
        color: #fca5a5;
        margin-top: 1;
    }
    #ctx-actions {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    """

    def __init__(self, model_name: str) -> None:
        super().__init__()
        self.model_name = sanitize_terminal_text(model_name)

    def compose(self) -> ComposeResult:
        with Vertical(id="ctx-box"):
            yield Label(f"CONTEXT WINDOW SIZE REQUIRED: {self.model_name}")
            yield Static(
                "EM Harness does not know the context window size for this model. "
                "Enter its maximum context window in tokens so automatic context compaction "
                "can trigger accurately (e.g., 32768, 128000, 200000)."
            )
            yield Input(placeholder="Enter token limit (integer >= 1024)", id="ctx-input")
            yield Static("", id="ctx-error")
            with Horizontal(id="ctx-actions"):
                yield Button("Cancel", id="cancel")
                yield Button("Save Context Window", id="save", variant="success")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self.dismiss(None)
            return
        if event.button.id != "save":
            return
        raw = self.query_one("#ctx-input", Input).value.strip().replace(",", "").replace("_", "")
        try:
            tokens = int(raw)
            if tokens < 1024:
                raise ValueError("Context window must be at least 1024 tokens.")
        except ValueError:
            self.query_one("#ctx-error", Static).update(
                "Please enter a valid positive integer >= 1024 tokens."
            )
            return
        self.dismiss(tokens)


class SettingsModal(ModalScreen[dict[str, Any] | None]):
    """Full TUI configuration modal covering every CLI setting (LLM, thinking, workspace, memory)."""

    DEFAULT_CSS = """
    SettingsModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #settings-box {
        width: 88;
        height: 90%;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #settings-scroll {
        height: 1fr;
        margin: 1 0;
        padding-right: 1;
    }
    .field-label {
        margin-top: 1;
        color: #cbd5e1;
    }
    .switch-row {
        height: auto;
        margin-top: 1;
        align-vertical: middle;
    }
    #settings-error {
        color: #fca5a5;
        height: auto;
    }
    #settings-actions {
        height: auto;
        align-horizontal: right;
    }
    """

    def __init__(self, settings: HarnessSettings, workspace: Path) -> None:
        super().__init__()
        self._settings = settings
        self._workspace = workspace

    def compose(self) -> ComposeResult:
        llm = self._settings.llm
        with Vertical(id="settings-box"):
            yield Label("EM HARNESS SETTINGS (FULL TUI CONFIGURATION)")
            with VerticalScroll(id="settings-scroll"):
                yield Static("Provider Protocol", classes="field-label")
                yield Select(
                    [("OpenAI-compatible", "openai"), ("Anthropic-compatible", "anthropic"), ("Gemini-compatible", "gemini")],
                    value=llm.provider,
                    id="set-provider",
                )
                yield Static("Base URL", classes="field-label")
                yield Input(value=llm.base_url, id="set-base-url")
                yield Static("Model ID", classes="field-label")
                yield Input(value=llm.model, id="set-model")
                yield Static("Secret Reference (${secret:KEY_NAME} or empty for keyless local)", classes="field-label")
                yield Input(value=llm.api_key_ref, id="set-secret-ref")
                yield Static("Context Window Override (tokens, optional)", classes="field-label")
                yield Input(
                    value=str(llm.context_window_tokens or ""),
                    placeholder="Leave blank for registry/prompt",
                    id="set-context-window",
                )
                yield Static("Max Output Tokens", classes="field-label")
                yield Input(value=str(llm.max_tokens), id="set-max-tokens")
                yield Static("Request Timeout (seconds)", classes="field-label")
                yield Input(value=str(llm.timeout_seconds), id="set-timeout")
                yield Static("Auto-Compaction Threshold (0.50 - 0.95)", classes="field-label")
                yield Input(value=str(llm.compaction_threshold), id="set-compaction")

                with Horizontal(classes="switch-row"):
                    yield Switch(value=llm.thinking_enabled, id="set-thinking-enabled")
                    yield Static("  Enable Model Thinking / Reasoning")
                with Horizontal(classes="switch-row"):
                    yield Switch(value=llm.show_thinking, id="set-show-thinking")
                    yield Static("  Display Thinking Blocks in TUI")
                yield Static("Reasoning Effort (OpenAI-compatible reasoning models)", classes="field-label")
                yield Select(
                    [("Off", "off"), ("Low", "low"), ("Medium", "medium"), ("High", "high")],
                    value=llm.reasoning_effort,
                    id="set-reasoning-effort",
                )
                yield Static("Thinking Budget Tokens (Anthropic/Gemini)", classes="field-label")
                yield Input(value=str(llm.thinking_budget_tokens), id="set-thinking-budget")

                yield Static("Workspace Directory (${workspace})", classes="field-label")
                yield Input(value=str(self._workspace), id="set-workspace")
                yield Static("Sandbox Timeout (seconds) / Max Memory (MiB)", classes="field-label")
                with Horizontal():
                    yield Input(value=str(self._settings.tool_timeout_seconds), id="set-tool-timeout")
                    yield Input(value=str(self._settings.tool_max_memory_mb), id="set-tool-mem")
                yield Static("Max TUI Scrollback Lines (lower = less RAM)", classes="field-label")
                yield Input(value=str(self._settings.max_scrollback_lines), id="set-scrollback")

            yield Static("", id="settings-error")
            with Horizontal(id="settings-actions"):
                yield Button("Apply Protocol Defaults", id="defaults")
                yield Button("Cancel", id="cancel")
                yield Button("Save Settings", id="save", variant="success")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self.dismiss(None)
            return
        if event.button.id == "defaults":
            proto = str(self.query_one("#set-provider", Select).value)
            if proto in DEFAULT_ENDPOINTS:
                self.query_one("#set-base-url", Input).value = DEFAULT_ENDPOINTS[proto]  # type: ignore[index]
                self.query_one("#set-model", Input).value = DEFAULT_MODELS[proto]  # type: ignore[index]
                self.query_one("#set-secret-ref", Input).value = f"${{secret:{DEFAULT_SECRETS[proto]}}}"  # type: ignore[index]
            return
        if event.button.id != "save":
            return

        err = self.query_one("#settings-error", Static)
        try:
            proto = str(self.query_one("#set-provider", Select).value)
            base_url = self.query_one("#set-base-url", Input).value.strip()
            model = self.query_one("#set-model", Input).value.strip()
            if not model:
                raise ValueError("Model ID cannot be empty.")
            secret_ref = self.query_one("#set-secret-ref", Input).value.strip()
            raw_ctx = self.query_one("#set-context-window", Input).value.strip().replace(",", "")
            ctx_override = int(raw_ctx) if raw_ctx else None
            max_tokens = int(self.query_one("#set-max-tokens", Input).value.strip())
            timeout_s = float(self.query_one("#set-timeout", Input).value.strip())
            compaction = float(self.query_one("#set-compaction", Input).value.strip())
            thinking_enabled = bool(self.query_one("#set-thinking-enabled", Switch).value)
            show_thinking = bool(self.query_one("#set-show-thinking", Switch).value)
            effort = str(self.query_one("#set-reasoning-effort", Select).value)
            budget = int(self.query_one("#set-thinking-budget", Input).value.strip() or "0")
            workspace_raw = self.query_one("#set-workspace", Input).value.strip()
            canon_ws = canonicalize_workspace(workspace_raw)
            tool_timeout = float(self.query_one("#set-tool-timeout", Input).value.strip())
            tool_mem = int(self.query_one("#set-tool-mem", Input).value.strip())
            scrollback = int(self.query_one("#set-scrollback", Input).value.strip())

            new_llm = ProviderSettings(
                provider=proto,  # type: ignore[arg-type]
                base_url=base_url,
                model=model,
                api_key_ref=secret_ref,
                timeout_seconds=timeout_s,
                max_tokens=max_tokens,
                context_window_tokens=ctx_override,
                compaction_threshold=compaction,
                thinking_enabled=thinking_enabled,
                reasoning_effort=effort,  # type: ignore[arg-type]
                thinking_budget_tokens=budget,
                show_thinking=show_thinking,
            )
            new_settings = HarnessSettings(
                llm=new_llm,
                model_context_windows=dict(self._settings.model_context_windows),
                default_mode=self._settings.default_mode,
                tool_timeout_seconds=tool_timeout,
                tool_max_memory_mb=tool_mem,
                max_scrollback_lines=scrollback,
                max_in_memory_thinking_turns=self._settings.max_in_memory_thinking_turns,
            )
            if ctx_override is not None:
                new_settings.model_context_windows[model] = ctx_override
        except Exception as exc:
            err.update(f"Validation error: {sanitize_terminal_text(str(exc))}")
            return

        self.dismiss({"settings": new_settings, "workspace": canon_ws})


class SecretsModal(ModalScreen[bool]):
    """Zero-secret TUI vault manager (add/update/delete secret keys; never displays values)."""

    DEFAULT_CSS = """
    SecretsModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #sec-box {
        width: 78;
        max-height: 85%;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #sec-list {
        height: 10;
        border: solid #334155;
        padding: 1;
        margin: 1 0;
    }
    #sec-status {
        color: #86efac;
        margin-top: 1;
    }
    #sec-actions {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    """

    def __init__(self, vault: SecretVault) -> None:
        super().__init__()
        self._vault = vault

    def _render_keys(self) -> str:
        keys = self._vault.list_keys()
        if not keys:
            return "No secrets stored yet. Add one below (e.g., OPENAI_API_KEY)."
        return "\n".join(f"  - {k}   (reference as ${{secret:{k}}})" for k in keys)

    def compose(self) -> ComposeResult:
        with Vertical(id="sec-box"):
            yield Label("VAULTED SECRETS MANAGER (VALUES ARE NEVER SHOWN)")
            yield Static(self._render_keys(), id="sec-list")
            yield Input(placeholder="Secret key name (e.g. OPENAI_API_KEY)", id="sec-key")
            yield Input(placeholder="Secret value (masked)", password=True, id="sec-val")
            yield Static("", id="sec-status")
            with Horizontal(id="sec-actions"):
                yield Button("Save Secret", id="save", variant="success")
                yield Button("Delete Key", id="delete", variant="error")
                yield Button("Close", id="close")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "close":
            self.dismiss(True)
            return
        key = self.query_one("#sec-key", Input).value.strip()
        val = self.query_one("#sec-val", Input).value
        status = self.query_one("#sec-status", Static)

        if event.button.id == "save":
            if not key or not val:
                status.update("Both secret key name and value are required.")
                return
            try:
                self._vault.set_secret(key, val)
                self.query_one("#sec-val", Input).value = ""
                self.query_one("#sec-list", Static).update(self._render_keys())
                status.update(f"Stored secret '{key}' securely. Reference as ${{secret:{key}}}.")
            except Exception as exc:
                status.update(f"Error: {sanitize_terminal_text(str(exc))}")
        elif event.button.id == "delete":
            if not key:
                status.update("Enter the secret key name to delete.")
                return
            removed = self._vault.delete_secret(key)
            self.query_one("#sec-list", Static).update(self._render_keys())
            status.update(f"Deleted '{key}'." if removed else f"Key '{key}' not found.")


class ModePickerModal(ModalScreen[str | None]):
    """Interactive mode list & switcher modal (routes selection through protected ModeSwitchModal)."""

    DEFAULT_CSS = """
    ModePickerModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #modes-box {
        width: 78;
        max-height: 85%;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #modes-scroll {
        height: 1fr;
        margin: 1 0;
    }
    .mode-row {
        height: auto;
        margin-bottom: 1;
    }
    """

    def __init__(self, modes: list[ModeMetadata], active_name: str) -> None:
        super().__init__()
        self._modes = modes
        self._active_name = active_name

    def compose(self) -> ComposeResult:
        with Vertical(id="modes-box"):
            yield Label(f"AGENT MODES (ACTIVE: {self._active_name})")
            with VerticalScroll(id="modes-scroll"):
                for mode in self._modes:
                    tag = "built-in, immutable" if mode.immutable else "custom"
                    active_mark = " [ACTIVE]" if mode.name == self._active_name else ""
                    with Horizontal(classes="mode-row"):
                        yield Button(
                            f"Switch -> {mode.name}{active_mark}",
                            id=f"pick-{mode.name}",
                            disabled=(mode.name == self._active_name),
                            variant="primary" if mode.name == "customization" else "default",
                        )
                        yield Static(f"  [{tag}] {sanitize_terminal_text(mode.description)}")
            with Horizontal():
                yield Button("Close", id="close")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "close":
            self.dismiss(None)
        elif bid.startswith("pick-"):
            self.dismiss(bid[len("pick-") :])


class ChatHistoryModal(ModalScreen[dict[str, str] | None]):
    """Lightweight disk-backed chat session browser (reads index.json only until opened)."""

    DEFAULT_CSS = """
    ChatHistoryModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #chats-box {
        width: 86;
        height: 82%;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #chats-scroll {
        height: 1fr;
        margin: 1 0;
        border: solid #334155;
        padding: 1;
    }
    .chat-row {
        height: auto;
        margin-bottom: 1;
    }
    #chats-actions {
        height: auto;
        align-horizontal: right;
    }
    """

    def __init__(self, store: ChatHistoryStore, active_session_id: str | None) -> None:
        super().__init__()
        self._store = store
        self._active_session_id = active_session_id

    def compose(self) -> ComposeResult:
        sessions = self._store.list_sessions(limit=40)
        with Vertical(id="chats-box"):
            yield Label(f"SAVED CHAT HISTORY ({len(sessions)} session(s) on disk)")
            with VerticalScroll(id="chats-scroll"):
                if not sessions:
                    yield Static("No saved chat sessions yet.")
                for meta in sessions:
                    active_mark = " *" if meta.session_id == self._active_session_id else ""
                    with Horizontal(classes="chat-row"):
                        yield Button("Open", id=f"open--{meta.session_id}", variant="success")
                        yield Button("Del", id=f"del--{meta.session_id}", variant="error")
                        yield Static(
                            f"  [{meta.mode}] ({meta.message_count} msgs){active_mark} "
                            f"{sanitize_terminal_text(meta.title)}  ({meta.updated_at})"
                        )
            with Horizontal(id="chats-actions"):
                yield Button("New Chat Session", id="new-chat", variant="primary")
                yield Button("Close", id="close")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "close":
            self.dismiss(None)
        elif bid == "new-chat":
            self.dismiss({"action": "new"})
        elif bid.startswith("open--"):
            self.dismiss({"action": "open", "session_id": bid[len("open--") :]})
        elif bid.startswith("del--"):
            self.dismiss({"action": "delete", "session_id": bid[len("del--") :]})


class GitHistoryModal(ModalScreen[str | None]):
    """Dulwich pure-Python Git history viewer with one-click rollback inside TUI."""

    DEFAULT_CSS = """
    GitHistoryModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #git-box {
        width: 86;
        height: 80%;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #git-scroll {
        height: 1fr;
        margin: 1 0;
        border: solid #334155;
        padding: 1;
    }
    .git-row {
        height: auto;
        margin-bottom: 1;
    }
    """

    def __init__(self, records: list[CommitRecord]) -> None:
        super().__init__()
        self._records = records

    def compose(self) -> ComposeResult:
        with Vertical(id="git-box"):
            yield Label("DULWICH GIT HISTORY & ROLLBACK (~/.em-harness/)")
            with VerticalScroll(id="git-scroll"):
                if not self._records:
                    yield Static("No commits recorded yet.")
                for idx, rec in enumerate(self._records):
                    with Horizontal(classes="git-row"):
                        yield Button(
                            "Current" if idx == 0 else f"Rollback {rec.short_sha}",
                            id=f"rb--{rec.short_sha}",
                            disabled=(idx == 0),
                            variant="warning" if idx > 0 else "default",
                        )
                        yield Static(
                            f"  {rec.short_sha}  {rec.timestamp_iso}  {sanitize_terminal_text(rec.message)}"
                        )
            with Horizontal():
                yield Button("Close", id="close")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "close":
            self.dismiss(None)
        elif bid.startswith("rb--"):
            self.dismiss(bid[len("rb--") :])
