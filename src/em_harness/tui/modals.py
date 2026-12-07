"""Lazy-mounted Textual modals providing 100% TUI configuration parity and HITL guardrails."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Select, Static, Switch

from em_harness.config import (
    DEFAULT_ENDPOINTS,
    DEFAULT_MODELS,
    DEFAULT_PROVIDER_NAMES,
    DEFAULT_SECRETS,
    HarnessSettings,
    ModelEntry,
    ProviderProfile,
    ProviderType,
    slugify_provider_id,
)
from em_harness.llm.context import resolve_context_window
from em_harness.llm.base import DiscoveredModel, format_api_error
from em_harness.llm.models_api import (
    fetch_provider_models,
    format_discovered_model_details,
    format_discovered_model_option,
)
from em_harness.tui.approval_format import (
    format_raw_json_preview,
    format_tool_approval_markdown,
    format_tool_approval_summary,
)
from em_harness.tui.widgets import (
    ClipboardInput as Input,
    ClipboardTextArea as TextArea,
    build_markdown_renderable,
)
from em_harness.history.store import ChatHistoryStore
from em_harness.modes.models import ModeMetadata, ModeResourceInventory
from em_harness.modes.skill_loader import extract_skill_spec
from em_harness.security.approval import (
    APPROVAL_POLICY_DESCRIPTIONS,
    APPROVAL_POLICY_LABELS,
    ApprovalPolicy,
    ToolSafetyInfo,
)
from em_harness.security.paths import canonicalize_workspace
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretNotFoundError, SecretVault
from em_harness.security.staging import StagingReview
from em_harness.versioning.git_store import CommitRecord

try:  # Textual >= 6 exposes a dedicated "no selection" sentinel type
    from textual.widgets.select import NoSelection as _NoSelection
except ImportError:  # pragma: no cover - older Textual releases
    _NoSelection = None  # type: ignore[assignment,misc]

def _is_blank_select_value(value: Any) -> bool:
    """Return True when a Select value means "nothing selected" on any supported Textual version.

    Older Textual releases use ``Select.BLANK`` (a ``NoSelection`` instance), while newer
    releases keep ``Select.BLANK`` as ``False`` and use ``Select.NULL`` as the real sentinel.
    """
    if value is None or value is False or value is Select.BLANK:
        return True
    return _NoSelection is not None and isinstance(value, _NoSelection)


def _clear_select_options(sel: Select[Any]) -> None:
    """Remove every option from *sel* and reset it to the blank state without raising."""
    with sel.prevent(Select.Changed):
        sel.set_options([])
        if not _is_blank_select_value(sel.value):
            try:
                sel.clear()
            except Exception:  # pragma: no cover - defensive across Textual versions
                pass


class ModeSwitchModal(ModalScreen[bool]):
    """Protected modal requiring explicit user approval before switching modes."""

    BINDINGS = [Binding("escape", "cancel_modal", "Cancel", show=False)]

    DEFAULT_CSS = """
    ModeSwitchModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.85);
    }
    #modal-box {
        width: 72;
        max-width: 95%;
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
            yield Label(f"PROTECTED MODE SWITCH REQUEST -> {self.target_mode}", markup=False)
            yield Static(f"Requested reason: {self.reason}", markup=False)
            if self.will_wipe_context:
                yield Static(
                    "SECURITY ISOLATION NOTICE: Entering 'customization' mode immediately wipes "
                    "the active conversation history so untrusted context cannot inject edits.",
                    id="wipe-warning",
                    markup=False,
                )
            with Horizontal(id="actions"):
                yield Button("Reject", id="reject", variant="error")
                yield Button("Approve Switch", id="approve", variant="success")

    def action_cancel_modal(self) -> None:
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "approve")


class DiffApprovalModal(ModalScreen[bool]):
    """Protected modal displaying unified diffs, MCP warnings, and tool capabilities."""

    BINDINGS = [Binding("escape", "cancel_modal", "Cancel", show=False)]

    DEFAULT_CSS = """
    DiffApprovalModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #diff-box {
        width: 96;
        max-width: 95%;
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
                f"PROTECTED CUSTOMIZATION DIFF REVIEW ({len(self.review.changes)} staged file(s))",
                markup=False,
            )
            with VerticalScroll(id="diff-scroll"):
                if self.review.mcp_warnings:
                    yield Static("MCP SECURITY WARNINGS:", markup=False)
                    for warning in self.review.mcp_warnings:
                        yield Static(f"  [!] {sanitize_terminal_text(warning)}", markup=False)
                if self.review.requested_capabilities:
                    yield Static("REQUESTED HOST CAPABILITIES:", markup=False)
                    for source, caps in self.review.requested_capabilities.items():
                        safe_src = sanitize_terminal_text(source)
                        safe_caps = ", ".join(sanitize_terminal_text(c) for c in caps)
                        yield Static(f"  - {safe_src}: {safe_caps}", markup=False)
                for change in self.review.changes:
                    safe_header = sanitize_terminal_text(
                        f"\n--- {change.action.upper()}: modes/{change.mode_name}/{change.relative_path} ---"
                    )
                    yield Static(safe_header, markup=False)
                    yield Static(sanitize_terminal_text(change.unified_diff), markup=False)
            with Horizontal(id="actions"):
                yield Button("Reject Changes", id="reject", variant="error")
                yield Button("Approve & Auto-Commit", id="approve", variant="success")

    def action_cancel_modal(self) -> None:
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "approve")


class ContextWindowModal(ModalScreen[int | None]):
    """Protected modal asking the user for the context window size of an unknown model."""

    BINDINGS = [Binding("escape", "cancel_modal", "Cancel", show=False)]

    DEFAULT_CSS = """
    ContextWindowModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #ctx-box {
        width: 72;
        max-width: 95%;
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
            yield Label(f"CONTEXT WINDOW SIZE REQUIRED: {self.model_name}", markup=False)
            yield Static(
                "EM Harness does not know the context window size for this model. "
                "Enter its maximum context window in tokens so automatic context compaction "
                "can trigger accurately (e.g., 32768, 128000, 200000).",
                markup=False,
            )
            yield Input(placeholder="Enter token limit (integer >= 1024)", id="ctx-input")
            yield Static("", id="ctx-error", markup=False)
            with Horizontal(id="ctx-actions"):
                yield Button("Cancel", id="cancel")
                yield Button("Save Context Window", id="save", variant="success")

    def action_cancel_modal(self) -> None:
        self.dismiss(None)

    def _submit_value(self) -> None:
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

    def on_input_submitted(self, event: Any) -> None:
        if getattr(event, "input", None) is not None and event.input.id == "ctx-input":
            self._submit_value()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self.dismiss(None)
            return
        if event.button.id != "save":
            return
        self._submit_value()


class SettingsModal(ModalScreen[dict[str, Any] | None]):
    """Full TUI configuration modal with multi-provider profiles and per-model context windows."""

    BINDINGS = [Binding("escape", "cancel_modal", "Cancel", show=False)]

    DEFAULT_CSS = """
    SettingsModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #settings-box {
        width: 94;
        max-width: 95%;
        height: 92%;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #settings-scroll {
        height: 1fr;
        margin: 1 0;
        padding-right: 1;
    }
    .section-heading {
        margin-top: 1;
        padding: 0 1;
        background: #1e293b;
        color: #7dd3fc;
        text-style: bold;
    }
    .field-label {
        margin-top: 1;
        color: #cbd5e1;
    }
    .inline-actions {
        height: auto;
        margin-top: 1;
    }
    .inline-actions Button {
        margin-right: 1;
    }
    #set-models-summary {
        margin-top: 1;
        padding: 0 1;
        color: #94a3b8;
        background: #111c33;
        border: solid #1e293b;
        height: auto;
    }
    #set-fetch-status {
        margin-top: 1;
        color: #7dd3fc;
        height: auto;
    }
    #set-fetch-status.fetch-error {
        color: #fca5a5;
    }
    #set-fetch-status.fetch-ok {
        color: #86efac;
    }
    #set-fetched-model-details {
        margin-top: 1;
        padding: 0 1;
        color: #cbd5e1;
        background: #0c172b;
        border: solid #1e293b;
        height: auto;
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
    #settings-actions Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        settings: HarnessSettings,
        workspace: Path,
        *,
        vault: SecretVault | None = None,
    ) -> None:
        super().__init__()
        self._settings = settings.model_copy(deep=True)
        self._workspace = workspace
        self._vault: SecretVault = vault if vault is not None else SecretVault()
        self._profiles: list[ProviderProfile] = [
            prof.model_copy(deep=True) for prof in self._settings.providers
        ]
        self._selected_profile_id: str = self._settings.get_active_provider().id
        self._syncing_fields: bool = False
        self._discovered_models: list[DiscoveredModel] = []
        self._discovered_by_id: dict[str, DiscoveredModel] = {}
        self._fetch_models_task: asyncio.Task[None] | None = None

    def _current_profile(self) -> ProviderProfile:
        for prof in self._profiles:
            if prof.id == self._selected_profile_id:
                return prof
        self._selected_profile_id = self._profiles[0].id
        return self._profiles[0]

    def _profile_options(self) -> list[tuple[str, str]]:
        options: list[tuple[str, str]] = []
        for prof in self._profiles:
            count = len(prof.models)
            noun = "model" if count == 1 else "models"
            label = f"[{prof.provider}] {sanitize_terminal_text(prof.name)} ({count} {noun})"
            options.append((label, prof.id))
        return options

    def _format_model_option_label(self, entry: ModelEntry) -> str:
        resolved = resolve_context_window(
            entry.model_id,
            configured_override=entry.context_window_tokens,
            custom_registry=self._settings.model_context_windows,
        )
        if entry.context_window_tokens is not None:
            ctx_txt = f"{entry.context_window_tokens:,} ctx"
        elif resolved is not None:
            ctx_txt = f"{resolved:,} ctx (auto)"
        else:
            ctx_txt = "ctx unknown"
        return f"{sanitize_terminal_text(entry.model_id)}  ({ctx_txt})"

    def _model_options(self, prof: ProviderProfile) -> list[tuple[str, str]]:
        return [(self._format_model_option_label(entry), entry.model_id) for entry in prof.models]

    def _format_models_summary(self, prof: ProviderProfile) -> str:
        lines = [f"Configured models for '{sanitize_terminal_text(prof.name)}' ({prof.provider}):"]
        for entry in prof.models:
            marker = "*" if entry.model_id == prof.active_model else " "
            lines.append(f"  {marker} {self._format_model_option_label(entry)}")
        return "\n".join(lines)

    def compose(self) -> ComposeResult:
        prof = self._current_profile()
        active_entry = prof.get_model_entry() or prof.models[0]
        with Vertical(id="settings-box"):
            yield Label("EM HARNESS SETTINGS (PROVIDERS, MODELS & RUNTIME)")
            with VerticalScroll(id="settings-scroll"):
                yield Static("1. AI Provider Profiles (Multiple Allowed per Server Type)", classes="section-heading")
                yield Static("Active Provider Profile", classes="field-label")
                yield Select(
                    self._profile_options(),
                    value=prof.id,
                    allow_blank=False,
                    id="set-profile-select",
                )
                with Horizontal(classes="inline-actions"):
                    yield Button("+ New Provider", id="btn-add-provider", variant="primary")
                    yield Button("Delete Provider", id="btn-del-provider", variant="error")
                    yield Button("Apply Protocol Defaults", id="defaults")

                yield Static("Provider Profile Name", classes="field-label")
                yield Input(value=prof.name, placeholder="e.g. OpenAI Cloud, Local Ollama, OpenRouter", id="set-provider-name")
                yield Static("Server Type / Protocol", classes="field-label")
                yield Select(
                    [
                        ("OpenAI-compatible", "openai"),
                        ("Anthropic-compatible", "anthropic"),
                        ("Gemini-compatible", "gemini"),
                    ],
                    value=prof.provider,
                    allow_blank=False,
                    id="set-provider",
                )
                yield Static("Base URL", classes="field-label")
                yield Input(value=prof.base_url, id="set-base-url")
                yield Static("Secret Reference (${secret:KEY_NAME} or empty for keyless local)", classes="field-label")
                yield Input(value=prof.api_key_ref, id="set-secret-ref")

                yield Static("2. Models & Context Windows (Per Provider)", classes="section-heading")
                yield Static("Selected Model for This Provider", classes="field-label")
                yield Select(
                    self._model_options(prof),
                    value=active_entry.model_id,
                    allow_blank=False,
                    id="set-model-select",
                )
                yield Static(self._format_models_summary(prof), id="set-models-summary", markup=False)

                with Horizontal(classes="inline-actions"):
                    yield Button("Fetch Models from API", id="btn-fetch-models", variant="primary")
                    yield Button(
                        "+ Add All Fetched",
                        id="btn-add-all-fetched",
                        variant="success",
                        disabled=True,
                    )
                yield Static("", id="set-fetch-status", markup=False)
                yield Static("Discovered Models from Provider API (select to auto-fill ID & details)", classes="field-label")
                yield Select(
                    [],
                    allow_blank=True,
                    prompt="Click 'Fetch Models from API' to query /models",
                    id="set-fetched-model-select",
                )
                yield Static(
                    "No API model selected yet. Click 'Fetch Models from API' to load available models and token limits.",
                    id="set-fetched-model-details",
                    markup=False,
                )

                yield Static("Model ID (edit active or enter a new Model ID to add)", classes="field-label")
                yield Input(value=active_entry.model_id, id="set-model")
                yield Static("Context Window Size for This Model (tokens, optional)", classes="field-label")
                yield Input(
                    value=str(active_entry.context_window_tokens or ""),
                    placeholder="e.g. 32768, 128000, 1048576 (blank = registry/prompt)",
                    id="set-context-window",
                )
                with Horizontal(classes="inline-actions"):
                    yield Button("Add / Update Model", id="btn-upsert-model", variant="primary")
                    yield Button("Remove Model", id="btn-del-model", variant="warning")

                yield Static("3. Generation, Thinking & Streaming (Per Provider)", classes="section-heading")
                yield Static("Max Output Tokens (blank = same as context length)", classes="field-label")
                yield Input(
                    value=str(prof.max_tokens) if prof.max_tokens is not None else "",
                    placeholder=self._max_tokens_placeholder(
                        active_entry.model_id, active_entry.context_window_tokens
                    ),
                    id="set-max-tokens",
                )
                yield Static("Request Timeout (seconds)", classes="field-label")
                yield Input(value=str(prof.timeout_seconds), id="set-timeout")
                yield Static("Auto-Compaction Threshold (0.50 - 0.95)", classes="field-label")
                yield Input(value=str(prof.compaction_threshold), id="set-compaction")

                with Horizontal(classes="switch-row"):
                    yield Switch(value=prof.thinking_enabled, id="set-thinking-enabled")
                    yield Static("  Enable Model Thinking / Reasoning")
                with Horizontal(classes="switch-row"):
                    yield Switch(value=prof.show_thinking, id="set-show-thinking")
                    yield Static("  Display Thinking Blocks in TUI")
                with Horizontal(classes="switch-row"):
                    yield Switch(value=prof.stream_enabled, id="set-stream-enabled")
                    yield Static("  Stream Agent Responses (Real-Time)")
                yield Static("Reasoning Effort (OpenAI-compatible reasoning models)", classes="field-label")
                yield Select(
                    [("Off", "off"), ("Low", "low"), ("Medium", "medium"), ("High", "high")],
                    value=prof.reasoning_effort,
                    allow_blank=False,
                    id="set-reasoning-effort",
                )
                yield Static("Thinking Budget Tokens (Anthropic/Gemini)", classes="field-label")
                yield Input(value=str(prof.thinking_budget_tokens), id="set-thinking-budget")

                yield Static("4. Security, Workspace & Memory", classes="section-heading")
                yield Static("Tool Approval Policy", classes="field-label")
                yield Select(
                    [
                        ("Auto Safe Approval", "auto_safe"),
                        ("Always Review", "always_review"),
                        ("Auto Approval", "auto_approve"),
                    ],
                    value=self._settings.approval_policy,
                    allow_blank=False,
                    id="set-approval-policy",
                )
                yield Static("Shell Command Timeout (seconds)", classes="field-label")
                yield Input(value=str(self._settings.shell_timeout_seconds), id="set-shell-timeout")

                yield Static("Workspace Directory (${workspace})", classes="field-label")
                yield Input(value=str(self._workspace), id="set-workspace")
                yield Static("Sandbox Timeout (seconds) / Max Memory (MiB)", classes="field-label")
                with Horizontal():
                    yield Input(value=str(self._settings.tool_timeout_seconds), id="set-tool-timeout")
                    yield Input(value=str(self._settings.tool_max_memory_mb), id="set-tool-mem")
                yield Static("Max TUI Scrollback Lines (lower = less RAM)", classes="field-label")
                yield Input(value=str(self._settings.max_scrollback_lines), id="set-scrollback")

            yield Static("", id="settings-error", markup=False)
            with Horizontal(id="settings-actions"):
                yield Button("Cancel", id="cancel")
                yield Button("Save Settings", id="save", variant="success")

    def _max_tokens_placeholder(
        self, model_id: str, ctx_override: int | None
    ) -> str:
        resolved = resolve_context_window(
            model_id,
            configured_override=ctx_override,
            custom_registry=self._settings.model_context_windows,
        )
        if resolved is not None:
            return f"Auto: {resolved:,} (same as context length)"
        return "Auto (same as context length)"

    def _refresh_max_tokens_placeholder(self) -> None:
        try:
            model_id = self.query_one("#set-model", Input).value.strip()
            try:
                ctx_override = self._parse_context_window_input()
            except ValueError:
                ctx_override = None
            self.query_one("#set-max-tokens", Input).placeholder = (
                self._max_tokens_placeholder(model_id, ctx_override)
            )
        except Exception:
            pass

    def _parse_context_window_input(self) -> int | None:
        raw_ctx = (
            self.query_one("#set-context-window", Input)
            .value.strip()
            .replace(",", "")
            .replace("_", "")
        )
        if not raw_ctx:
            return None
        val = int(raw_ctx)
        if val < 1024:
            raise ValueError("Context window must be at least 1024 tokens.")
        return val

    def _parse_max_tokens_input(self) -> int | None:
        raw_max = (
            self.query_one("#set-max-tokens", Input)
            .value.strip()
            .replace(",", "")
            .replace("_", "")
        )
        if not raw_max:
            return None
        val = int(raw_max)
        if val < 64:
            raise ValueError("Max output tokens must be at least 64.")
        return val

    def _capture_current_profile_from_inputs(self, *, strict: bool = True) -> ProviderProfile:
        prof = self._current_profile()
        name = self.query_one("#set-provider-name", Input).value.strip()
        proto_val = self.query_one("#set-provider", Select).value
        proto: ProviderType = str(proto_val) if not _is_blank_select_value(proto_val) else prof.provider  # type: ignore[assignment]
        base_url = self.query_one("#set-base-url", Input).value.strip()
        secret_ref = self.query_one("#set-secret-ref", Input).value.strip()
        model_id = self.query_one("#set-model", Input).value.strip()
        ctx_override = self._parse_context_window_input()
        max_tokens = self._parse_max_tokens_input()
        timeout_s = float(self.query_one("#set-timeout", Input).value.strip())
        compaction = float(self.query_one("#set-compaction", Input).value.strip())
        thinking_enabled = bool(self.query_one("#set-thinking-enabled", Switch).value)
        show_thinking = bool(self.query_one("#set-show-thinking", Switch).value)
        stream_enabled = bool(self.query_one("#set-stream-enabled", Switch).value)
        effort_val = self.query_one("#set-reasoning-effort", Select).value
        effort = str(effort_val) if not _is_blank_select_value(effort_val) else prof.reasoning_effort
        budget = int(self.query_one("#set-thinking-budget", Input).value.strip() or "0")

        if not name:
            if strict:
                raise ValueError("Provider profile name cannot be empty.")
            name = prof.name
        if not model_id:
            if strict:
                raise ValueError("Model ID cannot be empty.")
            model_id = prof.active_model

        updated_models = [m.model_copy(deep=True) for m in prof.models]
        found = False
        for idx, existing in enumerate(updated_models):
            if existing.model_id == model_id:
                updated_models[idx] = ModelEntry(
                    model_id=model_id,
                    context_window_tokens=ctx_override,
                    max_tokens=existing.max_tokens,
                )
                found = True
                break
        if not found:
            updated_models.append(
                ModelEntry(model_id=model_id, context_window_tokens=ctx_override)
            )

        updated = ProviderProfile(
            id=prof.id,
            name=name,
            provider=proto,
            base_url=base_url,
            api_key_ref=secret_ref,
            models=updated_models,
            active_model=model_id,
            timeout_seconds=timeout_s,
            max_tokens=max_tokens,
            compaction_threshold=compaction,
            thinking_enabled=thinking_enabled,
            reasoning_effort=effort,  # type: ignore[arg-type]
            thinking_budget_tokens=budget,
            show_thinking=show_thinking,
            stream_enabled=stream_enabled,
        )
        for idx, item in enumerate(self._profiles):
            if item.id == prof.id:
                self._profiles[idx] = updated
                break
        return updated

    def _refresh_profile_selector(self) -> None:
        sel = self.query_one("#set-profile-select", Select)
        with sel.prevent(Select.Changed):
            sel.set_options(self._profile_options())
            sel.value = self._selected_profile_id

    def _refresh_model_selector(self, prof: ProviderProfile) -> None:
        msel = self.query_one("#set-model-select", Select)
        with msel.prevent(Select.Changed):
            msel.set_options(self._model_options(prof))
            msel.value = prof.active_model
        self.query_one("#set-models-summary", Static).update(self._format_models_summary(prof))

    def _load_profile_into_inputs(self, prof: ProviderProfile) -> None:
        self._syncing_fields = True
        try:
            self._selected_profile_id = prof.id
            self._refresh_profile_selector()
            self.query_one("#set-provider-name", Input).value = prof.name
            proto_sel = self.query_one("#set-provider", Select)
            with proto_sel.prevent(Select.Changed):
                proto_sel.value = prof.provider
            self.query_one("#set-base-url", Input).value = prof.base_url
            self.query_one("#set-secret-ref", Input).value = prof.api_key_ref
            self._refresh_model_selector(prof)
            active_entry = prof.get_model_entry() or prof.models[0]
            self.query_one("#set-model", Input).value = active_entry.model_id
            self.query_one("#set-context-window", Input).value = (
                str(active_entry.context_window_tokens)
                if active_entry.context_window_tokens is not None
                else ""
            )
            max_inp = self.query_one("#set-max-tokens", Input)
            max_inp.value = str(prof.max_tokens) if prof.max_tokens is not None else ""
            max_inp.placeholder = self._max_tokens_placeholder(
                active_entry.model_id, active_entry.context_window_tokens
            )
            self.query_one("#set-timeout", Input).value = str(prof.timeout_seconds)
            self.query_one("#set-compaction", Input).value = str(prof.compaction_threshold)
            self.query_one("#set-thinking-enabled", Switch).value = prof.thinking_enabled
            self.query_one("#set-show-thinking", Switch).value = prof.show_thinking
            self.query_one("#set-stream-enabled", Switch).value = prof.stream_enabled
            effort_sel = self.query_one("#set-reasoning-effort", Select)
            with effort_sel.prevent(Select.Changed):
                effort_sel.value = prof.reasoning_effort
            self.query_one("#set-thinking-budget", Input).value = str(prof.thinking_budget_tokens)
        finally:
            self._syncing_fields = False
        self._reset_discovered_models()

    def _reset_discovered_models(self) -> None:
        self._discovered_models = []
        self._discovered_by_id = {}
        try:
            sel = self.query_one("#set-fetched-model-select", Select)
            _clear_select_options(sel)
            status = self.query_one("#set-fetch-status", Static)
            status.remove_class("fetch-error", "fetch-ok")
            status.update("")
            self.query_one("#set-fetched-model-details", Static).update(
                "No API model selected yet. Click 'Fetch Models from API' to load available models and token limits."
            )
            self.query_one("#btn-add-all-fetched", Button).disabled = True
        except NoMatches:
            pass

    def _apply_discovered_model_to_inputs(self, info: DiscoveredModel) -> None:
        self._syncing_fields = True
        try:
            self.query_one("#set-model", Input).value = info.model_id
            self.query_one("#set-context-window", Input).value = (
                str(info.context_window_tokens)
                if info.context_window_tokens is not None
                else ""
            )
            if info.max_output_tokens is not None:
                self.query_one("#set-max-tokens", Input).value = str(info.max_output_tokens)
            self.query_one("#set-fetched-model-details", Static).update(
                format_discovered_model_details(info)
            )
            self._refresh_max_tokens_placeholder()
        finally:
            self._syncing_fields = False

    async def _fetch_models_from_api(self) -> None:
        try:
            status = self.query_one("#set-fetch-status", Static)
            fetch_btn = self.query_one("#btn-fetch-models", Button)
        except NoMatches:
            return

        proto_val = self.query_one("#set-provider", Select).value
        proto_str = str(proto_val) if not _is_blank_select_value(proto_val) else self._current_profile().provider
        proto: ProviderType = proto_str if proto_str in ("openai", "anthropic", "gemini") else "openai"  # type: ignore[assignment]
        base_url = self.query_one("#set-base-url", Input).value.strip()
        secret_ref = self.query_one("#set-secret-ref", Input).value.strip()
        try:
            timeout_s = float(self.query_one("#set-timeout", Input).value.strip() or "20")
        except ValueError:
            timeout_s = 20.0

        status.remove_class("fetch-error", "fetch-ok")
        status.update(f"Fetching model list from {sanitize_terminal_text(base_url)}/models ...")
        fetch_btn.disabled = True
        try:
            try:
                api_key = self._vault.resolve_text(secret_ref) if secret_ref else ""
            except SecretNotFoundError:
                # Local servers (llama.cpp, Ollama, LM Studio, vLLM) need no key; if the server
                # does require one, its 401/403 response is reported below instead.
                api_key = ""
            models = await fetch_provider_models(
                provider=proto,
                base_url=base_url,
                api_key=api_key,
                timeout_seconds=min(max(timeout_s, 5.0), 30.0),
            )
            if not self.is_mounted:
                return
            self._discovered_models = models
            self._discovered_by_id = {m.model_id: m for m in models}
            sel = self.query_one("#set-fetched-model-select", Select)
            if not models:
                _clear_select_options(sel)
                self.query_one("#btn-add-all-fetched", Button).disabled = True
                status.add_class("fetch-error")
                status.update(
                    f"API returned 0 models from {sanitize_terminal_text(base_url)}/models."
                )
                return

            options = [(format_discovered_model_option(m), m.model_id) for m in models]
            with sel.prevent(Select.Changed):
                sel.set_options(options)
                sel.value = models[0].model_id
            self._apply_discovered_model_to_inputs(models[0])
            self.query_one("#btn-add-all-fetched", Button).disabled = False
            status.add_class("fetch-ok")
            status.update(
                f"Fetched {len(models)} model(s) from API. Pick a model below or click '+ Add All Fetched'."
            )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if not self.is_mounted:
                return
            detail = sanitize_terminal_text(
                self._vault.redact(
                    format_api_error(exc, provider=proto, url=f"{base_url.rstrip('/')}/models")
                )
            )
            status.add_class("fetch-error")
            status.update(f"Failed fetching models: {detail}")
        finally:
            if self.is_mounted:
                try:
                    self.query_one("#btn-fetch-models", Button).disabled = False
                except NoMatches:
                    pass

    def on_unmount(self) -> None:
        if self._fetch_models_task is not None and not self._fetch_models_task.done():
            self._fetch_models_task.cancel()

    def _new_unique_profile_id(self, base_name: str, server_type: ProviderType) -> str:
        base = slugify_provider_id(base_name, fallback=f"{server_type}-provider")
        existing = {p.id for p in self._profiles}
        if base not in existing:
            return base
        idx = 2
        while f"{base}-{idx}" in existing:
            idx += 1
        return f"{base}-{idx}"

    def on_select_changed(self, event: Select.Changed) -> None:
        if self._syncing_fields or _is_blank_select_value(event.value):
            return
        if event.select.value != event.value:
            return
        err = self.query_one("#settings-error", Static)
        sid = event.select.id
        if sid == "set-profile-select":
            target_id = str(event.value)
            if target_id == self._selected_profile_id:
                return
            try:
                self._capture_current_profile_from_inputs(strict=False)
                err.update("")
            except Exception as exc:
                err.update(f"Fix current provider before switching: {sanitize_terminal_text(str(exc))}")
                with event.select.prevent(Select.Changed):
                    event.select.value = self._selected_profile_id
                return
            for prof in self._profiles:
                if prof.id == target_id:
                    self._load_profile_into_inputs(prof)
                    break
        elif sid == "set-model-select":
            chosen_model = str(event.value)
            prof = self._current_profile()
            entry = prof.get_model_entry(chosen_model)
            if entry is None:
                return
            prof.active_model = entry.model_id
            self._syncing_fields = True
            try:
                self.query_one("#set-model", Input).value = entry.model_id
                self.query_one("#set-context-window", Input).value = (
                    str(entry.context_window_tokens)
                    if entry.context_window_tokens is not None
                    else ""
                )
                self.query_one("#set-models-summary", Static).update(
                    self._format_models_summary(prof)
                )
                self._refresh_max_tokens_placeholder()
            finally:
                self._syncing_fields = False
        elif sid == "set-fetched-model-select":
            chosen = str(event.value)
            info = self._discovered_by_id.get(chosen)
            if info is not None:
                self._apply_discovered_model_to_inputs(info)

    def action_cancel_modal(self) -> None:
        self.dismiss(None)

    def on_input_changed(self, event: Any) -> None:
        if self._syncing_fields:
            return
        if getattr(event, "input", None) is not None and event.input.id in ("set-model", "set-context-window"):
            self._refresh_max_tokens_placeholder()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        err = self.query_one("#settings-error", Static)
        err.update("")

        if bid == "cancel":
            self.dismiss(None)
            return

        if bid == "defaults":
            proto_val = self.query_one("#set-provider", Select).value
            proto = str(proto_val) if not _is_blank_select_value(proto_val) else "openai"
            if proto in DEFAULT_ENDPOINTS:
                self.query_one("#set-base-url", Input).value = DEFAULT_ENDPOINTS[proto]  # type: ignore[index]
                self.query_one("#set-model", Input).value = DEFAULT_MODELS[proto]  # type: ignore[index]
                self.query_one("#set-secret-ref", Input).value = f"${{secret:{DEFAULT_SECRETS[proto]}}}"  # type: ignore[index]
                self.query_one("#set-context-window", Input).value = ""
                self.query_one("#set-max-tokens", Input).value = ""
                self._refresh_max_tokens_placeholder()
            return

        if bid == "btn-add-provider":
            try:
                self._capture_current_profile_from_inputs(strict=False)
            except Exception as exc:
                err.update(f"Validation error: {sanitize_terminal_text(str(exc))}")
                return
            proto_val = self.query_one("#set-provider", Select).value
            raw_proto = str(proto_val) if not _is_blank_select_value(proto_val) else "openai"
            new_proto: ProviderType = (
                raw_proto if raw_proto in ("openai", "anthropic", "gemini") else "openai"  # type: ignore[assignment]
            )
            same_type_count = sum(1 for p in self._profiles if p.provider == new_proto)
            base_label = DEFAULT_PROVIDER_NAMES[new_proto].replace(" Default", "")
            new_name = f"{base_label} Provider {same_type_count + 1}"
            new_id = self._new_unique_profile_id(new_name, new_proto)
            new_prof = ProviderProfile(
                id=new_id,
                name=new_name,
                provider=new_proto,
                base_url=DEFAULT_ENDPOINTS[new_proto],
                api_key_ref=f"${{secret:{DEFAULT_SECRETS[new_proto]}}}",
                models=[ModelEntry(model_id=DEFAULT_MODELS[new_proto])],
                active_model=DEFAULT_MODELS[new_proto],
            )
            self._profiles.append(new_prof)
            self._load_profile_into_inputs(new_prof)
            return

        if bid == "btn-del-provider":
            if len(self._profiles) <= 1:
                err.update("Cannot delete the last remaining AI provider profile.")
                return
            self._profiles = [p for p in self._profiles if p.id != self._selected_profile_id]
            self._load_profile_into_inputs(self._profiles[0])
            return

        if bid == "btn-fetch-models":
            if self._fetch_models_task is not None and not self._fetch_models_task.done():
                self._fetch_models_task.cancel()
            self._fetch_models_task = asyncio.create_task(self._fetch_models_from_api())
            return

        if bid == "btn-add-all-fetched":
            if not self._discovered_models:
                err.update("Fetch models from the API first before importing.")
                return
            prof = self._current_profile()
            selected_val = self.query_one("#set-fetched-model-select", Select).value
            selected_id = str(selected_val) if not _is_blank_select_value(selected_val) else self._discovered_models[0].model_id
            for info in self._discovered_models:
                prof.upsert_model(
                    info.model_id,
                    context_window_tokens=info.context_window_tokens,
                    max_tokens=info.max_output_tokens,
                    activate=(info.model_id == selected_id),
                )
            self._syncing_fields = True
            try:
                self._refresh_profile_selector()
                self._refresh_model_selector(prof)
                status = self.query_one("#set-fetch-status", Static)
                status.remove_class("fetch-error")
                status.add_class("fetch-ok")
                status.update(
                    f"Added/updated {len(self._discovered_models)} fetched model(s) on '{sanitize_terminal_text(prof.name)}'."
                )
            finally:
                self._syncing_fields = False
            return

        if bid == "btn-upsert-model":
            try:
                prof = self._current_profile()
                model_id = self.query_one("#set-model", Input).value.strip()
                if not model_id:
                    raise ValueError("Model ID cannot be empty.")
                ctx_override = self._parse_context_window_input()
                max_out = self._parse_max_tokens_input()
                discovered = self._discovered_by_id.get(model_id)
                if ctx_override is None and discovered is not None:
                    ctx_override = discovered.context_window_tokens
                if max_out is None and discovered is not None:
                    max_out = discovered.max_output_tokens
                prof.upsert_model(
                    model_id,
                    context_window_tokens=ctx_override,
                    max_tokens=max_out,
                    activate=True,
                )
                self._syncing_fields = True
                try:
                    self._refresh_profile_selector()
                    self._refresh_model_selector(prof)
                finally:
                    self._syncing_fields = False
            except Exception as exc:
                err.update(f"Validation error: {sanitize_terminal_text(str(exc))}")
            return

        if bid == "btn-del-model":
            prof = self._current_profile()
            if len(prof.models) <= 1:
                err.update("A provider profile must keep at least one model ID.")
                return
            target_model = self.query_one("#set-model", Input).value.strip() or prof.active_model
            if not prof.remove_model(target_model):
                err.update(f"Model '{sanitize_terminal_text(target_model)}' was not found on this provider.")
                return
            self._load_profile_into_inputs(prof)
            return

        if bid != "save":
            return

        try:
            active_prof = self._capture_current_profile_from_inputs(strict=True)
            approval_policy = str(self.query_one("#set-approval-policy", Select).value)
            shell_timeout = float(self.query_one("#set-shell-timeout", Input).value.strip())
            workspace_raw = self.query_one("#set-workspace", Input).value.strip()
            canon_ws = canonicalize_workspace(workspace_raw)
            tool_timeout = float(self.query_one("#set-tool-timeout", Input).value.strip())
            tool_mem = int(self.query_one("#set-tool-mem", Input).value.strip())
            scrollback = int(self.query_one("#set-scrollback", Input).value.strip())

            new_windows = dict(self._settings.model_context_windows)
            active_entry = active_prof.get_model_entry()
            if active_entry is not None and active_entry.context_window_tokens is not None:
                new_windows[active_entry.model_id] = active_entry.context_window_tokens

            new_settings = HarnessSettings(
                llm=active_prof.to_provider_settings(custom_registry=new_windows),
                providers=[p.model_copy(deep=True) for p in self._profiles],
                active_provider_id=active_prof.id,
                model_context_windows=new_windows,
                default_mode=self._settings.default_mode,
                approval_policy=approval_policy,  # type: ignore[arg-type]
                shell_timeout_seconds=shell_timeout,
                tool_timeout_seconds=tool_timeout,
                tool_max_memory_mb=tool_mem,
                max_scrollback_lines=scrollback,
                max_in_memory_thinking_turns=self._settings.max_in_memory_thinking_turns,
            )
        except Exception as exc:
            err.update(f"Validation error: {sanitize_terminal_text(str(exc))}")
            return

        self.dismiss({"settings": new_settings, "workspace": canon_ws})

class SecretsModal(ModalScreen[bool]):
    """Zero-secret TUI vault manager (add/update/delete secret keys; never displays values)."""

    BINDINGS = [Binding("escape", "cancel_modal", "Close", show=False)]

    DEFAULT_CSS = """
    SecretsModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #sec-box {
        width: 78;
        max-width: 95%;
        max-height: 85%;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #sec-list-scroll {
        height: 10;
        border: solid #334155;
        padding: 1;
        margin: 1 0;
    }
    #sec-list {
        height: auto;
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
        self._pending_delete_key: str | None = None

    def _render_keys(self) -> str:
        keys = self._vault.list_keys()
        if not keys:
            return "No secrets stored yet. Add one below (e.g., OPENAI_API_KEY)."
        return "\n".join(
            f"  - {sanitize_terminal_text(k)}   (reference as ${{secret:{sanitize_terminal_text(k)}}})"
            for k in keys
        )

    def compose(self) -> ComposeResult:
        with Vertical(id="sec-box"):
            yield Label("VAULTED SECRETS MANAGER (VALUES ARE NEVER SHOWN)", markup=False)
            with VerticalScroll(id="sec-list-scroll"):
                yield Static(self._render_keys(), id="sec-list", markup=False)
            yield Input(placeholder="Secret key name (e.g. OPENAI_API_KEY)", id="sec-key")
            yield Input(placeholder="Secret value (masked)", password=True, id="sec-val")
            yield Static("", id="sec-status", markup=False)
            with Horizontal(id="sec-actions"):
                yield Button("Save Secret", id="save", variant="success")
                yield Button("Delete Key", id="delete", variant="error")
                yield Button("Close", id="close")

    def action_cancel_modal(self) -> None:
        self.dismiss(True)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "close":
            self.dismiss(True)
            return
        key = self.query_one("#sec-key", Input).value.strip()
        val = self.query_one("#sec-val", Input).value
        status = self.query_one("#sec-status", Static)

        if event.button.id == "save":
            self._pending_delete_key = None
            if not key or not val:
                status.update("Both secret key name and value are required.")
                return
            try:
                self._vault.set_secret(key, val)
                self.query_one("#sec-val", Input).value = ""
                self.query_one("#sec-list", Static).update(self._render_keys())
                safe_key = sanitize_terminal_text(key)
                status.update(
                    f"Stored secret '{safe_key}' securely. Reference as ${{secret:{safe_key}}}."
                )
            except Exception as exc:
                status.update(f"Error: {sanitize_terminal_text(self._vault.redact(str(exc)))}")
        elif event.button.id == "delete":
            if not key:
                self._pending_delete_key = None
                status.update("Enter the secret key name to delete.")
                return
            safe_key = sanitize_terminal_text(key)
            if self._pending_delete_key != key:
                self._pending_delete_key = key
                status.update(
                    f"Click 'Delete Key' again to confirm permanently deleting '{safe_key}'."
                )
                return
            self._pending_delete_key = None
            try:
                removed = self._vault.delete_secret(key)
                self.query_one("#sec-list", Static).update(self._render_keys())
                status.update(f"Deleted '{safe_key}'." if removed else f"Key '{safe_key}' not found.")
            except Exception as exc:
                status.update(f"Error: {sanitize_terminal_text(self._vault.redact(str(exc)))}")


class ModePickerModal(ModalScreen[dict[str, Any] | str | None]):
    """Interactive Modes Manager: create/delete modes, edit system prompts, and toggle tools/skills/MCPs."""

    BINDINGS = [
        Binding("escape", "close_modal", "Close", show=False),
    ]

    DEFAULT_CSS = """
    ModePickerModal {
        align: center middle;
        background: rgba(8, 13, 25, 0.90);
    }
    #modes-box {
        width: 118;
        max-width: 96%;
        height: 88%;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #modes-header {
        height: auto;
        align-vertical: middle;
        margin-bottom: 1;
    }
    #modes-title {
        width: 1fr;
        color: #f8fafc;
        text-style: bold;
    }
    #modes-body {
        height: 1fr;
        width: 100%;
    }
    #modes-list-pane {
        width: 44;
        height: 100%;
        border: solid #1e293b;
        background: #0b1120;
        padding: 1;
        margin-right: 1;
    }
    #modes-scroll {
        height: 1fr;
        margin-top: 1;
    }
    .mode-row {
        height: auto;
        margin-bottom: 0;
        align-vertical: middle;
    }
    .mode-del-btn {
        min-width: 6;
        width: 7;
        margin-right: 1;
    }
    .mode-select-btn {
        width: 1fr;
        min-width: 12;
        margin-right: 1;
    }
    .mode-use-btn {
        min-width: 7;
        width: 8;
    }
    #mode-detail-scroll {
        width: 1fr;
        height: 100%;
        border: solid #1e293b;
        background: #0b1120;
        padding: 1 2;
    }
    .section-heading {
        color: #7dd3fc;
        text-style: bold;
        margin-top: 1;
    }
    .mode-submeta {
        color: #94a3b8;
        margin-bottom: 1;
    }
    #mcp-json-input { height: 12; min-height: 8; border: round #334155; }
    #mode-prompt-input, #create-mode-prompt {
        height: 6;
        min-height: 5;
        border: round #334155;
        background: #0f172a;
        color: #f8fafc;
        margin-bottom: 1;
    }
    .toggle-row {
        height: auto;
        align-vertical: middle;
        margin-bottom: 0;
        padding: 0 0;
    }
    .toggle-label {
        width: 1fr;
        margin-left: 1;
        color: #e2e8f0;
    }
    .mcp-tool-row {
        height: auto;
        align-vertical: middle;
        margin-left: 4;
        margin-bottom: 0;
        padding: 0 0;
    }
    .mcp-tool-label {
        width: 1fr;
        margin-left: 1;
        color: #cbd5e1;
    }
    .skill-add-row {
        height: auto;
        margin-top: 0;
        margin-bottom: 1;
        align-vertical: middle;
    }
    .skill-add-row Input {
        width: 1fr;
        margin-right: 1;
    }
    .mini-btn {
        min-width: 8;
        margin-left: 1;
    }
    .inline-add-row {
        height: auto;
        margin-top: 1;
        margin-bottom: 1;
        align-vertical: middle;
    }
    .inline-add-row Input {
        width: 1fr;
        margin-right: 1;
    }
    #modes-footer {
        height: auto;
        margin-top: 1;
        align-vertical: middle;
    }
    #modes-status {
        width: 1fr;
        color: #86efac;
    }
    #modes-footer Button {
        margin-left: 1;
    }
    .editor-header-row {
        height: auto;
        align-vertical: middle;
        margin-bottom: 1;
    }
    .editor-header-row Label {
        width: 1fr;
        color: #f8fafc;
        text-style: bold;
    }
    .editor-header-row Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        modes: list[ModeMetadata],
        active_name: str,
        *,
        mode_manager: Any | None = None,
    ) -> None:
        super().__init__()
        self._mode_manager = mode_manager
        self._modes: list[ModeMetadata] = list(modes)
        self._active_name = active_name
        self._selected_mode: str = active_name
        self._creating: bool = False
        self._changed: bool = False
        self._active_mode_modified: bool = False
        self._deleted_active_mode: bool = False
        # Safe index maps so resource names with dots/special chars never break Textual CSS IDs
        self._tool_switch_map: dict[str, tuple[str, str]] = {}
        self._skill_switch_map: dict[str, str] = {}
        self._mcp_switch_map: dict[str, str] = {}
        self._skill_delete_map: dict[str, str] = {}
        self._mcp_delete_map: dict[str, str] = {}
        self._mcp_tool_switch_map: dict[str, str] = {}
        self._mcp_server_tool_switches: dict[str, list[str]] = {}

    def _refresh_modes_cache(self) -> None:
        if self._mode_manager is not None:
            self._modes = list(self._mode_manager.list_modes())
            self._active_name = self._mode_manager.active_mode.metadata.name
        names = [m.name for m in self._modes]
        if self._selected_mode not in names and names:
            self._selected_mode = self._active_name if self._active_name in names else names[0]

    def _get_inventory(self, mode_name: str) -> ModeResourceInventory | None:
        if self._mode_manager is not None:
            try:
                return self._mode_manager.get_mode_inventory(mode_name)
            except Exception:
                return None
        for meta in self._modes:
            if meta.name == mode_name:
                return ModeResourceInventory(
                    name=meta.name,
                    description=meta.description,
                    immutable=meta.immutable,
                    has_override=False,
                    system_prompt="",
                    tools=[],
                    skills=[],
                    mcp_servers=[],
                )
        return None

    def _build_mode_list_widgets(self) -> list[Any]:
        rows: list[Any] = []
        for mode in self._modes:
            is_active = mode.name == self._active_name
            is_selected = (not self._creating) and (mode.name == self._selected_mode)
            marker = " *" if is_active else ""
            tag = " [built-in]" if mode.immutable else ""
            del_btn = Button(
                "Del",
                id=f"del-mode--{mode.name}",
                variant="error",
                disabled=mode.immutable or self._mode_manager is None,
                classes="mode-del-btn",
            )
            sel_btn = Button(
                f"{mode.name}{marker}{tag}",
                id=f"select-mode--{mode.name}",
                variant="primary" if is_selected else "default",
                classes="mode-select-btn",
            )
            use_btn = Button(
                "Active" if is_active else "Use",
                id=f"pick-{mode.name}",
                disabled=is_active,
                variant="success" if not is_active else "default",
                classes="mode-use-btn",
            )
            rows.append(Horizontal(del_btn, sel_btn, use_btn, classes="mode-row"))
        return rows

    def _build_create_widgets(self) -> list[Any]:
        return [
            Label("CREATE NEW MODE", classes="section-heading"),
            Static(
                "Define a custom mode manually. Mode names must use lowercase letters, digits, '-' or '_'.",
                classes="mode-submeta",
            ),
            Static("Mode Name:", classes="section-heading"),
            Input(placeholder="e.g. docs-researcher", id="create-mode-name"),
            Static("Description:", classes="section-heading"),
            Input(placeholder="Short summary of what this mode does", id="create-mode-desc"),
            Static("System Prompt:", classes="section-heading"),
            TextArea(
                "You are a focused EM Harness custom assistant.",
                id="create-mode-prompt",
            ),
            Static("Enable Built-in Tools (no MCP server required):", classes="section-heading"),
            Horizontal(
                Switch(value=True, id="create-tool-markitdown"),
                Static("markitdown  (convert workspace files & URLs to Markdown)", classes="toggle-label"),
                classes="toggle-row",
            ),
            Horizontal(
                Switch(value=False, id="create-tool-fetch"),
                Static("fetch       (fetch HTTP/HTTPS web pages as Markdown)", classes="toggle-label"),
                classes="toggle-row",
            ),
            Horizontal(
                Switch(value=False, id="create-tool-shell"),
                Static("shell       (run shell commands inside workspace)", classes="toggle-label"),
                classes="toggle-row",
            ),
            Horizontal(
                Switch(value=False, id="create-tool-filesystem"),
                Static("filesystem  (built-in workspace read/write/search tools)", classes="toggle-label"),
                classes="toggle-row",
            ),
        ]

    def _build_editor_widgets(self) -> list[Any]:
        self._tool_switch_map.clear()
        self._skill_switch_map.clear()
        self._mcp_switch_map.clear()
        self._skill_delete_map.clear()
        self._mcp_delete_map.clear()
        self._mcp_tool_switch_map.clear()
        self._mcp_server_tool_switches.clear()

        inv = self._get_inventory(self._selected_mode)
        if inv is None:
            return [Static("Select a mode on the left to inspect or configure it.")]

        is_active = inv.name == self._active_name
        kind_tag = "built-in" if inv.immutable else "custom"
        header_children: list[Any] = [
            Label(f"MODE: {sanitize_terminal_text(inv.name)}  [{kind_tag}]", markup=False),
            Button(
                "Active" if is_active else "Switch to Mode",
                id=f"switch-detail--{inv.name}",
                variant="success" if not is_active else "default",
                disabled=is_active,
            ),
        ]
        if inv.immutable and inv.has_override and self._mode_manager is not None:
            header_children.append(
                Button("Reset Default", id="btn-reset-mode", variant="warning")
            )

        widgets: list[Any] = [
            Horizontal(*header_children, classes="editor-header-row"),
            Static("Description:", classes="section-heading"),
            Input(
                value=inv.description,
                placeholder="Mode description",
                id="mode-desc-input",
            ),
            Static("System Prompt:", classes="section-heading"),
            TextArea(inv.system_prompt, id="mode-prompt-input"),
        ]

        # Tools toggle section (built-in & custom tools; MCP server tools are listed under each MCP server)
        non_mcp_tools = [t for t in inv.tools if not t[1].startswith("mcp:")]
        widgets.append(
            Static(
                f"Tools ({len(non_mcp_tools)} built-in/custom — toggle ON/OFF):",
                classes="section-heading",
            )
        )
        if not non_mcp_tools:
            widgets.append(Static("No built-in or custom tools registered for this mode.", classes="mode-submeta"))
        else:
            for idx, (tool_name, source_tag, is_enabled) in enumerate(non_mcp_tools):
                sw_id = f"tool-sw--{idx}"
                self._tool_switch_map[sw_id] = (tool_name, source_tag)
                widgets.append(
                    Horizontal(
                        Switch(value=is_enabled, id=sw_id),
                        Static(
                            f"{sanitize_terminal_text(tool_name)}  ({source_tag})",
                            classes="toggle-label",
                            markup=False,
                        ),
                        classes="toggle-row",
                    )
                )

        # Skills toggle + Agent Skills (SKILL.md) add section
        bundle = (
            self._mode_manager.load_mode(self._selected_mode)
            if self._mode_manager is not None
            else None
        )
        widgets.append(
            Static(
                f"Skills ({len(inv.skills)} configured — Agent Skills SKILL.md standard):",
                classes="section-heading",
            )
        )
        if not inv.skills:
            widgets.append(Static("No skills added yet for this mode.", classes="mode-submeta"))
        else:
            for idx, (skill_name, is_enabled) in enumerate(inv.skills):
                sw_id = f"skill-sw--{idx}"
                del_id = f"del-skill--{idx}"
                self._skill_switch_map[sw_id] = skill_name
                self._skill_delete_map[del_id] = skill_name
                skill_detail = sanitize_terminal_text(skill_name)
                if bundle is not None and skill_name in bundle.skills:
                    spec = extract_skill_spec(skill_name, bundle.skills[skill_name])
                    desc_preview = sanitize_terminal_text(spec.description)
                    if len(desc_preview) > 58:
                        desc_preview = desc_preview[:55].rstrip() + "..."
                    line_note = (
                        f"{spec.line_count}L (>500 rec)"
                        if spec.line_count > 500
                        else f"{spec.line_count}L"
                    )
                    skill_detail = f"{sanitize_terminal_text(skill_name)}  [{line_note}] — {desc_preview}"
                widgets.append(
                    Horizontal(
                        Switch(value=is_enabled, id=sw_id),
                        Static(skill_detail, classes="toggle-label", markup=False),
                        Button("Del", id=del_id, variant="error", classes="mini-btn"),
                        classes="toggle-row",
                    )
                )
        if self._mode_manager is not None:
            widgets.append(
                Static(
                    "Best practices: kebab-case name, trigger-focused description (what & when to use), "
                    "SKILL.md <=500 lines, progressive disclosure via read_skill.",
                    classes="mode-submeta",
                    markup=False,
                )
            )
            widgets.append(
                Horizontal(
                    Input(
                        placeholder="Skill name (kebab-case, optional for URL/dir)",
                        id="new-skill-name",
                    ),
                    Input(
                        placeholder="Description: what it does & when to use it (optional if in SKILL.md)",
                        id="new-skill-desc",
                    ),
                    classes="inline-add-row",
                )
            )
            widgets.append(
                Horizontal(
                    Input(
                        placeholder="SKILL.md Markdown, GitHub/http(s):// URL, or local skill dir/file path",
                        id="new-skill-body",
                    ),
                    Button("+ Add Skill", id="btn-add-skill", variant="default"),
                    classes="skill-add-row",
                )
            )

        # MCP servers JSON configuration (single source of truth)
        if self._mode_manager is not None and bundle is not None:
            entries = {
                name: cfg.model_dump(mode="json", exclude_defaults=True, exclude_none=True)
                for name, cfg in bundle.mcp_servers.items()
            }
            widgets.append(
                Static(
                    "MCP Servers Configuration (mcpServers.json — save replaces this mode's server list):",
                    classes="section-heading",
                )
            )
            widgets.append(
                TextArea(
                    json.dumps({"mcpServers": entries}, indent=2, ensure_ascii=False),
                    id="mcp-json-input",
                )
            )
            widgets.append(
                Static(
                    'Example: {"mcpServers": {"memory": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-memory"]}}}',
                    markup=False,
                    classes="mode-submeta",
                )
            )
            widgets.append(Button("Save MCP JSON", id="btn-save-mcp-json"))

        # Loaded MCP servers & per-tool ON/OFF toggles
        widgets.append(
            Static(
                f"MCP Servers & Tools ({len(inv.mcp_servers)} configured — toggle servers & individual tools ON/OFF):",
                classes="section-heading",
            )
        )
        if not inv.mcp_servers:
            widgets.append(
                Static(
                    "No MCP servers configured. Add entries to mcpServers JSON above and click Save MCP JSON.",
                    classes="mode-submeta",
                )
            )
        else:
            for idx, mcp_entry in enumerate(inv.mcp_servers):
                if len(mcp_entry) >= 4:
                    srv_name, summary, is_enabled, srv_tools = mcp_entry
                else:
                    srv_name, summary, is_enabled = mcp_entry[:3]  # type: ignore[misc]
                    srv_tools = []
                sw_id = f"mcp-sw--{idx}"
                del_id = f"del-mcp--{idx}"
                self._mcp_switch_map[sw_id] = srv_name
                self._mcp_delete_map[del_id] = srv_name
                server_tool_entries = inv.mcp_server_tools.get(srv_name, [])
                tool_count = len(server_tool_entries) or len(srv_tools)
                enabled_tool_count = (
                    sum(1 for _tn, _td, ton in server_tool_entries if ton)
                    if server_tool_entries
                    else tool_count
                )
                tools_badge = (
                    f"  · {enabled_tool_count}/{tool_count} tool(s) ON"
                    if tool_count > 0
                    else ""
                )
                widgets.append(
                    Horizontal(
                        Switch(value=is_enabled, id=sw_id),
                        Static(
                            f"{sanitize_terminal_text(srv_name)}  [{sanitize_terminal_text(summary[:44])}]{sanitize_terminal_text(tools_badge)}",
                            classes="toggle-label",
                            markup=False,
                        ),
                        Button("Del", id=del_id, variant="error", classes="mini-btn"),
                        classes="toggle-row",
                    )
                )
                if self._mode_manager is not None and self._selected_mode == self._active_name:
                    status = self._mode_manager.mcp_manager.server_statuses.get(srv_name)
                    if status and status.error:
                        error = self._mode_manager.vault.redact(status.error)
                        widgets.append(
                            Static(
                                f"  └ Error: {sanitize_terminal_text(error)}",
                                classes="mode-submeta",
                                markup=False,
                            )
                        )
                if server_tool_entries:
                    tool_sw_ids: list[str] = []
                    for tidx, (t_name, t_desc, t_enabled) in enumerate(server_tool_entries):
                        tsw_id = f"mcp-tool-sw--{idx}--{tidx}"
                        self._mcp_tool_switch_map[tsw_id] = t_name
                        tool_sw_ids.append(tsw_id)
                        short_desc = sanitize_terminal_text(t_desc)
                        if len(short_desc) > 54:
                            short_desc = short_desc[:51].rstrip() + "..."
                        desc_part = f" — {short_desc}" if short_desc else ""
                        widgets.append(
                            Horizontal(
                                Switch(value=t_enabled, id=tsw_id, disabled=not is_enabled),
                                Static(
                                    f"└ {sanitize_terminal_text(t_name)}{desc_part}",
                                    classes="mcp-tool-label",
                                    markup=False,
                                ),
                                classes="mcp-tool-row",
                            )
                        )
                    self._mcp_server_tool_switches[srv_name] = tool_sw_ids
                elif not is_enabled:
                    widgets.append(
                        Static(
                            "  └ Server disabled — toggle ON and save to load tools.",
                            classes="mode-submeta",
                            markup=False,
                        )
                    )
                elif self._selected_mode != self._active_name:
                    widgets.append(
                        Static(
                            "  └ Switch to this mode to load server and toggle its tools.",
                            classes="mode-submeta",
                            markup=False,
                        )
                    )
                else:
                    widgets.append(
                        Static(
                            "  └ No tools discovered from this server.",
                            classes="mode-submeta",
                            markup=False,
                        )
                    )

        return widgets

    def compose(self) -> ComposeResult:
        self._refresh_modes_cache()
        with Vertical(id="modes-box"):
            with Horizontal(id="modes-header"):
                yield Label(f"MODES MANAGER  ·  ACTIVE: {sanitize_terminal_text(self._active_name)}", id="modes-title", markup=False)
                yield Button(
                    "+ Create Mode",
                    id="btn-create-mode",
                    variant="success",
                    disabled=self._mode_manager is None,
                )
            with Horizontal(id="modes-body"):
                with Vertical(id="modes-list-pane"):
                    yield Static("Installed Modes (Del | Edit | Use)", classes="section-heading")
                    yield VerticalScroll(*self._build_mode_list_widgets(), id="modes-scroll")
                detail_children = (
                    self._build_create_widgets() if self._creating else self._build_editor_widgets()
                )
                yield VerticalScroll(*detail_children, id="mode-detail-scroll")
            with Horizontal(id="modes-footer"):
                yield Static("", id="modes-status", markup=False)
                confirm_btn = Button(
                    "Create Mode",
                    id="btn-confirm-create",
                    variant="success",
                    disabled=self._mode_manager is None,
                )
                confirm_btn.display = self._creating
                yield confirm_btn
                cancel_create_btn = Button(
                    "Cancel",
                    id="btn-cancel-create",
                    variant="default",
                )
                cancel_create_btn.display = self._creating
                yield cancel_create_btn
                save_btn = Button(
                    "Save Mode Changes",
                    id="btn-save-mode",
                    variant="primary",
                    disabled=self._creating or self._mode_manager is None,
                )
                save_btn.display = not self._creating
                yield save_btn
                yield Button("Close", id="close", variant="default")

    def _set_status(self, msg: str) -> None:
        try:
            vault = getattr(self._mode_manager, "vault", None)
            redacted = vault.redact(msg) if vault is not None else msg
            self.query_one("#modes-status", Static).update(sanitize_terminal_text(redacted))
        except NoMatches:
            pass

    async def _rebuild_panes(self) -> None:
        self._refresh_modes_cache()
        try:
            self.query_one("#modes-title", Label).update(
                f"MODES MANAGER  ·  ACTIVE: {self._active_name}"
            )
        except NoMatches:
            pass

        list_scroll = self.query_one("#modes-scroll", VerticalScroll)
        await list_scroll.remove_children()
        await list_scroll.mount(*self._build_mode_list_widgets())

        detail_scroll = self.query_one("#mode-detail-scroll", VerticalScroll)
        await detail_scroll.remove_children()
        children = self._build_create_widgets() if self._creating else self._build_editor_widgets()
        await detail_scroll.mount(*children)
        detail_scroll.scroll_home(animate=False)

        try:
            confirm_btn = self.query_one("#btn-confirm-create", Button)
            confirm_btn.display = self._creating
            confirm_btn.disabled = self._mode_manager is None
            cancel_create_btn = self.query_one("#btn-cancel-create", Button)
            cancel_create_btn.display = self._creating
            save_btn = self.query_one("#btn-save-mode", Button)
            save_btn.display = not self._creating
            save_btn.disabled = self._creating or self._mode_manager is None
        except NoMatches:
            pass

    def _save_current_editor(self) -> bool:
        if self._mode_manager is None or self._creating:
            return False
        inv = self._get_inventory(self._selected_mode)
        if inv is None:
            return False

        desc = self.query_one("#mode-desc-input", Input).value.strip()
        prompt_text = self.query_one("#mode-prompt-input", TextArea).text

        disabled_tools: list[str] = []
        enabled_builtins: list[str] = []
        is_agent_or_custom_builtin = inv.name in ("agent", "customization")
        for sw_id, (tool_name, source_tag) in self._tool_switch_map.items():
            try:
                is_on = bool(self.query_one(f"#{sw_id}", Switch).value)
            except NoMatches:
                continue
            if not is_agent_or_custom_builtin and source_tag.startswith("built-in"):
                if is_on:
                    enabled_builtins.append(tool_name)
            else:
                if not is_on:
                    disabled_tools.append(tool_name)

        for sw_id, mcp_tool_name in self._mcp_tool_switch_map.items():
            try:
                if not bool(self.query_one(f"#{sw_id}", Switch).value):
                    disabled_tools.append(mcp_tool_name)
            except NoMatches:
                continue
        disabled_tools = list(dict.fromkeys(disabled_tools))

        disabled_skills: list[str] = []
        for sw_id, skill_name in self._skill_switch_map.items():
            try:
                if not bool(self.query_one(f"#{sw_id}", Switch).value):
                    disabled_skills.append(skill_name)
            except NoMatches:
                continue

        disabled_mcps: list[str] = []
        for sw_id, srv_name in self._mcp_switch_map.items():
            try:
                if not bool(self.query_one(f"#{sw_id}", Switch).value):
                    disabled_mcps.append(srv_name)
            except NoMatches:
                continue

        self._mode_manager.update_mode_config(
            inv.name,
            description=desc,
            system_prompt=prompt_text,
            disabled_tools=disabled_tools,
            disabled_skills=disabled_skills,
            disabled_mcp_servers=disabled_mcps,
            enabled_builtin_tools=enabled_builtins,
        )
        self._changed = True
        if inv.name == self._active_name:
            self._active_mode_modified = True
        self._set_status(f"Saved changes for mode '{inv.name}'.")
        return True

    def action_close_modal(self) -> None:
        if self._changed:
            self.dismiss(
                {
                    "action": "changed",
                    "active_modified": self._active_mode_modified,
                    "deleted_active": self._deleted_active_mode,
                }
            )
        else:
            self.dismiss(None)

    def on_switch_changed(self, event: Switch.Changed) -> None:
        sw_id = event.switch.id or ""
        if sw_id in self._mcp_switch_map:
            srv_name = self._mcp_switch_map[sw_id]
            for child_sw_id in self._mcp_server_tool_switches.get(srv_name, []):
                try:
                    self.query_one(f"#{child_sw_id}", Switch).disabled = not bool(event.value)
                except NoMatches:
                    continue
        elif sw_id in self._mcp_tool_switch_map:
            tname = self._mcp_tool_switch_map[sw_id]
            for other_id, (other_name, _src) in self._tool_switch_map.items():
                if other_name == tname:
                    try:
                        other_sw = self.query_one(f"#{other_id}", Switch)
                        if bool(other_sw.value) != bool(event.value):
                            other_sw.value = bool(event.value)
                    except NoMatches:
                        continue
        elif sw_id in self._tool_switch_map:
            tname, _src = self._tool_switch_map[sw_id]
            for other_id, other_name in self._mcp_tool_switch_map.items():
                if other_name == tname:
                    try:
                        other_sw = self.query_one(f"#{other_id}", Switch)
                        if bool(other_sw.value) != bool(event.value):
                            other_sw.value = bool(event.value)
                    except NoMatches:
                        continue

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "close":
            self.action_close_modal()
            return

        if bid.startswith("pick-"):
            target = bid[len("pick-") :]
            self.dismiss(
                {
                    "action": "switch",
                    "target_mode": target,
                    "changed": self._changed,
                    "active_modified": self._active_mode_modified,
                }
            )
            return

        if bid.startswith("switch-detail--"):
            target = bid[len("switch-detail--") :]
            self.dismiss(
                {
                    "action": "switch",
                    "target_mode": target,
                    "changed": self._changed,
                    "active_modified": self._active_mode_modified,
                }
            )
            return

        if bid.startswith("select-mode--"):
            self._creating = False
            self._selected_mode = bid[len("select-mode--") :]
            await self._rebuild_panes()
            self._set_status(f"Editing mode '{self._selected_mode}'.")
            return

        if bid == "btn-create-mode":
            self._creating = True
            await self._rebuild_panes()
            self._set_status("Fill in details to create a new custom mode.")
            return

        if bid == "btn-cancel-create":
            self._creating = False
            await self._rebuild_panes()
            self._set_status("")
            return

        if bid == "btn-confirm-create" and self._mode_manager is not None:
            name = self.query_one("#create-mode-name", Input).value.strip().lower()
            desc = self.query_one("#create-mode-desc", Input).value.strip()
            prompt = self.query_one("#create-mode-prompt", TextArea).text
            enabled_builtins: list[str] = []
            if bool(self.query_one("#create-tool-markitdown", Switch).value):
                enabled_builtins.append("markitdown")
            if bool(self.query_one("#create-tool-fetch", Switch).value):
                enabled_builtins.append("fetch")
            if bool(self.query_one("#create-tool-shell", Switch).value):
                enabled_builtins.append("shell")
            if bool(self.query_one("#create-tool-filesystem", Switch).value):
                enabled_builtins.extend(sorted(self._mode_manager._get_fs_toolkit().tool_names))
            try:
                created = self._mode_manager.create_mode(
                    name,
                    description=desc,
                    system_prompt=prompt,
                    enabled_builtin_tools=enabled_builtins,
                )
                self._creating = False
                self._selected_mode = created.metadata.name
                self._changed = True
                await self._rebuild_panes()
                self._set_status(f"Created custom mode '{created.metadata.name}'.")
            except Exception as exc:
                self._set_status(f"Error: {exc}")
            return

        if bid.startswith("del-mode--") and self._mode_manager is not None:
            target = bid[len("del-mode--") :]
            was_active = target == self._active_name
            try:
                removed = self._mode_manager.delete_mode(target)
                if removed:
                    self._changed = True
                    if was_active:
                        self._deleted_active_mode = True
                        self._active_mode_modified = True
                    if self._selected_mode == target:
                        self._selected_mode = "base"
                    self._creating = False
                    await self._rebuild_panes()
                    self._set_status(f"Deleted mode '{target}'.")
                else:
                    self._set_status(f"Mode '{target}' not found.")
            except Exception as exc:
                self._set_status(f"Cannot delete '{target}': {exc}")
            return

        if bid == "btn-save-mode":
            try:
                self._save_current_editor()
                if self._selected_mode == self._active_name and self._mode_manager is not None:
                    await self._mode_manager.reload_active_mode()
                await self._rebuild_panes()
            except Exception as exc:
                self._set_status(f"Error saving mode: {exc}")
            return

        if bid == "btn-reset-mode" and self._mode_manager is not None:
            try:
                self._mode_manager.reset_builtin_mode(self._selected_mode)
                self._changed = True
                if self._selected_mode == self._active_name:
                    self._active_mode_modified = True
                    await self._mode_manager.reload_active_mode()
                await self._rebuild_panes()
                self._set_status(f"Reset '{self._selected_mode}' to built-in defaults.")
            except Exception as exc:
                self._set_status(f"Error resetting mode: {exc}")
            return

        if bid == "btn-add-skill" and self._mode_manager is not None:
            skill_name = self.query_one("#new-skill-name", Input).value.strip()
            skill_desc = ""
            try:
                skill_desc = self.query_one("#new-skill-desc", Input).value.strip()
            except NoMatches:
                skill_desc = ""
            skill_body = self.query_one("#new-skill-body", Input).value.strip()
            try:
                self._set_status("Resolving & validating SKILL.md...")
                if hasattr(self._mode_manager, "add_mode_skill_from_input"):
                    saved_name, source_kind = await self._mode_manager.add_mode_skill_from_input(
                        self._selected_mode,
                        skill_name,
                        skill_body,
                        description=skill_desc,
                    )
                else:
                    self._mode_manager.add_mode_skill(
                        self._selected_mode, skill_name, skill_body, description=skill_desc
                    )
                    saved_name, source_kind = skill_name, "inline"
                self._changed = True
                if self._selected_mode == self._active_name:
                    self._active_mode_modified = True
                advisory = ""
                try:
                    updated_bundle = self._mode_manager.load_mode(self._selected_mode)
                    if saved_name in updated_bundle.skills:
                        spec = extract_skill_spec(saved_name, updated_bundle.skills[saved_name])
                        if spec.warnings:
                            advisory = f" Note: {spec.warnings[0]}"
                except Exception:
                    advisory = ""
                await self._rebuild_panes()
                self._set_status(
                    f"Added skill '{saved_name}' ({source_kind}) to '{self._selected_mode}'.{advisory}"
                )
            except Exception as exc:
                self._set_status(f"Error adding skill: {exc}")
            return

        if bid in self._skill_delete_map and self._mode_manager is not None:
            skill_name = self._skill_delete_map[bid]
            try:
                self._mode_manager.delete_mode_skill(self._selected_mode, skill_name)
                self._changed = True
                if self._selected_mode == self._active_name:
                    self._active_mode_modified = True
                await self._rebuild_panes()
                self._set_status(f"Removed skill '{skill_name}'.")
            except Exception as exc:
                self._set_status(f"Error removing skill: {exc}")
            return

        if bid == "btn-save-mcp-json" and self._mode_manager is not None:
            try:
                document = json.loads(self.query_one("#mcp-json-input", TextArea).text)
                self._mode_manager.replace_mode_mcp_servers(self._selected_mode, document)
                self._changed = True
                if self._selected_mode == self._active_name:
                    self._active_mode_modified = True
                    self._set_status("Starting MCP servers and discovering tools...")
                    await self._mode_manager.reload_active_mode()
                await self._rebuild_panes()
                self._set_status("MCP configuration saved. Check the server list for discovered tools and errors.")
            except Exception as exc:
                self._set_status(f"Error saving MCP JSON: {exc}")
            return

        if bid in self._mcp_delete_map and self._mode_manager is not None:
            srv_name = self._mcp_delete_map[bid]
            try:
                self._mode_manager.delete_mode_mcp_server(self._selected_mode, srv_name)
                self._changed = True
                if self._selected_mode == self._active_name:
                    self._active_mode_modified = True
                    await self._mode_manager.reload_active_mode()
                await self._rebuild_panes()
                self._set_status(f"Removed MCP server '{srv_name}'.")
            except Exception as exc:
                self._set_status(f"Error removing MCP server: {exc}")
            return


class ChatHistoryModal(ModalScreen[dict[str, str] | None]):
    """Lightweight disk-backed chat session browser (reads index.json only until opened)."""

    BINDINGS = [Binding("escape", "cancel_modal", "Close", show=False)]

    DEFAULT_CSS = """
    ChatHistoryModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #chats-box {
        width: 86;
        max-width: 95%;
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
    #chats-hint {
        color: #fcd34d;
        height: auto;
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
        self._pending_delete_id: str | None = None

    def compose(self) -> ComposeResult:
        sessions = self._store.list_sessions(limit=40)
        with Vertical(id="chats-box"):
            yield Label(f"SAVED CHAT HISTORY ({len(sessions)} session(s) on disk)", markup=False)
            with VerticalScroll(id="chats-scroll"):
                if not sessions:
                    yield Static("No saved chat sessions yet.", markup=False)
                for meta in sessions:
                    active_mark = " *" if meta.session_id == self._active_session_id else ""
                    with Horizontal(classes="chat-row"):
                        yield Button("Open", id=f"open--{meta.session_id}", variant="success")
                        yield Button("Del", id=f"del--{meta.session_id}", variant="error")
                        yield Static(
                            f"  [{sanitize_terminal_text(meta.mode)}] ({meta.message_count} msgs){active_mark} "
                            f"{sanitize_terminal_text(meta.title)}  ({meta.updated_at})",
                            markup=False,
                        )
            yield Static("", id="chats-hint", markup=False)
            with Horizontal(id="chats-actions"):
                yield Button("New Chat Session", id="new-chat", variant="primary")
                yield Button("Close", id="close")

    def action_cancel_modal(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "close":
            self.dismiss(None)
        elif bid == "new-chat":
            self.dismiss({"action": "new"})
        elif bid.startswith("open--"):
            self.dismiss({"action": "open", "session_id": bid[len("open--") :]})
        elif bid.startswith("del--"):
            sid = bid[len("del--") :]
            if self._pending_delete_id != sid:
                if self._pending_delete_id is not None:
                    try:
                        self.query_one(f"#del--{self._pending_delete_id}", Button).label = "Del"
                    except NoMatches:
                        pass
                self._pending_delete_id = sid
                event.button.label = "Confirm"
                self.query_one("#chats-hint", Static).update(
                    f"Click 'Confirm' again to permanently delete session '{sanitize_terminal_text(sid)}'."
                )
                return
            self.dismiss({"action": "delete", "session_id": sid})


class GitHistoryModal(ModalScreen[str | None]):
    """Dulwich pure-Python Git history viewer with confirmed rollback inside TUI."""

    BINDINGS = [Binding("escape", "cancel_modal", "Close", show=False)]

    DEFAULT_CSS = """
    GitHistoryModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #git-box {
        width: 86;
        max-width: 95%;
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
    #git-hint {
        color: #fcd34d;
        height: auto;
    }
    """

    def __init__(self, records: list[CommitRecord]) -> None:
        super().__init__()
        self._records = records
        self._pending_rollback_sha: str | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="git-box"):
            yield Label("DULWICH GIT HISTORY & ROLLBACK (~/.em-harness/)", markup=False)
            with VerticalScroll(id="git-scroll"):
                if not self._records:
                    yield Static("No commits recorded yet.", markup=False)
                for idx, rec in enumerate(self._records):
                    with Horizontal(classes="git-row"):
                        yield Button(
                            "Current" if idx == 0 else f"Rollback {rec.short_sha}",
                            id=f"rb--{rec.sha}",
                            disabled=(idx == 0),
                            variant="warning" if idx > 0 else "default",
                        )
                        yield Static(
                            f"  {rec.short_sha}  {rec.timestamp_iso}  {sanitize_terminal_text(rec.message)}",
                            markup=False,
                        )
            yield Static("", id="git-hint", markup=False)
            with Horizontal():
                yield Button("Close", id="close")

    def action_cancel_modal(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "close":
            self.dismiss(None)
        elif bid.startswith("rb--"):
            full_sha = bid[len("rb--") :]
            if self._pending_rollback_sha != full_sha:
                if self._pending_rollback_sha is not None:
                    try:
                        prev_btn = self.query_one(f"#rb--{self._pending_rollback_sha}", Button)
                        prev_btn.label = f"Rollback {self._pending_rollback_sha[:8]}"
                    except NoMatches:
                        pass
                self._pending_rollback_sha = full_sha
                event.button.label = f"Confirm {full_sha[:8]}"
                self.query_one("#git-hint", Static).update(
                    f"Click 'Confirm {full_sha[:8]}' again to restore ~/.em-harness to commit {full_sha[:8]}."
                )
                return
            self.dismiss(full_sha)


class ApprovalPolicyModal(ModalScreen[ApprovalPolicy | None]):
    """Modal selector allowing the user to pick Auto Approval, Always Review, or Auto Safe Approval."""

    BINDINGS = [Binding("escape", "cancel_modal", "Cancel", show=False)]

    DEFAULT_CSS = """
    ApprovalPolicyModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #approval-box {
        width: 84;
        max-width: 95%;
        height: auto;
        max-height: 85%;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    .policy-row {
        height: auto;
        margin-top: 1;
        padding: 1;
        border: solid #1e293b;
        background: #111c33;
    }
    .policy-desc {
        color: #cbd5e1;
        margin-top: 1;
    }
    #approval-actions {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    """

    def __init__(self, current_policy: ApprovalPolicy) -> None:
        super().__init__()
        self._current_policy: ApprovalPolicy = current_policy

    def compose(self) -> ComposeResult:
        options: list[tuple[ApprovalPolicy, Literal["primary", "warning", "error"]]] = [
            ("auto_safe", "primary"),
            ("always_review", "warning"),
            ("auto_approve", "error"),
        ]
        with Vertical(id="approval-box"):
            yield Label(
                f"TOOL APPROVAL POLICY (CURRENT: {APPROVAL_POLICY_LABELS[self._current_policy]})",
                markup=False,
            )
            for policy_key, variant in options:
                active = " [ACTIVE]" if policy_key == self._current_policy else ""
                with Vertical(classes="policy-row"):
                    yield Button(
                        f"{APPROVAL_POLICY_LABELS[policy_key]}{active}",
                        id=f"policy-{policy_key}",
                        variant=variant,
                    )
                    yield Static(
                        APPROVAL_POLICY_DESCRIPTIONS[policy_key],
                        classes="policy-desc",
                        markup=False,
                    )
            with Horizontal(id="approval-actions"):
                yield Button("Cancel", id="cancel")

    def action_cancel_modal(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "cancel":
            self.dismiss(None)
        elif bid == "policy-auto_approve":
            self.dismiss("auto_approve")
        elif bid == "policy-auto_safe":
            self.dismiss("auto_safe")
        elif bid == "policy-always_review":
            self.dismiss("always_review")


class ToolApprovalModal(ModalScreen[bool]):
    """Protected HITL confirmation modal displaying human-readable tool actions & diffs."""

    BINDINGS = [
        Binding("escape", "cancel_modal", "Deny", show=False),
        Binding("f8", "change_approval_policy", "Approval Policy"),
    ]

    DEFAULT_CSS = """
    ToolApprovalModal {
        align: center middle;
        background: rgba(10, 15, 28, 0.88);
    }
    #tool-approve-box {
        width: 96;
        max-width: 95%;
        max-height: 88%;
        background: #0f172a;
        border: heavy #f59e0b;
        padding: 1 2;
    }
    #tool-summary {
        color: #f8fafc;
        text-style: bold;
        margin-top: 1;
    }
    #tool-meta {
        color: #fcd34d;
        margin-top: 0;
    }
    #tool-args-scroll {
        height: 1fr;
        min-height: 8;
        max-height: 26;
        margin: 1 0;
        border: solid #334155;
        padding: 1 2;
        background: #0b1120;
    }
    #tool-approval-body {
        height: auto;
        width: 100%;
    }
    #tool-approve-actions {
        height: auto;
        align-horizontal: right;
    }
    #tool-approve-actions Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        safety: ToolSafetyInfo,
        vault: SecretVault,
    ) -> None:
        super().__init__()
        self._tool_name = sanitize_terminal_text(tool_name)
        self._safety = safety
        self._summary_line = format_tool_approval_summary(
            tool_name, arguments, vault=vault
        )
        self._human_markdown = format_tool_approval_markdown(
            tool_name, arguments, safety=safety, vault=vault
        )
        self._raw_json_preview = format_raw_json_preview(arguments, vault=vault)
        self._formatted_args = self._human_markdown
        self._showing_raw_json = False

    @property
    def human_markdown(self) -> str:
        """Human-readable Markdown shown by default for inspection."""
        return self._human_markdown

    @property
    def raw_json_preview(self) -> str:
        """Sanitized, secret-redacted raw JSON shown when toggled."""
        return self._raw_json_preview

    @property
    def showing_raw_json(self) -> bool:
        return self._showing_raw_json

    def compose(self) -> ComposeResult:
        with Vertical(id="tool-approve-box"):
            yield Label(f"TOOL APPROVAL REQUIRED: {self._tool_name}", markup=False)
            yield Static(self._summary_line, id="tool-summary", markup=False)
            yield Static(
                f"Risk: {self._safety.risk.upper()} | Reason: {sanitize_terminal_text(self._safety.reason)}",
                id="tool-meta",
                markup=False,
            )
            with VerticalScroll(id="tool-args-scroll"):
                yield Static(
                    build_markdown_renderable(self._human_markdown),
                    id="tool-approval-body",
                )
            with Horizontal(id="tool-approve-actions"):
                yield Button("Policy (F8)", id="change-policy", variant="primary")
                yield Button("Show Raw JSON", id="toggle-raw-json", variant="default")
                yield Button("Deny Tool", id="deny", variant="error")
                yield Button("Approve Tool", id="approve", variant="success")

    def action_cancel_modal(self) -> None:
        self.dismiss(False)

    def action_change_approval_policy(self) -> None:
        opener = getattr(self.app, "action_open_approval_policy", None)
        if callable(opener):
            opener()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "change-policy":
            self.action_change_approval_policy()
            return
        if bid == "toggle-raw-json":
            self._showing_raw_json = not self._showing_raw_json
            body = self.query_one("#tool-approval-body", Static)
            toggle_btn = self.query_one("#toggle-raw-json", Button)
            if self._showing_raw_json:
                body.update(Text(self._raw_json_preview))
                toggle_btn.label = "Show Readable View"
            else:
                body.update(build_markdown_renderable(self._human_markdown))
                toggle_btn.label = "Show Raw JSON"
            toggle_btn.remove_class("-active")
            return
        self.dismiss(bid == "approve")
