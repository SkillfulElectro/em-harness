"""Lazy-mounted Textual modals providing 100% TUI configuration parity and HITL guardrails."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Callable, Literal

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Label, ListItem, ListView, Select, Static, Switch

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
    format_raw_json_value,
    format_tool_approval_markdown,
    format_tool_approval_summary,
    format_tool_inspection_arguments_markdown,
    format_tool_inspection_outcome_markdown,
)
from em_harness.tui.widgets import (
    ClipboardInput,
    copy_text_to_clipboard,
    ClipboardInput as Input,
    ClipboardTextArea,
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
from em_harness.tui.bidi import format_bidi_text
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


_COMMON_WORKSPACE_DIR_NAMES: tuple[str, ...] = (
    "Projects",
    "projects",
    "workspace",
    "workspaces",
    "code",
    "dev",
    "repos",
    "src",
    "work",
    "Documents",
    "Desktop",
    "Downloads",
)


def _format_workspace_option_label(path: Path, tag: str = "") -> str:
    """Build a concise, readable label for a candidate workspace directory."""
    try:
        home = Path.home().resolve()
        rel = path.relative_to(home)
        display = "~" if str(rel) == "." else f"~/{rel}"
    except Exception:
        display = str(path)
    if len(display) > 64:
        display = "..." + display[-61:]
    prefix = f"[{tag}] " if tag else ""
    return sanitize_terminal_text(f"{prefix}{display}")


def _format_browsing_label(path: Path) -> str:
    """Format the browsing directory header so it stays on a single line across OS temp paths."""
    display = sanitize_terminal_text(str(path))
    if len(display) > 54:
        display = "..." + display[-51:]
    return f"Available directories in {display}:"


def discover_workspace_options(
    current_workspace: Path,
    *,
    max_options: int = 30,
) -> list[tuple[str, str]]:
    """Discover existing directories near the current workspace, CWD, and Home for easy picking."""
    options: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(candidate: Path, tag: str = "") -> None:
        if len(options) >= max_options:
            return
        try:
            resolved = candidate.expanduser().resolve()
            if not resolved.is_dir():
                return
        except Exception:
            return
        key = str(resolved)
        if key in seen:
            return
        seen.add(key)
        options.append((_format_workspace_option_label(resolved, tag), key))

    cur = current_workspace.expanduser().resolve()
    _add(cur, "current")
    if cur.parent != cur:
        _add(cur.parent, "parent")

    try:
        _add(Path.cwd(), "cwd")
    except Exception:
        pass

    try:
        home = Path.home().resolve()
        _add(home, "home")
    except Exception:
        home = None

    # Sibling directories next to current workspace (common for multi-repo folders)
    try:
        if cur.parent != cur and cur.parent.is_dir():
            for child in sorted(cur.parent.iterdir(), key=lambda p: p.name.lower()):
                if len(options) >= max_options:
                    break
                if child.name.startswith("."):
                    continue
                if child.is_dir():
                    _add(child, "sibling")
    except Exception:
        pass

    # Common workspace roots under Home
    if home is not None:
        for dirname in _COMMON_WORKSPACE_DIR_NAMES:
            if len(options) >= max_options:
                break
            cand = home / dirname
            if cand.is_dir():
                _add(cand, "home")

    # Direct subdirectories inside current workspace
    try:
        if cur.is_dir():
            for child in sorted(cur.iterdir(), key=lambda p: p.name.lower()):
                if len(options) >= max_options:
                    break
                if child.name.startswith("."):
                    continue
                if child.is_dir():
                    _add(child, "subdir")
    except Exception:
        pass

    return options


def list_directory_suggestions(
    raw_input: str,
    fallback_dir: Path,
    *,
    max_entries: int = 40,
) -> tuple[Path, list[tuple[str, str]]]:
    """Return ``(base_dir, [(label, full_path_str), ...])`` matching the user's current input."""
    try:
        safe_fallback = fallback_dir.expanduser().resolve()
    except Exception:
        safe_fallback = Path.cwd()

    text = raw_input.strip()
    if not text or "\x00" in text:
        base_dir = safe_fallback
        prefix = ""
    else:
        try:
            expanded = Path(text).expanduser()
            if not expanded.is_absolute():
                expanded = safe_fallback / expanded
            if expanded.is_dir():
                base_dir = expanded.resolve()
                prefix = ""
            else:
                parent = expanded.parent
                if parent.is_dir():
                    base_dir = parent.resolve()
                    prefix = expanded.name.lower()
                else:
                    base_dir = safe_fallback
                    prefix = ""
        except Exception:
            base_dir = safe_fallback
            prefix = ""

    entries: list[tuple[str, str]] = []
    try:
        if not prefix and base_dir.parent != base_dir:
            entries.append((f"[..]  {sanitize_terminal_text(str(base_dir.parent))}", str(base_dir.parent)))
    except Exception:
        pass

    try:
        children = sorted(base_dir.iterdir(), key=lambda p: (p.name.startswith("."), p.name.lower()))
        for child in children:
            if len(entries) >= max_entries:
                break
            try:
                if not child.is_dir():
                    continue
                if prefix and not child.name.lower().startswith(prefix):
                    continue
                if not prefix and child.name.startswith("."):
                    continue
                resolved_child = child.resolve()
            except Exception:
                continue
            entries.append((f"[dir] {sanitize_terminal_text(child.name)}/", str(resolved_child)))
    except Exception:
        pass

    return base_dir, entries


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
                if getattr(self.review, "critic_warnings", None):
                    critic_header = (
                        "RRSI OVERFITTING CRITIC REJECTIONS:"
                        if not getattr(self.review, "critic_passed", True)
                        else "RRSI OVERFITTING CRITIC WARNINGS:"
                    )
                    yield Static(critic_header, markup=False)
                    for cwarn in self.review.critic_warnings:
                        yield Static(f"  [!] {sanitize_terminal_text(cwarn)}", markup=False)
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
    .workspace-input-row {
        height: auto;
        min-height: 3;
        width: 100%;
        align-vertical: middle;
    }
    .workspace-input-row Input {
        width: 1fr;
        margin-right: 1;
    }
    .multi-input-row {
        height: auto;
        min-height: 3;
        width: 100%;
        align-vertical: middle;
    }
    .multi-input-row Input {
        width: 1fr;
        min-width: 10;
        margin-right: 1;
    }
    .multi-input-row Input:last-of-type {
        margin-right: 0;
    }
    #settings-scroll Checkbox {
        width: 100%;
        height: auto;
        margin-top: 1;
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
        self._last_quick_workspace: str | None = None
        self._initial_quick_workspace: str | None = None
        self._initial_quick_workspace_consumed: bool = False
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
                yield Static("Workspace Directory (${workspace}) — pick below, browse folders, or type a path", classes="field-label")
                with Horizontal(classes="workspace-input-row"):
                    yield Input(value=str(self._workspace), id="set-workspace")
                    yield Button("Browse...", id="btn-browse-workspace", variant="primary")
                ws_options = discover_workspace_options(self._workspace)
                ws_values = {val for _lbl, val in ws_options}
                ws_current = str(self._workspace.resolve())
                ws_select_kwargs: dict[str, Any] = {
                    "allow_blank": True,
                    "prompt": "Quick select an available workspace directory...",
                    "id": "set-workspace-quick",
                }
                if ws_current in ws_values:
                    ws_select_kwargs["value"] = ws_current
                    self._last_quick_workspace = ws_current
                    self._initial_quick_workspace = ws_current
                yield Select(ws_options, **ws_select_kwargs)
                yield Static("Sandbox Timeout (seconds) / Max Memory (MiB)", classes="field-label")
                with Horizontal(classes="multi-input-row"):
                    yield Input(
                        value=str(self._settings.tool_timeout_seconds),
                        placeholder="Timeout (s)",
                        id="set-tool-timeout",
                    )
                    yield Input(
                        value=str(self._settings.tool_max_memory_mb),
                        placeholder="Max Memory (MiB)",
                        id="set-tool-mem",
                    )
                yield Static("API Message Break Min / Max (seconds between sending each message)", classes="field-label")
                with Horizontal(classes="multi-input-row"):
                    yield Input(
                        value=str(self._settings.api_delay_min_seconds),
                        placeholder="Min (s)",
                        id="set-api-delay-min",
                    )
                    yield Input(
                        value=str(self._settings.api_delay_max_seconds),
                        placeholder="Max (s)",
                        id="set-api-delay-max",
                    )
                yield Checkbox(
                    "Enable Thermal Guard (pause on CPU/GPU threshold until cooled; deactivates random API break)",
                    value=self._settings.thermal_guard_enabled,
                    id="set-thermal-guard-enabled",
                )
                yield Static("Thermal Guard Pause Temp / Resume Temp (°C) / Poll Interval (s)", classes="field-label")
                with Horizontal(classes="multi-input-row"):
                    yield Input(
                        value=str(self._settings.thermal_pause_temp_c),
                        placeholder="Pause °C",
                        id="set-thermal-pause-temp",
                    )
                    yield Input(
                        value=str(self._settings.thermal_resume_temp_c),
                        placeholder="Resume °C",
                        id="set-thermal-resume-temp",
                    )
                    yield Input(
                        value=str(self._settings.thermal_poll_interval_seconds),
                        placeholder="Poll (s)",
                        id="set-thermal-poll-interval",
                    )
                yield Static("Max TUI Scrollback Lines (lower = less RAM)", classes="field-label")
                yield Input(value=str(self._settings.max_scrollback_lines), id="set-scrollback")
                yield Static("TUI Text Direction (Persian / Arabic / Mixed RTL-LTR)", classes="field-label")
                yield Select(
                    [
                        ("Auto (detect Persian / Arabic / English)", "auto"),
                        ("RTL (Right-to-Left)", "rtl"),
                        ("LTR (Left-to-Right)", "ltr"),
                    ],
                    value=self._settings.text_direction,
                    allow_blank=False,
                    id="set-text-direction",
                )
                yield Checkbox(
                    "Enable Arabic/Persian contextual RTL shaping (standalone pure-Python)",
                    value=self._settings.rtl_shaping_enabled,
                    id="set-rtl-shaping",
                )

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
        elif sid == "set-workspace-quick":
            chosen_ws = str(event.value).strip()
            if (
                not self._initial_quick_workspace_consumed
                and self._initial_quick_workspace is not None
                and chosen_ws == self._initial_quick_workspace
            ):
                self._initial_quick_workspace_consumed = True
                return
            self._initial_quick_workspace_consumed = True
            if chosen_ws and chosen_ws != self._last_quick_workspace:
                self._last_quick_workspace = chosen_ws
                ws_input = self.query_one("#set-workspace", Input)
                with ws_input.prevent(Input.Changed):
                    ws_input.value = chosen_ws

    def action_cancel_modal(self) -> None:
        self.dismiss(None)

    def on_input_changed(self, event: Any) -> None:
        if self._syncing_fields:
            return
        inp = getattr(event, "input", None)
        if inp is not None:
            if inp.id in ("set-model", "set-context-window"):
                self._refresh_max_tokens_placeholder()
            elif inp.id == "set-workspace":
                if event.value.strip() != (self._last_quick_workspace or ""):
                    self._last_quick_workspace = None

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

        if bid == "btn-browse-workspace":
            raw_ws = self.query_one("#set-workspace", Input).value.strip()
            try:
                start_dir = canonicalize_workspace(raw_ws) if raw_ws else self._workspace
            except Exception:
                start_dir = self._workspace

            def _after_browse(picked: Path | dict[str, Any] | None) -> None:
                if not isinstance(picked, Path):
                    return
                picked_str = str(picked.resolve())
                self.query_one("#set-workspace", Input).value = picked_str
                try:
                    sel = self.query_one("#set-workspace-quick", Select)
                    opts = discover_workspace_options(picked)
                    with sel.prevent(Select.Changed):
                        sel.set_options(opts)
                        if any(val == picked_str for _lbl, val in opts):
                            sel.value = picked_str
                            self._last_quick_workspace = picked_str
                        else:
                            self._last_quick_workspace = None
                except NoMatches:
                    pass

            self.app.push_screen(WorkspacePickerModal(start_dir), callback=_after_browse)
            return

        if bid != "save":
            return

        try:
            active_prof = self._capture_current_profile_from_inputs(strict=True)
            approval_policy = str(self.query_one("#set-approval-policy", Select).value)
            workspace_raw = self.query_one("#set-workspace", Input).value.strip()
            canon_ws = canonicalize_workspace(workspace_raw)
            tool_timeout = float(self.query_one("#set-tool-timeout", Input).value.strip())
            tool_mem = int(self.query_one("#set-tool-mem", Input).value.strip())
            api_delay_min = float(self.query_one("#set-api-delay-min", Input).value.strip())
            api_delay_max = float(self.query_one("#set-api-delay-max", Input).value.strip())
            if api_delay_min < 0 or api_delay_max < 0:
                raise ValueError("API message break seconds cannot be negative.")
            if api_delay_max < api_delay_min:
                raise ValueError("API message break max must be >= min seconds.")
            thermal_guard_enabled = bool(
                self.query_one("#set-thermal-guard-enabled", Checkbox).value
            )
            thermal_pause_temp = float(
                self.query_one("#set-thermal-pause-temp", Input).value.strip()
            )
            thermal_resume_temp = float(
                self.query_one("#set-thermal-resume-temp", Input).value.strip()
            )
            thermal_poll_interval = float(
                self.query_one("#set-thermal-poll-interval", Input).value.strip()
            )
            if not (20.0 <= thermal_pause_temp <= 120.0):
                raise ValueError("Thermal pause temperature must be between 20 and 120 °C.")
            if not (10.0 <= thermal_resume_temp <= 115.0):
                raise ValueError("Thermal resume temperature must be between 10 and 115 °C.")
            if thermal_resume_temp >= thermal_pause_temp:
                raise ValueError("Thermal resume temperature must be lower than pause threshold (°C).")
            if not (0.5 <= thermal_poll_interval <= 60.0):
                raise ValueError("Thermal poll interval must be between 0.5 and 60 seconds.")
            scrollback = int(self.query_one("#set-scrollback", Input).value.strip())
            text_direction = str(self.query_one("#set-text-direction", Select).value or "auto")
            if text_direction not in ("auto", "rtl", "ltr"):
                text_direction = "auto"
            rtl_shaping_enabled = bool(self.query_one("#set-rtl-shaping", Checkbox).value)

            new_windows = dict(self._settings.model_context_windows)
            active_entry = active_prof.get_model_entry()
            if active_entry is not None and active_entry.context_window_tokens is not None:
                new_windows[active_entry.model_id] = active_entry.context_window_tokens

            new_settings = HarnessSettings.model_validate(
                self._settings.model_copy(
                    update={
                        "llm": active_prof.to_provider_settings(custom_registry=new_windows),
                        "providers": [p.model_copy(deep=True) for p in self._profiles],
                        "active_provider_id": active_prof.id,
                        "model_context_windows": new_windows,
                        "approval_policy": approval_policy,
                        "shell_timeout_seconds": None,
                        "tool_timeout_seconds": tool_timeout,
                        "tool_max_memory_mb": tool_mem,
                        "api_delay_min_seconds": api_delay_min,
                        "api_delay_max_seconds": api_delay_max,
                        "thermal_guard_enabled": thermal_guard_enabled,
                        "thermal_pause_temp_c": thermal_pause_temp,
                        "thermal_resume_temp_c": thermal_resume_temp,
                        "thermal_poll_interval_seconds": thermal_poll_interval,
                        "max_scrollback_lines": scrollback,
                        "text_direction": text_direction,
                        "rtl_shaping_enabled": rtl_shaping_enabled,
                    }
                ).model_dump()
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
        height: 90%;
        max-height: 28;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #sec-list-scroll {
        height: 1fr;
        min-height: 4;
        border: solid #334155;
        padding: 0 1;
        margin: 1 0;
    }
    #sec-list {
        height: auto;
    }
    #sec-status {
        color: #86efac;
        height: auto;
        margin-top: 1;
    }
    #sec-status.status-warn {
        color: #fcd34d;
    }
    #sec-status.status-error {
        color: #fda4af;
    }
    #sec-actions {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    #sec-actions Button {
        margin-left: 1;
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

    def on_mount(self) -> None:
        try:
            self.query_one("#sec-key", Input).focus()
        except NoMatches:
            pass

    def _set_status(self, message: str, *, kind: str = "ok") -> None:
        status = self.query_one("#sec-status", Static)
        status.remove_class("status-warn", "status-error")
        if kind == "warn":
            status.add_class("status-warn")
        elif kind == "error":
            status.add_class("status-error")
        status.update(message)

    def _save_secret_from_inputs(self) -> None:
        key = self.query_one("#sec-key", Input).value.strip()
        val = self.query_one("#sec-val", Input).value
        self._pending_delete_key = None
        if not key or not val:
            self._set_status("Both secret key name and value are required.", kind="error")
            return
        try:
            self._vault.set_secret(key, val)
            self.query_one("#sec-val", Input).value = ""
            self.query_one("#sec-list", Static).update(self._render_keys())
            safe_key = sanitize_terminal_text(key)
            self._set_status(
                f"Stored secret '{safe_key}' securely. Reference as ${{secret:{safe_key}}}.",
                kind="ok",
            )
        except Exception as exc:
            self._set_status(
                f"Error: {sanitize_terminal_text(self._vault.redact(str(exc)))}",
                kind="error",
            )

    def action_cancel_modal(self) -> None:
        self.dismiss(True)

    def on_input_submitted(self, event: Any) -> None:
        if event.input.id == "sec-key":
            try:
                self.query_one("#sec-val", Input).focus()
            except NoMatches:
                pass
        elif event.input.id == "sec-val":
            self._save_secret_from_inputs()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "close":
            self.dismiss(True)
            return
        if event.button.id == "save":
            self._save_secret_from_inputs()
        elif event.button.id == "delete":
            key = self.query_one("#sec-key", Input).value.strip()
            if not key:
                self._pending_delete_key = None
                self._set_status("Enter the secret key name to delete.", kind="error")
                return
            safe_key = sanitize_terminal_text(key)
            if self._pending_delete_key != key:
                self._pending_delete_key = key
                self._set_status(
                    f"Click 'Delete Key' again to confirm permanently deleting '{safe_key}'.",
                    kind="warn",
                )
                return
            self._pending_delete_key = None
            try:
                removed = self._vault.delete_secret(key)
                self.query_one("#sec-list", Static).update(self._render_keys())
                self._set_status(
                    f"Deleted '{safe_key}'." if removed else f"Key '{safe_key}' not found.",
                    kind="ok" if removed else "warn",
                )
            except Exception as exc:
                self._set_status(
                    f"Error: {sanitize_terminal_text(self._vault.redact(str(exc)))}",
                    kind="error",
                )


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
        width: 38%;
        min-width: 26;
        max-width: 44;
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
            Horizontal(
                Switch(value=False, id="create-tool-documents"),
                Static(
                    "documents   (Word, PowerPoint, Excel, PDF & local offline OCR tools)",
                    classes="toggle-label",
                ),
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
            has_doc_tools = any(src == "built-in doc" for _tn, src, _on in non_mcp_tools)
            if has_doc_tools:
                widgets.append(
                    Horizontal(
                        Button("+ Enable All Doc Tools", id="btn-enable-all-doc-tools", variant="primary"),
                        Button("Disable All Doc Tools", id="btn-disable-all-doc-tools", variant="default"),
                        classes="inline-add-row",
                    )
                )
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
        if not self.is_mounted:
            return
        self._refresh_modes_cache()
        try:
            self.query_one("#modes-title", Label).update(
                f"MODES MANAGER  ·  ACTIVE: {self._active_name}"
            )
        except NoMatches:
            pass

        try:
            list_scroll = self.query_one("#modes-scroll", VerticalScroll)
            await list_scroll.remove_children()
            if not self.is_mounted:
                return
            await list_scroll.mount(*self._build_mode_list_widgets())

            if not self.is_mounted:
                return
            detail_scroll = self.query_one("#mode-detail-scroll", VerticalScroll)
            await detail_scroll.remove_children()
            if not self.is_mounted:
                return
            children = self._build_create_widgets() if self._creating else self._build_editor_widgets()
            await detail_scroll.mount(*children)
            detail_scroll.scroll_home(animate=False)
        except NoMatches:
            return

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
        for sw_id, (tool_name, source_tag) in self._tool_switch_map.items():
            try:
                is_on = bool(self.query_one(f"#{sw_id}", Switch).value)
            except NoMatches:
                continue
            is_default_builtin = (
                self._mode_manager.is_default_builtin_tool_for_mode(inv.name, tool_name)
                if hasattr(self._mode_manager, "is_default_builtin_tool_for_mode")
                else inv.name in ("agent", "customization")
            )
            if source_tag.startswith("built-in") and not is_default_builtin:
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
                if bool(self.query_one("#create-tool-documents", Switch).value):
                    enabled_builtins.extend(sorted(self._mode_manager._get_doc_toolkit().tool_names))
            except NoMatches:
                pass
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

        if bid in ("btn-enable-all-doc-tools", "btn-disable-all-doc-tools"):
            target_state = bid == "btn-enable-all-doc-tools"
            toggled = 0
            for sw_id, (_tname, src) in self._tool_switch_map.items():
                if src == "built-in doc":
                    try:
                        self.query_one(f"#{sw_id}", Switch).value = target_state
                        toggled += 1
                    except NoMatches:
                        continue
            action_word = "Enabled" if target_state else "Disabled"
            self._set_status(
                f"{action_word} all {toggled} built-in document tool(s) — click Save Mode to apply."
            )
            return

        if bid == "btn-save-mode":
            try:
                self._save_current_editor()
                if self._selected_mode == self._active_name and self._mode_manager is not None:
                    self._set_status("Saving mode and reloading MCP servers...")
                    await self._mode_manager.reload_active_mode()
                await self._rebuild_panes()
                self._set_status(f"Saved changes for mode '{self._selected_mode}'.")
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
        padding: 0 1;
        align-vertical: middle;
    }
    .chat-row.active-chat {
        background: #132238;
        border-left: thick #38bdf8;
    }
    #chats-box .chat-row Button,
    #chats-box .chat-row Button.-style-default,
    #chats-box .chat-row Button.-style-flat {
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 6;
        padding: 0 1;
        margin-right: 1;
        border: none;
        border-top: none;
        border-bottom: none;
        border-left: none;
        border-right: none;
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
                    if meta.has_virtual_workspace:
                        ws_badge = f" [VIRTUAL:{sanitize_terminal_text(meta.workspace_image)}]"
                    elif getattr(meta, "workspace_path", ""):
                        ws_dir_name = Path(meta.workspace_path).name or meta.workspace_path
                        ws_badge = f" [ACTUAL:{sanitize_terminal_text(ws_dir_name)}]"
                    else:
                        ws_badge = " [ACTUAL]"
                    model_val = sanitize_terminal_text(getattr(meta, "model", "") or "").strip()
                    model_badge = f" [{model_val}]" if model_val else ""
                    row_classes = "chat-row active-chat" if meta.session_id == self._active_session_id else "chat-row"
                    shaped_title = format_bidi_text(sanitize_terminal_text(meta.title))
                    with Horizontal(classes=row_classes):
                        yield Button("Open", id=f"open--{meta.session_id}", variant="success")
                        if meta.has_virtual_workspace:
                            if meta.session_id != self._active_session_id:
                                yield Button(
                                    "Use WS",
                                    id=f"use-ws--{meta.session_id}",
                                    variant="warning",
                                )
                            yield Button(
                                "Export WS",
                                id=f"export-ws--{meta.session_id}",
                                variant="primary",
                            )
                        yield Button("Del", id=f"del--{meta.session_id}", variant="error")
                        yield Static(
                            f" [{sanitize_terminal_text(meta.mode)}]{ws_badge}{model_badge} ({meta.message_count} msgs){active_mark} "
                            f"{shaped_title}  ({meta.updated_at})",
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
        elif bid.startswith("use-ws--"):
            self.dismiss({"action": "use_workspace", "session_id": bid[len("use-ws--") :]})
        elif bid.startswith("export-ws--"):
            self.dismiss({"action": "export_workspace", "session_id": bid[len("export-ws--") :]})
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
        height: 92%;
        max-height: 36;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #approval-scroll {
        height: 1fr;
        min-height: 6;
        margin-top: 1;
    }
    .policy-row {
        height: auto;
        margin-top: 1;
        padding: 0 1;
        border: solid #1e293b;
        background: #111c33;
    }
    .policy-desc {
        color: #cbd5e1;
        margin-top: 0;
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
            with VerticalScroll(id="approval-scroll"):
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
class ConfirmDeleteMessageModal(ModalScreen[bool]):
    """Confirmation dialog before deleting a message (and any dependent tool entries) from context."""

    BINDINGS = [Binding("escape", "cancel", "Cancel", show=False)]

    DEFAULT_CSS = """
    ConfirmDeleteMessageModal {
        align: center middle;
        background: rgba(2, 6, 23, 0.78);
    }
    #delete-msg-dialog {
        width: 72;
        max-width: 90%;
        height: auto;
        padding: 1 2;
        background: #0f172a;
        border: round #ef4444;
    }
    #delete-msg-title {
        text-style: bold;
        color: #fca5a5;
        margin-bottom: 1;
    }
    #delete-msg-preview {
        height: auto;
        max-height: 8;
        padding: 1;
        margin-bottom: 1;
        background: #090e1a;
        border: solid #1e293b;
        color: #e2e8f0;
    }
    #delete-msg-impact {
        color: #fbbf24;
        margin-bottom: 1;
    }
    #delete-msg-actions {
        height: auto;
        align-horizontal: right;
    }
    #delete-msg-actions Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        *,
        role: str,
        preview: str,
        dependent_count: int = 0,
    ) -> None:
        super().__init__()
        self._role = sanitize_terminal_text(role)
        clean_preview = sanitize_terminal_text(preview).strip()
        if len(clean_preview) > 280:
            clean_preview = clean_preview[:277] + "..."
        self._preview = clean_preview or "(empty message)"
        self._dependent_count = max(0, dependent_count)

    def compose(self) -> ComposeResult:
        with Vertical(id="delete-msg-dialog"):
            yield Static(f"Delete {self._role} message?", id="delete-msg-title", markup=False)
            yield Static(self._preview, id="delete-msg-preview", markup=False)
            if self._dependent_count > 0:
                impact = (
                    f"This will also remove {self._dependent_count} linked tool-call/result "
                    f"message(s) to preserve valid conversation structure. Future model calls "
                    f"will no longer see these messages."
                )
            else:
                impact = (
                    "Deleting removes this message from persistent chat history and from all "
                    "future model context."
                )
            yield Static(impact, id="delete-msg-impact", markup=False)
            with Horizontal(id="delete-msg-actions"):
                yield Button("Cancel", id="btn-cancel-delete")
                yield Button("Delete Message", id="btn-confirm-delete", variant="error")

    def action_cancel(self) -> None:
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-confirm-delete":
            self.dismiss(True)
        else:
            self.dismiss(False)


class EditMessageModal(ModalScreen[dict[str, Any] | None]):
    """Modal for editing either a selected substring or an entire message with downstream truncation notice."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("ctrl+s", "save", "Save", show=False),
    ]

    DEFAULT_CSS = """
    EditMessageModal {
        align: center middle;
        background: rgba(2, 6, 23, 0.80);
    }
    #edit-msg-dialog {
        width: 84;
        max-width: 94%;
        height: 88%;
        max-height: 28;
        padding: 1 2;
        background: #0f172a;
        border: round #38bdf8;
    }
    #edit-msg-title {
        text-style: bold;
        color: #7dd3fc;
        margin-bottom: 1;
    }
    #edit-msg-context {
        height: auto;
        max-height: 5;
        padding: 0 1;
        margin-bottom: 1;
        background: #090e1a;
        color: #94a3b8;
        border-left: thick #334155;
    }
    #edit-msg-editor {
        height: 1fr;
        min-height: 5;
        width: 100%;
        border: round #334155;
        background: #080d18;
        color: #f8fafc;
        margin-bottom: 1;
    }
    #edit-msg-note {
        color: #fbbf24;
        margin-bottom: 1;
    }
    #edit-msg-actions {
        height: auto;
        align-horizontal: right;
    }
    #edit-msg-actions Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        *,
        role: str,
        full_text: str,
        selection_start: int | None = None,
        selection_end: int | None = None,
        downstream_count: int = 0,
    ) -> None:
        super().__init__()
        self._role = sanitize_terminal_text(role)
        self._full_text = full_text
        self._selection_start = selection_start
        self._selection_end = selection_end
        self._downstream_count = max(0, downstream_count)
        self._is_selection = (
            selection_start is not None
            and selection_end is not None
            and 0 <= selection_start < selection_end <= len(full_text)
        )
        self._initial_edit_text = (
            full_text[selection_start:selection_end] if self._is_selection else full_text
        )

    def compose(self) -> ComposeResult:
        mode_label = "Edit Selected Text" if self._is_selection else f"Edit {self._role} Message"
        with Vertical(id="edit-msg-dialog"):
            yield Static(mode_label, id="edit-msg-title", markup=False)
            if self._is_selection and self._selection_start is not None and self._selection_end is not None:
                before = sanitize_terminal_text(self._full_text[max(0, self._selection_start - 48) : self._selection_start])
                after = sanitize_terminal_text(self._full_text[self._selection_end : self._selection_end + 48])
                ctx_line = (
                    f"Unselected text is preserved verbatim.\n"
                    f"Before: …{before!r}  |  After: {after!r}…"
                )
                yield Static(ctx_line, id="edit-msg-context", markup=False)
            yield ClipboardTextArea(self._initial_edit_text, id="edit-msg-editor")
            if self._downstream_count > 0:
                note = (
                    f"Saving will persist the edit and truncate {self._downstream_count} downstream "
                    f"message(s) so future model responses stay consistent with the edited context."
                )
            else:
                note = "Saving updates persistent chat history and future model context (Ctrl+S to save)."
            yield Static(note, id="edit-msg-note", markup=False)
            with Horizontal(id="edit-msg-actions"):
                yield Button("Cancel", id="btn-edit-cancel")
                yield Button("Save Edit (Ctrl+S)", id="btn-edit-save", variant="primary")

    def on_mount(self) -> None:
        try:
            self.query_one("#edit-msg-editor", ClipboardTextArea).focus()
        except Exception:
            pass

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_save(self) -> None:
        editor = self.query_one("#edit-msg-editor", ClipboardTextArea)
        self.dismiss(
            {
                "text": editor.text,
                "selection_start": self._selection_start if self._is_selection else None,
                "selection_end": self._selection_end if self._is_selection else None,
                "truncate_downstream": True,
            }
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-edit-save":
            self.action_save()
        else:
            self.action_cancel()


class AttachFileModal(ModalScreen[str | None]):
    """Workspace file attachment picker supporting images, PDFs, Office docs, CSV, JSON, and code."""

    BINDINGS = [Binding("escape", "cancel", "Cancel", show=False)]

    DEFAULT_CSS = """
    AttachFileModal {
        align: center middle;
        background: rgba(2, 6, 23, 0.80);
    }
    #attach-dialog {
        width: 78;
        max-width: 92%;
        height: 88%;
        max-height: 26;
        padding: 1 2;
        background: #0f172a;
        border: round #38bdf8;
    }
    #attach-title {
        text-style: bold;
        color: #7dd3fc;
        margin-bottom: 1;
    }
    #attach-hint {
        color: #94a3b8;
        margin-bottom: 1;
    }
    #attach-path-input {
        margin-bottom: 1;
    }
    #attach-list {
        height: 1fr;
        min-height: 4;
        border: round #1e293b;
        background: #090e1a;
        margin-bottom: 1;
    }
    #attach-actions {
        height: auto;
        align-horizontal: right;
    }
    #attach-actions Button {
        margin-left: 1;
    }
    """

    def __init__(self, workspace: Path) -> None:
        super().__init__()
        self._workspace = workspace.resolve()
        self._candidate_files = self._discover_workspace_files()
        self._filtered_files: list[str] = list(self._candidate_files)

    def _discover_workspace_files(self) -> list[str]:
        from em_harness.attachments import (
            SUPPORTED_ATTACHMENT_EXTENSIONS,
            is_supported_attachment_path,
        )

        _ = SUPPORTED_ATTACHMENT_EXTENSIONS
        skip_dirs = {
            ".git",
            "node_modules",
            "__pycache__",
            ".venv",
            "venv",
            "dist",
            "build",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
        }
        found: list[str] = []
        try:
            for dirpath, dirnames, filenames in os.walk(self._workspace):
                # Prune ignored directories in-place before descending to prevent UI freezes
                dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
                parent = Path(dirpath)
                for fname in sorted(filenames):
                    if len(found) >= 80:
                        return found
                    item = parent / fname
                    if item.is_file() and is_supported_attachment_path(item):
                        try:
                            rel = str(item.relative_to(self._workspace))
                        except ValueError:
                            continue
                        found.append(rel)
        except Exception:
            pass
        return found

    def compose(self) -> ComposeResult:
        with Vertical(id="attach-dialog"):
            yield Static("Attach Workspace File", id="attach-title", markup=False)
            yield Static(
                "Supported: PNG, JPEG, WEBP, PDF, DOCX, PPTX, XLSX, TXT, MD, CSV, JSON, code files.",
                id="attach-hint",
                markup=False,
            )
            yield ClipboardInput(
                placeholder="Type to filter or enter relative workspace path (e.g. docs/spec.pdf)",
                id="attach-path-input",
            )
            with ListView(id="attach-list"):
                for rel in self._filtered_files:
                    yield ListItem(Static(sanitize_terminal_text(rel), markup=False))
            with Horizontal(id="attach-actions"):
                yield Button("Cancel", id="btn-attach-cancel")
                yield Button("Attach", id="btn-attach-confirm", variant="primary")

    def on_mount(self) -> None:
        try:
            self.query_one("#attach-path-input", ClipboardInput).focus()
        except Exception:
            pass

    def action_cancel(self) -> None:
        self.dismiss(None)

    async def on_input_changed(self, event: Any) -> None:
        if getattr(event.input, "id", None) != "attach-path-input":
            return
        query = str(event.value or "").strip().lower()
        if not query:
            matched = list(self._candidate_files)
        else:
            matched = [rel for rel in self._candidate_files if query in rel.lower()]
        if matched == self._filtered_files:
            return
        self._filtered_files = matched
        try:
            lv = self.query_one("#attach-list", ListView)
            await lv.clear()
            for rel in self._filtered_files:
                await lv.append(ListItem(Static(sanitize_terminal_text(rel), markup=False)))
        except NoMatches:
            pass

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        idx = event.list_view.index
        if idx is not None and 0 <= idx < len(self._filtered_files):
            inp = self.query_one("#attach-path-input", ClipboardInput)
            inp.value = self._filtered_files[idx]

    def on_input_submitted(self, event: Input.Submitted) -> None:
        val = event.value.strip()
        if val:
            self.dismiss(val)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-attach-confirm":
            val = self.query_one("#attach-path-input", ClipboardInput).value.strip()
            self.dismiss(val or None)
        else:
            self.dismiss(None)



class WorkspacePickerModal(ModalScreen[Path | dict[str, Any] | None]):
    """Interactive workspace picker supporting Host directories AND Virtual OCI workspaces."""

    BINDINGS = [Binding("escape", "cancel", "Cancel", show=False)]
    DEFAULT_CSS = """
    WorkspacePickerModal {
        align: center middle;
        background: rgba(8, 13, 25, 0.88);
    }
    #ws-dialog {
        width: 114;
        max-width: 98%;
        height: 96%;
        min-height: 16;
        max-height: 98%;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 0 1;
    }
    #ws-dialog Button,
    #ws-dialog Button.-style-default,
    #ws-dialog Button.-style-flat,
    #ws-dialog Button:hover,
    #ws-dialog Button:focus,
    #ws-dialog Button:disabled {
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 8;
        padding: 0 1;
        border: none;
        border-top: none;
        border-bottom: none;
        border-left: none;
        border-right: none;
    }
    #ws-title {
        color: #f8fafc;
        text-style: bold;
        margin-bottom: 0;
    }
    #ws-active-banner {
        height: auto;
        padding: 0 1;
        margin-bottom: 0;
        text-style: bold;
    }
    #ws-active-banner.ws-mode-actual {
        background: #0d2b1d;
        color: #86efac;
        border-left: thick #22c55e;
    }
    #ws-active-banner.ws-mode-virtual {
        background: #2b1d09;
        color: #fde68a;
        border-left: thick #f59e0b;
    }
    #ws-top-activation-bar {
        height: auto;
        padding: 0 1;
        margin-bottom: 0;
        background: #111c33;
        align-vertical: middle;
    }
    .ws-top-label {
        width: auto;
        color: #cbd5e1;
        margin-right: 1;
    }
    #ws-top-activation-bar Button {
        margin-right: 2;
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 10;
        padding: 0 1;
        border: none;
        border-top: none;
        border-bottom: none;
        border-left: none;
        border-right: none;
    }
    .ws-section-header {
        height: auto;
        align-vertical: middle;
        margin-bottom: 0;
    }
    .ws-section-header Static {
        width: 1fr;
    }
    .ws-section-header Button {
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 10;
        padding: 0 1;
        border: none;
        border-top: none;
        border-bottom: none;
        border-left: none;
        border-right: none;
    }
    #ws-host-section {
        height: auto;
        border: round #1e293b;
        background: #0b1324;
        padding: 0 1;
        margin-bottom: 0;
    }
    #ws-host-section.ws-section-active {
        border: heavy #22c55e;
        background: #0a1b16;
    }
    #ws-host-title {
        color: #86efac;
        text-style: bold;
        margin-bottom: 0;
    }
    #ws-virtual-section.ws-section-active {
        border: heavy #f59e0b;
        background: #1d160b;
    }
    #ws-body-scroll {
        height: 1fr;
        min-height: 6;
    }
    #ws-hint {
        color: #94a3b8;
        margin-bottom: 0;
    }
    #ws-quick-row {
        height: auto;
        margin-bottom: 0;
        align-vertical: middle;
    }
    #ws-quick-row Button {
        margin-right: 1;
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 9;
        padding: 0 1;
        border: none;
        border-top: none;
        border-bottom: none;
        border-left: none;
        border-right: none;
    }
    #ws-quick-select {
        width: 1fr;
        margin-bottom: 0;
    }
    #ws-path-input {
        margin-bottom: 0;
    }
    #ws-dir-list {
        height: auto;
        min-height: 3;
        max-height: 8;
        border: round #38bdf8;
        background: #090e1a;
        margin-bottom: 0;
        display: none;
    }
    #ws-dir-list.has-suggestions {
        display: block;
    }
    #ws-virtual-section {
        height: auto;
        border: round #1e3a5f;
        background: #0b1324;
        padding: 0 1;
        margin-top: 0;
    }
    #ws-virtual-title {
        color: #7dd3fc;
        text-style: bold;
        margin-bottom: 0;
    }
    #ws-virtual-status {
        color: #cbd5e1;
        margin-bottom: 0;
    }
    #ws-vws-list {
        height: auto;
        max-height: 6;
        border: round #1e293b;
        background: #090f1d;
        padding: 0 1;
        margin-bottom: 0;
    }
    .ws-vws-row {
        height: auto;
        align-vertical: middle;
        margin-bottom: 0;
        padding: 0;
    }
    .ws-vws-info {
        width: 1fr;
        color: #e2e8f0;
    }
    .ws-vws-row Button {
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
    }
    .ws-virtual-row {
        height: auto;
        margin-bottom: 0;
        align-vertical: middle;
    }
    .ws-virtual-row Input {
        width: 1fr;
        margin-right: 1;
    }
    .ws-virtual-row Select {
        width: 1fr;
        margin-right: 1;
    }
    #ws-import-path {
        width: 2fr;
    }
    #ws-import-name {
        width: 1fr;
    }
    .ws-virtual-row Button {
        margin-right: 1;
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 9;
        padding: 0 1;
        border: none;
        border-top: none;
        border-bottom: none;
        border-left: none;
        border-right: none;
    }
    #ws-error {
        color: #fca5a5;
        height: auto;
        margin-bottom: 0;
    }
    #ws-actions {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    #ws-actions Button {
        margin-left: 1;
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 10;
        padding: 0 2;
        border: none;
        border-top: none;
        border-bottom: none;
        border-left: none;
        border-right: none;
    }
    """

    def __init__(
        self,
        current_workspace: Path,
        *,
        active_oci_image: str | None = None,
        available_oci_images: list[str] | None = None,
        available_chat_workspaces: list[dict[str, str]] | None = None,
        virtual_workspaces: list[dict[str, Any]] | None = None,
        oci_store: Any | None = None,
        mode_manager: Any | None = None,
        can_export_virtual: bool = False,
        default_export_path: str = "",
        effective_workspace: Path | None = None,
        workspace_session_id: str = "",
    ) -> None:
        super().__init__()
        self._current_workspace = current_workspace.expanduser().resolve()
        self._active_oci_image = (active_oci_image or "").strip()
        self._is_virtual_active = bool(self._active_oci_image)
        self._effective_workspace = (
            effective_workspace.expanduser().resolve()
            if effective_workspace is not None
            else self._current_workspace
        )
        self._workspace_session_id = sanitize_terminal_text(workspace_session_id).strip()
        self._available_oci_images = list(available_oci_images or [])
        self._available_chat_workspaces = list(available_chat_workspaces or [])
        self._oci_store = oci_store
        self._mode_manager = mode_manager
        self._virtual_workspaces: list[dict[str, Any]] = list(virtual_workspaces or [])
        if not self._virtual_workspaces and self._oci_store is not None:
            self._virtual_workspaces = self._build_vws_items_from_store()
        self._chat_ws_by_key = {
            str(item.get("key") or ""): item
            for item in self._available_chat_workspaces
            if item.get("key")
        }
        self._can_export_virtual = bool(can_export_virtual or self._active_oci_image)
        self._default_export_path = default_export_path.strip() or str(
            self._current_workspace / "em-workspace-export.tar"
        )
        self._quick_options = discover_workspace_options(self._current_workspace)
        self._browsing_dir = self._current_workspace
        self._dir_entries: list[tuple[str, str]] = []
        self._syncing = False
        self._last_quick_value: str | None = None
        self._initial_quick_value: str | None = None
        self._initial_quick_consumed: bool = False
        self._last_input_value: str = str(self._current_workspace)
        self._pending_remove_idx: int | None = None
        self._dir_refresh_seq: int = 0

    def _build_vws_items_from_store(self) -> list[dict[str, Any]]:
        if self._oci_store is None:
            return []
        items: list[dict[str, Any]] = []
        try:
            recs = self._oci_store.list_virtual_workspace_records()
        except Exception:
            recs = []
        for rec in recs:
            is_act = (
                self._is_virtual_active
                and rec.image_ref == self._active_oci_image
                and rec.workspace_id == self._workspace_session_id
            )
            items.append(
                {
                    "workspace_id": rec.workspace_id,
                    "image_ref": rec.image_ref,
                    "dir_name": rec.dir_name,
                    "upperdir_path": str(rec.upperdir_path),
                    "file_count": int(getattr(rec, "file_count", 0) or 0),
                    "is_active": is_act,
                }
            )
        return items

    def _format_active_banner(self) -> str:
        if self._is_virtual_active:
            img = sanitize_terminal_text(self._active_oci_image)
            sid_part = f" · id={self._workspace_session_id}" if self._workspace_session_id else ""
            eff = sanitize_terminal_text(str(self._effective_workspace))
            return (
                f"ACTIVE MODE: [VIRTUAL — OCI CONTAINER: {img}{sid_part}]\n"
                f"Isolated root: {eff}  (Host directory paused)"
            )
        cur = sanitize_terminal_text(str(self._current_workspace))
        return (
            f"ACTIVE MODE: [ACTUAL — HOST DIRECTORY]\n"
            f"Direct host path: {cur}"
        )

    def _compose_host_section(self, host_section_class: str, host_badge: str) -> ComposeResult:
        with Vertical(id="ws-host-section", classes=host_section_class):
            with Horizontal(classes="ws-section-header"):
                yield Static(
                    f"ACTUAL MODE — Host Directory  {host_badge}",
                    id="ws-host-title",
                    markup=False,
                )
                if not self._is_virtual_active:
                    yield Button("Activated", id="btn-ws-host-state", variant="success", disabled=True)
                else:
                    yield Button("Activate", id="btn-ws-activate-host", variant="primary")
            yield Static(
                "Pick a quick location or type a path (matching folders appear as you type):",
                id="ws-hint",
                markup=False,
            )
            ws_values = {val for _lbl, val in self._quick_options}
            cur_str = str(self._current_workspace)
            quick_kwargs: dict[str, Any] = {
                "allow_blank": True,
                "prompt": "Jump to an available workspace location...",
                "id": "ws-quick-select",
            }
            if cur_str in ws_values:
                quick_kwargs["value"] = cur_str
                self._last_quick_value = cur_str
                self._initial_quick_value = cur_str
            with Horizontal(id="ws-quick-row"):
                yield Button("Up (..)", id="btn-ws-up")
                yield Button("Home (~)", id="btn-ws-home")
                yield Button("Current (cwd)", id="btn-ws-cwd")
                yield Select(self._quick_options, **quick_kwargs)
            yield Input(
                value=cur_str,
                placeholder="Type a host directory path to see matching folders...",
                id="ws-path-input",
            )
            yield ListView(id="ws-dir-list")

    def _build_vws_row_widgets(self) -> list[Any]:
        if not self._virtual_workspaces:
            return [
                Static(
                    "No virtual workspaces created yet. Create or import one below.",
                    id="ws-vws-empty",
                    markup=False,
                )
            ]
        rows: list[Any] = []
        for idx, item in enumerate(self._virtual_workspaces):
            ws_id = sanitize_terminal_text(str(item.get("workspace_id") or "default"))
            img_ref = sanitize_terminal_text(str(item.get("image_ref") or "ubuntu:24.04"))
            fcount = int(item.get("file_count", 0) or 0)
            is_act = bool(item.get("is_active"))
            active_tag = " [ACTIVE]" if is_act else ""
            action_btn = (
                Button("Activated", id=f"btn-vws-active--{idx}", variant="success", disabled=True)
                if is_act
                else Button("Attach", id=f"btn-vws-attach--{idx}", variant="primary")
            )
            rows.append(
                Horizontal(
                    Static(
                        f"{ws_id} · {img_ref} · {fcount} file(s){active_tag}",
                        classes="ws-vws-info",
                        markup=False,
                    ),
                    action_btn,
                    Button("Modify", id=f"btn-vws-modify--{idx}"),
                    Button("Export", id=f"btn-vws-export--{idx}", variant="warning"),
                    Button("Remove", id=f"btn-vws-remove--{idx}", variant="error"),
                    classes="ws-vws-row",
                )
            )
        return rows

    def _compose_virtual_section(self, virtual_section_class: str, virtual_badge: str) -> ComposeResult:
        with Vertical(id="ws-virtual-section", classes=virtual_section_class):
            with Horizontal(classes="ws-section-header"):
                yield Static(
                    f"VIRTUAL MODE — Virtual Workspaces (OCI)  {virtual_badge}",
                    id="ws-virtual-title",
                    markup=False,
                )
                if self._is_virtual_active:
                    yield Button("Activated", id="btn-ws-virtual-state", variant="success", disabled=True)
                else:
                    yield Button("Activate", id="btn-ws-activate-virtual", variant="primary")
            status_line = (
                f"Active virtual workspace: {sanitize_terminal_text(self._active_oci_image)} "
                f"({sanitize_terminal_text(str(self._effective_workspace))})"
                if self._is_virtual_active
                else "Zero-Docker-daemon OCI sandboxes (create, modify, import, export, or attach)"
            )
            yield Static(status_line, id="ws-virtual-status", markup=False)
            yield Static("Virtual Workspaces List:", markup=False)
            with Vertical(id="ws-vws-list"):
                yield from self._build_vws_row_widgets()
            img_choices = [img for img in dict.fromkeys(["ubuntu:24.04", *self._available_oci_images]) if isinstance(img, str) and img.strip()]
            with Horizontal(classes="ws-virtual-row"):
                yield Input(
                    value="",
                    placeholder="New workspace name/id (optional)",
                    id="ws-create-name",
                )
                yield Select(
                    [(img, img) for img in img_choices],
                    value="ubuntu:24.04",
                    allow_blank=False,
                    id="ws-create-image-select",
                )
                yield Button("Create", id="btn-ws-create-virtual", variant="primary")
            with Horizontal(classes="ws-virtual-row"):
                yield Button(
                    "Create Empty Ubuntu Workspace",
                    id="btn-ws-create-ubuntu",
                    variant="primary",
                )
                if self._active_oci_image:
                    yield Button(
                        "Switch to Actual (Host) Mode",
                        id="btn-ws-host-mode",
                        variant="success",
                    )
            if self._available_chat_workspaces:
                chat_ws_opts = [
                    (
                        sanitize_terminal_text(str(item.get("label") or item["key"])),
                        str(item["key"]),
                    )
                    for item in self._available_chat_workspaces
                    if item.get("key")
                ]
                yield Static(
                    "Reuse virtual workspace from another chat (share live files or clone a copy):",
                    markup=False,
                )
                with Horizontal(classes="ws-virtual-row"):
                    yield Select(
                        chat_ws_opts,
                        allow_blank=True,
                        prompt="Select another chat's virtual workspace...",
                        id="ws-chat-ws-select",
                    )
                    yield Button(
                        "Attach Chat Workspace",
                        id="btn-ws-attach-chat-ws",
                        variant="primary",
                    )
                    yield Button(
                        "Clone to This Chat",
                        id="btn-ws-clone-chat-ws",
                    )
            if self._available_oci_images:
                img_opts = [(img, img) for img in self._available_oci_images]
                with Horizontal(classes="ws-virtual-row"):
                    yield Select(
                        img_opts,
                        allow_blank=True,
                        prompt="Select an existing local OCI image...",
                        id="ws-oci-image-select",
                    )
                    yield Button("Attach Selected Image", id="btn-ws-use-image")
            yield Static(
                "Import Docker/OCI image (.tar / .tar.gz from `docker save` or OCI layout):",
                markup=False,
            )
            with Horizontal(classes="ws-virtual-row"):
                yield Input(
                    value="",
                    placeholder="/path/to/my-image.tar or .tar.gz",
                    id="ws-import-path",
                )
                yield Input(
                    value="",
                    placeholder="Optional name:tag",
                    id="ws-import-name",
                )
                yield Button("Import & Use Image", id="btn-ws-import-image", variant="success")
                yield Button("Import to List", id="btn-ws-import-only")
            yield Static(
                "Export active virtual workspace (Docker-loadable .tar + SHA256SUMS):",
                markup=False,
            )
            with Horizontal(classes="ws-virtual-row"):
                yield Input(
                    value=self._default_export_path,
                    placeholder="/path/to/exported-workspace.tar",
                    id="ws-export-path",
                )
                yield Button(
                    "Export Virtual Workspace",
                    id="btn-ws-export-oci",
                    variant="warning",
                    disabled=not self._can_export_virtual,
                )

    def compose(self) -> ComposeResult:
        banner_class = "ws-mode-virtual" if self._is_virtual_active else "ws-mode-actual"
        host_section_class = "ws-section-active" if not self._is_virtual_active else ""
        virtual_section_class = "ws-section-active" if self._is_virtual_active else ""
        host_badge = "[CURRENTLY ACTIVE]" if not self._is_virtual_active else "[INACTIVE — click Activate to switch back]"
        virtual_badge = (
            f"[CURRENTLY ACTIVE: {sanitize_terminal_text(self._active_oci_image)}]"
            if self._is_virtual_active
            else "[INACTIVE]"
        )
        host_short = sanitize_terminal_text(self._current_workspace.name or str(self._current_workspace))
        virt_short = (
            sanitize_terminal_text(f"{self._active_oci_image} ({self._workspace_session_id or 'active'})")
            if self._is_virtual_active
            else "Virtual OCI"
        )
        with Vertical(id="ws-dialog"):
            yield Static("Workspace Mode & Location (Actual Host vs Virtual OCI)", id="ws-title", markup=False)
            yield Static(
                self._format_active_banner(),
                id="ws-active-banner",
                classes=banner_class,
                markup=False,
            )
            with Horizontal(id="ws-top-activation-bar"):
                yield Static(f"Actual: {host_short}", classes="ws-top-label", markup=False)
                if not self._is_virtual_active:
                    yield Button("Activated", id="btn-ws-top-actual-state", variant="success", disabled=True)
                else:
                    yield Button("Activate", id="btn-ws-top-activate-host", variant="primary")
                yield Static(f"Virtual: {virt_short}", classes="ws-top-label", markup=False)
                if self._is_virtual_active:
                    yield Button("Activated", id="btn-ws-top-virtual-state", variant="success", disabled=True)
                else:
                    yield Button("Activate", id="btn-ws-top-activate-virtual", variant="primary")
            with VerticalScroll(id="ws-body-scroll"):
                if self._is_virtual_active:
                    yield from self._compose_virtual_section(virtual_section_class, virtual_badge)
                    yield from self._compose_host_section(host_section_class, host_badge)
                else:
                    yield from self._compose_host_section(host_section_class, host_badge)
                    yield from self._compose_virtual_section(virtual_section_class, virtual_badge)
            yield Static("", id="ws-error", markup=False)
            with Horizontal(id="ws-actions"):
                yield Button("Cancel", id="btn-ws-cancel")
                yield Button(
                    "Save",
                    id="btn-ws-select",
                    variant="success",
                )

    def on_mount(self) -> None:
        focus_targets = (
            ("#ws-export-path", "#btn-ws-top-activate-host", "#ws-path-input")
            if self._is_virtual_active
            else ("#ws-path-input",)
        )
        for selector in focus_targets:
            try:
                self.query_one(selector).focus()
                return
            except Exception:
                continue

    def action_cancel(self) -> None:
        self.dismiss(None)

    async def _refresh_directory_list(self, raw_path: str, *, show: bool = True) -> None:
        self._dir_refresh_seq += 1
        seq = self._dir_refresh_seq
        text = raw_path.strip()
        try:
            lv = self.query_one("#ws-dir-list", ListView)
        except NoMatches:
            return
        if not show or not text:
            self._dir_entries = []
            try:
                if lv.has_focus:
                    self.query_one("#ws-path-input", Input).focus()
            except Exception:
                pass
            try:
                await lv.clear()
            except Exception:
                pass
            if seq == self._dir_refresh_seq:
                lv.remove_class("has-suggestions")
            return
        try:
            base_dir, entries = list_directory_suggestions(text, self._current_workspace)
        except Exception:
            base_dir, entries = self._current_workspace, []
        if seq != self._dir_refresh_seq:
            return
        self._browsing_dir = base_dir
        self._dir_entries = entries
        try:
            await lv.clear()
        except Exception:
            return
        if seq != self._dir_refresh_seq:
            return
        if entries:
            try:
                await lv.extend(
                    [ListItem(Static(label, markup=False)) for label, _path_str in entries]
                )
            except Exception:
                return
            if seq == self._dir_refresh_seq:
                lv.add_class("has-suggestions")
        else:
            try:
                if lv.has_focus:
                    self.query_one("#ws-path-input", Input).focus()
            except Exception:
                pass
            lv.remove_class("has-suggestions")

    async def _set_input_path(self, target_path: str, *, show_suggestions: bool = False) -> None:
        self._syncing = True
        self._last_input_value = target_path
        try:
            ws_input = self.query_one("#ws-path-input", Input)
            with ws_input.prevent(Input.Changed):
                ws_input.value = target_path
            self.query_one("#ws-error", Static).update("")
        except NoMatches:
            pass
        finally:
            self._syncing = False
        await self._refresh_directory_list(target_path, show=show_suggestions)

    async def _refresh_virtual_workspaces_list(self) -> None:
        if self._oci_store is not None:
            self._virtual_workspaces = self._build_vws_items_from_store()
        self._pending_remove_idx = None
        try:
            banner = self.query_one("#ws-active-banner", Static)
            banner.update(self._format_active_banner())
            banner.set_class(self._is_virtual_active, "ws-mode-virtual")
            banner.set_class(not self._is_virtual_active, "ws-mode-actual")
        except NoMatches:
            pass
        try:
            container = self.query_one("#ws-vws-list", Vertical)
        except NoMatches:
            return
        await container.remove_children()
        rows = self._build_vws_row_widgets()
        if rows:
            await container.mount(*rows)

    def _confirm_current_path(self) -> None:
        raw = self.query_one("#ws-path-input", Input).value.strip()
        try:
            canon = canonicalize_workspace(raw)
        except Exception as exc:
            self.query_one("#ws-error", Static).update(
                f"Invalid workspace directory: {sanitize_terminal_text(str(exc))}"
            )
            return
        self.dismiss(canon)

    async def on_input_changed(self, event: Any) -> None:
        if self._syncing:
            return
        if getattr(event, "input", None) is not None and event.input.id == "ws-path-input":
            if event.value == self._last_input_value:
                return
            self._last_input_value = event.value
            self._last_quick_value = None
            try:
                self.query_one("#ws-error", Static).update("")
            except NoMatches:
                pass
            await self._refresh_directory_list(event.value, show=bool(event.value.strip()))

    def on_input_submitted(self, event: Any) -> None:
        if getattr(event, "input", None) is not None and event.input.id == "ws-path-input":
            self._confirm_current_path()

    async def on_select_changed(self, event: Select.Changed) -> None:
        if self._syncing or event.select.id != "ws-quick-select" or _is_blank_select_value(event.value):
            return
        if event.select.value != event.value:
            return
        chosen = str(event.value)
        if (
            not self._initial_quick_consumed
            and self._initial_quick_value is not None
            and chosen == self._initial_quick_value
        ):
            self._initial_quick_consumed = True
            return
        self._initial_quick_consumed = True
        if chosen == self._last_quick_value:
            return
        self._last_quick_value = chosen
        await self._set_input_path(chosen, show_suggestions=False)

    async def on_list_view_selected(self, event: ListView.Selected) -> None:
        if getattr(event.list_view, "id", "") != "ws-dir-list":
            return
        idx = event.list_view.index
        if idx is not None and 0 <= idx < len(self._dir_entries):
            _label, path_str = self._dir_entries[idx]
            self._last_quick_value = None
            await self._set_input_path(path_str, show_suggestions=False)
            try:
                self.query_one("#ws-path-input", Input).focus()
            except Exception:
                pass

    def on_key(self, event: events.Key) -> None:
        if event.key == "down":
            try:
                ws_input = self.query_one("#ws-path-input", Input)
                lv = self.query_one("#ws-dir-list", ListView)
                if ws_input.has_focus and lv.has_class("has-suggestions") and self._dir_entries:
                    lv.focus()
                    if lv.index is None:
                        lv.index = 0
                    event.stop()
            except Exception:
                pass

    def _activate_host_workspace(self) -> None:
        raw = self.query_one("#ws-path-input", Input).value.strip()
        try:
            canon = canonicalize_workspace(raw) if raw else self._current_workspace
        except Exception:
            canon = self._current_workspace
        self.dismiss({"action": "use_host", "workspace": str(canon)})

    def _activate_virtual_workspace(self) -> None:
        if self._virtual_workspaces:
            first = self._virtual_workspaces[0]
            self.dismiss(
                {
                    "action": "attach_virtual",
                    "image_ref": str(first.get("image_ref") or "ubuntu:24.04"),
                    "workspace_id": str(first.get("workspace_id") or ""),
                }
            )
            return
        if self._available_chat_workspaces:
            chosen = self._available_chat_workspaces[0]
            self.dismiss(
                {
                    "action": "attach_chat_workspace",
                    "source_session_id": chosen.get("source_session_id", ""),
                    "image_ref": chosen.get("image_ref", ""),
                    "workspace_id": chosen.get("workspace_id", ""),
                }
            )
            return
        if self._available_oci_images:
            self.dismiss({"action": "use_image", "image_ref": self._available_oci_images[0]})
            return
        self.dismiss({"action": "create_ubuntu"})

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-ws-cancel":
            self.dismiss(None)
        elif bid == "btn-ws-select":
            self._confirm_current_path()
        elif bid == "btn-ws-up":
            self._last_quick_value = None
            cur = self._browsing_dir
            await self._set_input_path(str(cur.parent if cur.parent != cur else cur), show_suggestions=False)
        elif bid == "btn-ws-home":
            self._last_quick_value = None
            await self._set_input_path(str(Path.home().resolve()), show_suggestions=False)
        elif bid == "btn-ws-cwd":
            self._last_quick_value = None
            await self._set_input_path(str(Path.cwd().resolve()), show_suggestions=False)
        elif bid in {"btn-ws-host-mode", "btn-ws-activate-host", "btn-ws-top-activate-host"}:
            self._activate_host_workspace()
        elif bid in {"btn-ws-activate-virtual", "btn-ws-top-activate-virtual"}:
            self._activate_virtual_workspace()
        elif bid == "btn-ws-create-ubuntu":
            name_val = ""
            try:
                name_val = self.query_one("#ws-create-name", Input).value.strip()
            except NoMatches:
                name_val = ""
            if name_val:
                self.dismiss({"action": "create_virtual", "workspace_id": name_val, "image_ref": "ubuntu:24.04"})
            else:
                self.dismiss({"action": "create_ubuntu"})
        elif bid == "btn-ws-create-virtual":
            name_val = self.query_one("#ws-create-name", Input).value.strip()
            img_sel = self.query_one("#ws-create-image-select", Select)
            img_val = "ubuntu:24.04" if _is_blank_select_value(img_sel.value) else str(img_sel.value)
            self.dismiss({"action": "create_virtual", "workspace_id": name_val, "image_ref": img_val})
        elif bid.startswith("btn-vws-attach--"):
            try:
                idx = int(bid.split("--", 1)[1])
            except ValueError:
                return
            if 0 <= idx < len(self._virtual_workspaces):
                item = self._virtual_workspaces[idx]
                self.dismiss(
                    {
                        "action": "attach_virtual",
                        "image_ref": str(item.get("image_ref") or "ubuntu:24.04"),
                        "workspace_id": str(item.get("workspace_id") or ""),
                    }
                )
        elif bid.startswith("btn-vws-export--"):
            try:
                idx = int(bid.split("--", 1)[1])
            except ValueError:
                return
            if 0 <= idx < len(self._virtual_workspaces):
                item = self._virtual_workspaces[idx]
                out_raw = self.query_one("#ws-export-path", Input).value.strip()
                if not out_raw:
                    ws_id = str(item.get("workspace_id") or "workspace")
                    out_raw = str(self._current_workspace / f"em-workspace-{ws_id}.tar")
                self.dismiss(
                    {
                        "action": "export_virtual_target",
                        "image_ref": str(item.get("image_ref") or ""),
                        "workspace_id": str(item.get("workspace_id") or ""),
                        "output_path": out_raw,
                    }
                )
        elif bid.startswith("btn-vws-remove--"):
            try:
                idx = int(bid.split("--", 1)[1])
            except ValueError:
                return
            if 0 <= idx < len(self._virtual_workspaces):
                item = self._virtual_workspaces[idx]
                ws_id = str(item.get("workspace_id") or "")
                img_ref = str(item.get("image_ref") or "")
                if self._pending_remove_idx != idx:
                    if self._pending_remove_idx is not None:
                        try:
                            self.query_one(f"#btn-vws-remove--{self._pending_remove_idx}", Button).label = "Remove"
                        except NoMatches:
                            pass
                    self._pending_remove_idx = idx
                    event.button.label = "Confirm"
                    self.query_one("#ws-error", Static).update(
                        f"Click 'Confirm' again to permanently remove virtual workspace '{sanitize_terminal_text(ws_id)}'."
                    )
                    return
                if self._mode_manager is not None:
                    self._mode_manager.delete_virtual_workspace(img_ref, workspace_id=ws_id)
                    self._is_virtual_active = bool(self._mode_manager.has_virtual_workspace())
                    self._active_oci_image = str(getattr(self._mode_manager, "_workspace_image", "") or "")
                    self._workspace_session_id = str(getattr(self._mode_manager, "_workspace_session_id", "") or "")
                    await self._refresh_virtual_workspaces_list()
                    self.query_one("#ws-error", Static).update(
                        f"Removed virtual workspace '{sanitize_terminal_text(ws_id)}'."
                    )
                else:
                    self.dismiss(
                        {
                            "action": "delete_virtual",
                            "image_ref": img_ref,
                            "workspace_id": ws_id,
                        }
                    )
        elif bid.startswith("btn-vws-modify--"):
            try:
                idx = int(bid.split("--", 1)[1])
            except ValueError:
                return
            if 0 <= idx < len(self._virtual_workspaces):
                item = self._virtual_workspaces[idx]
                ws_id = str(item.get("workspace_id") or "")
                img_ref = str(item.get("image_ref") or "")
                if self._oci_store is not None:
                    async def _after_modify(_res: dict[str, Any] | None) -> None:
                        if self._mode_manager is not None:
                            self._is_virtual_active = bool(self._mode_manager.has_virtual_workspace())
                            self._active_oci_image = str(getattr(self._mode_manager, "_workspace_image", "") or "")
                            self._workspace_session_id = str(getattr(self._mode_manager, "_workspace_session_id", "") or "")
                        await self._refresh_virtual_workspaces_list()
                        if isinstance(_res, dict) and _res.get("cloned_workspace_id"):
                            self.query_one("#ws-error", Static).update(
                                f"Cloned virtual workspace into '{sanitize_terminal_text(str(_res['cloned_workspace_id']))}'."
                            )

                    self.app.push_screen(
                        VirtualWorkspaceModifyModal(
                            oci_store=self._oci_store,
                            mode_manager=self._mode_manager,
                            image_ref=img_ref,
                            workspace_id=ws_id,
                        ),
                        callback=_after_modify,
                    )
                else:
                    self.dismiss(
                        {
                            "action": "modify_virtual",
                            "image_ref": img_ref,
                            "workspace_id": ws_id,
                        }
                    )
        elif bid in {"btn-ws-attach-chat-ws", "btn-ws-clone-chat-ws"}:
            try:
                sel = self.query_one("#ws-chat-ws-select", Select)
                if _is_blank_select_value(sel.value):
                    self.query_one("#ws-error", Static).update(
                        "Select a virtual workspace from another chat first."
                    )
                    return
                chosen = self._chat_ws_by_key.get(str(sel.value))
                if not chosen:
                    self.query_one("#ws-error", Static).update("Selected virtual workspace not found.")
                    return
                self.dismiss(
                    {
                        "action": "clone_chat_workspace"
                        if bid == "btn-ws-clone-chat-ws"
                        else "attach_chat_workspace",
                        "source_session_id": chosen.get("source_session_id", ""),
                        "image_ref": chosen.get("image_ref", ""),
                        "workspace_id": chosen.get("workspace_id", ""),
                    }
                )
            except NoMatches:
                self.query_one("#ws-error", Static).update(
                    "No virtual workspaces from other chats are available yet."
                )
        elif bid == "btn-ws-use-image":
            try:
                sel = self.query_one("#ws-oci-image-select", Select)
                if _is_blank_select_value(sel.value):
                    self.query_one("#ws-error", Static).update("Select a local OCI image first.")
                    return
                self.dismiss({"action": "use_image", "image_ref": str(sel.value)})
            except NoMatches:
                self.query_one("#ws-error", Static).update("No local OCI images available yet.")
        elif bid in {"btn-ws-import-image", "btn-ws-import-only"}:
            tar_raw = self.query_one("#ws-import-path", Input).value.strip()
            img_name = self.query_one("#ws-import-name", Input).value.strip()
            if not tar_raw:
                self.query_one("#ws-error", Static).update(
                    "Enter the path to a Docker/OCI .tar or .tar.gz image archive to import."
                )
                return
            tar_path = Path(tar_raw).expanduser()
            if not tar_path.is_file():
                self.query_one("#ws-error", Static).update(
                    f"Image archive not found: {sanitize_terminal_text(str(tar_path))}"
                )
                return
            self.dismiss(
                {
                    "action": "import_image",
                    "tar_path": str(tar_path.resolve()),
                    "image_name": img_name,
                    "activate": bid == "btn-ws-import-image",
                }
            )
        elif bid == "btn-ws-export-oci":
            if not self._can_export_virtual:
                self.query_one("#ws-error", Static).update(
                    "No virtual workspace is active for this chat."
                )
                return
            out_raw = self.query_one("#ws-export-path", Input).value.strip()
            if not out_raw:
                self.query_one("#ws-error", Static).update("Enter an output .tar path to export to.")
                return
            self.dismiss({"action": "export_workspace", "output_path": out_raw})


class VirtualWorkspaceModifyModal(ModalScreen[dict[str, Any] | None]):
    """Modify a virtual workspace: rename ID, inspect/create/edit/delete files, or clone."""

    BINDINGS = [Binding("escape", "cancel", "Close", show=False)]
    DEFAULT_CSS = """
    VirtualWorkspaceModifyModal {
        align: center middle;
        background: rgba(8, 13, 25, 0.90);
    }
    #vws-dialog {
        width: 96;
        max-width: 95%;
        height: 90%;
        min-height: 18;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #vws-title {
        color: #f8fafc;
        text-style: bold;
    }
    #vws-subtitle {
        color: #7dd3fc;
        margin-bottom: 1;
    }
    .vws-row {
        height: auto;
        margin-bottom: 1;
        align-vertical: middle;
    }
    .vws-row Input {
        width: 1fr;
        margin-right: 1;
    }
    .vws-row Select {
        width: 1fr;
        margin-right: 1;
    }
    .vws-row Button {
        margin-right: 1;
    }
    #vws-file-content {
        height: 1fr;
        min-height: 8;
        border: round #2b3b55;
        background: #080d18;
        color: #e2e8f0;
        margin-bottom: 1;
    }
    #vws-status {
        color: #86efac;
        height: auto;
        margin-bottom: 1;
    }
    #vws-actions {
        height: auto;
        align-horizontal: right;
    }
    #vws-actions Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        *,
        oci_store: Any,
        mode_manager: Any | None = None,
        image_ref: str,
        workspace_id: str,
    ) -> None:
        super().__init__()
        self._store = oci_store
        self._mode_manager = mode_manager
        self._image_ref = image_ref
        self._workspace_id = workspace_id
        self._changed = False

    def _list_files(self) -> list[str]:
        try:
            return self._store.list_workspace_files(self._image_ref, session_id=self._workspace_id)
        except Exception:
            return []

    def compose(self) -> ComposeResult:
        files = self._list_files()
        file_opts = [(f, f) for f in files]
        with Vertical(id="vws-dialog"):
            yield Static(
                f"Modify Virtual Workspace: {sanitize_terminal_text(self._workspace_id)}",
                id="vws-title",
                markup=False,
            )
            yield Static(
                f"Image: {sanitize_terminal_text(self._image_ref)} · {len(files)} file(s) in /workspace",
                id="vws-subtitle",
                markup=False,
            )
            with Horizontal(classes="vws-row"):
                yield Input(
                    value=self._workspace_id,
                    placeholder="New workspace ID",
                    id="vws-rename-input",
                )
                yield Button("Rename ID", id="btn-vws-rename", variant="primary")
                yield Button("Clone Copy", id="btn-vws-clone", variant="default")
            with Horizontal(classes="vws-row"):
                yield Select(
                    file_opts,
                    allow_blank=True,
                    prompt="Select a file in /workspace...",
                    id="vws-file-select",
                )
                yield Button("Load File", id="btn-vws-load-file")
                yield Button("Delete File", id="btn-vws-del-file", variant="error")
            with Horizontal(classes="vws-row"):
                yield Input(
                    value="",
                    placeholder="Relative file path (e.g. notes.txt or src/main.py)",
                    id="vws-file-path",
                )
                yield Button("Save File", id="btn-vws-save-file", variant="success")
            yield ClipboardTextArea("", id="vws-file-content")
            yield Static("", id="vws-status", markup=False)
            with Horizontal(id="vws-actions"):
                yield Button("Done", id="btn-vws-close", variant="primary")

    def _refresh_file_select(self) -> None:
        files = self._list_files()
        try:
            self.query_one("#vws-subtitle", Static).update(
                f"Image: {sanitize_terminal_text(self._image_ref)} · {len(files)} file(s) in /workspace"
            )
            sel = self.query_one("#vws-file-select", Select)
            sel.set_options([(f, f) for f in files])
        except NoMatches:
            pass

    def action_cancel(self) -> None:
        self.dismiss({"changed": self._changed, "workspace_id": self._workspace_id})

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-vws-close":
            self.dismiss({"changed": self._changed, "workspace_id": self._workspace_id})
        elif bid == "btn-vws-rename":
            new_id = self.query_one("#vws-rename-input", Input).value.strip()
            if not new_id:
                self.query_one("#vws-status", Static).update("Enter a valid new workspace ID.")
                return
            try:
                if self._mode_manager is not None:
                    self._mode_manager.rename_virtual_workspace(
                        self._image_ref,
                        old_workspace_id=self._workspace_id,
                        new_workspace_id=new_id,
                    )
                else:
                    self._store.rename_workspace_upperdir(
                        self._image_ref,
                        old_session_id=self._workspace_id,
                        new_session_id=new_id,
                    )
                self._workspace_id = new_id
                self._changed = True
                self.query_one("#vws-title", Static).update(
                    f"Modify Virtual Workspace: {sanitize_terminal_text(new_id)}"
                )
                self._refresh_file_select()
                self.query_one("#vws-status", Static).update(
                    f"Renamed workspace to '{sanitize_terminal_text(new_id)}'."
                )
            except Exception as exc:
                self.query_one("#vws-status", Static).update(f"Error: {sanitize_terminal_text(str(exc))}")
        elif bid == "btn-vws-clone":
            import secrets as _secrets

            target_id = f"{self._workspace_id}-copy-{_secrets.token_hex(2)}"
            try:
                self._store.clone_workspace_upperdir(
                    self._image_ref,
                    source_session_id=self._workspace_id,
                    target_session_id=target_id,
                    overwrite=True,
                )
                self._changed = True
                self.dismiss(
                    {
                        "changed": True,
                        "workspace_id": self._workspace_id,
                        "cloned_workspace_id": target_id,
                    }
                )
            except Exception as exc:
                self.query_one("#vws-status", Static).update(f"Error: {sanitize_terminal_text(str(exc))}")
        elif bid == "btn-vws-load-file":
            sel = self.query_one("#vws-file-select", Select)
            if _is_blank_select_value(sel.value):
                self.query_one("#vws-status", Static).update("Select a file to load first.")
                return
            rel = str(sel.value)
            try:
                text = self._store.read_workspace_file(
                    self._image_ref, session_id=self._workspace_id, rel_path=rel
                )
                self.query_one("#vws-file-path", Input).value = rel
                self.query_one("#vws-file-content", ClipboardTextArea).load_text(text)
                self.query_one("#vws-status", Static).update(f"Loaded '{sanitize_terminal_text(rel)}'.")
            except Exception as exc:
                self.query_one("#vws-status", Static).update(f"Error: {sanitize_terminal_text(str(exc))}")
        elif bid == "btn-vws-save-file":
            rel = self.query_one("#vws-file-path", Input).value.strip()
            if not rel:
                self.query_one("#vws-status", Static).update("Enter a relative file path to save.")
                return
            content = self.query_one("#vws-file-content", ClipboardTextArea).text
            try:
                self._store.write_workspace_file(
                    self._image_ref,
                    session_id=self._workspace_id,
                    rel_path=rel,
                    content=content,
                )
                self._changed = True
                self._refresh_file_select()
                self.query_one("#vws-status", Static).update(f"Saved '{sanitize_terminal_text(rel)}'.")
            except Exception as exc:
                self.query_one("#vws-status", Static).update(f"Error: {sanitize_terminal_text(str(exc))}")
        elif bid == "btn-vws-del-file":
            sel = self.query_one("#vws-file-select", Select)
            rel = self.query_one("#vws-file-path", Input).value.strip()
            if not _is_blank_select_value(sel.value):
                rel = str(sel.value)
            if not rel:
                self.query_one("#vws-status", Static).update("Select or enter a file path to delete.")
                return
            try:
                deleted = self._store.delete_workspace_file(
                    self._image_ref, session_id=self._workspace_id, rel_path=rel
                )
                if deleted:
                    self._changed = True
                    self._refresh_file_select()
                    self.query_one("#vws-status", Static).update(f"Deleted '{sanitize_terminal_text(rel)}'.")
                else:
                    self.query_one("#vws-status", Static).update(f"File not found: '{sanitize_terminal_text(rel)}'.")
            except Exception as exc:
                self.query_one("#vws-status", Static).update(f"Error: {sanitize_terminal_text(str(exc))}")


class _InspectRenderView(Static):
    """Readable Markdown/text panel exposing `.text` for clipboard & tests."""

    def __init__(self, renderable: Any, *, plain_text: str, **kwargs: Any) -> None:
        super().__init__(renderable, **kwargs)
        self._plain_text = plain_text

    @property
    def text(self) -> str:
        return self._plain_text

    def set_rendered(self, renderable: Any, *, plain_text: str) -> None:
        self._plain_text = plain_text
        self.update(renderable)


class ToolInspectionModal(ModalScreen[None]):
    """Interactive inspector modal for launched tool calls with parsed human-readable view."""

    BINDINGS = [Binding("escape", "cancel", "Close", show=False)]
    DEFAULT_CSS = """
    ToolInspectionModal {
        align: center middle;
        background: rgba(8, 13, 25, 0.88);
    }
    #ti-dialog {
        width: 98;
        max-width: 96%;
        height: 88%;
        min-height: 16;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #ti-title {
        color: #f8fafc;
        text-style: bold;
    }
    #ti-summary {
        color: #e2e8f0;
        margin-top: 0;
    }
    #ti-subtitle {
        color: #7dd3fc;
        margin-bottom: 1;
    }
    .ti-label {
        color: #93c5fd;
        text-style: bold;
        margin-bottom: 0;
    }
    #ti-args-scroll {
        height: 10;
        min-height: 4;
        max-height: 38%;
        border: round #2b3b55;
        background: #0b1120;
        padding: 0 1;
        margin-bottom: 1;
    }
    #ti-output-scroll {
        height: 1fr;
        min-height: 6;
        border: round #2b3b55;
        background: #0b1120;
        padding: 0 1;
        margin-bottom: 1;
    }
    #ti-args-view, #ti-output-view {
        height: auto;
        width: 100%;
        color: #e2e8f0;
    }
    #ti-actions {
        height: auto;
        min-height: 3;
        dock: bottom;
        align-horizontal: right;
    }
    #ti-actions Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        outcome: dict[str, Any] | None = None,
        status: str = "completed",
        vault: SecretVault | None = None,
    ) -> None:
        super().__init__()
        self._tool_name = sanitize_terminal_text(tool_name)
        args_dict = arguments if isinstance(arguments, dict) else {}
        self._summary_line = format_tool_approval_summary(
            tool_name, args_dict, vault=vault
        )
        self._args_markdown = format_tool_inspection_arguments_markdown(
            tool_name, arguments, vault=vault
        )
        self._outcome_markdown = format_tool_inspection_outcome_markdown(
            tool_name, outcome, arguments=args_dict, vault=vault
        )
        self._args_raw = format_raw_json_value(
            arguments if arguments is not None else {}, vault=vault
        )
        self._outcome_raw = (
            format_raw_json_value(outcome, vault=vault)
            if outcome is not None
            else "(Tool is still running or awaiting completion)"
        )
        self._arguments_text = self._args_markdown
        self._outcome_text = self._outcome_markdown
        self._showing_raw_json = False
        self._status = sanitize_terminal_text(status)

    @property
    def showing_raw_json(self) -> bool:
        return self._showing_raw_json

    @property
    def args_markdown(self) -> str:
        return self._args_markdown

    @property
    def outcome_markdown(self) -> str:
        return self._outcome_markdown

    @staticmethod
    def _format_payload(payload: Any) -> str:
        return format_raw_json_value(payload)

    def compose(self) -> ComposeResult:
        with Vertical(id="ti-dialog"):
            yield Static(f"Tool Inspector: {self._tool_name}", id="ti-title", markup=False)
            yield Static(self._summary_line, id="ti-summary", markup=False)
            yield Static(f"Status: {self._status}", id="ti-subtitle", markup=False)
            yield Static("Arguments", classes="ti-label", markup=False)
            with VerticalScroll(id="ti-args-scroll"):
                yield _InspectRenderView(
                    build_markdown_renderable(self._args_markdown),
                    plain_text=self._args_markdown,
                    id="ti-args-view",
                )
            yield Static("Result / Output", classes="ti-label", markup=False)
            with VerticalScroll(id="ti-output-scroll"):
                yield _InspectRenderView(
                    build_markdown_renderable(self._outcome_markdown),
                    plain_text=self._outcome_markdown,
                    id="ti-output-view",
                )
            with Horizontal(id="ti-actions"):
                yield Button("Show Raw JSON", id="btn-ti-toggle-raw", variant="default")
                yield Button("Copy Arguments", id="btn-ti-copy-args")
                yield Button("Copy Output", id="btn-ti-copy-out", variant="primary")
                yield Button("Close", id="btn-ti-close")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _sync_render_mode(self) -> None:
        args_view = self.query_one("#ti-args-view", _InspectRenderView)
        out_view = self.query_one("#ti-output-view", _InspectRenderView)
        toggle_btn = self.query_one("#btn-ti-toggle-raw", Button)
        if self._showing_raw_json:
            self._arguments_text = self._args_raw
            self._outcome_text = self._outcome_raw
            args_view.set_rendered(Text(self._args_raw), plain_text=self._args_raw)
            out_view.set_rendered(Text(self._outcome_raw), plain_text=self._outcome_raw)
            toggle_btn.label = "Show Readable View"
        else:
            self._arguments_text = self._args_markdown
            self._outcome_text = self._outcome_markdown
            args_view.set_rendered(
                build_markdown_renderable(self._args_markdown),
                plain_text=self._args_markdown,
            )
            out_view.set_rendered(
                build_markdown_renderable(self._outcome_markdown),
                plain_text=self._outcome_markdown,
            )
            toggle_btn.label = "Show Raw JSON"
        toggle_btn.remove_class("-active")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-ti-close":
            self.dismiss(None)
        elif bid == "btn-ti-toggle-raw":
            self._showing_raw_json = not self._showing_raw_json
            self._sync_render_mode()
        elif bid == "btn-ti-copy-args":
            if copy_text_to_clipboard(self, self._arguments_text):
                event.button.label = "Copied ✓"
        elif bid == "btn-ti-copy-out":
            if copy_text_to_clipboard(self, self._outcome_text):
                event.button.label = "Copied ✓"


class TeamManagerModal(ModalScreen[dict[str, Any] | None]):
    """Boss / Manager control modal with live agent status refresh and full activity/output inspector."""

    BINDINGS = [Binding("escape", "cancel", "Close", show=False)]
    DEFAULT_CSS = """
    TeamManagerModal {
        align: center middle;
        background: rgba(8, 13, 25, 0.88);
    }
    #tm-dialog {
        width: 108;
        max-width: 96%;
        height: 92%;
        min-height: 16;
        max-height: 94%;
        background: #0f172a;
        border: heavy #38bdf8;
        padding: 1 2;
    }
    #tm-title {
        color: #f8fafc;
        text-style: bold;
    }
    #tm-subtitle {
        color: #7dd3fc;
        margin-bottom: 1;
    }
    #tm-body-scroll {
        height: 1fr;
        min-height: 6;
    }
    #tm-agents-container {
        height: auto;
    }
    .tm-agent-row {
        height: auto;
        border: round #1e293b;
        background: #0b1324;
        padding: 0 1;
        margin-bottom: 1;
    }
    .tm-agent-row.tm-status-running {
        border: round #0284c7;
        background: #0b192c;
    }
    .tm-agent-row.tm-status-completed {
        border: round #16a34a;
        background: #0a1f16;
    }
    .tm-agent-row.tm-status-error {
        border: round #dc2626;
        background: #241016;
    }
    .tm-agent-row.tm-status-stopped {
        border: round #d97706;
        background: #221a0b;
    }
    .tm-agent-header {
        color: #f8fafc;
        text-style: bold;
    }
    .tm-agent-meta {
        color: #cbd5e1;
    }
    .tm-agent-activity {
        color: #93c5fd;
    }
    .tm-agent-actions {
        height: auto;
        margin-top: 0;
    }
    .tm-agent-actions Button {
        margin-right: 1;
    }
    #tm-inspector-panel {
        height: auto;
        border: heavy #38bdf8;
        background: #071121;
        padding: 1;
        margin-bottom: 1;
        display: none;
    }
    #tm-inspector-panel.visible {
        display: block;
    }
    #tm-inspector-title {
        color: #38bdf8;
        text-style: bold;
        margin-bottom: 0;
    }
    #tm-inspector-scroll {
        height: auto;
        max-height: 16;
        border: round #1e293b;
        background: #090e1a;
        padding: 0 1;
        margin-top: 0;
        margin-bottom: 1;
    }
    #tm-inspector-body {
        color: #e2e8f0;
        height: auto;
    }
    .tm-section-title {
        color: #fde68a;
        text-style: bold;
        margin-top: 1;
    }
    #tm-error {
        color: #fca5a5;
        height: auto;
    }
    #tm-actions {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    #tm-actions Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        *,
        workspace_label: str,
        agents: list[dict[str, Any]],
        active_mode: str,
        agents_provider: Callable[[], list[dict[str, Any]]] | None = None,
        trace_provider: Callable[[str], list[dict[str, Any]]] | None = None,
        initial_inspect_agent_id: str | None = None,
    ) -> None:
        super().__init__()
        self._workspace_label = sanitize_terminal_text(workspace_label)
        self._agents = [dict(a) for a in agents]
        self._active_mode = active_mode
        self._agents_provider = agents_provider
        self._trace_provider = trace_provider
        self._selected_inspect_id: str | None = initial_inspect_agent_id
        self._last_render_sig: str = ""
        self._poll_timer: Any | None = None
        self._rebuilding: bool = False
        self._rebuild_pending: bool = False

    def _format_subtitle(self) -> str:
        running = sum(1 for a in self._agents if str(a.get("status")) == "running")
        live_tag = " · Live auto-refresh ON" if self._agents_provider is not None else ""
        return (
            f"Shared Workspace: {self._workspace_label} | Mode: {self._active_mode} "
            f"| Agents: {running} running / {len(self._agents)} total{live_tag}"
        )

    @staticmethod
    def _agent_render_signature(agents: list[dict[str, Any]], inspect_id: str | None) -> str:
        compact = [
            (
                a.get("agent_id"),
                a.get("status"),
                a.get("rounds_used"),
                a.get("tool_calls_count"),
                a.get("tokens_used"),
                a.get("current_action"),
                len(a.get("activity_log") or []),
                len(a.get("touched_files") or []),
                a.get("last_updated_at"),
                a.get("summary"),
                a.get("error"),
            )
            for a in agents
        ]
        return json.dumps({"inspect": inspect_id, "agents": compact}, default=str)

    def _build_agent_row_widgets(self, ag: dict[str, Any]) -> Vertical:
        aid = str(ag.get("agent_id", ""))
        name = sanitize_terminal_text(str(ag.get("name", aid)))
        role = sanitize_terminal_text(str(ag.get("role", "")))
        mode = sanitize_terminal_text(str(ag.get("mode", "agent")))
        status = sanitize_terminal_text(str(ag.get("status", "idle")))
        rounds = int(ag.get("rounds_used", 0) or 0)
        tools = int(ag.get("tool_calls_count", 0) or 0)
        tokens = int(ag.get("tokens_used", 0) or 0)
        cur_act = sanitize_terminal_text(str(ag.get("current_action") or "")).strip()
        touched = list(ag.get("touched_files") or [])
        conflicts = list(ag.get("conflict_warnings") or [])
        events = list(ag.get("activity_log") or [])
        touched_str = ", ".join(sanitize_terminal_text(str(p)) for p in touched[:4]) + (
            f" (+{len(touched) - 4} more)" if len(touched) > 4 else ""
        )
        summary_raw = str(ag.get("error") if status == "error" and ag.get("error") else (ag.get("summary") or ag.get("task") or ""))
        summary_snip = format_bidi_text(sanitize_terminal_text(summary_raw)[:200])

        children: list[Any] = [
            Static(
                f"[{status.upper()}] {name} ({aid}) | Role: {role} | Mode: {mode} "
                f"| Rounds: {rounds} | Tools: {tools} | Tokens: {tokens}",
                classes="tm-agent-header",
                markup=False,
            )
        ]
        if cur_act:
            children.append(Static(f"  Now: {cur_act}", classes="tm-agent-activity", markup=False))
        if touched_str:
            children.append(Static(f"  Touched files ({len(touched)}): {touched_str}", classes="tm-agent-meta", markup=False))
        if conflicts:
            children.append(
                Static(
                    f"  Conflicts: {' | '.join(sanitize_terminal_text(str(c)) for c in conflicts[:2])}",
                    classes="tm-agent-meta",
                    markup=False,
                )
            )
        if events:
            recent_lines = [
                f"    [{sanitize_terminal_text(str(ev.get('ts', '')))}] {sanitize_terminal_text(str(ev.get('message', '')))}"
                for ev in events[-3:]
            ]
            children.append(
                Static(
                    "  Recent steps:\n" + "\n".join(recent_lines),
                    classes="tm-agent-activity",
                    markup=False,
                )
            )
        if summary_snip:
            label_prefix = "  Summary: " if ag.get("summary") else "  Task: "
            children.append(Static(f"{label_prefix}{summary_snip}", classes="tm-agent-meta", markup=False))

        action_btns: list[Button] = [
            Button(
                "Inspect Output & Log",
                id=f"tm-inspect--{aid}",
                variant="primary",
            )
        ]
        if status == "running":
            action_btns.append(Button("Stop", id=f"tm-stop--{aid}", variant="error"))
        action_btns.append(Button("Dismiss (Free RAM)", id=f"tm-dismiss--{aid}"))
        children.append(Horizontal(*action_btns, classes="tm-agent-actions"))

        status_cls = f"tm-status-{status}" if status in {"running", "completed", "error", "stopped"} else ""
        return Vertical(*children, classes=f"tm-agent-row {status_cls}".strip())

    def _format_inspector_report(self, ag: dict[str, Any]) -> str:
        aid = str(ag.get("agent_id", ""))
        name = sanitize_terminal_text(str(ag.get("name", aid)))
        role = sanitize_terminal_text(str(ag.get("role", "")))
        mode = sanitize_terminal_text(str(ag.get("mode", "agent")))
        status = sanitize_terminal_text(str(ag.get("status", "idle"))).upper()
        rounds = int(ag.get("rounds_used", 0) or 0)
        tools = int(ag.get("tool_calls_count", 0) or 0)
        tokens = int(ag.get("tokens_used", 0) or 0)
        started = sanitize_terminal_text(str(ag.get("started_at") or "-"))
        finished = sanitize_terminal_text(str(ag.get("finished_at") or "running"))
        cur_act = sanitize_terminal_text(str(ag.get("current_action") or "-"))
        task_txt = sanitize_terminal_text(str(ag.get("task") or ""))
        touched = list(ag.get("touched_files") or [])
        conflicts = list(ag.get("conflict_warnings") or [])
        events = list(ag.get("activity_log") or [])
        summary = sanitize_terminal_text(str(ag.get("summary") or "")).strip()
        err = sanitize_terminal_text(str(ag.get("error") or "")).strip()
        trace_path = sanitize_terminal_text(str(ag.get("trace_path") or "")).strip()

        lines = [
            f"Agent:   {name} ({aid}) | Status: {status} | Mode: {mode} | Role: {role}",
            f"Metrics: Rounds={rounds} | Tool Calls={tools} | Tokens={tokens}",
            f"Timing:  Started={started} | Finished={finished}",
            f"Current: {cur_act}",
            f"Task:    {task_txt}",
        ]
        if touched:
            lines.append("Touched Files:")
            for p in touched:
                lines.append(f"  - {sanitize_terminal_text(str(p))}")
        else:
            lines.append("Touched Files: (none yet)")
        if conflicts:
            lines.append("Conflict Warnings:")
            for c in conflicts:
                lines.append(f"  ! {sanitize_terminal_text(str(c))}")

        lines.append(f"Activity Timeline ({len(events)} event(s)):")
        if events:
            for ev in events:
                ts = sanitize_terminal_text(str(ev.get("ts") or ""))
                kind = sanitize_terminal_text(str(ev.get("kind") or ""))
                msg = sanitize_terminal_text(str(ev.get("message") or ""))
                lines.append(f"  [{ts}] ({kind}) {msg}")
                if ev.get("detail"):
                    lines.append(f"      {sanitize_terminal_text(str(ev.get('detail')))}")
        elif self._trace_provider is not None:
            trace_events = self._trace_provider(aid)
            if trace_events:
                for tev in trace_events[-40:]:
                    ts = sanitize_terminal_text(str(tev.get("ts") or ""))
                    ev_name = sanitize_terminal_text(str(tev.get("event") or ""))
                    extra = sanitize_terminal_text(str(tev.get("summary") or tev.get("message") or tev.get("tool") or ""))
                    lines.append(f"  [{ts}] ({ev_name}) {extra}")
            else:
                lines.append("  (No events recorded yet)")
        else:
            lines.append("  (No events recorded yet)")

        if err:
            lines.append(f"Error:\n  {err}")
        lines.append("Full Output / Summary:")
        if summary:
            lines.append(format_bidi_text(summary))
        else:
            lines.append("  (Worker is still running or has not produced final output yet.)")
        if trace_path:
            lines.append(f"Trace JSONL: {trace_path}")
        return "\n".join(lines)

    def _find_agent(self, agent_id: str | None) -> dict[str, Any] | None:
        if not agent_id:
            return None
        for ag in self._agents:
            if str(ag.get("agent_id") or "") == agent_id:
                return ag
        return None

    def _sync_inspector_panel(self) -> None:
        try:
            panel = self.query_one("#tm-inspector-panel", Vertical)
            title = self.query_one("#tm-inspector-title", Static)
            body = self.query_one("#tm-inspector-body", Static)
        except NoMatches:
            return
        ag = self._find_agent(self._selected_inspect_id)
        if ag is None:
            panel.remove_class("visible")
            body.update("")
            return
        name = sanitize_terminal_text(str(ag.get("name") or ag.get("agent_id") or ""))
        status = sanitize_terminal_text(str(ag.get("status") or "idle")).upper()
        title.update(f"AGENT INSPECTOR — {name} ({ag.get('agent_id')}) [{status}]")
        body.update(self._format_inspector_report(ag))
        panel.add_class("visible")

    async def _rebuild_agents_view(self) -> None:
        if self._rebuilding:
            self._rebuild_pending = True
            return
        self._rebuilding = True
        try:
            while True:
                self._rebuild_pending = False
                if not self.is_mounted:
                    return
                try:
                    subtitle = self.query_one("#tm-subtitle", Static)
                    container = self.query_one("#tm-agents-container", Vertical)
                except NoMatches:
                    return
                subtitle.update(self._format_subtitle())
                await container.remove_children()
                if not self._agents:
                    await container.mount(
                        Static(
                            "No worker agents spawned yet. Create one below or switch to 'manager' mode.",
                            markup=False,
                        )
                    )
                else:
                    for ag in list(self._agents):
                        await container.mount(self._build_agent_row_widgets(ag))
                self._sync_inspector_panel()
                if not self._rebuild_pending:
                    break
        finally:
            self._rebuilding = False

    def refresh_agents(self, agents: list[dict[str, Any]]) -> None:
        """Accept live agent list updates while the modal is open."""
        self._agents = [dict(a) for a in agents]
        sig = self._agent_render_signature(self._agents, self._selected_inspect_id)
        if sig == self._last_render_sig:
            return
        self._last_render_sig = sig
        if self.is_mounted:
            asyncio.create_task(self._rebuild_agents_view())

    def _poll_live_agents(self) -> None:
        if self._agents_provider is None or not self.is_mounted:
            return
        try:
            fresh = self._agents_provider()
        except Exception:
            return
        self.refresh_agents(fresh)

    def compose(self) -> ComposeResult:
        with Vertical(id="tm-dialog"):
            yield Static("BOSS / MANAGER — MULTI-AGENT WORKSPACE CONTROL", id="tm-title", markup=False)
            yield Static(self._format_subtitle(), id="tm-subtitle", markup=False)
            with VerticalScroll(id="tm-body-scroll"):
                with Vertical(id="tm-inspector-panel"):
                    yield Static("AGENT INSPECTOR", id="tm-inspector-title", markup=False)
                    with VerticalScroll(id="tm-inspector-scroll"):
                        yield Static("", id="tm-inspector-body", markup=False)
                    with Horizontal(classes="tm-agent-actions"):
                        yield Button("Copy Full Report", id="btn-tm-copy-inspect", variant="success")
                        yield Button("Close Inspector", id="btn-tm-close-inspect")

                yield Static("Active & Managed Agents (Shared Workspace)", classes="tm-section-title", markup=False)
                with Vertical(id="tm-agents-container"):
                    if not self._agents:
                        yield Static(
                            "No worker agents spawned yet. Create one below or switch to 'manager' mode.",
                            markup=False,
                        )
                    for ag in self._agents:
                        yield self._build_agent_row_widgets(ag)

                yield Static("Spawn New Worker Agent on Same Workspace", classes="tm-section-title", markup=False)
                yield Input(value="", placeholder="Agent Name (e.g. Backend-Coder)", id="tm-new-name")
                yield Input(value="", placeholder="Role (e.g. Implement API & unit tests)", id="tm-new-role")
                yield Select(
                    [
                        ("agent (full coding & shell tools)", "agent"),
                        ("explorer (read-only codebase search)", "explorer"),
                        ("documents (DOCX/PPTX/XLSX/PDF/OCR)", "documents"),
                    ],
                    value="agent",
                    allow_blank=False,
                    id="tm-new-mode",
                )
                yield Input(value="", placeholder="Concrete task for this worker agent...", id="tm-new-task")
                yield Button("Spawn Agent", id="btn-tm-spawn", variant="success")

                yield Static("Send Boss Directive / Broadcast", classes="tm-section-title", markup=False)
                yield Input(value="", placeholder="Target agent ID or name (blank for Broadcast All)", id="tm-dir-agent")
                yield Input(value="", placeholder="Boss directive or follow-up instruction...", id="tm-dir-text")
                with Horizontal(classes="tm-agent-actions"):
                    yield Button("Send Directive", id="btn-tm-direct", variant="primary")
                    yield Button("Broadcast All", id="btn-tm-broadcast")
            yield Static("", id="tm-error", markup=False)
            with Horizontal(id="tm-actions"):
                if self._active_mode != "manager":
                    yield Button("Enter Manager Mode", id="btn-tm-mode", variant="primary")
                yield Button("Stop All", id="btn-tm-stop-all", variant="error")
                yield Button("Purge Finished", id="btn-tm-purge")
                yield Button("Close", id="btn-tm-close")

    def on_mount(self) -> None:
        self._last_render_sig = self._agent_render_signature(self._agents, self._selected_inspect_id)
        if self._selected_inspect_id:
            self._sync_inspector_panel()
        if self._agents_provider is not None:
            try:
                self._poll_timer = self.set_interval(0.5, self._poll_live_agents)
            except Exception:
                self._poll_timer = None

    def on_unmount(self) -> None:
        if self._poll_timer is not None:
            try:
                self._poll_timer.stop()
            except Exception:
                pass
            self._poll_timer = None

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-tm-close":
            self.dismiss(None)
        elif bid == "btn-tm-mode":
            self.dismiss({"action": "switch_manager_mode"})
        elif bid == "btn-tm-stop-all":
            self.dismiss({"action": "stop_all"})
        elif bid == "btn-tm-purge":
            self.dismiss({"action": "purge_finished"})
        elif bid == "btn-tm-close-inspect":
            self._selected_inspect_id = None
            self._sync_inspector_panel()
        elif bid == "btn-tm-copy-inspect":
            ag = self._find_agent(self._selected_inspect_id)
            if ag is not None:
                copied = copy_text_to_clipboard(self, self._format_inspector_report(ag))
                event.button.label = "Copied ✓" if copied else "Copy Failed"
        elif bid.startswith("tm-inspect--"):
            self._selected_inspect_id = bid[len("tm-inspect--") :]
            self._sync_inspector_panel()
            try:
                self.query_one("#tm-body-scroll", VerticalScroll).scroll_home(animate=False)
            except Exception:
                pass
        elif bid.startswith("tm-stop--"):
            self.dismiss({"action": "stop_agent", "agent_id": bid[len("tm-stop--") :]})
        elif bid.startswith("tm-dismiss--"):
            self.dismiss({"action": "dismiss_agent", "agent_id": bid[len("tm-dismiss--") :]})
        elif bid == "btn-tm-spawn":
            name = self.query_one("#tm-new-name", Input).value.strip()
            role = self.query_one("#tm-new-role", Input).value.strip() or "Workspace Worker"
            mode = str(self.query_one("#tm-new-mode", Select).value or "agent")
            task = self.query_one("#tm-new-task", Input).value.strip()
            if not task:
                self.query_one("#tm-error", Static).update("Enter a task for the worker agent.")
                return
            self.dismiss(
                {
                    "action": "spawn_agent",
                    "name": name or f"Agent-{len(self._agents) + 1}",
                    "role": role,
                    "mode": mode,
                    "task": task,
                }
            )
        elif bid == "btn-tm-direct":
            target = self.query_one("#tm-dir-agent", Input).value.strip()
            directive = self.query_one("#tm-dir-text", Input).value.strip()
            if not directive:
                self.query_one("#tm-error", Static).update("Enter a directive message first.")
                return
            if not target:
                self.dismiss({"action": "broadcast", "message": directive})
            else:
                self.dismiss({"action": "assign_task", "agent_id": target, "task": directive})
        elif bid == "btn-tm-broadcast":
            directive = self.query_one("#tm-dir-text", Input).value.strip()
            if not directive:
                self.query_one("#tm-error", Static).update("Enter a directive message to broadcast.")
                return
            self.dismiss({"action": "broadcast", "message": directive})
