"""Protected high-contrast HITL confirmation modals for EM Harness."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static

from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.staging import StagingReview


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
        from textual.widgets import Input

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
                yield Button("Save Context Window", id="save", variant="success")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        from textual.widgets import Input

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
