"""Readable Markdown message box widgets and non-blocking ChatScroll for the Textual TUI."""

from __future__ import annotations

from datetime import datetime
import inspect
import shutil
import subprocess
import sys
import time
from typing import Any, Literal

from rich.markdown import Markdown as RichMarkdown
from textual import events
from textual.actions import SkipAction
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message as TextualMessage
from textual.widgets import Button, Input, Static, TextArea

from em_harness.security.sanitizer import sanitize_terminal_text

NoticeLevel = Literal["info", "tool", "success", "warning", "error"]


def copy_text_to_clipboard(widget: Any, text: str) -> bool:
    """Copy ``text`` to both the OS clipboard and Textual's terminal clipboard (OSC 52)."""
    if not text:
        return False
    wrote_os = False
    try:
        wrote_os = write_system_clipboard(text)
    except Exception:
        wrote_os = False
    app = getattr(widget, "app", None)
    if app is not None:
        try:
            app.copy_to_clipboard(text)
            return True
        except Exception:
            pass
    return wrote_os


def build_markdown_renderable(
    text: str,
    *,
    placeholder: str = "",
    code_theme: str = "monokai",
) -> RichMarkdown:
    """Sanitize untrusted text and build a safe Rich Markdown renderable.

    Disables terminal OSC-8 hyperlinks (`hyperlinks=False`) to preserve EM Harness's
    terminal escape isolation policy while rendering headings, lists, tables,
    blockquotes, inline code, and syntax-highlighted fenced code blocks.
    """
    safe = sanitize_terminal_text(text)
    rendered_source = safe if safe.strip() else placeholder
    return RichMarkdown(rendered_source, code_theme=code_theme, hyperlinks=False)


class ChatScroll(VerticalScroll):
    """Scrollable chat viewport that never fights user scrolling while streaming."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.auto_follow: bool = True
        self._programmatic_scroll: bool = False
        self._scroll_scheduled: bool = False

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self.auto_follow = False
        super()._on_mouse_scroll_up(event)

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        super()._on_mouse_scroll_down(event)
        if self.max_scroll_y <= 0.0 or self.scroll_y >= self.max_scroll_y - 0.5:
            self.auto_follow = True

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if self._programmatic_scroll:
            return
        if new_value < old_value:
            self.auto_follow = False
        elif self.max_scroll_y > 0.0 and new_value >= self.max_scroll_y - 0.5:
            self.auto_follow = True

    def enable_auto_follow(self, *, scroll_now: bool = True) -> None:
        """Re-engage bottom auto-follow (for example when submitting a new user prompt)."""
        self.auto_follow = True
        if scroll_now:
            self.schedule_follow_scroll()

    def schedule_follow_scroll(self) -> None:
        """Scroll to bottom after layout refresh ONLY if auto-follow is still active."""
        if not self.auto_follow or self._scroll_scheduled or not self.is_mounted:
            return
        self._scroll_scheduled = True
        self.call_after_refresh(self._perform_follow_scroll)

    def _perform_follow_scroll(self) -> None:
        self._scroll_scheduled = False
        if not self.auto_follow or not self.is_mounted:
            return
        self._programmatic_scroll = True
        try:
            self.scroll_end(animate=False)
        finally:
            self._programmatic_scroll = False

    def user_scroll_page_up(self) -> None:
        """Scroll up one page and disengage auto-follow so generation never yanks back."""
        self.auto_follow = False
        self.scroll_page_up(animate=False)

    def user_scroll_page_down(self) -> None:
        """Scroll down one page; re-engage auto-follow once the user reaches the bottom."""
        self.scroll_page_down(animate=False)
        if self.max_scroll_y <= 0.0 or self.scroll_y >= self.max_scroll_y - 0.5:
            self.auto_follow = True


_BUTTON_SUPPORTS_COMPACT = "compact" in inspect.signature(Button.__init__).parameters


class CompactActionButton(Button):
    """Single-row borderless action button whose label is never clipped by tall Button borders."""

    DEFAULT_CSS = """
    CompactActionButton {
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
        background: #1e293b;
        color: #e2e8f0;
        text-style: none;
    }
    CompactActionButton.-style-default,
    CompactActionButton.-style-flat {
        border: none;
        border-top: none;
        border-bottom: none;
        background: #1e293b;
        color: #e2e8f0;
    }
    CompactActionButton:hover {
        background: #334155;
        color: #f8fafc;
        border: none;
        border-top: none;
        border-bottom: none;
    }
    CompactActionButton:focus {
        background: #2563eb;
        color: #ffffff;
        border: none;
        border-top: none;
        border-bottom: none;
        text-style: bold;
    }
    CompactActionButton.-active {
        background: #0f172a;
        color: #38bdf8;
        border: none;
        border-top: none;
        border-bottom: none;
    }
    CompactActionButton.copied {
        background: #166534;
        color: #dcfce7;
    }
    """

    def __init__(self, label: str, *, tooltip: str = "", **kwargs: Any) -> None:
        if _BUTTON_SUPPORTS_COMPACT and "compact" not in kwargs:
            kwargs["compact"] = True
        super().__init__(label, **kwargs)
        if tooltip:
            self.tooltip = tooltip


class MarkdownMessageBox(Vertical):
    """Base bordered Markdown message box supporting live streaming and one-click/keyboard copy."""

    can_focus = True

    BINDINGS = [
        Binding("ctrl+c,super+c,ctrl+insert", "copy_message", "Copy", show=False),
        Binding("y", "copy_message", "Copy", show=False),
    ]

    DEFAULT_CSS = """
    MarkdownMessageBox {
        height: auto;
        padding: 0 2;
        margin-bottom: 1;
        border-title-align: left;
        border-subtitle-align: right;
    }
    MarkdownMessageBox:focus {
        border-subtitle-style: bold;
    }
    MarkdownMessageBox .msg-toolbar {
        height: auto;
        width: 100%;
        align-horizontal: right;
        margin-bottom: 0;
        padding: 0;
    }
    MarkdownMessageBox .msg-copy-btn,
    MarkdownMessageBox .msg-select-btn {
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
        background: #1e293b;
        color: #e2e8f0;
    }
    MarkdownMessageBox .msg-copy-btn:hover,
    MarkdownMessageBox .msg-select-btn:hover {
        background: #334155;
        color: #f8fafc;
    }
    MarkdownMessageBox .msg-copy-btn.copied {
        background: #166534;
        color: #dcfce7;
    }
    MarkdownMessageBox .msg-body {
        height: auto;
        width: 100%;
        padding: 0;
        background: transparent;
    }
    MarkdownMessageBox .msg-raw-view {
        height: auto;
        min-height: 3;
        max-height: 14;
        width: 100%;
        margin-top: 1;
        border: round #334155;
        background: #0b1120;
        color: #e2e8f0;
    }
    MarkdownMessageBox .msg-stats {
        height: auto;
        width: 100%;
        margin-top: 1;
        padding-top: 0;
        border-top: solid #1e293b;
        color: #94a3b8;
        text-style: dim;
        background: transparent;
        display: none;
    }
    MarkdownMessageBox .msg-stats.has-stats {
        display: block;
    }
    """

    def __init__(
        self,
        initial_text: str = "",
        *,
        title: str,
        subtitle: str = "",
        stats: str = "",
        placeholder: str = "",
        streaming: bool = False,
        min_render_interval: float = 0.04,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._raw_text = sanitize_terminal_text(initial_text)
        self._base_title = sanitize_terminal_text(title)
        self._stats_text = sanitize_terminal_text(stats).strip()
        self._placeholder = placeholder
        self._streaming = streaming
        self._min_render_interval = max(0.0, min_render_interval)
        self._last_render_at = 0.0
        self._pending_render = False
        self._body_widget: Static | None = None
        self._stats_widget: Static | None = None
        self._copy_btn: Button | None = None
        self._select_btn: Button | None = None
        self._raw_view: ClipboardTextArea | None = None
        self._raw_view_open = False
        self.border_title = self._format_title()
        if subtitle:
            self.border_subtitle = sanitize_terminal_text(subtitle)

    @property
    def markdown_text(self) -> str:
        """Current sanitized Markdown source rendered inside this box."""
        return self._raw_text

    @property
    def copyable_text(self) -> str:
        """Plain/Markdown text copied when the user clicks Copy or presses Ctrl+C."""
        return self._raw_text

    @property
    def stats_text(self) -> str:
        """Current sanitized telemetry footer rendered beneath this message."""
        return self._stats_text

    @property
    def is_streaming(self) -> bool:
        return self._streaming

    @property
    def is_select_view_open(self) -> bool:
        return self._raw_view_open

    def _format_title(self) -> str:
        if self._streaming:
            return f" {self._base_title} · streaming... "
        return f" {self._base_title} "

    def compose(self) -> ComposeResult:
        with Horizontal(classes="msg-toolbar"):
            self._select_btn = CompactActionButton(
                "Select Text",
                classes="msg-select-btn",
                tooltip="Open selectable raw text to highlight and copy a snippet",
            )
            self._copy_btn = CompactActionButton(
                "Copy Message",
                classes="msg-copy-btn",
                tooltip="Copy the entire message to clipboard",
            )
            yield self._select_btn
            yield self._copy_btn
        self._body_widget = Static(
            build_markdown_renderable(self._raw_text, placeholder=self._placeholder),
            classes="msg-body",
        )
        yield self._body_widget
        stats_classes = "msg-stats has-stats" if self._stats_text else "msg-stats"
        self._stats_widget = Static(
            self._stats_text,
            markup=False,
            classes=stats_classes,
        )
        yield self._stats_widget

    def on_mount(self) -> None:
        self._render_now()

    def _flash_copied(self) -> None:
        if self._copy_btn is None or not self._copy_btn.is_mounted:
            return
        self._copy_btn.label = "Copied ✓"
        self._copy_btn.add_class("copied")

        def _restore() -> None:
            if self._copy_btn is not None and self._copy_btn.is_mounted:
                self._copy_btn.label = "Copy Message"
                self._copy_btn.remove_class("copied")

        try:
            self.set_timer(1.5, _restore)
        except Exception:
            pass

    def action_copy_message(self) -> bool:
        """Copy this message box's full text to OS and terminal clipboards."""
        copied = copy_text_to_clipboard(self, self.copyable_text)
        if copied:
            self._flash_copied()
        return copied

    async def toggle_select_view(self) -> bool:
        """Toggle an inline read-only selectable TextArea for partial text copying."""
        if self._raw_view_open:
            self._raw_view_open = False
            if self._raw_view is not None and self._raw_view.is_mounted:
                await self._raw_view.remove()
            self._raw_view = None
            if self._select_btn is not None and self._select_btn.is_mounted:
                self._select_btn.label = "Select Text"
            return False

        self._raw_view_open = True
        ta = ClipboardTextArea(self._raw_text, read_only=True, classes="msg-raw-view")
        self._raw_view = ta
        if self._stats_widget is not None and self._stats_widget.is_mounted:
            await self.mount(ta, before=self._stats_widget)
        else:
            await self.mount(ta)
        if self._select_btn is not None and self._select_btn.is_mounted:
            self._select_btn.label = "Hide Text"
        try:
            ta.focus()
        except Exception:
            pass
        return True

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button is self._copy_btn or event.button.has_class("msg-copy-btn"):
            event.stop()
            self.action_copy_message()
            return
        if event.button is self._select_btn or event.button.has_class("msg-select-btn"):
            event.stop()
            await self.toggle_select_view()
            return

    def _render_now(self) -> None:
        self._pending_render = False
        self._last_render_at = time.monotonic()
        if self._body_widget is not None and self._body_widget.is_mounted:
            self._body_widget.update(
                build_markdown_renderable(self._raw_text, placeholder=self._placeholder)
            )
            if self._raw_view is not None and self._raw_view.is_mounted:
                try:
                    self._raw_view.load_text(self._raw_text)
                except Exception:
                    pass
            parent = self.parent
            if isinstance(parent, ChatScroll):
                parent.schedule_follow_scroll()

    def _flush_pending(self) -> None:
        if self._pending_render:
            self._render_now()

    def append_chunk(self, delta: str) -> None:
        """Append a streamed Markdown token delta with throttled re-rendering."""
        safe_delta = sanitize_terminal_text(delta)
        if not safe_delta:
            return
        self._raw_text += safe_delta
        if not self.is_mounted:
            return
        elapsed = time.monotonic() - self._last_render_at
        if elapsed >= self._min_render_interval:
            self._render_now()
        elif not self._pending_render:
            self._pending_render = True
            self.set_timer(self._min_render_interval, self._flush_pending)

    def set_markdown(self, full_text: str) -> None:
        """Replace the full Markdown buffer and re-render immediately."""
        self._raw_text = sanitize_terminal_text(full_text)
        self._render_now()

    def set_stats(self, stats_text: str) -> None:
        """Update the telemetry footer line displayed directly beneath the message."""
        clean = sanitize_terminal_text(stats_text).strip()
        self._stats_text = clean
        if self._stats_widget is not None:
            if clean:
                self._stats_widget.add_class("has-stats")
            else:
                self._stats_widget.remove_class("has-stats")
            if self._stats_widget.is_mounted:
                self._stats_widget.update(clean)
                parent = self.parent
                if isinstance(parent, ChatScroll):
                    parent.schedule_follow_scroll()

    def mark_complete(
        self,
        *,
        final_text: str | None = None,
        subtitle: str | None = None,
        stats: str | None = None,
    ) -> None:
        """Finalize a streamed box, flushing pending Markdown and updating its header."""
        self._streaming = False
        self.border_title = self._format_title()
        if subtitle is not None:
            self.border_subtitle = sanitize_terminal_text(subtitle)
        if final_text is not None:
            self._raw_text = sanitize_terminal_text(final_text)
        if stats is not None:
            self.set_stats(stats)
        self._render_now()


class UserMessageBox(MarkdownMessageBox):
    """Distinct User Text Box rendering user prompts in Markdown."""

    DEFAULT_CSS = """
    UserMessageBox {
        background: #0f2136;
        color: #f8fafc;
        border: round #38bdf8;
        border-title-color: #7dd3fc;
        border-title-style: bold;
        border-subtitle-color: #94a3b8;
        margin: 0 0 1 4;
    }
    """

    def __init__(
        self,
        text: str,
        *,
        timestamp: str | None = None,
        stats: str = "",
        **kwargs: Any,
    ) -> None:
        ts = timestamp if timestamp is not None else datetime.now().strftime("%H:%M:%S")
        super().__init__(
            text,
            title="You",
            subtitle=f" {ts} " if ts else "",
            stats=stats,
            streaming=False,
            **kwargs,
        )


class ThinkingMessageBox(MarkdownMessageBox):
    """Distinct Assistant Thinking Box rendering reasoning traces in Markdown."""

    DEFAULT_CSS = """
    ThinkingMessageBox {
        background: #13162d;
        color: #c7d2fe;
        border: round #818cf8;
        border-title-color: #a5b4fc;
        border-title-style: bold;
        border-subtitle-color: #818cf8;
        margin: 0 2 1 0;
    }
    """

    def __init__(
        self,
        text: str = "",
        *,
        streaming: bool = False,
        subtitle: str = " reasoning ",
        stats: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            text,
            title="Assistant Thinking",
            subtitle=subtitle,
            stats=stats,
            placeholder="_Thinking..._",
            streaming=streaming,
            **kwargs,
        )


class AssistantResponseBox(MarkdownMessageBox):
    """Distinct Assistant Response Box rendering replies in Markdown."""

    DEFAULT_CSS = """
    AssistantResponseBox {
        background: #091e1c;
        color: #f1f5f9;
        border: round #10b981;
        border-title-color: #6ee7b7;
        border-title-style: bold;
        border-subtitle-color: #94a3b8;
        margin: 0 4 1 0;
    }
    """

    def __init__(
        self,
        text: str = "",
        *,
        mode_name: str = "base",
        streaming: bool = False,
        subtitle: str = "",
        stats: str = "",
        **kwargs: Any,
    ) -> None:
        self._mode_name = sanitize_terminal_text(mode_name)
        super().__init__(
            text,
            title="Assistant",
            subtitle=subtitle,
            stats=stats,
            placeholder="_Generating response..._",
            streaming=streaming,
            **kwargs,
        )


class SystemNoticeBox(Horizontal):
    """Compact sanitized status/tool notice rendered cleanly between message boxes with Copy support."""

    can_focus = True

    BINDINGS = [
        Binding("ctrl+c,super+c,ctrl+insert", "copy_message", "Copy", show=False),
        Binding("y", "copy_message", "Copy", show=False),
    ]

    DEFAULT_CSS = """
    SystemNoticeBox {
        height: auto;
        padding: 0 1 0 2;
        margin: 0 2 1 0;
        color: #94a3b8;
        background: #0e1628;
        border: none;
        border-left: heavy #334155;
        align-vertical: middle;
    }
    SystemNoticeBox.notice-info {
        color: #93c5fd;
        background: #0d182d;
        border-left: heavy #38bdf8;
    }
    SystemNoticeBox.notice-tool {
        color: #fde68a;
        background: #1a170e;
        border-left: heavy #f59e0b;
    }
    SystemNoticeBox.notice-success {
        color: #86efac;
        background: #0b1c15;
        border-left: heavy #10b981;
    }
    SystemNoticeBox.notice-warning {
        color: #fdba74;
        background: #1f160d;
        border-left: heavy #f97316;
    }
    SystemNoticeBox.notice-error {
        color: #fca5a5;
        background: #220f14;
        border-left: heavy #ef4444;
    }
    SystemNoticeBox .notice-body {
        width: 1fr;
        height: auto;
        background: transparent;
    }
    SystemNoticeBox .notice-copy-btn {
        height: 1;
        min-height: 1;
        min-width: 7;
        padding: 0 1;
        margin-left: 1;
        border: none;
        background: #1e293b;
        color: #cbd5e1;
    }
    SystemNoticeBox .notice-copy-btn:hover {
        background: #334155;
        color: #f8fafc;
    }
    SystemNoticeBox .notice-copy-btn.copied {
        background: #166534;
        color: #dcfce7;
    }
    """

    def __init__(
        self,
        message: str,
        *,
        level: NoticeLevel = "info",
        **kwargs: Any,
    ) -> None:
        safe = sanitize_terminal_text(message)
        extra_classes = kwargs.pop("classes", "")
        combined_classes = f"notice-{level} {extra_classes}".strip()
        super().__init__(classes=combined_classes, **kwargs)
        self.notice_text = safe
        self.notice_level = level
        self._body_widget: Static | None = None
        self._copy_btn: Button | None = None

    @property
    def copyable_text(self) -> str:
        return self.notice_text

    def compose(self) -> ComposeResult:
        self._body_widget = Static(self.notice_text, markup=False, classes="notice-body")
        self._copy_btn = CompactActionButton(
            "Copy Notice",
            classes="notice-copy-btn",
            tooltip="Copy this notice to clipboard",
        )
        yield self._body_widget
        yield self._copy_btn

    def update_notice(self, message: str, *, level: NoticeLevel | None = None) -> None:
        safe = sanitize_terminal_text(message)
        self.notice_text = safe
        if level is not None and level != self.notice_level:
            self.remove_class(f"notice-{self.notice_level}")
            self.notice_level = level
            self.add_class(f"notice-{level}")
        if self._body_widget is not None and self._body_widget.is_mounted:
            self._body_widget.update(safe)

    def _flash_copied(self) -> None:
        if self._copy_btn is None or not self._copy_btn.is_mounted:
            return
        self._copy_btn.label = "Copied ✓"
        self._copy_btn.add_class("copied")

        def _restore() -> None:
            if self._copy_btn is not None and self._copy_btn.is_mounted:
                self._copy_btn.label = "Copy Notice"
                self._copy_btn.remove_class("copied")

        try:
            self.set_timer(1.5, _restore)
        except Exception:
            pass

    def action_copy_message(self) -> bool:
        copied = copy_text_to_clipboard(self, self.copyable_text)
        if copied:
            self._flash_copied()
        return copied

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button is self._copy_btn or event.button.has_class("notice-copy-btn"):
            event.stop()
            self.action_copy_message()


SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


class CompactionActivityBox(SystemNoticeBox):
    """Animated in-chat compaction indicator showing live spinner, progress bar, and phases."""

    DEFAULT_CSS = """
    CompactionActivityBox {
        height: auto;
        padding: 0 1 0 2;
        margin: 0 2 1 0;
        color: #bae6fd;
        background: #0c1d33;
        border: round #38bdf8;
        align-vertical: middle;
    }
    CompactionActivityBox.compact-done {
        color: #86efac;
        background: #0b1f16;
        border: solid #166534;
    }
    CompactionActivityBox.compact-error {
        color: #fca5a5;
        background: #220f14;
        border: solid #b91c1c;
    }
    """

    _PHASE_PROGRESS: dict[str, tuple[int, str]] = {
        "analyzing": (25, "Analyzing conversation history"),
        "summarizing": (60, "Summarizing earlier turns"),
        "applying": (90, "Applying compacted context & freeing RAM"),
        "done": (100, "Compaction complete"),
        "noop": (100, "No messages to compact"),
        "error": (100, "Compaction failed"),
    }

    def __init__(
        self,
        *,
        auto: bool = False,
        tick_interval: float = 0.10,
        **kwargs: Any,
    ) -> None:
        self._auto = auto
        self._phase: str = "analyzing"
        self._detail: str = "Scanning conversation turns..."
        self._step_history: list[str] = ["analyzing"]
        self._started_at: float = time.monotonic()
        self._tick_interval: float = max(0.05, tick_interval)
        self._frame_idx: int = 0
        self._timer: Any | None = None
        self._final_message: str = ""
        super().__init__(self._render_line(), level="info", **kwargs)

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def step_history(self) -> list[str]:
        return list(self._step_history)

    @property
    def is_animating(self) -> bool:
        return self._timer is not None and self._phase in ("analyzing", "summarizing", "applying")

    def _animated_bar(self, width: int = 12) -> str:
        pct, _ = self._PHASE_PROGRESS.get(self._phase, (50, "Compacting"))
        if self._phase in ("done", "noop"):
            return "█" * width
        if self._phase == "error":
            return "✕" * width
        base_fill = max(1, min(width - 1, int(round((pct / 100.0) * width))))
        pulse_pos = self._frame_idx % width
        chars: list[str] = []
        for idx in range(width):
            if idx < base_fill:
                chars.append("▓" if idx == pulse_pos else "█")
            elif idx == pulse_pos:
                chars.append("▒")
            else:
                chars.append("░")
        return "".join(chars)

    def _render_line(self) -> str:
        if self._phase in ("done", "noop", "error") and self._final_message:
            return self._final_message
        elapsed = max(0.0, time.monotonic() - self._started_at)
        frame = SPINNER_FRAMES[self._frame_idx % len(SPINNER_FRAMES)]
        pct, default_label = self._PHASE_PROGRESS.get(self._phase, (50, "Compacting context"))
        bar = self._animated_bar()
        prefix = "Auto-compacting" if self._auto else "Compacting"
        detail = self._detail or default_label
        return f"{frame} {prefix} [{bar}] {pct}% · {detail} ({elapsed:.1f}s)"

    def on_mount(self) -> None:
        if self._phase in ("analyzing", "summarizing", "applying"):
            self._start_timer(force=True)
        self.update_notice(self._render_line())

    def on_unmount(self) -> None:
        self._stop_timer()

    def _start_timer(self, *, force: bool = False) -> None:
        if self._timer is not None:
            return
        if not (force or self.is_mounted or self.is_running):
            return
        try:
            self._timer = self.set_interval(self._tick_interval, self._advance_frame)
        except Exception:
            self._timer = None

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _advance_frame(self) -> None:
        if self._phase not in ("analyzing", "summarizing", "applying"):
            self._stop_timer()
            return
        self._frame_idx = (self._frame_idx + 1) % len(SPINNER_FRAMES)
        if self.is_mounted or self.is_running:
            try:
                self.update_notice(self._render_line())
            except Exception:
                pass

    def set_phase(self, phase: str, detail: str = "") -> None:
        clean_phase = sanitize_terminal_text(phase).strip().lower() or "summarizing"
        self._phase = clean_phase
        if clean_phase not in self._step_history:
            self._step_history.append(clean_phase)
        if detail:
            self._detail = sanitize_terminal_text(detail).strip()
        if clean_phase in ("analyzing", "summarizing", "applying"):
            self._start_timer(force=True)
        self.update_notice(self._render_line())

    def mark_complete(self, summary: str) -> None:
        self._stop_timer()
        self._phase = "done"
        if "done" not in self._step_history:
            self._step_history.append("done")
        elapsed = max(0.0, time.monotonic() - self._started_at)
        self._final_message = f"✓ {sanitize_terminal_text(summary)} ({elapsed:.1f}s)"
        self.remove_class("compact-error")
        self.add_class("compact-done")
        self.update_notice(self._final_message, level="success")

    def mark_noop(self, message: str) -> None:
        self._stop_timer()
        self._phase = "noop"
        if "noop" not in self._step_history:
            self._step_history.append("noop")
        self._final_message = sanitize_terminal_text(message)
        self.remove_class("compact-done", "compact-error")
        self.update_notice(self._final_message, level="info")

    def mark_failed(self, error_message: str) -> None:
        self._stop_timer()
        self._phase = "error"
        if "error" not in self._step_history:
            self._step_history.append("error")
        self._final_message = f"✗ {sanitize_terminal_text(error_message)}"
        self.remove_class("compact-done")
        self.add_class("compact-error")
        self.update_notice(self._final_message, level="error")


class ToolActivityBox(Horizontal):
    """Lightweight animated indicator shown while the model prepares or runs tool calls (copyable)."""

    can_focus = True

    BINDINGS = [
        Binding("ctrl+c,super+c,ctrl+insert", "copy_message", "Copy", show=False),
        Binding("y", "copy_message", "Copy", show=False),
    ]

    DEFAULT_CSS = """
    ToolActivityBox {
        height: auto;
        padding: 0 1 0 2;
        margin: 0 2 1 0;
        color: #fde68a;
        background: #1c1917;
        border: round #d97706;
        align-vertical: middle;
    }
    ToolActivityBox.phase-running {
        color: #bae6fd;
        background: #0c1a2e;
        border: round #0284c7;
    }
    ToolActivityBox.phase-approval {
        color: #fed7aa;
        background: #27170b;
        border: round #f97316;
    }
    ToolActivityBox.phase-done {
        color: #86efac;
        background: #0b1f16;
        border: solid #166534;
    }
    ToolActivityBox .activity-body {
        width: 1fr;
        height: auto;
        background: transparent;
    }
    ToolActivityBox .activity-copy-btn {
        height: 1;
        min-height: 1;
        min-width: 7;
        padding: 0 1;
        margin-left: 1;
        border: none;
        background: #1e293b;
        color: #cbd5e1;
    }
    ToolActivityBox .activity-copy-btn:hover {
        background: #334155;
        color: #f8fafc;
    }
    ToolActivityBox .activity-copy-btn.copied {
        background: #166534;
        color: #dcfce7;
    }
    """

    def __init__(
        self,
        *,
        phase: Literal["generating", "approval", "running", "done"] = "generating",
        tool_name: str = "",
        tick_interval: float = 0.12,
        **kwargs: Any,
    ) -> None:
        self._phase: Literal["generating", "approval", "running", "done"] = phase
        self._tool_names: list[str] = []
        if tool_name:
            self._tool_names.append(sanitize_terminal_text(tool_name))
        self._arg_chars: int = 0
        self._started_at: float = time.monotonic()
        self._tick_interval: float = max(0.05, tick_interval)
        self._frame_idx: int = 0
        self._timer: Any | None = None
        self._final_message: str = ""
        self._body_widget: Static | None = None
        self._copy_btn: Button | None = None
        super().__init__(**kwargs)
        self._sync_phase_classes()

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def is_animating(self) -> bool:
        return self._timer is not None and self._phase in ("generating", "running")

    @property
    def tool_names(self) -> list[str]:
        return list(self._tool_names)

    @property
    def arg_chars(self) -> int:
        return self._arg_chars

    @property
    def copyable_text(self) -> str:
        return self._render_line()

    def compose(self) -> ComposeResult:
        self._body_widget = Static(self._render_line(), markup=False, classes="activity-body")
        self._copy_btn = CompactActionButton(
            "Copy Activity",
            classes="activity-copy-btn",
            tooltip="Copy tool activity status to clipboard",
        )
        yield self._body_widget
        yield self._copy_btn

    def _update_body(self, text: str) -> None:
        if self._body_widget is not None and self._body_widget.is_mounted:
            self._body_widget.update(text)

    def _flash_copied(self) -> None:
        if self._copy_btn is None or not self._copy_btn.is_mounted:
            return
        self._copy_btn.label = "Copied ✓"
        self._copy_btn.add_class("copied")

        def _restore() -> None:
            if self._copy_btn is not None and self._copy_btn.is_mounted:
                self._copy_btn.label = "Copy Activity"
                self._copy_btn.remove_class("copied")

        try:
            self.set_timer(1.5, _restore)
        except Exception:
            pass

    def action_copy_message(self) -> bool:
        copied = copy_text_to_clipboard(self, self.copyable_text)
        if copied:
            self._flash_copied()
        return copied

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button is self._copy_btn or event.button.has_class("activity-copy-btn"):
            event.stop()
            self.action_copy_message()

    def _sync_phase_classes(self) -> None:
        self.remove_class("phase-running", "phase-approval", "phase-done")
        if self._phase == "running":
            self.add_class("phase-running")
        elif self._phase == "approval":
            self.add_class("phase-approval")
        elif self._phase == "done":
            self.add_class("phase-done")

    def _render_line(self) -> str:
        if self._phase == "done" and self._final_message:
            return self._final_message
        elapsed = max(0.0, time.monotonic() - self._started_at)
        frame = SPINNER_FRAMES[self._frame_idx % len(SPINNER_FRAMES)]
        names = ", ".join(self._tool_names) if self._tool_names else "tool"
        if self._phase == "generating":
            noun = "tool call" if len(self._tool_names) <= 1 else f"{len(self._tool_names)} tool calls"
            detail = f" · {self._arg_chars:,} chars" if self._arg_chars > 0 else ""
            return f"{frame} Preparing {noun}: {names}{detail} ({elapsed:.1f}s)"
        if self._phase == "approval":
            return f"⏸ Awaiting your approval for {names} ({elapsed:.1f}s)"
        if self._phase == "running":
            return f"{frame} Running tool: {names} ({elapsed:.1f}s)"
        return f"✓ Tool activity complete: {names} ({elapsed:.1f}s)"

    def on_mount(self) -> None:
        if self._phase in ("generating", "running"):
            self._start_timer(force=True)
        self._update_body(self._render_line())

    def on_unmount(self) -> None:
        self._stop_timer()

    def _start_timer(self, *, force: bool = False) -> None:
        if self._timer is not None:
            return
        if not (force or self.is_mounted or self.is_running):
            return
        try:
            self._timer = self.set_interval(self._tick_interval, self._advance_frame)
        except Exception:
            self._timer = None

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _advance_frame(self) -> None:
        if self._phase not in ("generating", "running"):
            self._stop_timer()
            return
        self._frame_idx = (self._frame_idx + 1) % len(SPINNER_FRAMES)
        if self.is_mounted or self.is_running:
            try:
                self._update_body(self._render_line())
            except Exception:
                pass

    def record_tool_chunk(self, tool_name: str, arg_delta: str = "") -> None:
        """Record streamed tool call name/argument progress without leaking raw JSON."""
        clean_name = sanitize_terminal_text(tool_name).strip()
        if clean_name and clean_name not in self._tool_names:
            self._tool_names.append(clean_name)
        if arg_delta:
            self._arg_chars += len(arg_delta)
        self._phase = "generating"
        self._sync_phase_classes()
        if self.is_mounted or self.is_running:
            self._start_timer(force=True)
            self._update_body(self._render_line())

    def set_awaiting_approval(self, tool_name: str) -> None:
        clean_name = sanitize_terminal_text(tool_name).strip()
        if clean_name:
            self._tool_names = [clean_name]
        self._phase = "approval"
        self._stop_timer()
        self._sync_phase_classes()
        if self.is_mounted or self.is_running:
            self._update_body(self._render_line())

    def set_running_tool(self, tool_name: str) -> None:
        clean_name = sanitize_terminal_text(tool_name).strip()
        if clean_name:
            self._tool_names = [clean_name]
        self._started_at = time.monotonic()
        self._phase = "running"
        self._sync_phase_classes()
        if self.is_mounted or self.is_running:
            self._start_timer(force=True)
            self._update_body(self._render_line())

    def mark_complete(self, summary: str | None = None) -> None:
        """Stop animation cleanly and display a compact final status line."""
        self._stop_timer()
        self._phase = "done"
        elapsed = max(0.0, time.monotonic() - self._started_at)
        if summary is not None:
            self._final_message = sanitize_terminal_text(summary)
        else:
            names = ", ".join(self._tool_names) if self._tool_names else "tool"
            noun = "tool call" if len(self._tool_names) <= 1 else f"{len(self._tool_names)} tool calls"
            self._final_message = f"✓ Prepared {noun}: {names} ({elapsed:.1f}s)"
        self._sync_phase_classes()
        if self.is_mounted or self.is_running:
            self._update_body(self._final_message)


def read_system_clipboard(timeout_seconds: float = 0.5) -> str:
    """Best-effort cross-platform OS clipboard read for Ctrl+V code pasting.

    Returns an empty string silently if no clipboard utility is available or if
    reading times out, allowing callers to fall back to Textual's clipboard.
    """
    commands: list[list[str]] = []
    if sys.platform == "darwin":
        if shutil.which("pbpaste"):
            commands.append(["pbpaste"])
    elif sys.platform.startswith("win"):
        for exe in ("powershell", "pwsh"):
            if shutil.which(exe):
                commands.append([exe, "-NoProfile", "-Command", "Get-Clipboard -Raw"])
                break
    else:
        if shutil.which("wl-paste"):
            commands.append(["wl-paste", "--no-newline"])
        if shutil.which("xclip"):
            commands.append(["xclip", "-o", "-selection", "clipboard"])
        if shutil.which("xsel"):
            commands.append(["xsel", "--clipboard", "--output"])

    for cmd in commands:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
        except Exception:
            continue
    return ""


def write_system_clipboard(text: str, timeout_seconds: float = 0.5) -> bool:
    """Best-effort cross-platform OS clipboard write for Ctrl+C / Ctrl+X copying."""
    if not text:
        return False
    commands: list[list[str]] = []
    if sys.platform == "darwin":
        if shutil.which("pbcopy"):
            commands.append(["pbcopy"])
    elif sys.platform.startswith("win"):
        for exe in ("powershell", "pwsh"):
            if shutil.which(exe):
                commands.append([exe, "-NoProfile", "-Command", "$input | Set-Clipboard"])
                break
        if shutil.which("clip"):
            commands.append(["clip"])
    else:
        if shutil.which("wl-copy"):
            commands.append(["wl-copy"])
        if shutil.which("xclip"):
            commands.append(["xclip", "-i", "-selection", "clipboard"])
        if shutil.which("xsel"):
            commands.append(["xsel", "--clipboard", "--input"])

    for cmd in commands:
        try:
            proc = subprocess.run(
                cmd,
                input=text,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
            if proc.returncode == 0:
                return True
        except Exception:
            continue
    return False


def _normalize_pasted_code(raw_text: str) -> str:
    """Normalize line endings and strip dangerous ANSI/OSC escapes while preserving code intact."""
    if not raw_text:
        return ""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    return sanitize_terminal_text(normalized)


def _normalize_single_line_paste(raw_text: str) -> str:
    """Collapse newlines into spaces and sanitize pasted text for single-line Input fields."""
    clean = _normalize_pasted_code(raw_text)
    if not clean:
        return ""
    if "\n" in clean:
        clean = " ".join(part.strip() for part in clean.splitlines() if part.strip())
    return clean


class ClipboardInput(Input):
    """Single-line Input with full OS + Textual clipboard copy/cut/paste across all platforms."""

    BINDINGS = [
        Binding("ctrl+v,super+v,shift+insert", "paste", "Paste", show=False),
        Binding("ctrl+c,super+c,ctrl+insert", "copy", "Copy", show=False),
        Binding("ctrl+x,super+x,shift+delete", "cut", "Cut", show=False),
        Binding("ctrl+shift+a,super+a", "select_all", "Select all", show=False),
    ]

    def action_copy(self) -> None:
        if self.password:
            return
        selected = self.selected_text
        if not selected:
            raise SkipAction()
        self.app.copy_to_clipboard(selected)
        write_system_clipboard(selected)

    def action_cut(self) -> None:
        selected = self.selected_text
        if selected and not self.password:
            self.app.copy_to_clipboard(selected)
            write_system_clipboard(selected)
        self.delete_selection()

    def action_paste(self) -> None:
        raw = read_system_clipboard() or self.app.clipboard
        clean = _normalize_single_line_paste(raw)
        if not clean:
            return
        start, end = self.selection
        self.replace(clean, start, end)

    def _on_paste(self, event: events.Paste) -> None:
        event.stop()
        event.prevent_default()
        clean = _normalize_single_line_paste(event.text)
        if not clean:
            return
        selection = self.selection
        if selection.is_empty:
            self.insert_text_at_cursor(clean)
        else:
            self.replace(clean, *selection)


class ClipboardTextArea(TextArea):
    """Multi-line TextArea with full OS + Textual clipboard copy/cut/paste across all modals."""

    BINDINGS = [
        Binding("ctrl+v,super+v,shift+insert", "paste", "Paste", show=False),
        Binding("ctrl+c,super+c,ctrl+insert", "copy", "Copy", show=False),
        Binding("ctrl+x,super+x,shift+delete", "cut", "Cut", show=False),
        Binding("ctrl+shift+a,super+a", "select_all", "Select all", show=False),
    ]

    def action_copy(self) -> None:
        selected = self.selected_text
        if not selected:
            raise SkipAction()
        self.app.copy_to_clipboard(selected)
        write_system_clipboard(selected)

    def action_cut(self) -> None:
        if self.read_only:
            return
        start, end = self.selection
        if start == end:
            edit_result = self._delete_cursor_line()
        else:
            edit_result = self._delete_via_keyboard(start, end)
        if edit_result is not None and edit_result.replaced_text:
            self.app.copy_to_clipboard(edit_result.replaced_text)
            write_system_clipboard(edit_result.replaced_text)

    def action_paste(self) -> None:
        if self.read_only:
            return
        raw = read_system_clipboard() or self.app.clipboard
        clean_text = _normalize_pasted_code(raw)
        if not clean_text:
            return
        if result := self._replace_via_keyboard(clean_text, *self.selection):
            self.move_cursor(result.end_location)

    async def _on_paste(self, event: events.Paste) -> None:
        if self.read_only:
            return
        event.stop()
        event.prevent_default()
        clean_text = _normalize_pasted_code(event.text)
        if not clean_text:
            return
        if result := self._replace_via_keyboard(clean_text, *self.selection):
            self.move_cursor(result.end_location)
            self.focus()


class PromptTextArea(ClipboardTextArea):
    """Multi-line prompt composer supporting code pasting and newline shortcuts.

    - ``Enter`` submits non-empty input via ``PromptTextArea.Submitted``.
    - ``Shift+Enter``, ``Ctrl+J``, ``Alt+Enter``, ``Ctrl+Enter`` insert a newline.
    - Terminal bracketed paste (``events.Paste``) and ``Ctrl+V`` preserve multi-line
      code, blank lines, and indentation verbatim without triggering submission.
    - Delegates app-level shortcuts (``F6``, ``F7``, ``PageUp``, ``PageDown``,
      ``Ctrl+U``) back to ``EMHarnessApp`` instead of shadowing them.
    """

    MIN_HEIGHT = 3
    MAX_HEIGHT = 12
    _APP_DELEGATED_ACTIONS = frozenset(
        {
            "select_line",
            "select_all",
            "cursor_page_up",
            "cursor_page_down",
            "delete_to_start_of_line",
        }
    )
    _NEWLINE_KEYS = frozenset(
        {
            "shift+enter",
            "ctrl+j",
            "alt+enter",
            "meta+enter",
            "ctrl+enter",
        }
    )

    class Submitted(TextualMessage):
        """Posted when the user presses Enter to submit the composer prompt."""

        def __init__(self, prompt: PromptTextArea, value: str) -> None:
            super().__init__()
            self.prompt = prompt
            self.value = value

        @property
        def control(self) -> PromptTextArea:
            return self.prompt

    def __init__(
        self,
        text: str = "",
        *,
        placeholder: str = "",
        id: str | None = None,
        classes: str | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("soft_wrap", True)
        kwargs.setdefault("show_line_numbers", False)
        kwargs.setdefault("tab_behavior", "focus")
        super().__init__(
            text,
            placeholder=placeholder,
            id=id,
            classes=classes,
            **kwargs,
        )

    @property
    def value(self) -> str:
        """Backwards-compatible text accessor mirroring Textual Input.value."""
        return self.text

    @value.setter
    def value(self, new_value: str) -> None:
        self.load_text(new_value)
        self._sync_composer_height()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action in self._APP_DELEGATED_ACTIONS:
            return False
        return True

    def _sync_composer_height(self) -> None:
        line_count = max(1, self.text.count("\n") + 1)
        target_height = min(self.MAX_HEIGHT, max(self.MIN_HEIGHT, line_count + 2))
        self.styles.height = target_height

    def on_mount(self) -> None:
        self._sync_composer_height()

    def _on_text_area_changed(self, event: TextArea.Changed) -> None:
        self._sync_composer_height()

    async def _on_key(self, event: events.Key) -> None:
        if self.read_only:
            return
        key = event.key
        if key == "enter":
            event.stop()
            event.prevent_default()
            if self.text.strip():
                self.post_message(self.Submitted(self, self.text))
            return
        if key in self._NEWLINE_KEYS:
            event.stop()
            event.prevent_default()
            self._replace_via_keyboard("\n", *self.selection)
            self._sync_composer_height()
            return
        await super()._on_key(event)
        self._sync_composer_height()

    async def _on_paste(self, event: events.Paste) -> None:
        if self.read_only:
            return
        event.stop()
        event.prevent_default()
        clean_text = _normalize_pasted_code(event.text)
        if not clean_text:
            return
        if result := self._replace_via_keyboard(clean_text, *self.selection):
            self.move_cursor(result.end_location)
            self.focus()
        self._sync_composer_height()

    def action_paste(self) -> None:
        """Paste multi-line text or code from OS clipboard (with Textual clipboard fallback)."""
        if self.read_only:
            return
        raw = read_system_clipboard() or self.app.clipboard
        clean_text = _normalize_pasted_code(raw)
        if not clean_text:
            return
        if result := self._replace_via_keyboard(clean_text, *self.selection):
            self.move_cursor(result.end_location)
        self._sync_composer_height()
