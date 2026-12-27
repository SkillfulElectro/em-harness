"""Readable Markdown message box widgets and non-blocking ChatScroll for the Textual TUI."""

from __future__ import annotations

from datetime import datetime
import inspect
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Literal

from rich.markdown import Markdown as RichMarkdown
from rich.syntax import Syntax as RichSyntax
from textual import events
from textual.actions import SkipAction
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message as TextualMessage
from textual.widgets import Button, Input, Static, TextArea

from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.tui.bidi import (
    TextDirection,
    detect_text_direction,
    format_bidi_text,
    prepare_markdown_for_tui,
)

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
    text_direction: TextDirection = "auto",
    rtl_shaping: bool = True,
) -> RichMarkdown:
    """Sanitize untrusted text and build a safe Rich Markdown renderable with RTL/BiDi support.

    Disables terminal OSC-8 hyperlinks (`hyperlinks=False`) to preserve EM Harness's
    terminal escape isolation policy while rendering headings, lists, tables,
    blockquotes, inline code, syntax-highlighted fenced code blocks, and Persian/Arabic
    or mixed RTL/LTR prose cleanly.
    """
    safe = sanitize_terminal_text(text)
    if safe.strip():
        rendered_source = prepare_markdown_for_tui(
            safe, direction=text_direction, shape_rtl=rtl_shaping
        )
    else:
        rendered_source = placeholder
    return RichMarkdown(rendered_source, code_theme=code_theme, hyperlinks=False)


_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})([^\n]*)$")
_INLINE_CODE_RE = re.compile(r"(`+)(.+?)\1", re.DOTALL)


def extract_code_blocks(markdown_text: str) -> list[dict[str, str]]:
    """Extract fenced code blocks (language + raw code) from Markdown text."""
    if not markdown_text:
        return []
    blocks: list[dict[str, str]] = []
    lines = markdown_text.splitlines()
    in_fence = False
    fence_char = ""
    fence_len = 0
    lang = ""
    buf: list[str] = []

    for line in lines:
        if not in_fence:
            m = _FENCE_OPEN_RE.match(line)
            if m:
                marker = m.group(1)
                info = m.group(2).strip()
                if marker[0] == "`" and "`" in info:
                    continue
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                lang = info.split()[0] if info else ""
                buf = []
        else:
            stripped = line.strip()
            if (
                stripped
                and all(ch == fence_char for ch in stripped)
                and len(stripped) >= fence_len
            ):
                code = "\n".join(buf)
                if code:
                    blocks.append({"kind": "block", "language": lang, "code": code})
                in_fence = False
                fence_char = ""
                fence_len = 0
                lang = ""
                buf = []
            else:
                buf.append(line)

    if in_fence and buf:
        code = "\n".join(buf).rstrip("\n")
        if code:
            blocks.append({"kind": "block", "language": lang, "code": code})
    return blocks


def extract_inline_code_spans(markdown_text: str) -> list[str]:
    """Extract unique non-empty inline backtick code spans outside fenced code blocks."""
    if not markdown_text:
        return []
    # Mask out fenced blocks before scanning inline spans
    cleaned_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in markdown_text.splitlines():
        if not in_fence:
            m = _FENCE_OPEN_RE.match(line)
            if m:
                marker = m.group(1)
                info = m.group(2).strip()
                if not (marker[0] == "`" and "`" in info):
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                    continue
            cleaned_lines.append(line)
        else:
            stripped = line.strip()
            if (
                stripped
                and all(ch == fence_char for ch in stripped)
                and len(stripped) >= fence_len
            ):
                in_fence = False
    prose = "\n".join(cleaned_lines)
    spans: list[str] = []
    seen: set[str] = set()
    for match in _INLINE_CODE_RE.finditer(prose):
        code = match.group(2).strip()
        if code and code not in seen:
            seen.add(code)
            spans.append(code)
    return spans


def extract_copyable_code_parts(markdown_text: str) -> list[dict[str, str]]:
    """Return copyable code parts (fenced blocks, or inline code spans if no fenced blocks)."""
    blocks = extract_code_blocks(markdown_text)
    if blocks:
        return blocks
    inline = extract_inline_code_spans(markdown_text)
    return [{"kind": "inline", "language": "", "code": span} for span in inline]


def split_markdown_code_segments(markdown_text: str) -> list[dict[str, str]]:
    """Split Markdown into ordered prose and fenced-code segments for inline code-block rendering."""
    if not markdown_text:
        return []
    segments: list[dict[str, str]] = []
    lines = markdown_text.splitlines()
    prose_buf: list[str] = []
    code_buf: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    lang = ""

    def _flush_prose() -> None:
        if prose_buf:
            chunk = "\n".join(prose_buf)
            if chunk.strip():
                segments.append({"kind": "markdown", "text": chunk})
            prose_buf.clear()

    for line in lines:
        if not in_fence:
            m = _FENCE_OPEN_RE.match(line)
            if m:
                marker = m.group(1)
                info = m.group(2).strip()
                if marker[0] == "`" and "`" in info:
                    prose_buf.append(line)
                    continue
                _flush_prose()
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                lang = info.split()[0] if info else ""
                code_buf = []
                continue
            prose_buf.append(line)
        else:
            stripped = line.strip()
            if (
                stripped
                and all(ch == fence_char for ch in stripped)
                and len(stripped) >= fence_len
            ):
                code = "\n".join(code_buf)
                segments.append({"kind": "code", "language": lang, "code": code})
                in_fence = False
                fence_char = ""
                fence_len = 0
                lang = ""
                code_buf = []
            else:
                code_buf.append(line)

    if in_fence:
        code = "\n".join(code_buf).rstrip("\n")
        if code or lang:
            segments.append({"kind": "code", "language": lang, "code": code})
    else:
        _flush_prose()

    return segments


def build_code_renderable(code: str, language: str = "", *, theme: str = "monokai") -> RichSyntax:
    """Render a fenced code block with syntax highlighting and soft line wrapping."""
    lexer = sanitize_terminal_text(language).strip() or "text"
    clean_code = sanitize_terminal_text(code)
    return RichSyntax(
        clean_code,
        lexer,
        theme=theme,
        word_wrap=True,
        background_color="#0a101d",
        padding=(0, 0),
    )


class ChatScroll(VerticalScroll):
    """Scrollable chat viewport that follows streaming smoothly without fighting user scrolling."""

    _BOTTOM_TOLERANCE: float = 1.5

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.auto_follow: bool = True
        self._programmatic_scroll: bool = False
        self._scroll_scheduled: bool = False
        self._last_max_scroll_y: float = 0.0

    def _is_at_bottom(self, y: float | None = None) -> bool:
        max_y = float(self.max_scroll_y)
        if max_y <= 0.0:
            return True
        pos = float(self.scroll_y if y is None else y)
        return pos >= max_y - self._BOTTOM_TOLERANCE

    def _scroll_to_bottom_now(self) -> None:
        if not self.auto_follow or not self.is_mounted:
            return
        self._programmatic_scroll = True
        try:
            self.scroll_end(animate=False, immediate=True)
            self._last_max_scroll_y = float(self.max_scroll_y)
        finally:
            self._programmatic_scroll = False

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self.auto_follow = False
        super()._on_mouse_scroll_up(event)

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        super()._on_mouse_scroll_down(event)
        target_y = max(float(self.scroll_y), float(getattr(self, "scroll_target_y", self.scroll_y)))
        if self._is_at_bottom(target_y):
            self.auto_follow = True

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        cur_max = float(self.max_scroll_y)
        if self._programmatic_scroll:
            self._last_max_scroll_y = cur_max
            return
        max_shrank = cur_max < self._last_max_scroll_y - 0.1
        if new_value < old_value:
            # Do not falsely disengage auto-follow when widget removal/pruning/reflow
            # shrinks max_scroll_y and Textual clamps scroll_y to the new bottom.
            if not (max_shrank and self._is_at_bottom(new_value)):
                self.auto_follow = False
        elif self._is_at_bottom(new_value):
            self.auto_follow = True
        self._last_max_scroll_y = cur_max

    def watch_virtual_size(self, old_size: Any, new_size: Any) -> None:
        if not self.is_mounted:
            return
        if self.auto_follow and new_size.height != old_size.height:
            self._scroll_to_bottom_now()
            if not self._is_at_bottom():
                self.schedule_follow_scroll()
        else:
            self._last_max_scroll_y = float(self.max_scroll_y)

    def on_resize(self, _event: events.Resize) -> None:
        if self.auto_follow and self.is_mounted:
            self.schedule_follow_scroll()

    def enable_auto_follow(self, *, scroll_now: bool = True) -> None:
        """Re-engage bottom auto-follow (for example when submitting a new user prompt)."""
        self.auto_follow = True
        if scroll_now:
            self._scroll_to_bottom_now()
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
        self._scroll_to_bottom_now()

    def user_scroll_page_up(self) -> None:
        """Scroll up one page and disengage auto-follow so generation never yanks back."""
        self.auto_follow = False
        self.scroll_page_up(animate=False)

    def user_scroll_page_down(self) -> None:
        """Scroll down one page; re-engage auto-follow once the user reaches the bottom."""
        self.scroll_page_down(animate=False)
        target_y = max(float(self.scroll_y), float(getattr(self, "scroll_target_y", self.scroll_y)))
        if self._is_at_bottom(target_y):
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




def text_location_to_offset(text: str, row: int, col: int) -> int:
    """Convert a 0-indexed (row, col) TextArea cursor location to a string offset."""
    if row <= 0:
        return max(0, min(len(text), col))
    lines = text.splitlines(keepends=True)
    if row >= len(lines):
        return len(text)
    offset = sum(len(line) for line in lines[:row])
    line_content = lines[row].rstrip("\r\n")
    return min(len(text), offset + max(0, min(len(line_content), col)))


class MarkdownMessageBox(Vertical):
    """Base bordered Markdown message box supporting streaming, selection editing, deletion, and copy."""

    class DeleteRequested(TextualMessage):
        """Posted when the user clicks Delete on a message box."""

        def __init__(
            self,
            box: MarkdownMessageBox,
            *,
            message_id: str = "",
            message_index: int | None = None,
        ) -> None:
            self.box = box
            self.message_id = message_id
            self.message_index = message_index
            super().__init__()

        @property
        def control(self) -> MarkdownMessageBox:
            return self.box

    class EditRequested(TextualMessage):
        """Posted when the user clicks Edit / Edit Selection on a message box."""

        def __init__(
            self,
            box: MarkdownMessageBox,
            *,
            message_id: str = "",
            message_index: int | None = None,
            selection_start: int | None = None,
            selection_end: int | None = None,
            selected_text: str = "",
        ) -> None:
            self.box = box
            self.message_id = message_id
            self.message_index = message_index
            self.selection_start = selection_start
            self.selection_end = selection_end
            self.selected_text = selected_text
            super().__init__()

        @property
        def control(self) -> MarkdownMessageBox:
            return self.box

    can_focus = True
    BINDINGS = [
        Binding("ctrl+c,super+c,ctrl+insert", "copy_message", "Copy", show=False),
        Binding("y", "copy_message", "Copy", show=False),
        Binding("c", "copy_code", "Copy Code", show=False),
        Binding("e", "edit_message", "Edit", show=False),
        Binding("delete", "delete_message", "Delete", show=False),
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
    MarkdownMessageBox .msg-select-btn,
    MarkdownMessageBox .msg-edit-btn,
    MarkdownMessageBox .msg-delete-btn {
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
        background: #182234;
        color: #cbd5e1;
    }
    MarkdownMessageBox .msg-copy-btn:hover,
    MarkdownMessageBox .msg-select-btn:hover,
    MarkdownMessageBox .msg-edit-btn:hover {
        background: #28354d;
        color: #f8fafc;
    }
    MarkdownMessageBox .msg-delete-btn {
        background: #231622;
        color: #fda4af;
    }
    MarkdownMessageBox .msg-delete-btn:hover {
        background: #7f1d1d;
        color: #fff1f2;
    }
    MarkdownMessageBox .msg-copy-btn.copied {
        background: #166534;
        color: #dcfce7;
    }
    MarkdownMessageBox .msg-attachments {
        height: auto;
        width: 100%;
        margin-bottom: 1;
        padding: 0 1;
        background: #111b2e;
        color: #7dd3fc;
        border-left: thick #38bdf8;
        display: none;
    }
    MarkdownMessageBox .msg-attachments.has-attachments {
        display: block;
    }
    MarkdownMessageBox .msg-body {
        height: auto;
        width: 100%;
        padding: 0;
        background: transparent;
    }
    MarkdownMessageBox .msg-body.rtl-body {
        text-align: right;
    }
    MarkdownMessageBox .msg-raw-view {
        height: auto;
        min-height: 3;
        max-height: 14;
        width: 100%;
        margin-top: 1;
        border: round #2b3b55;
        background: #080d18;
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
    MarkdownMessageBox .msg-content {
        width: 100%;
        height: auto;
        background: transparent;
    }
    MarkdownMessageBox .msg-code-block {
        width: 100%;
        height: auto;
        margin: 1 0;
        border: round #1e3a5f;
        background: #0a101d;
        padding: 0;
    }
    MarkdownMessageBox .msg-code-header {
        width: 100%;
        height: 1;
        background: #132036;
        padding: 0 1;
        align-vertical: middle;
    }
    MarkdownMessageBox .msg-code-lang {
        width: 1fr;
        height: 1;
        color: #7dd3fc;
        text-style: bold;
        background: transparent;
    }
    MarkdownMessageBox .msg-code-content {
        width: 100%;
        height: auto;
        padding: 0 1;
        background: #0a101d;
    }
    MarkdownMessageBox .msg-code-copy-btn {
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 6;
        padding: 0 1;
        margin: 0;
        border: none;
        border-top: none;
        border-bottom: none;
        border-left: none;
        border-right: none;
        background: #1d3557;
        color: #e0f2fe;
    }
    MarkdownMessageBox .msg-code-copy-btn:hover {
        background: #2563eb;
        color: #ffffff;
    }
    MarkdownMessageBox .msg-code-copy-btn.copied {
        background: #166534;
        color: #dcfce7;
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
        message_id: str = "",
        message_index: int | None = None,
        edited: bool = False,
        editable: bool = True,
        deletable: bool = True,
        attachments_text: str = "",
        text_direction: TextDirection = "auto",
        rtl_shaping: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._raw_text = sanitize_terminal_text(initial_text)
        self._text_direction: TextDirection = text_direction
        self._rtl_shaping: bool = bool(rtl_shaping)
        self._base_title = sanitize_terminal_text(title)
        self._stats_text = sanitize_terminal_text(stats).strip()
        self._placeholder = placeholder
        self._streaming = streaming
        self._min_render_interval = max(0.0, min_render_interval)
        self._last_render_at = 0.0
        self._pending_render = False
        self._message_id = sanitize_terminal_text(message_id)
        self._message_index = message_index
        self._edited = edited
        self._editable = editable
        self._deletable = deletable
        self._attachments_text = sanitize_terminal_text(attachments_text).strip()
        self._content_box: Vertical | None = None
        self._body_widget: Static | None = None
        self._attachments_widget: Static | None = None
        self._stats_widget: Static | None = None
        self._copy_btn: Button | None = None
        self._select_btn: Button | None = None
        self._edit_btn: Button | None = None
        self._delete_btn: Button | None = None
        self._code_items: list[dict[str, str]] = extract_copyable_code_parts(self._raw_text)
        self._segment_kinds: tuple[str, ...] = ()
        self._segment_nodes: list[dict[str, Any]] = []
        self._code_btn_payloads: dict[int, tuple[Button, str, str]] = {}
        self._raw_view: ClipboardTextArea | None = None
        self._raw_view_open = False
        self.border_title = self._format_title()
        if subtitle:
            self.border_subtitle = sanitize_terminal_text(subtitle)

    @property
    def message_id(self) -> str:
        return self._message_id

    @message_id.setter
    def message_id(self, value: str) -> None:
        self._message_id = sanitize_terminal_text(value)

    @property
    def message_index(self) -> int | None:
        return self._message_index

    @message_index.setter
    def message_index(self, value: int | None) -> None:
        self._message_index = value

    @property
    def is_edited(self) -> bool:
        return self._edited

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
        parts = [self._base_title]
        if self._edited:
            parts.append("edited")
        if self._streaming:
            parts.append("streaming...")
        return " " + " · ".join(parts) + " "

    def compose(self) -> ComposeResult:
        with Horizontal(classes="msg-toolbar"):
            self._select_btn = CompactActionButton(
                "Select Text",
                classes="msg-select-btn",
                tooltip="Open selectable raw text to highlight, copy, or edit a selection",
            )
            yield self._select_btn
            if self._editable:
                self._edit_btn = CompactActionButton(
                    "Edit",
                    classes="msg-edit-btn",
                    tooltip="Edit this message (or edit the highlighted text selection)",
                )
                yield self._edit_btn
            self._copy_btn = CompactActionButton(
                "Copy Message",
                classes="msg-copy-btn",
                tooltip="Copy the entire message to clipboard",
            )
            yield self._copy_btn
            if self._deletable:
                self._delete_btn = CompactActionButton(
                    "Delete",
                    classes="msg-delete-btn",
                    tooltip="Delete this message from conversation context",
                )
                yield self._delete_btn
        att_classes = "msg-attachments has-attachments" if self._attachments_text else "msg-attachments"
        self._attachments_widget = Static(
            self._attachments_text,
            markup=False,
            classes=att_classes,
        )
        yield self._attachments_widget
        self._content_box = Vertical(classes="msg-content")
        with self._content_box:
            yield from self._compose_content_segments()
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

    @property
    def code_blocks(self) -> list[str]:
        """All copyable code snippets/blocks extracted from this message."""
        return [item["code"] for item in extract_copyable_code_parts(self._raw_text)]

    def _flash_code_button(self, btn: Button, orig_label: str) -> None:
        if not btn.is_mounted:
            return
        btn.label = "Copied ✓"
        btn.add_class("copied")

        def _restore() -> None:
            if btn.is_mounted:
                btn.label = orig_label
                btn.remove_class("copied")

        try:
            self.set_timer(1.5, _restore)
        except Exception:
            pass

    def copy_code_block(self, index: int = 0) -> bool:
        """Copy a specific code part (or all code parts when index == -1) to clipboard."""
        parts = extract_copyable_code_parts(self._raw_text)
        if not parts:
            return False
        if index < 0:
            payload = "\n\n".join(p["code"] for p in parts)
        elif 0 <= index < len(parts):
            payload = parts[index]["code"]
        else:
            return False
        copied = copy_text_to_clipboard(self, payload)
        if copied:
            for _bid, (btn, orig_label, btn_code) in self._code_btn_payloads.items():
                if btn_code == payload:
                    self._flash_code_button(btn, orig_label)
                    break
        return copied

    def action_copy_code(self) -> bool:
        """Keyboard action ('c') to copy code part(s) from this message."""
        parts = extract_copyable_code_parts(self._raw_text)
        if not parts:
            return False
        return self.copy_code_block(0 if len(parts) == 1 else -1)

    def _build_content_segments(self) -> list[dict[str, str]]:
        segs = split_markdown_code_segments(self._raw_text)
        has_code = any(s["kind"] == "code" for s in segs)
        if not has_code:
            return [{"kind": "markdown", "text": self._raw_text}]
        return segs

    def _make_segment_widget(self, seg: dict[str, str], *, is_rtl: bool) -> tuple[Any, dict[str, Any]]:
        if seg["kind"] == "code":
            lang = sanitize_terminal_text(seg.get("language", "")).strip()
            code = seg.get("code", "")
            lang_label = lang if lang else "code"
            btn_label = "Copy"
            tip = f"Copy {lang_label} code block to clipboard"
            lang_widget = Static(lang_label, classes="msg-code-lang", markup=False)
            btn = CompactActionButton(btn_label, classes="msg-code-copy-btn", tooltip=tip)
            self._code_btn_payloads[id(btn)] = (btn, btn_label, code)
            code_widget = Static(build_code_renderable(code, lang), classes="msg-code-content")
            card = Vertical(
                Horizontal(lang_widget, btn, classes="msg-code-header"),
                code_widget,
                classes="msg-code-block",
            )
            return card, {
                "kind": "code",
                "card": card,
                "lang_widget": lang_widget,
                "btn": btn,
                "code_widget": code_widget,
            }
        md_classes = "msg-body rtl-body" if is_rtl else "msg-body"
        md_widget = Static(
            build_markdown_renderable(
                seg.get("text", ""),
                placeholder=self._placeholder if not self._raw_text else "",
                text_direction=self._text_direction,
                rtl_shaping=self._rtl_shaping,
            ),
            classes=md_classes,
        )
        return md_widget, {"kind": "markdown", "widget": md_widget}

    def _compose_content_segments(self) -> ComposeResult:
        segs = self._build_content_segments()
        self._code_items = extract_copyable_code_parts(self._raw_text)
        self._code_btn_payloads.clear()
        self._segment_nodes = []
        self._body_widget = None
        is_rtl = self.effective_direction == "rtl"
        for seg in segs:
            widget, node = self._make_segment_widget(seg, is_rtl=is_rtl)
            self._segment_nodes.append(node)
            if seg["kind"] == "markdown" and self._body_widget is None:
                self._body_widget = node["widget"]
            yield widget
        self._segment_kinds = tuple(s["kind"] for s in segs)

    def _sync_content_segments(self) -> None:
        if self._content_box is None or not self._content_box.is_mounted:
            return
        segs = self._build_content_segments()
        self._code_items = extract_copyable_code_parts(self._raw_text)
        new_kinds = tuple(s["kind"] for s in segs)
        is_rtl = self.effective_direction == "rtl"

        if new_kinds == self._segment_kinds and len(segs) == len(self._segment_nodes):
            # Fast in-place update without remounting widgets (flicker-free streaming)
            self._code_btn_payloads.clear()
            for seg, node in zip(segs, self._segment_nodes):
                if seg["kind"] == "code":
                    lang = sanitize_terminal_text(seg.get("language", "")).strip()
                    code = seg.get("code", "")
                    lang_label = lang if lang else "code"
                    lang_w: Static = node["lang_widget"]
                    code_w: Static = node["code_widget"]
                    btn: Button = node["btn"]
                    if lang_w.is_mounted:
                        lang_w.update(lang_label)
                    if code_w.is_mounted:
                        code_w.update(build_code_renderable(code, lang))
                    self._code_btn_payloads[id(btn)] = (btn, "Copy", code)
                else:
                    md_w: Static = node["widget"]
                    if md_w.is_mounted:
                        md_w.set_class(is_rtl, "rtl-body")
                        md_w.update(
                            build_markdown_renderable(
                                seg.get("text", ""),
                                placeholder=self._placeholder if not self._raw_text else "",
                                text_direction=self._text_direction,
                                rtl_shaping=self._rtl_shaping,
                            )
                        )
            return

        # Segment layout changed (e.g., new code fence opened/closed): rebuild segment children
        self._code_btn_payloads.clear()
        self._segment_nodes = []
        self._body_widget = None
        self._content_box.remove_children()
        for seg in segs:
            widget, node = self._make_segment_widget(seg, is_rtl=is_rtl)
            self._segment_nodes.append(node)
            if seg["kind"] == "markdown" and self._body_widget is None:
                self._body_widget = node["widget"]
            self._content_box.mount(widget)
        self._segment_kinds = new_kinds

    def get_selected_text_range(self) -> tuple[int, int, str] | None:
        """Return (start_offset, end_offset, selected_text) from the inline raw text selector if active."""
        if self._raw_view is None or not self._raw_view.is_mounted:
            return None
        selected = getattr(self._raw_view, "selected_text", "") or ""
        if not selected:
            return None
        try:
            sel = self._raw_view.selection
            start_loc = sel.start
            end_loc = sel.end
            a = text_location_to_offset(self._raw_text, int(start_loc[0]), int(start_loc[1]))
            b = text_location_to_offset(self._raw_text, int(end_loc[0]), int(end_loc[1]))
            lo, hi = (a, b) if a <= b else (b, a)
            if hi > lo:
                return lo, hi, self._raw_text[lo:hi]
        except Exception:
            pass
        idx = self._raw_text.find(selected)
        if idx >= 0:
            return idx, idx + len(selected), selected
        return None

    def request_edit(
        self,
        *,
        selection_start: int | None = None,
        selection_end: int | None = None,
    ) -> None:
        """Emit EditRequested using explicit range, active raw-view selection, or full message."""
        if not self._editable:
            return
        sel_text = ""
        if selection_start is None and selection_end is None:
            detected = self.get_selected_text_range()
            if detected is not None:
                selection_start, selection_end, sel_text = detected
        elif selection_start is not None and selection_end is not None:
            lo = max(0, min(selection_start, selection_end))
            hi = min(len(self._raw_text), max(selection_start, selection_end))
            selection_start, selection_end = lo, hi
            sel_text = self._raw_text[lo:hi]
        self.post_message(
            self.EditRequested(
                self,
                message_id=self._message_id,
                message_index=self._message_index,
                selection_start=selection_start,
                selection_end=selection_end,
                selected_text=sel_text,
            )
        )

    def request_delete(self) -> None:
        """Emit DeleteRequested for this message."""
        if not self._deletable:
            return
        self.post_message(
            self.DeleteRequested(
                self,
                message_id=self._message_id,
                message_index=self._message_index,
            )
        )

    def action_edit_message(self) -> None:
        self.request_edit()

    def action_delete_message(self) -> None:
        self.request_delete()

    async def toggle_select_view(self) -> bool:
        """Toggle an inline read-only selectable TextArea for partial text copying or selection editing."""
        if self._raw_view_open:
            self._raw_view_open = False
            raw_view = self._raw_view
            self._raw_view = None
            if self._select_btn is not None and self._select_btn.is_mounted:
                self._select_btn.label = "Select Text"
            if self._edit_btn is not None and self._edit_btn.is_mounted:
                self._edit_btn.label = "Edit"
            if raw_view is not None and raw_view.is_mounted:
                raw_view.display = False
                await raw_view.remove()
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
        if self._edit_btn is not None and self._edit_btn.is_mounted:
            self._edit_btn.label = "Edit Selection"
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
        if event.button is self._edit_btn or event.button.has_class("msg-edit-btn"):
            event.stop()
            self.request_edit()
            return
        if event.button is self._delete_btn or event.button.has_class("msg-delete-btn"):
            event.stop()
            self.request_delete()
            return
        if event.button.has_class("msg-code-copy-btn"):
            event.stop()
            entry = self._code_btn_payloads.get(id(event.button))
            if entry is not None:
                btn, orig_lbl, code = entry
                if copy_text_to_clipboard(self, code):
                    self._flash_code_button(btn, orig_lbl)
            return

    @property
    def effective_direction(self) -> Literal["rtl", "ltr"]:
        return detect_text_direction(self._raw_text, self._text_direction)

    def set_rtl_options(self, *, text_direction: TextDirection, rtl_shaping: bool) -> None:
        self._text_direction = text_direction
        self._rtl_shaping = bool(rtl_shaping)
        self._render_now()

    def _render_now(self) -> None:
        self._pending_render = False
        self._last_render_at = time.monotonic()
        self._sync_content_segments()
        if self._raw_view is not None and self._raw_view.is_mounted:
            try:
                self._raw_view.load_text(self._raw_text)
            except Exception:
                pass

    def _flush_pending(self) -> None:
        if self._pending_render:
            self._render_now()
            for ancestor in self.ancestors:
                if isinstance(ancestor, ChatScroll):
                    ancestor.schedule_follow_scroll()
                    break

    def append_chunk(self, delta: str) -> None:
        """Append a streamed Markdown fragment with throttled live rendering."""
        if not delta:
            return
        self._raw_text += sanitize_terminal_text(delta)
        now = time.monotonic()
        elapsed = now - self._last_render_at
        if elapsed >= self._min_render_interval:
            self._render_now()
        elif not self._pending_render:
            if not self.is_mounted:
                self._render_now()
                return
            self._pending_render = True
            delay = max(0.01, self._min_render_interval - elapsed)
            try:
                self.set_timer(delay, self._flush_pending)
            except RuntimeError:
                self._render_now()

    def set_markdown(self, full_text: str) -> None:
        """Replace full Markdown text and render immediately."""
        self._raw_text = sanitize_terminal_text(full_text)
        self._render_now()

    def set_edited(self, edited: bool) -> None:
        """Update edited indicator badge in the card header."""
        self._edited = edited
        self.border_title = self._format_title()

    def set_stats(self, stats_text: str) -> None:
        """Set or update the subtle telemetry line rendered beneath this message."""
        clean = sanitize_terminal_text(stats_text).strip()
        self._stats_text = clean
        if self._stats_widget is not None and self._stats_widget.is_mounted:
            self._stats_widget.update(clean)
            if clean:
                self._stats_widget.add_class("has-stats")
            else:
                self._stats_widget.remove_class("has-stats")

    def mark_complete(
        self,
        *,
        final_text: str | None = None,
        subtitle: str | None = None,
        stats: str | None = None,
        message_id: str | None = None,
        message_index: int | None = None,
    ) -> None:
        """Finalize the box after streaming finishes."""
        self._streaming = False
        if final_text is not None:
            self._raw_text = sanitize_terminal_text(final_text)
        if message_id is not None:
            self._message_id = sanitize_terminal_text(message_id)
        if message_index is not None:
            self._message_index = message_index
        self.border_title = self._format_title()
        if subtitle is not None:
            self.border_subtitle = sanitize_terminal_text(subtitle)
        if stats is not None:
            self.set_stats(stats)
        self._render_now()


class UserMessageBox(MarkdownMessageBox):
    """Distinct User Text Box rendering user prompts and attachment summaries in Markdown."""

    DEFAULT_CSS = """
    UserMessageBox {
        background: #0e1929;
        color: #f8fafc;
        border: round #2563eb;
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
        message_id: str = "",
        message_index: int | None = None,
        edited: bool = False,
        attachments_text: str = "",
        **kwargs: Any,
    ) -> None:
        ts = timestamp if timestamp is not None else datetime.now().strftime("%H:%M:%S")
        super().__init__(
            text,
            title="You",
            subtitle=f" {ts} " if ts else "",
            stats=stats,
            streaming=False,
            message_id=message_id,
            message_index=message_index,
            edited=edited,
            editable=True,
            deletable=True,
            attachments_text=attachments_text,
            **kwargs,
        )


class ThinkingMessageBox(MarkdownMessageBox):
    """Distinct Assistant Thinking Box rendering reasoning traces in Markdown."""

    DEFAULT_CSS = """
    ThinkingMessageBox {
        background: #101324;
        color: #c7d2fe;
        border: round #4f46e5;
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
        message_id: str = "",
        message_index: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            text,
            title="Assistant Thinking",
            subtitle=subtitle,
            stats=stats,
            placeholder="_Thinking..._",
            streaming=streaming,
            message_id=message_id,
            message_index=message_index,
            editable=False,
            deletable=True,
            **kwargs,
        )


class AssistantResponseBox(MarkdownMessageBox):
    """Distinct Assistant Response Box rendering replies in Markdown."""

    DEFAULT_CSS = """
    AssistantResponseBox {
        background: #0b161a;
        color: #f1f5f9;
        border: round #0d9488;
        border-title-color: #5eead4;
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
        message_id: str = "",
        message_index: int | None = None,
        edited: bool = False,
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
            message_id=message_id,
            message_index=message_index,
            edited=edited,
            editable=True,
            deletable=True,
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
    SystemNoticeBox .notice-body.rtl-body {
        text-align: right;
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
        text_direction: TextDirection = "auto",
        rtl_shaping: bool = True,
        **kwargs: Any,
    ) -> None:
        safe = sanitize_terminal_text(message)
        extra_classes = kwargs.pop("classes", "")
        combined_classes = f"notice-{level} {extra_classes}".strip()
        super().__init__(classes=combined_classes, **kwargs)
        self.notice_text = safe
        self.notice_level = level
        self._text_direction: TextDirection = text_direction
        self._rtl_shaping: bool = bool(rtl_shaping)
        self._body_widget: Static | None = None
        self._copy_btn: Button | None = None

    @property
    def copyable_text(self) -> str:
        return self.notice_text

    def compose(self) -> ComposeResult:
        display_text = format_bidi_text(
            self.notice_text, direction=self._text_direction, shape_rtl=self._rtl_shaping
        )
        body_classes = (
            "notice-body rtl-body"
            if detect_text_direction(self.notice_text, self._text_direction) == "rtl"
            else "notice-body"
        )
        self._body_widget = Static(display_text, markup=False, classes=body_classes)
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
    """Lightweight animated indicator shown while the model prepares or runs tool calls (copyable & inspectable)."""

    class InspectRequested(TextualMessage):
        """Posted when the user clicks/presses a launched tool indicator to inspect it."""

        def __init__(
            self,
            box: ToolActivityBox,
            *,
            tool_name: str,
            arguments: dict[str, Any] | None = None,
            outcome: dict[str, Any] | None = None,
            status: str = "running",
        ) -> None:
            self.box = box
            self.tool_name = tool_name
            self.arguments = dict(arguments or {})
            self.outcome = dict(outcome) if outcome is not None else None
            self.status = status
            super().__init__()

        @property
        def control(self) -> ToolActivityBox:
            return self.box

    can_focus = True

    BINDINGS = [
        Binding("ctrl+c,super+c,ctrl+insert", "copy_message", "Copy", show=False),
        Binding("y", "copy_message", "Copy", show=False),
        Binding("enter", "inspect_tool", "Inspect", show=False),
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
    ToolActivityBox .activity-inspect-btn {
        height: 1;
        min-height: 1;
        min-width: 7;
        padding: 0 1;
        margin-left: 1;
        border: none;
        background: #17253d;
        color: #7dd3fc;
    }
    ToolActivityBox .activity-inspect-btn:hover {
        background: #1d3557;
        color: #e0f2fe;
    }
    """

    def __init__(
        self,
        *,
        phase: Literal["generating", "approval", "running", "done"] = "generating",
        tool_name: str = "",
        tool_arguments: dict[str, Any] | None = None,
        tick_interval: float = 0.12,
        **kwargs: Any,
    ) -> None:
        self._phase: Literal["generating", "approval", "running", "done"] = phase
        self._tool_names: list[str] = []
        if tool_name:
            self._tool_names.append(sanitize_terminal_text(tool_name))
        self._tool_arguments: dict[str, Any] = dict(tool_arguments or {})
        self._tool_calls_meta: list[dict[str, Any]] = []
        if tool_name:
            self._tool_calls_meta.append({"name": sanitize_terminal_text(tool_name), "arguments": dict(tool_arguments or {})})
        self._raw_arg_buffer: str = ""
        self._arg_chars: int = 0
        self._started_at: float = time.monotonic()
        self._tick_interval: float = max(0.05, tick_interval)
        self._frame_idx: int = 0
        self._timer: Any | None = None
        self._final_message: str = ""
        self._body_widget: Static | None = None
        self._inspect_btn: Button | None = None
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
        self._inspect_btn = CompactActionButton(
            "Inspect",
            classes="activity-inspect-btn",
            tooltip="Inspect launched tool arguments and details",
        )
        self._copy_btn = CompactActionButton(
            "Copy Activity",
            classes="activity-copy-btn",
            tooltip="Copy tool activity status to clipboard",
        )
        yield self._body_widget
        yield self._inspect_btn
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

    def action_inspect_tool(self) -> None:
        args = dict(self._tool_arguments)
        if not args and self._raw_arg_buffer:
            args = {"raw_arguments_stream": self._raw_arg_buffer}
        elif self._tool_calls_meta and len(self._tool_calls_meta) > 1:
            args = {"calls": self._tool_calls_meta}
        name = ", ".join(self._tool_names) if self._tool_names else "tool"
        self.post_message(
            self.InspectRequested(
                self,
                tool_name=name,
                arguments=args,
                outcome=None,
                status=self._phase,
            )
        )

    def on_click(self, event: events.Click) -> None:
        if event.widget is self._copy_btn:
            return
        event.stop()
        self.action_inspect_tool()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button is self._inspect_btn or event.button.has_class("activity-inspect-btn"):
            event.stop()
            self.action_inspect_tool()
        elif event.button is self._copy_btn or event.button.has_class("activity-copy-btn"):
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
            if len(self._raw_arg_buffer) < 4096:
                self._raw_arg_buffer += sanitize_terminal_text(arg_delta)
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


class ToolExecutionBox(SystemNoticeBox):
    """Clickable, inspectable tool execution notice rendered in chat (extends SystemNoticeBox)."""

    class InspectRequested(TextualMessage):
        """Posted when the user presses/clicks a launched tool execution notice to inspect it."""

        def __init__(
            self,
            box: ToolExecutionBox,
            *,
            tool_name: str,
            arguments: dict[str, Any] | None = None,
            outcome: dict[str, Any] | None = None,
            status: str = "completed",
        ) -> None:
            self.box = box
            self.tool_name = tool_name
            self.arguments = dict(arguments or {})
            self.outcome = dict(outcome) if outcome is not None else None
            self.status = status
            super().__init__()

        @property
        def control(self) -> ToolExecutionBox:
            return self.box

    BINDINGS = [
        Binding("ctrl+c,super+c,ctrl+insert", "copy_message", "Copy", show=False),
        Binding("y", "copy_message", "Copy", show=False),
        Binding("enter", "inspect_tool", "Inspect", show=False),
    ]

    DEFAULT_CSS = """
    ToolExecutionBox .tool-inspect-btn {
        height: 1;
        min-height: 1;
        min-width: 7;
        padding: 0 1;
        margin-left: 1;
        border: none;
        background: #17253d;
        color: #7dd3fc;
    }
    ToolExecutionBox .tool-inspect-btn:hover {
        background: #1d3557;
        color: #e0f2fe;
    }
    """

    def __init__(
        self,
        message: str,
        *,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        outcome: dict[str, Any] | None = None,
        status: str = "completed",
        level: NoticeLevel = "tool",
        text_direction: TextDirection = "auto",
        rtl_shaping: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            message,
            level=level,
            text_direction=text_direction,
            rtl_shaping=rtl_shaping,
            **kwargs,
        )
        self.tool_name = sanitize_terminal_text(tool_name)
        self.tool_arguments: dict[str, Any] = dict(arguments or {})
        self.tool_outcome: dict[str, Any] | None = dict(outcome) if outcome is not None else None
        self.tool_status = sanitize_terminal_text(status)
        self._inspect_btn: Button | None = None

    def compose(self) -> ComposeResult:
        display_text = format_bidi_text(
            self.notice_text, direction=self._text_direction, shape_rtl=self._rtl_shaping
        )
        body_classes = (
            "notice-body rtl-body"
            if detect_text_direction(self.notice_text, self._text_direction) == "rtl"
            else "notice-body"
        )
        self._body_widget = Static(display_text, markup=False, classes=body_classes)
        self._inspect_btn = CompactActionButton(
            "Inspect",
            classes="tool-inspect-btn",
            tooltip="Inspect tool arguments and full output",
        )
        self._copy_btn = CompactActionButton(
            "Copy Notice",
            classes="notice-copy-btn",
            tooltip="Copy this notice to clipboard",
        )
        yield self._body_widget
        yield self._inspect_btn
        yield self._copy_btn

    def action_inspect_tool(self) -> None:
        self.post_message(
            self.InspectRequested(
                self,
                tool_name=self.tool_name,
                arguments=self.tool_arguments,
                outcome=self.tool_outcome,
                status=self.tool_status,
            )
        )

    def on_click(self, event: events.Click) -> None:
        if event.widget is self._copy_btn:
            return
        event.stop()
        self.action_inspect_tool()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button is self._inspect_btn or event.button.has_class("tool-inspect-btn"):
            event.stop()
            self.action_inspect_tool()
            return
        super().on_button_pressed(event)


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

    def _watch_selection(self, selection: Any) -> None:
        try:
            super()._watch_selection(selection)
        except Exception:
            pass

    def action_copy(self) -> None:
        if self.password:
            return
        selected = self.selected_text
        if not selected:
            raise SkipAction()
        try:
            self.app.copy_to_clipboard(selected)
        except Exception:
            pass
        write_system_clipboard(selected)

    def action_cut(self) -> None:
        selected = self.selected_text
        if selected and not self.password:
            try:
                self.app.copy_to_clipboard(selected)
            except Exception:
                pass
            write_system_clipboard(selected)
        self.delete_selection()

    def _insert_or_replace_selection(self, clean: str) -> None:
        selection = self.selection
        if selection.is_empty:
            self.insert_text_at_cursor(clean)
        else:
            lo = min(selection.start, selection.end)
            hi = max(selection.start, selection.end)
            self.replace(clean, lo, hi)

    def action_paste(self) -> None:
        raw = read_system_clipboard()
        if not raw:
            try:
                raw = self.app.clipboard
            except Exception:
                raw = ""
        clean = _normalize_single_line_paste(raw)
        if not clean:
            return
        self._insert_or_replace_selection(clean)

    def _on_paste(self, event: events.Paste) -> None:
        event.stop()
        event.prevent_default()
        clean = _normalize_single_line_paste(event.text)
        if not clean:
            return
        self._insert_or_replace_selection(clean)

    def get_component_styles(self, *names: str) -> Any:
        try:
            return super().get_component_styles(*names)
        except KeyError:
            return super().get_component_styles()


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

    def get_component_styles(self, *names: str) -> Any:
        try:
            return super().get_component_styles(*names)
        except KeyError:
            return super().get_component_styles()

    def render_lines(self, crop: Any) -> list[Any]:
        if not self.is_mounted or "text-area--gutter" not in getattr(self, "_component_styles", {}):
            return []
        try:
            return super().render_lines(crop)
        except KeyError:
            return []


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
    def detected_direction(self) -> Literal["rtl", "ltr"]:
        """Return detected paragraph direction ('rtl' or 'ltr') for current composer content."""
        return detect_text_direction(self.text, "auto")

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
        explicit_lines = max(1, self.text.count("\n") + 1)
        wrapped_lines = explicit_lines
        if self.is_mounted:
            wrapped_doc = getattr(self, "wrapped_document", None)
            wrapped_h = getattr(wrapped_doc, "height", None)
            if isinstance(wrapped_h, int) and wrapped_h > wrapped_lines:
                wrapped_lines = wrapped_h
        target_height = min(self.MAX_HEIGHT, max(self.MIN_HEIGHT, wrapped_lines + 2))
        self.styles.height = target_height

    def on_mount(self) -> None:
        self._sync_composer_height()

    def _on_text_area_changed(self, event: TextArea.Changed) -> None:
        self._sync_composer_height()

    def _has_pending_attachments(self) -> bool:
        try:
            return bool(getattr(self.app, "_pending_attachments", None))
        except Exception:
            return False

    async def _on_key(self, event: events.Key) -> None:
        if self.read_only:
            return
        key = event.key
        if key == "enter":
            event.stop()
            event.prevent_default()
            if self.text.strip() or self._has_pending_attachments():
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
class AttachmentChip(Horizontal):
    """Compact pending-attachment indicator displayed above the composer with a remove button."""

    class Removed(TextualMessage):
        """Posted when the user clicks remove on an attachment chip."""

        def __init__(self, chip: AttachmentChip, attachment_id: str) -> None:
            self.chip = chip
            self.attachment_id = attachment_id
            super().__init__()

        @property
        def control(self) -> AttachmentChip:
            return self.chip

    DEFAULT_CSS = """
    AttachmentChip {
        height: 1;
        width: auto;
        margin-right: 1;
        padding: 0 1;
        background: #162235;
        color: #bae6fd;
    }
    AttachmentChip .att-chip-label {
        height: 1;
        width: auto;
        color: #bae6fd;
        padding-right: 1;
    }
    AttachmentChip .att-chip-remove {
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 3;
        padding: 0 1;
        margin: 0;
        border: none;
        border-top: none;
        border-bottom: none;
        background: #2b1a24;
        color: #fda4af;
    }
    AttachmentChip .att-chip-remove:hover {
        background: #991b1b;
        color: #fff1f2;
    }
    """

    def __init__(self, attachment_id: str, label: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.attachment_id = attachment_id
        self._label = sanitize_terminal_text(label)
        self._remove_btn: CompactActionButton | None = None

    def compose(self) -> ComposeResult:
        yield Static(self._label, markup=False, classes="att-chip-label")
        self._remove_btn = CompactActionButton(
            "×",
            classes="att-chip-remove",
            tooltip="Remove this attachment before sending",
        )
        yield self._remove_btn

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button is self._remove_btn or event.button.has_class("att-chip-remove"):
            event.stop()
            self.post_message(self.Removed(self, self.attachment_id))


class SubagentActivityBox(SystemNoticeBox):
    """Compact activity card summarizing an ephemeral sub-agent delegation & memory teardown."""

    def __init__(
        self,
        *,
        subagent_id: str,
        mode: str,
        depth: int,
        status: str,
        rounds_used: int,
        tokens_used: int,
        summary_preview: str = "",
        memory_released: bool = True,
    ) -> None:
        teardown = "RAM unloaded" if memory_released else "active"
        header = (
            f"[subagent:{subagent_id}] mode={mode} depth={depth} "
            f"status={status} rounds={rounds_used} tokens={tokens_used} ({teardown})"
        )
        body = f"{header}\n{summary_preview[:300]}" if summary_preview else header
        level = "success" if status == "completed" else ("error" if status == "error" else "info")
        super().__init__(body, level=level)


class TeamAgentActivityBox(Vertical):
    """Live-updating activity card in the chat stream for a spawned Boss/Manager worker agent."""

    can_focus = True

    BINDINGS = [
        Binding("ctrl+c,super+c,ctrl+insert", "copy_message", "Copy", show=False),
        Binding("y", "copy_message", "Copy", show=False),
    ]

    class StopRequested(TextualMessage):
        """Posted when the user clicks Stop directly on a live team agent activity card."""

        def __init__(self, box: TeamAgentActivityBox, agent_id: str) -> None:
            super().__init__()
            self.box = box
            self.agent_id = agent_id

    DEFAULT_CSS = """
    TeamAgentActivityBox {
        height: auto;
        padding: 0 1 0 2;
        margin: 0 2 1 0;
        color: #e2e8f0;
        background: #0b1629;
        border: round #0284c7;
    }
    TeamAgentActivityBox.team-completed {
        color: #dcfce7;
        background: #0a1f16;
        border: solid #16a34a;
    }
    TeamAgentActivityBox.team-stopped {
        color: #fef3c7;
        background: #231b0b;
        border: solid #d97706;
    }
    TeamAgentActivityBox.team-error {
        color: #fee2e2;
        background: #261016;
        border: solid #dc2626;
    }
    TeamAgentActivityBox.team-idle {
        color: #cbd5e1;
        background: #111827;
        border: round #475569;
    }
    TeamAgentActivityBox .team-card-header {
        height: auto;
        width: 100%;
        align-vertical: middle;
    }
    TeamAgentActivityBox .team-card-title {
        width: 1fr;
        height: auto;
        text-style: bold;
        background: transparent;
    }
    TeamAgentActivityBox .team-card-actions {
        width: auto;
        height: 1;
        align-vertical: middle;
    }
    TeamAgentActivityBox .team-card-body {
        width: 100%;
        height: auto;
        color: #cbd5e1;
        background: transparent;
        margin-top: 0;
    }
    TeamAgentActivityBox .team-card-btn {
        height: 1;
        min-height: 1;
        max-height: 1;
        width: auto;
        min-width: 8;
        padding: 0 1;
        margin-left: 1;
        border: none;
        background: #1e293b;
        color: #cbd5e1;
    }
    TeamAgentActivityBox .team-card-btn:hover {
        background: #334155;
        color: #f8fafc;
    }
    TeamAgentActivityBox .team-card-stop-btn {
        background: #7f1d1d;
        color: #fee2e2;
    }
    TeamAgentActivityBox .team-card-stop-btn:hover {
        background: #991b1b;
        color: #ffffff;
    }
    TeamAgentActivityBox .team-card-btn.copied {
        background: #166534;
        color: #dcfce7;
    }
    """

    def __init__(
        self,
        record: dict[str, Any],
        *,
        text_direction: TextDirection = "auto",
        rtl_shaping: bool = True,
        tick_interval: float = 0.2,
        **kwargs: Any,
    ) -> None:
        self._record: dict[str, Any] = dict(record)
        self.agent_id: str = str(record.get("agent_id") or "")
        self._text_direction: TextDirection = text_direction
        self._rtl_shaping: bool = bool(rtl_shaping)
        self._expanded: bool = False
        self._frame_idx: int = 0
        self._tick_interval: float = max(0.08, tick_interval)
        self._timer: Any | None = None
        self._title_widget: Static | None = None
        self._body_widget: Static | None = None
        self._toggle_btn: Button | None = None
        self._stop_btn: Button | None = None
        self._copy_btn: Button | None = None
        super().__init__(**kwargs)
        self._sync_status_classes()

    @property
    def agent_status(self) -> str:
        return str(self._record.get("status") or "idle")

    @property
    def expanded(self) -> bool:
        return self._expanded

    def _status_icon(self) -> str:
        st = self.agent_status
        if st == "running":
            return SPINNER_FRAMES[self._frame_idx % len(SPINNER_FRAMES)]
        if st == "completed":
            return "✓"
        if st == "stopped":
            return "■"
        if st == "error":
            return "✗"
        return "•"

    def _format_header(self) -> str:
        rec = self._record
        icon = self._status_icon()
        name = sanitize_terminal_text(str(rec.get("name") or self.agent_id))
        role = sanitize_terminal_text(str(rec.get("role") or "Worker"))
        mode = sanitize_terminal_text(str(rec.get("mode") or "agent"))
        status = sanitize_terminal_text(str(rec.get("status") or "idle")).upper()
        rounds = int(rec.get("rounds_used") or 0)
        tools = int(rec.get("tool_calls_count") or 0)
        tokens = int(rec.get("tokens_used") or 0)
        return (
            f"{icon} [TEAM AGENT: {name} ({self.agent_id})] {status} "
            f"· mode={mode} · role={role} · rounds={rounds} · tools={tools} · tokens={tokens}"
        )

    def _format_body(self, *, full: bool = False) -> str:
        rec = self._record
        lines: list[str] = []
        task_txt = sanitize_terminal_text(str(rec.get("task") or "")).strip()
        cur_act = sanitize_terminal_text(str(rec.get("current_action") or "")).strip()
        status = str(rec.get("status") or "idle")

        if task_txt:
            t_disp = task_txt if full else (task_txt[:160] + ("..." if len(task_txt) > 160 else ""))
            lines.append(f"Task: {t_disp}")
        if cur_act:
            lines.append(f"Now:  {cur_act}")

        touched = list(rec.get("touched_files") or [])
        if touched:
            if full or len(touched) <= 6:
                lines.append(f"Files ({len(touched)}): {', '.join(sanitize_terminal_text(str(p)) for p in touched)}")
            else:
                preview = ", ".join(sanitize_terminal_text(str(p)) for p in touched[:6])
                lines.append(f"Files ({len(touched)}): {preview} (+{len(touched) - 6} more)")

        conflicts = list(rec.get("conflict_warnings") or [])
        if conflicts:
            lines.append(f"Conflicts: {' | '.join(sanitize_terminal_text(str(c)) for c in conflicts)}")

        events = list(rec.get("activity_log") or [])
        if events:
            shown = events if full else events[-6:]
            omitted = len(events) - len(shown)
            header_lbl = "Activity Log:" if full else f"Recent Activity ({len(events)} event(s)):"
            lines.append(header_lbl)
            if omitted > 0:
                lines.append(f"  ... ({omitted} earlier event(s); click 'Show Details' to expand)")
            kind_icons = {
                "spawned": "+",
                "start": "▶",
                "round": "◆",
                "thinking": "…",
                "tool_start": "→",
                "tool_done": "✓",
                "tool_error": "✗",
                "output": "✎",
                "directive": "!",
                "finish": "★",
                "stopped": "■",
                "error": "✗",
            }
            for ev in shown:
                ts = sanitize_terminal_text(str(ev.get("ts") or ""))
                kind = str(ev.get("kind") or "")
                mark = kind_icons.get(kind, "·")
                msg = sanitize_terminal_text(str(ev.get("message") or ""))
                lines.append(f"  [{ts}] {mark} {msg}")
                if full and ev.get("detail"):
                    lines.append(f"      {sanitize_terminal_text(str(ev.get('detail')))}")

        err_txt = sanitize_terminal_text(str(rec.get("error") or "")).strip()
        summary_txt = sanitize_terminal_text(str(rec.get("summary") or "")).strip()
        if err_txt and status == "error":
            lines.append(f"Error: {err_txt}")
        if summary_txt:
            formatted_summary = format_bidi_text(
                summary_txt, direction=self._text_direction, shape_rtl=self._rtl_shaping
            )
            if full or len(formatted_summary) <= 420:
                lines.append(f"Output:\n{formatted_summary}")
            else:
                lines.append(
                    f"Output:\n{formatted_summary[:420]}...\n  (Click 'Show Details' for full output)"
                )

        trace_path = sanitize_terminal_text(str(rec.get("trace_path") or "")).strip()
        if full and trace_path:
            lines.append(f"Trace file: {trace_path}")

        return "\n".join(lines)

    @property
    def copyable_text(self) -> str:
        return f"{self._format_header()}\n{self._format_body(full=True)}"

    def _sync_status_classes(self) -> None:
        self.remove_class("team-running", "team-completed", "team-stopped", "team-error", "team-idle")
        st = self.agent_status
        if st in {"running", "completed", "stopped", "error", "idle"}:
            self.add_class(f"team-{st}")
        else:
            self.add_class("team-idle")

    def _sync_timer(self) -> None:
        if self.agent_status == "running" and self.is_mounted:
            if self._timer is None:
                try:
                    self._timer = self.set_interval(self._tick_interval, self._tick_spinner)
                except Exception:
                    self._timer = None
        else:
            if self._timer is not None:
                try:
                    self._timer.stop()
                except Exception:
                    pass
                self._timer = None

    def _tick_spinner(self) -> None:
        if self.agent_status != "running" or not self.is_mounted:
            self._sync_timer()
            return
        self._frame_idx = (self._frame_idx + 1) % len(SPINNER_FRAMES)
        if self._title_widget is not None and self._title_widget.is_mounted:
            self._title_widget.update(self._format_header())

    def compose(self) -> ComposeResult:
        with Horizontal(classes="team-card-header"):
            self._title_widget = Static(self._format_header(), markup=False, classes="team-card-title")
            yield self._title_widget
            with Horizontal(classes="team-card-actions"):
                self._toggle_btn = CompactActionButton(
                    "Show Details",
                    classes="team-card-btn team-card-toggle-btn",
                    tooltip="Expand or collapse full activity log and output",
                )
                self._stop_btn = CompactActionButton(
                    "Stop Agent",
                    classes="team-card-btn team-card-stop-btn",
                    tooltip="Stop this running team agent",
                )
                self._stop_btn.display = self.agent_status == "running"
                self._copy_btn = CompactActionButton(
                    "Copy Log",
                    classes="team-card-btn team-card-copy-btn",
                    tooltip="Copy full team agent activity log and output",
                )
                yield self._toggle_btn
                yield self._stop_btn
                yield self._copy_btn
        self._body_widget = Static(
            self._format_body(full=self._expanded),
            markup=False,
            classes="team-card-body",
        )
        yield self._body_widget

    def on_mount(self) -> None:
        self.update_from_record(self._record)

    def on_unmount(self) -> None:
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:
                pass
            self._timer = None

    def update_from_record(self, record: dict[str, Any]) -> None:
        """Update this live card in place when the worker agent advances or completes."""
        self._record = dict(record)
        self._sync_status_classes()
        self._sync_timer()
        if self._title_widget is not None and self._title_widget.is_mounted:
            self._title_widget.update(self._format_header())
        if self._body_widget is not None and self._body_widget.is_mounted:
            self._body_widget.update(self._format_body(full=self._expanded))
        if self._stop_btn is not None and self._stop_btn.is_mounted:
            self._stop_btn.display = self.agent_status == "running"

    def toggle_details(self) -> None:
        self._expanded = not self._expanded
        if self._toggle_btn is not None and self._toggle_btn.is_mounted:
            self._toggle_btn.label = "Hide Details" if self._expanded else "Show Details"
        if self._body_widget is not None and self._body_widget.is_mounted:
            self._body_widget.update(self._format_body(full=self._expanded))

    def _flash_copied(self) -> None:
        if self._copy_btn is None or not self._copy_btn.is_mounted:
            return
        self._copy_btn.label = "Copied ✓"
        self._copy_btn.add_class("copied")

        def _restore() -> None:
            if self._copy_btn is not None and self._copy_btn.is_mounted:
                self._copy_btn.label = "Copy Log"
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
        if event.button is self._toggle_btn or event.button.has_class("team-card-toggle-btn"):
            event.stop()
            self.toggle_details()
        elif event.button is self._stop_btn or event.button.has_class("team-card-stop-btn"):
            event.stop()
            self.post_message(self.StopRequested(self, self.agent_id))
        elif event.button is self._copy_btn or event.button.has_class("team-card-copy-btn"):
            event.stop()
            self.action_copy_message()
