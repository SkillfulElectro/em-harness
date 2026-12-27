"""Verification tests for EM Harness v0.4.5 TUI UX fixes.

Covers:
1. SettingsModal multi-input row layout (no overlapping or clipped inputs).
2. Human-readable parsed ToolInspectionModal with optional Raw JSON toggle.
3. Responsive ChatScroll auto-following that survives widget removal/reflow.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, Checkbox, Input, Static

from em_harness import __version__
from em_harness.config import HarnessSettings
from em_harness.security.secrets import SecretVault
from em_harness.tui.approval_format import (
    format_tool_inspection_arguments_markdown,
    format_tool_inspection_outcome_markdown,
)
from em_harness.tui.modals import SettingsModal, ToolInspectionModal
from em_harness.tui.widgets import AssistantResponseBox, ChatScroll


def test_release_version_is_0_4_5() -> None:
    assert __version__ == "0.4.5"
    pyproject_text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert 'version = "0.4.5"' in pyproject_text


@pytest.mark.asyncio
@pytest.mark.parametrize("term_size", [(100, 32), (80, 24)])
async def test_settings_modal_multi_input_rows_do_not_overlap_and_accept_typing(
    tmp_path: Path, term_size: tuple[int, int]
) -> None:
    class _HostApp(App[None]):
        pass

    app = _HostApp()
    async with app.run_test(size=term_size) as pilot:
        modal = SettingsModal(HarnessSettings(), tmp_path)
        app.push_screen(modal)
        await pilot.pause()
        await pilot.pause()

        scroll = modal.query_one("#settings-scroll")
        scroll_right = scroll.content_region.right

        # Verify all multi-input rows have full height and all inputs are non-overlapping & in-bounds
        target_ids = [
            "set-tool-timeout",
            "set-tool-mem",
            "set-api-delay-min",
            "set-api-delay-max",
            "set-thermal-pause-temp",
            "set-thermal-resume-temp",
            "set-thermal-poll-interval",
        ]
        inputs = [modal.query_one(f"#{wid}", Input) for wid in target_ids]
        for inp in inputs:
            assert inp.region.height >= 3, f"{inp.id} height collapsed: {inp.region}"
            assert inp.region.width >= 10, f"{inp.id} width too narrow: {inp.region}"
            assert inp.region.right <= scroll_right + 1, (
                f"{inp.id} clipped past right edge ({inp.region.right} > {scroll_right})"
            )

        # Zero pairwise overlaps among ALL inputs inside SettingsModal
        all_inputs = list(modal.query("#settings-scroll Input"))
        for idx, left in enumerate(all_inputs):
            for right in all_inputs[idx + 1 :]:
                assert not left.region.overlaps(right.region), (
                    f"Overlapping inputs: {left.id} {left.region} vs {right.id} {right.region}"
                )

        # Verify thermal guard checkbox fits inside scroll width
        thermal_cb = modal.query_one("#set-thermal-guard-enabled", Checkbox)
        assert thermal_cb.region.right <= scroll_right + 1

        # Verify user can focus and type into previously unreachable inputs
        for wid, new_val in (
            ("set-tool-mem", "2048"),
            ("set-api-delay-max", "4.5"),
            ("set-thermal-resume-temp", "68"),
            ("set-thermal-poll-interval", "3.0"),
        ):
            field = modal.query_one(f"#{wid}", Input)
            field.value = ""
            field.focus()
            await pilot.pause()
            await pilot.press(*list(new_val))
            await pilot.pause()
            assert field.value == new_val


def test_tool_inspection_formatters_render_human_readable_markdown(tmp_path: Path) -> None:
    vault = SecretVault(fallback_path=tmp_path / "secrets.json", use_keyring=False)
    vault.set_secret("API_TOKEN", "super-secret-xyz")

    args_md = format_tool_inspection_arguments_markdown(
        "shell",
        {"command": "echo super-secret-xyz && ls -la", "cwd": "/tmp/demo"},
        vault=vault,
    )
    assert "### Run Shell Command" in args_md
    assert "```bash" in args_md
    assert "super-secret-xyz" not in args_md
    assert not args_md.lstrip().startswith("{")

    nested_json = json.dumps({"branch": "main", "dirty": False, "files": ["a.py", "b.py"]})
    out_md = format_tool_inspection_outcome_markdown(
        "shell",
        {
            "ok": True,
            "exit_code": 0,
            "stdout": "hello world\nline 2",
            "stderr": "",
            "result": nested_json,
        },
        vault=vault,
    )
    assert "✓ Succeeded" in out_md
    assert "Exit code" in out_md
    assert "### Standard Output" in out_md
    assert "hello world" in out_md
    assert "Branch" in out_md
    assert not out_md.lstrip().startswith("{")


@pytest.mark.asyncio
async def test_tool_inspection_modal_defaults_to_readable_and_toggles_raw_json() -> None:
    class _HostApp(App[None]):
        pass

    app = _HostApp()
    async with app.run_test(size=(100, 32)) as pilot:
        modal = ToolInspectionModal(
            tool_name="read_file",
            arguments={"path": "src/demo.py", "head": 20},
            outcome={"ok": True, "path": "src/demo.py", "content": "def greet():\n    return 'hi'\n"},
            status="completed",
        )
        app.push_screen(modal)
        await pilot.pause()
        await pilot.pause()

        assert modal.showing_raw_json is False
        args_view = modal.query_one("#ti-args-view")
        out_view = modal.query_one("#ti-output-view")
        assert "src/demo.py" in args_view.text
        assert not args_view.text.lstrip().startswith("{")
        assert "✓ Succeeded" in out_view.text
        assert "```python" in out_view.text

        # Toggle to raw JSON
        toggle_btn = modal.query_one("#btn-ti-toggle-raw", Button)
        toggle_btn.press()
        await pilot.pause()
        assert modal.showing_raw_json is True
        assert args_view.text.lstrip().startswith("{")
        assert out_view.text.lstrip().startswith("{")
        assert "Readable" in str(toggle_btn.label)

        # Toggle back to readable view
        toggle_btn.press()
        await pilot.pause()
        assert modal.showing_raw_json is False
        assert not args_view.text.lstrip().startswith("{")
        assert "Raw JSON" in str(toggle_btn.label)


@pytest.mark.asyncio
async def test_chat_scroll_stays_pinned_through_streaming_and_widget_removal() -> None:
    class _ScrollApp(App[None]):
        def compose(self) -> ComposeResult:
            yield ChatScroll(id="chat-scroll")

    app = _ScrollApp()
    async with app.run_test(size=(80, 20)) as pilot:
        chat = app.query_one("#chat-scroll", ChatScroll)
        # Fill beyond viewport height
        for idx in range(25):
            chat.mount(Static(f"Message line {idx}\nExtra line {idx}", id=f"msg-{idx}"))
        chat.schedule_follow_scroll()
        await pilot.pause()
        await pilot.pause()

        assert chat.auto_follow is True
        assert chat.max_scroll_y > 0
        assert chat.scroll_y >= chat.max_scroll_y - 1.5

        # Removing a widget shrinks max_scroll_y; auto_follow must stay True!
        ephemeral = Static("Temporary tool activity\nLine 2\nLine 3", id="ephemeral-tool")
        chat.mount(ephemeral)
        await pilot.pause()
        await ephemeral.remove()
        await pilot.pause()
        assert chat.auto_follow is True

        # Streaming into an AssistantResponseBox keeps viewport at the bottom
        box = AssistantResponseBox("", streaming=True)
        chat.mount(box)
        await pilot.pause()
        for idx in range(15):
            box.append_chunk(f"- Streamed bullet {idx}\n")
            chat.schedule_follow_scroll()
        await pilot.pause()
        await pilot.pause()
        assert chat.auto_follow is True
        assert chat.scroll_y >= chat.max_scroll_y - 1.5

        # User scrolling up disengages auto_follow and new content does not yank back
        chat.user_scroll_page_up()
        await pilot.pause()
        assert chat.auto_follow is False
        saved_y = chat.scroll_y
        chat.mount(Static("New message while user reads history\nLine 2"))
        chat.schedule_follow_scroll()
        await pilot.pause()
        assert chat.auto_follow is False
        assert chat.scroll_y <= saved_y + 0.5
