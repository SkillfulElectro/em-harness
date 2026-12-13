"""Verification tests for EM Harness v0.3.7:
  1. WorkspacePickerModal buttons render visible text (content_region.height >= 1, border: none).
  2. WorkspacePickerModal directory suggestions never crash on invalid/tilde/NUL/rapid inputs.
  3. Code block copy buttons are placed at the top-right of each code block only (never at the end of the message).
  4. Per-chat session memory persists & restores mode, host/virtual workspace, model, approval, thinking, and streaming.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from textual.widgets import Button, Input, ListView

from em_harness import __version__
from em_harness.history.store import ChatHistoryStore
from em_harness.llm.base import Message
from em_harness.tui.app import EMHarnessApp
from em_harness.tui.modals import (
    ChatHistoryModal,
    WorkspacePickerModal,
    list_directory_suggestions,
)
from em_harness.tui.widgets import split_markdown_code_segments


def test_version_is_0_3_7() -> None:
    assert __version__ == "0.3.7"
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    assert 'version = "0.3.7"' in pyproject.read_text(encoding="utf-8")


def test_list_directory_suggestions_handles_edge_inputs_without_crashing(tmp_path: Path) -> None:
    sub = tmp_path / "alpha_dir"
    sub.mkdir()
    # Invalid ~user path previously raised RuntimeError on POSIX (and resolves under Users on Windows)
    base_dir, entries = list_directory_suggestions("~nonexistent_user_em_harness_xyz", tmp_path)
    assert isinstance(base_dir, Path) and base_dir.is_dir()
    assert isinstance(entries, list)

    # NUL byte input must not raise ValueError
    base_dir2, entries2 = list_directory_suggestions("/tmp/bad\x00path", tmp_path)
    assert base_dir2 == tmp_path.resolve()
    assert isinstance(entries2, list)

    # Prefix matching finds matching directory
    base_dir3, entries3 = list_directory_suggestions(str(tmp_path / "alp"), tmp_path)
    assert base_dir3 == tmp_path.resolve()
    assert any("alpha_dir" in lbl for lbl, _ in entries3)


def test_split_markdown_code_segments_preserves_order_and_streaming() -> None:
    md = "Intro text.\n```python\nprint(1)\n```\nMiddle.\n```bash\necho ok\n```\nOutro."
    segs = split_markdown_code_segments(md)
    assert [s["kind"] for s in segs] == ["markdown", "code", "markdown", "code", "markdown"]
    assert segs[1]["language"] == "python"
    assert segs[1]["code"] == "print(1)"
    assert segs[3]["language"] == "bash"
    assert segs[3]["code"] == "echo ok"

    # Unclosed streaming fence still produces a code segment
    streamed = "Working:\n```python\nx = 10"
    segs_s = split_markdown_code_segments(streamed)
    assert [s["kind"] for s in segs_s] == ["markdown", "code"]
    assert segs_s[1]["code"] == "x = 10"


@pytest.mark.asyncio
async def test_ws_modal_buttons_have_visible_text_and_suggestions_never_crash(tmp_path: Path) -> None:
    ws = tmp_path / "ws_main"
    ws.mkdir()
    child_dir = ws / "subdir_alpha"
    child_dir.mkdir()
    app = EMHarnessApp(workspace=ws, harness_home=tmp_path / ".em-harness")
    async with app.run_test(size=(120, 42)) as pilot:
        await pilot.pause()
        modal = WorkspacePickerModal(ws)
        app.push_screen(modal)
        await pilot.pause()

        buttons = list(modal.query(Button))
        assert len(buttons) >= 10
        for btn in buttons:
            assert str(btn.label).strip() != ""
            assert btn.content_region.height >= 1, (
                f"Button {btn.id!r} ({btn.label!r}) has clipped height: {btn.content_region}"
            )

        inp = modal.query_one("#ws-path-input", Input)
        lv = modal.query_one("#ws-dir-list", ListView)

        # Edge-case tilde & NUL inputs must never crash
        inp.value = "~nonexistent_user_em_harness_xyz"
        await pilot.pause()
        inp.value = str(ws) + "\x00bad"
        await pilot.pause()

        # Rapid path typing & selecting a suggestion works cleanly
        inp.value = str(ws) + "/sub"
        await pilot.pause()
        assert lv.has_class("has-suggestions")
        assert len(lv.children) >= 1
        lv.index = 0
        lv.action_select_cursor()
        await pilot.pause()
        assert Path(inp.value).resolve() == child_dir.resolve()
        assert not lv.has_class("has-suggestions")


@pytest.mark.asyncio
async def test_code_copy_buttons_positioned_top_right_of_each_code_block_only(tmp_path: Path) -> None:
    ws = tmp_path / "ws_code"
    ws.mkdir()
    app = EMHarnessApp(workspace=ws, harness_home=tmp_path / ".em-harness")
    async with app.run_test(size=(120, 42)) as pilot:
        await pilot.pause()
        a_box = app._append_assistant_box(
            "Here is Python:\n```python\nprint('one')\n```\nAnd Bash:\n```bash\necho two\n```\nClosing explanation.",
            streaming=False,
        )
        await pilot.pause()

        # No bottom .msg-code-bar at the end of the message
        assert len(list(a_box.query(".msg-code-bar"))) == 0

        code_blocks = list(a_box.query(".msg-code-block"))
        assert len(code_blocks) == 2

        for blk in code_blocks:
            header = blk.query_one(".msg-code-header")
            lang_w = header.query_one(".msg-code-lang")
            copy_btn = header.query_one(".msg-code-copy-btn", Button)
            code_body = blk.query_one(".msg-code-content")

            # Copy button is in the header, to the right of the language label and above the code content
            assert copy_btn.content_region.height >= 1
            assert copy_btn.region.x >= lang_w.region.x
            assert copy_btn.region.y == header.region.y
            assert header.region.y < code_body.region.y

        # Streaming into a code block updates copy payload in-place
        s_box = app._append_assistant_box("", streaming=True)
        await pilot.pause()
        s_box.append_chunk("Example:\n```python\nval = 1")
        s_box.mark_complete(final_text="Example:\n```python\nval = 123\n```")
        await pilot.pause()
        s_btns = list(s_box.query(".msg-code-copy-btn"))
        assert len(s_btns) == 1
        assert s_box.code_blocks == ["val = 123"]


@pytest.mark.asyncio
async def test_per_chat_session_memory_restores_mode_workspace_and_settings(tmp_path: Path) -> None:
    home = tmp_path / ".em-harness"
    ws_a = tmp_path / "project_alpha"
    ws_b = tmp_path / "project_beta"
    ws_a.mkdir()
    ws_b.mkdir()

    store = ChatHistoryStore(home)
    sess_x = store.create_session(
        mode="agent",
        title="Alpha Agent Chat",
        workspace_backend="host",
        workspace_path=str(ws_a),
        provider="openai",
        model="gpt-4.1",
        approval_policy="auto_approve",
        thinking_enabled=False,
        reasoning_effort="high",
        streaming=False,
    )
    store.append_message(sess_x.session_id, Message(role="user", content="Work on alpha"), mode="agent")

    sess_y = store.create_session(
        mode="base",
        title="Beta Base Chat",
        workspace_backend="host",
        workspace_path=str(ws_b),
        provider="openai",
        model="gpt-4o",
        approval_policy="always_review",
        thinking_enabled=True,
        reasoning_effort="low",
        streaming=True,
    )
    store.append_message(sess_y.session_id, Message(role="user", content="Discuss beta"), mode="base")

    app = EMHarnessApp(workspace=ws_b, harness_home=home)
    async with app.run_test(size=(120, 42)) as pilot:
        await pilot.pause()

        # Load Chat X -> restores agent mode, ws_a, gpt-4.1, auto_approve, thinking=False, effort=high, stream=False
        app._load_chat_session(sess_x.session_id)
        await pilot.pause()
        assert app.mode_manager.active_mode.metadata.name == "agent"
        assert app.workspace.resolve() == ws_a.resolve()
        assert app.mode_manager.workspace.resolve() == ws_a.resolve()
        assert app.settings.llm.model == "gpt-4.1"
        assert app.settings.approval_policy == "auto_approve"
        assert app.settings.llm.thinking_enabled is False
        assert app.settings.llm.reasoning_effort == "high"
        assert app.settings.llm.stream_enabled is False

        # Load Chat Y -> restores base mode, ws_b, gpt-4o, always_review, thinking=True, effort=low, stream=True
        app._load_chat_session(sess_y.session_id)
        await pilot.pause()
        assert app.mode_manager.active_mode.metadata.name == "base"
        assert app.workspace.resolve() == ws_b.resolve()
        assert app.mode_manager.workspace.resolve() == ws_b.resolve()
        assert app.settings.llm.model == "gpt-4o"
        assert app.settings.approval_policy == "always_review"
        assert app.settings.llm.thinking_enabled is True
        assert app.settings.llm.reasoning_effort == "low"
        assert app.settings.llm.stream_enabled is True

        # ChatHistoryModal renders remembered badges cleanly without clipped buttons
        hist_modal = ChatHistoryModal(store, app.active_session_id)
        app.push_screen(hist_modal)
        await pilot.pause()
        for btn in hist_modal.query(".chat-row Button"):
            assert btn.content_region.height >= 1
