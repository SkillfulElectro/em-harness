"""Human-readable, secret-redacted Markdown formatters for ToolApprovalModal."""

from __future__ import annotations

import difflib
import json
from pathlib import PurePosixPath
from typing import Any

from em_harness.security.approval import ToolSafetyInfo
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

MAX_PREVIEW_CHARS = 12_000

_EXT_LANG_MAP: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "jsx",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".json": "json",
    ".jsonl": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".md": "markdown",
    ".markdown": "markdown",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".ps1": "powershell",
    ".bat": "bat",
    ".cmd": "bat",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
    ".sql": "sql",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".kt": "kotlin",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".xml": "xml",
    ".ini": "ini",
    ".cfg": "ini",
    ".env": "bash",
    ".dockerfile": "dockerfile",
    ".diff": "diff",
    ".patch": "diff",
}


def _clean(text: Any, vault: SecretVault | None) -> str:
    raw = str(text)
    if vault is not None:
        raw = vault.redact(raw)
    return sanitize_terminal_text(raw)


def _inline_code(text: str) -> str:
    """Wrap a value safely in inline Markdown backticks."""
    max_run = 0
    cur = 0
    for ch in text:
        if ch == "`":
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    ticks = "`" * (max_run + 1)
    needs_pad = text.startswith("`") or text.endswith("`")
    if needs_pad:
        return f"{ticks} {text} {ticks}"
    return f"{ticks}{text}{ticks}"


def _fence_code(content: str, lang: str = "") -> str:
    """Render multiline text inside a collision-proof Markdown fenced code block."""
    max_run = 2
    cur = 0
    for ch in content:
        if ch == "`":
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    fence = "`" * max(3, max_run + 1)
    body = content.rstrip("\n")
    return f"{fence}{lang}\n{body}\n{fence}"


def _truncate_preview(text: str, limit: int = MAX_PREVIEW_CHARS) -> tuple[str, int]:
    if len(text) <= limit:
        return text, 0
    return text[:limit], len(text) - limit


def _language_for_path(path_str: str) -> str:
    name = PurePosixPath(path_str.replace("\\", "/")).name.lower()
    if name == "dockerfile":
        return "dockerfile"
    if name == "makefile":
        return "makefile"
    suffix = PurePosixPath(name).suffix
    return _EXT_LANG_MAP.get(suffix, "")


def _format_human_label(key: str) -> str:
    spaced = key.replace("_", " ").replace("-", " ").strip()
    if not spaced:
        return "Value"
    return spaced[0].upper() + spaced[1:]


def _format_scalar(value: Any, vault: SecretVault | None) -> str:
    if value is None:
        return "_none_"
    if isinstance(value, bool):
        return "**Yes**" if value else "**No**"
    if isinstance(value, (int, float)):
        return _inline_code(f"{value:,}" if isinstance(value, int) else str(value))
    return _inline_code(_clean(value, vault))


def _format_generic_value(
    key: str,
    value: Any,
    vault: SecretVault | None,
    *,
    indent: int = 0,
) -> list[str]:
    prefix = "  " * indent
    label = _format_human_label(key)
    if value is None or isinstance(value, (bool, int, float)):
        return [f"{prefix}- **{label}**: {_format_scalar(value, vault)}"]
    if isinstance(value, str):
        cleaned = _clean(value, vault)
        if "\n" not in cleaned and len(cleaned) <= 100:
            return [f"{prefix}- **{label}**: {_inline_code(cleaned)}"]
        preview, omitted = _truncate_preview(cleaned)
        lines = [f"{prefix}- **{label}** ({len(cleaned):,} chars):"]
        lines.append(_fence_code(preview, ""))
        if omitted:
            lines.append(f"_… truncated {omitted:,} additional characters_")
        return lines
    if isinstance(value, list):
        if not value:
            return [f"{prefix}- **{label}**: _(empty list)_"]
        lines = [f"{prefix}- **{label}** ({len(value)} item(s)):"]
        for idx, item in enumerate(value, start=1):
            if isinstance(item, dict):
                lines.append(f"{prefix}  - **Item {idx}**:")
                for sub_k, sub_v in item.items():
                    lines.extend(
                        _format_generic_value(str(sub_k), sub_v, vault, indent=indent + 2)
                    )
            elif isinstance(item, str) and "\n" in item:
                preview, omitted = _truncate_preview(_clean(item, vault))
                lines.append(f"{prefix}  - **Item {idx}**:")
                lines.append(_fence_code(preview, ""))
                if omitted:
                    lines.append(f"_… truncated {omitted:,} additional characters_")
            else:
                lines.append(f"{prefix}  - {_format_scalar(item, vault)}")
        return lines
    if isinstance(value, dict):
        if not value:
            return [f"{prefix}- **{label}**: _(empty)_"]
        lines = [f"{prefix}- **{label}**:"]
        for sub_k, sub_v in value.items():
            lines.extend(_format_generic_value(str(sub_k), sub_v, vault, indent=indent + 1))
        return lines
    return [f"{prefix}- **{label}**: {_inline_code(_clean(value, vault))}"]


def format_raw_json_preview(
    arguments: dict[str, Any],
    *,
    vault: SecretVault | None = None,
) -> str:
    """Format sanitized, secret-redacted raw JSON for the optional toggle view."""
    try:
        pretty = json.dumps(arguments, indent=2, ensure_ascii=False)
    except Exception:
        pretty = str(arguments)
    cleaned = _clean(pretty, vault)
    preview, omitted = _truncate_preview(cleaned)
    if omitted:
        return f"{preview}\n... (truncated {omitted:,} additional characters)"
    return preview


def format_tool_approval_summary(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    vault: SecretVault | None = None,
) -> str:
    """Produce a concise one-line human summary for headers/banners."""
    args = arguments or {}
    if tool_name == "shell":
        cmd = _clean(args.get("command", ""), vault).splitlines()[0] if args.get("command") else ""
        return f"Run shell command: {cmd[:72]}"
    if tool_name in ("write_file", "append_file"):
        verb = "Write" if tool_name == "write_file" else "Append to"
        return f"{verb} file {_clean(args.get('path', ''), vault)}"
    if tool_name == "edit_file":
        raw_edits = args.get("edits")
        edits: list[Any] = raw_edits if isinstance(raw_edits, list) else []
        dry = " (dry run)" if args.get("dryRun") else ""
        return f"Edit {_clean(args.get('path', ''), vault)} ({len(edits)} change(s)){dry}"
    if tool_name in ("move_file", "copy_file"):
        verb = "Move" if tool_name == "move_file" else "Copy"
        return f"{verb} {_clean(args.get('source', ''), vault)} -> {_clean(args.get('destination', ''), vault)}"
    if tool_name == "create_directory":
        return f"Create directory {_clean(args.get('path', ''), vault)}"
    if tool_name == "fetch":
        return f"Fetch URL {_clean(args.get('url', ''), vault)}"
    if tool_name == "markitdown":
        src = _clean(args.get("uri") or args.get("path") or "", vault)
        return f"Convert to Markdown: {src}"
    return f"Run tool {_clean(tool_name, vault)}"


def format_tool_approval_markdown(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    safety: ToolSafetyInfo | None = None,
    vault: SecretVault | None = None,
) -> str:
    """Render a tool invocation into clear, human-readable Markdown for approval inspection."""
    args = arguments or {}
    lines: list[str] = []

    if tool_name == "shell":
        cmd = _clean(args.get("command", ""), vault)
        cwd = _clean(args.get("cwd", ""), vault) if args.get("cwd") else "Workspace root (${workspace})"
        lines.append("### Run Shell Command")
        lines.append(f"- **Working Directory**: {_inline_code(cwd)}")
        if args.get("timeout_seconds") is not None:
            lines.append(f"- **Timeout**: {_format_scalar(args['timeout_seconds'], vault)}s")
        lines.append("")
        lines.append("**Command:**")
        preview, omitted = _truncate_preview(cmd)
        lines.append(_fence_code(preview, "bash"))
        if omitted:
            lines.append(f"_… truncated {omitted:,} additional characters_")
        return "\n".join(lines)

    if tool_name in ("write_file", "append_file"):
        path_str = _clean(args.get("path", ""), vault)
        content = _clean(args.get("content", ""), vault)
        line_count = content.count("\n") + (1 if content else 0)
        heading = "Write File (Creates or Overwrites)" if tool_name == "write_file" else "Append to File"
        lines.append(f"### {heading}")
        lines.append(f"- **File Path**: {_inline_code(path_str or '(unspecified)')}")
        lines.append(f"- **Payload Size**: {line_count:,} line(s) · {len(content):,} character(s)")
        lines.append("")
        if content:
            lines.append("**Content Preview:**")
            preview, omitted = _truncate_preview(content)
            lines.append(_fence_code(preview, _language_for_path(path_str)))
            if omitted:
                lines.append(f"_… truncated {omitted:,} additional characters_")
        else:
            lines.append("_(Empty file content)_")
        return "\n".join(lines)

    if tool_name == "edit_file":
        path_str = _clean(args.get("path", ""), vault)
        raw_edits = args.get("edits")
        edits: list[Any] = raw_edits if isinstance(raw_edits, list) else []
        dry_run = bool(args.get("dryRun", False))
        mode_note = " (Dry Run — preview only, no disk write)" if dry_run else ""
        lines.append(f"### Edit File{mode_note}")
        lines.append(f"- **File Path**: {_inline_code(path_str or '(unspecified)')}")
        lines.append(f"- **Proposed Edits**: {len(edits)}")
        if not edits:
            lines.append("")
            lines.append("_(No edit hunks provided)_")
            return "\n".join(lines)
        for idx, edit in enumerate(edits, start=1):
            lines.append("")
            lines.append(f"#### Change {idx} of {len(edits)}")
            if not isinstance(edit, dict):
                lines.append(_fence_code(_clean(edit, vault), ""))
                continue
            old_text = _clean(edit.get("oldText", ""), vault)
            new_text = _clean(edit.get("newText", ""), vault)
            diff_lines = list(
                difflib.unified_diff(
                    old_text.splitlines(),
                    new_text.splitlines(),
                    fromfile="before",
                    tofile="after",
                    lineterm="",
                )
            )
            if diff_lines:
                diff_body = "\n".join(diff_lines)
                preview, omitted = _truncate_preview(diff_body)
                lines.append(_fence_code(preview, "diff"))
                if omitted:
                    lines.append(f"_… truncated {omitted:,} additional characters_")
            else:
                lines.append("_(Identical before and after text)_")
        return "\n".join(lines)

    if tool_name in ("move_file", "copy_file"):
        heading = "Move File or Directory" if tool_name == "move_file" else "Copy File or Directory"
        src_path = _clean(args.get("source", ""), vault)
        dst_path = _clean(args.get("destination", ""), vault)
        lines.append(f"### {heading}")
        lines.append(f"- **From**: {_inline_code(src_path or '(unspecified)')}")
        lines.append(f"- **To**: {_inline_code(dst_path or '(unspecified)')}")
        return "\n".join(lines)

    if tool_name == "create_directory":
        dir_path = _clean(args.get("path", ""), vault)
        lines.append("### Create Directory")
        lines.append(f"- **Directory Path**: {_inline_code(dir_path or '(unspecified)')}")
        return "\n".join(lines)

    if tool_name == "fetch":
        url = _clean(args.get("url", ""), vault)
        lines.append("### Fetch Web Document")
        lines.append(f"- **URL**: {_inline_code(url or '(unspecified)')}")
        for opt_key in ("max_length", "start_index", "timeout_seconds"):
            if opt_key in args and args[opt_key] is not None:
                lines.append(f"- **{_format_human_label(opt_key)}**: {_format_scalar(args[opt_key], vault)}")
        return "\n".join(lines)

    if tool_name == "markitdown":
        src = _clean(args.get("uri") or args.get("path") or "", vault)
        lines.append("### Convert Document with MarkItDown")
        lines.append(f"- **Source**: {_inline_code(src or '(unspecified)')}")
        for opt_key in ("max_length", "start_index", "timeout_seconds"):
            if opt_key in args and args[opt_key] is not None:
                lines.append(f"- **{_format_human_label(opt_key)}**: {_format_scalar(args[opt_key], vault)}")
        return "\n".join(lines)

    if tool_name in ("read_text_file", "read_file", "read_media_file", "get_file_info"):
        lines.append(f"### {_format_human_label(tool_name)}")
        lines.append(f"- **Path**: {_inline_code(_clean(args.get('path', ''), vault))}")
        for opt_key in ("head", "tail"):
            if opt_key in args and args[opt_key] is not None:
                lines.append(f"- **{_format_human_label(opt_key)} lines**: {_format_scalar(args[opt_key], vault)}")
        return "\n".join(lines)

    if tool_name == "read_multiple_files":
        raw_paths = args.get("paths")
        paths: list[Any] = raw_paths if isinstance(raw_paths, list) else []
        lines.append("### Read Multiple Files")
        lines.append(f"- **Files ({len(paths)})**:")
        for p_item in paths:
            lines.append(f"  - {_inline_code(_clean(p_item, vault))}")
        return "\n".join(lines)

    if tool_name in ("list_directory", "list_directory_with_sizes", "directory_tree", "search_files"):
        lines.append(f"### {_format_human_label(tool_name)}")
        if "path" in args:
            lines.append(f"- **Path**: {_inline_code(_clean(args.get('path', '.'), vault))}")
        if "pattern" in args:
            lines.append(f"- **Search Pattern**: {_inline_code(_clean(args.get('pattern', ''), vault))}")
        if "sortBy" in args and args.get("sortBy"):
            lines.append(f"- **Sort By**: {_inline_code(_clean(args['sortBy'], vault))}")
        if "depth" in args and args.get("depth") is not None:
            lines.append(f"- **Max Depth**: {_format_scalar(args['depth'], vault)}")
        excludes = args.get("excludePatterns")
        if isinstance(excludes, list) and excludes:
            joined = ", ".join(_inline_code(_clean(e, vault)) for e in excludes)
            lines.append(f"- **Exclude Patterns**: {joined}")
        return "\n".join(lines)

    # Generic structured human-readable rendering for custom Python tools & MCP tools
    clean_tool = _clean(tool_name, vault)
    lines.append(f"### Tool Call: {_inline_code(clean_tool)}")
    if safety is not None and safety.reason:
        lines.append(f"- **Classification**: {safety.risk.upper()} — {_clean(safety.reason, vault)}")
    if not args:
        lines.append("")
        lines.append("_(No arguments)_")
        return "\n".join(lines)
    lines.append("")
    lines.append("**Arguments:**")
    for k, v in args.items():
        lines.extend(_format_generic_value(str(k), v, vault))
    return "\n".join(lines)
