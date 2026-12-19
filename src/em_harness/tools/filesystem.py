"""Built-in filesystem tools matching modelcontextprotocol/servers/src/filesystem.

All operations are built directly into EM Harness (no external MCP servers) and strictly
confined to the canonicalized `${workspace}` directory while respecting harness immutability.
"""

from __future__ import annotations

import base64
from datetime import UTC, datetime
import difflib
import fnmatch
import json
import mimetypes
import os
import re
from pathlib import Path
import shutil
import stat
from typing import Any

from em_harness.llm.base import ToolDefinition
from em_harness.security.paths import PathSecurityError, resolve_within_workspace
from em_harness.security.policy import SecurityPolicy
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault

MAX_WALK_ENTRIES = 100_000
MAX_READ_FILE_BYTES = 20 * 1024 * 1024  # 20 MiB cap for workspace file reads


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    val = float(num_bytes)
    for unit in ("KB", "MB", "GB", "TB"):
        val /= 1024.0
        if val < 1024.0 or unit == "TB":
            return f"{val:.2f} {unit}"
    return f"{num_bytes} B"


def _normalize_line_endings(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _detect_line_ending(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def _matches_exclude_pattern(rel_posix: str, entry_name: str, patterns: list[str]) -> bool:
    for raw in patterns:
        pat = raw.strip().replace("\\", "/")
        if not pat:
            continue
        # Bare name excludes matching entry name at any depth
        if "/" not in pat and "*" not in pat and "?" not in pat and "[" not in pat:
            if entry_name == pat or pat in rel_posix.split("/"):
                return True
            continue
        # Glob ending in /** also excludes the directory itself
        if pat.endswith("/**"):
            prefix = pat[:-3]
            if prefix.startswith("**/"):
                sub = prefix[3:]
                if entry_name == sub or rel_posix == sub or rel_posix.endswith(f"/{sub}") or fnmatch.fnmatch(rel_posix, prefix):
                    return True
            elif rel_posix == prefix or rel_posix.startswith(f"{prefix}/") or fnmatch.fnmatch(rel_posix, prefix):
                return True
        if pat.startswith("**/"):
            tail = pat[3:]
            if fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(rel_posix, tail) or fnmatch.fnmatch(entry_name, tail):
                return True
        elif fnmatch.fnmatch(rel_posix, pat):
            return True
    return False


def _matches_search_pattern(rel_posix: str, entry_name: str, pattern: str) -> bool:
    pat = pattern.strip().replace("\\", "/")
    if not pat:
        return False
    if "**" in pat:
        if pat.startswith("**/"):
            tail = pat[3:]
            return fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(rel_posix, tail) or fnmatch.fnmatch(entry_name, tail)
        return fnmatch.fnmatch(rel_posix, pat)
    if "/" in pat:
        return fnmatch.fnmatch(rel_posix, pat)
    # Single-depth pattern matches direct entries under start path
    if "/" not in rel_posix:
        return fnmatch.fnmatch(rel_posix, pat)
    return False


def _apply_file_edits(
    original_raw: str,
    edits: list[dict[str, Any]],
    display_path: str,
) -> tuple[str, str]:
    """Apply MCP-compatible edits with exact + whitespace-normalized line matching."""
    line_ending = _detect_line_ending(original_raw)
    normalized = _normalize_line_endings(original_raw)
    modified = normalized

    for idx, edit in enumerate(edits):
        if not isinstance(edit, dict) or "oldText" not in edit or "newText" not in edit:
            raise ValueError(f"Edit #{idx + 1} must be an object containing 'oldText' and 'newText'.")
        old_text = _normalize_line_endings(str(edit["oldText"]))
        new_text = _normalize_line_endings(str(edit["newText"]))
        if old_text == "":
            raise ValueError(f"Edit #{idx + 1} 'oldText' cannot be empty.")

        if old_text in modified:
            modified = modified.replace(old_text, new_text, 1)
            continue

        # Whitespace-normalized line-by-line match with indentation preservation
        old_had_trailing_nl = old_text.endswith("\n")
        new_had_trailing_nl = new_text.endswith("\n")
        old_core = old_text[:-1] if old_had_trailing_nl else old_text
        new_core = new_text[:-1] if new_had_trailing_nl else new_text
        old_lines = old_core.split("\n")
        new_lines = new_core.split("\n")
        content_lines = modified.split("\n")

        match_start: int | None = None
        for i in range(0, len(content_lines) - len(old_lines) + 1):
            window = content_lines[i : i + len(old_lines)]
            if all(w.strip() == o.strip() for w, o in zip(window, old_lines, strict=True)):
                if old_had_trailing_nl and i + len(old_lines) >= len(content_lines):
                    continue
                match_start = i
                break

        if match_start is None:
            # Find closest snippet for actionable error reporting
            first_target = old_lines[0].strip() if old_lines else ""
            closest_idx = 0
            best_ratio = -1.0
            for i, line in enumerate(content_lines):
                ratio = difflib.SequenceMatcher(None, line.strip(), first_target).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    closest_idx = i
            lo = max(0, closest_idx - 2)
            hi = min(len(content_lines), closest_idx + len(old_lines) + 2)
            snippet = "\n".join(f"  {n + 1}: {json.dumps(content_lines[n])}" for n in range(lo, hi))
            raise ValueError(
                f"Could not find exact match for edit #{idx + 1} in {display_path}.\n"
                f"Expected: {json.dumps(old_lines[0] if old_lines else old_text)}\n"
                f"Closest lines:\n{snippet}"
            )

        matched_window = content_lines[match_start : match_start + len(old_lines)]
        base_indent = ""
        for line in matched_window:
            if line.strip():
                base_indent = line[: len(line) - len(line.lstrip())]
                break

        old_base_indent = ""
        for line in old_lines:
            if line.strip():
                old_base_indent = line[: len(line) - len(line.lstrip())]
                break

        reindented: list[str] = []
        for j, new_line in enumerate(new_lines):
            if not new_line.strip():
                reindented.append("")
                continue
            if j < len(matched_window) and j < len(old_lines):
                orig_line = matched_window[j]
                orig_indent = orig_line[: len(orig_line) - len(orig_line.lstrip())]
                new_indent = new_line[: len(new_line) - len(new_line.lstrip())]
                old_indent = old_lines[j][: len(old_lines[j]) - len(old_lines[j].lstrip())]
                if new_indent == old_indent:
                    reindented.append(orig_indent + new_line.lstrip())
                    continue
            if old_base_indent and new_line.startswith(old_base_indent):
                reindented.append(base_indent + new_line[len(old_base_indent) :])
            else:
                reindented.append(base_indent + new_line.lstrip() if base_indent and not new_line[:1].isspace() else new_line)

        if old_had_trailing_nl and not new_had_trailing_nl and match_start + len(old_lines) < len(content_lines):
            # Merge the following line onto the last replacement line since trailing newline was removed
            next_line = content_lines[match_start + len(old_lines)]
            if reindented:
                reindented[-1] = reindented[-1] + next_line
            else:
                reindented = [next_line]
            content_lines[match_start : match_start + len(old_lines) + 1] = reindented
        else:
            content_lines[match_start : match_start + len(old_lines)] = reindented

        modified = "\n".join(content_lines)

    diff_lines = list(
        difflib.unified_diff(
            normalized.splitlines(keepends=True),
            modified.splitlines(keepends=True),
            fromfile=f"a/{display_path}",
            tofile=f"b/{display_path}",
            lineterm="",
        )
    )
    formatted_diff = "\n".join(line.rstrip("\n") for line in diff_lines)
    final_output = modified.replace("\n", line_ending) if line_ending != "\n" else modified
    return final_output, formatted_diff


class FilesystemToolkit:
    """Built-in MCP-specification filesystem toolkit strictly scoped to `${workspace}`."""

    def __init__(
        self,
        *,
        workspace: Path,
        policy: SecurityPolicy | None = None,
        vault: SecretVault | None = None,
    ) -> None:
        self.workspace = Path(os.path.realpath(workspace))
        self._policy = policy
        self._vault = vault

    def set_workspace(self, workspace: Path) -> None:
        self.workspace = Path(os.path.realpath(workspace))

    def _safe_text(self, value: str) -> str:
        redacted = self._vault.redact(value) if self._vault is not None else value
        return sanitize_terminal_text(redacted)

    def _resolve(self, raw_path: str) -> Path:
        target = resolve_within_workspace(self.workspace, raw_path)
        if self._policy is not None:
            self._policy.assert_path_not_protected(target)
        return target

    @staticmethod
    def _assert_regular_file(path: Path, raw_path: str) -> None:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {raw_path}")
        st = path.stat()
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Path is not a regular file: {raw_path}")

    def get_tool_definitions(self) -> list[ToolDefinition]:
        """Return all 16 tool definitions matching modelcontextprotocol/servers/src/filesystem."""
        return [
            ToolDefinition(
                name="read_text_file",
                description=(
                    "Read complete or partial contents of a file as UTF-8 text. "
                    "Supports optional 'head' (first N lines) or 'tail' (last N lines), not both."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path inside workspace"},
                        "head": {"type": "integer", "minimum": 0, "description": "Return first N lines"},
                        "tail": {"type": "integer", "minimum": 0, "description": "Return last N lines"},
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="read_file",
                description="Alias of read_text_file. Read complete or partial UTF-8 text contents of a file.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path inside workspace"},
                        "head": {"type": "integer", "minimum": 0, "description": "Return first N lines"},
                        "tail": {"type": "integer", "minimum": 0, "description": "Return last N lines"},
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="read_media_file",
                description="Read a binary/media file and return base64-encoded content with its MIME type.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Media or binary file path inside workspace"},
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="read_multiple_files",
                description="Read multiple text files simultaneously; individual errors do not fail the batch.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of file paths inside workspace",
                        }
                    },
                    "required": ["paths"],
                },
            ),
            ToolDefinition(
                name="write_file",
                description=(
                    "Create a new file or overwrite an existing file with UTF-8 content. "
                    "Parent directory must already exist (use create_directory first)."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Target file path inside workspace"},
                        "content": {"type": "string", "description": "Complete UTF-8 file content"},
                    },
                    "required": ["path", "content"],
                },
            ),
            ToolDefinition(
                name="append_file",
                description="Append exact text to the end of a file, creating it if it does not exist.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Target file path inside workspace"},
                        "content": {"type": "string", "description": "Exact UTF-8 text to append"},
                    },
                    "required": ["path", "content"],
                },
            ),
            ToolDefinition(
                name="edit_file",
                description=(
                    "Make selective search-and-replace edits to a text file with whitespace-tolerant "
                    "line matching, indentation preservation, and git-style diff output. Supports dryRun."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path to edit"},
                        "edits": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "oldText": {"type": "string"},
                                    "newText": {"type": "string"},
                                },
                                "required": ["oldText", "newText"],
                            },
                            "description": "Ordered list of search-and-replace edit operations",
                        },
                        "dryRun": {
                            "type": "boolean",
                            "default": False,
                            "description": "Preview unified diff without writing to disk",
                        },
                    },
                    "required": ["path", "edits"],
                },
            ),
            ToolDefinition(
                name="create_directory",
                description="Create a directory (and parent directories if needed). Succeeds if it already exists.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Directory path inside workspace"},
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="list_directory",
                description="List direct entries inside a directory with [DIR] and [FILE] prefixes.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Directory path inside workspace", "default": "."},
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="list_directory_with_sizes",
                description="List direct directory entries with [DIR]/[FILE] prefixes, file sizes, and summary totals.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Directory path inside workspace", "default": "."},
                        "sortBy": {
                            "type": "string",
                            "enum": ["name", "size"],
                            "default": "name",
                            "description": "Sort by 'name' or 'size' (largest first)",
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="directory_tree",
                description="Return a recursive JSON tree of files and directories with optional excludePatterns and depth.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Root directory inside workspace", "default": "."},
                        "excludePatterns": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Bare names or globs to exclude",
                        },
                        "depth": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Optional maximum traversal depth",
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="move_file",
                description="Move or rename a file or directory within workspace. Fails if destination already exists.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "description": "Existing source path"},
                        "destination": {"type": "string", "description": "Target path (must not exist)"},
                    },
                    "required": ["source", "destination"],
                },
            ),
            ToolDefinition(
                name="copy_file",
                description="Copy a regular file to a new destination path. Never overwrites existing files.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "description": "Existing regular file path"},
                        "destination": {"type": "string", "description": "Destination file path (must not exist)"},
                    },
                    "required": ["source", "destination"],
                },
            ),
            ToolDefinition(
                name="search_files",
                description="Recursively search for files and directories matching a glob pattern by path name.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Starting directory inside workspace", "default": "."},
                        "pattern": {"type": "string", "description": "Case-sensitive glob pattern (e.g. '**/*.py')"},
                        "excludePatterns": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Bare names or globs to skip",
                        },
                    },
                    "required": ["path", "pattern"],
                },
            ),
            ToolDefinition(
                name="get_file_info",
                description="Return detailed metadata (size, timestamps, type, permissions, hardLinks) for a path.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File or directory path inside workspace"},
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="list_allowed_directories",
                description="List all workspace directories that built-in filesystem tools are permitted to access.",
                input_schema={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="grep_search",
                description=(
                    "Search file contents across `${workspace}` using a regex or literal pattern "
                    "(like ripgrep/Claude Code Grep), returning `file:line: text` matches with optional context."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Regex or literal search pattern."},
                        "path": {"type": "string", "description": "Directory or file inside workspace (default: '.').", "default": "."},
                        "glob": {"type": "string", "description": "Optional filename glob filter (e.g. '*.py')."},
                        "literal": {"type": "boolean", "description": "Treat pattern as literal text instead of regex (default: false)."},
                        "case_insensitive": {"type": "boolean", "description": "Case-insensitive search (default: false)."},
                        "context_lines": {"type": "integer", "description": "Lines of context before/after each match (0-5, default: 0)."},
                        "max_results": {"type": "integer", "description": "Maximum matching lines to return (default: 100)."},
                    },
                    "required": ["pattern"],
                },
            ),
            ToolDefinition(
                name="glob_files",
                description=(
                    "Fast recursive glob matching inside `${workspace}` sorted by most recently modified "
                    "(Claude Code / OpenCode Glob style), automatically skipping .git/node_modules/__pycache__."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Glob pattern (e.g. '**/*.py', 'src/**/*.ts')."},
                        "path": {"type": "string", "description": "Starting directory inside workspace (default: '.').", "default": "."},
                        "max_results": {"type": "integer", "description": "Maximum matched files (default: 200)."},
                    },
                    "required": ["pattern"],
                },
            ),
            ToolDefinition(
                name="apply_patch",
                description=(
                    "Atomically apply a unified diff (`--- a/...` / `+++ b/...` / `@@ ... @@`) across one or more "
                    "workspace files (Codex / OpenCode style). Supports dry_run preview and rolls back on hunk mismatch."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "patch": {"type": "string", "description": "Unified diff patch text."},
                        "dry_run": {"type": "boolean", "description": "Validate and preview without writing to disk (default: false)."},
                    },
                    "required": ["patch"],
                },
            ),
        ]

    @property
    def tool_names(self) -> frozenset[str]:
        return frozenset(t.name for t in self.get_tool_definitions())

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        args = arguments or {}
        dispatch = {
            "read_text_file": self._read_text_file,
            "read_file": self._read_text_file,
            "read_media_file": self._read_media_file,
            "read_multiple_files": self._read_multiple_files,
            "write_file": self._write_file,
            "append_file": self._append_file,
            "edit_file": self._edit_file,
            "create_directory": self._create_directory,
            "list_directory": self._list_directory,
            "list_directory_with_sizes": self._list_directory_with_sizes,
            "directory_tree": self._directory_tree,
            "move_file": self._move_file,
            "copy_file": self._copy_file,
            "search_files": self._search_files,
            "get_file_info": self._get_file_info,
            "list_allowed_directories": self._list_allowed_directories,
            "grep_search": self._grep_search,
            "glob_files": self._glob_files,
            "apply_patch": self._apply_patch,
        }
        handler = dispatch.get(name)
        if handler is None:
            raise KeyError(f"Unknown built-in filesystem tool: {name!r}")
        return handler(args)

    def _read_text_file(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", ""))
        head = args.get("head")
        tail = args.get("tail")
        if head is not None and tail is not None:
            raise ValueError("Cannot specify both 'head' and 'tail' simultaneously.")
        if head is not None and (not isinstance(head, int) or isinstance(head, bool) or head < 0):
            raise ValueError("'head' must be a non-negative integer.")
        if tail is not None and (not isinstance(tail, int) or isinstance(tail, bool) or tail < 0):
            raise ValueError("'tail' must be a non-negative integer.")

        target = self._resolve(raw_path)
        self._assert_regular_file(target, raw_path)
        file_size = target.stat().st_size
        if file_size > MAX_READ_FILE_BYTES:
            raise ValueError(
                f"File '{raw_path}' ({file_size:,} bytes) exceeds maximum read limit ({MAX_READ_FILE_BYTES:,} bytes)."
            )
        text = target.read_text(encoding="utf-8", errors="replace")

        if head is not None:
            if head == 0:
                text = ""
            else:
                text = "\n".join(text.splitlines()[:head])
        elif tail is not None:
            if tail == 0:
                text = ""
            else:
                text = "\n".join(text.splitlines()[-tail:])

        return {"path": str(target), "content": self._safe_text(text)}

    def _read_media_file(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", ""))
        target = self._resolve(raw_path)
        self._assert_regular_file(target, raw_path)
        file_size = target.stat().st_size
        if file_size > MAX_READ_FILE_BYTES:
            raise ValueError(
                f"Media file '{raw_path}' ({file_size:,} bytes) exceeds maximum read limit ({MAX_READ_FILE_BYTES:,} bytes)."
            )
        raw_bytes = target.read_bytes()
        mime_type, _enc = mimetypes.guess_type(str(target))
        mime_type = mime_type or "application/octet-stream"
        encoded = base64.b64encode(raw_bytes).decode("ascii")
        if mime_type.startswith("image/"):
            kind = "image"
        elif mime_type.startswith("audio/"):
            kind = "audio"
        else:
            kind = "resource"
        return {
            "path": str(target),
            "type": kind,
            "mimeType": mime_type,
            "size": len(raw_bytes),
            "data": encoded,
        }

    def _read_multiple_files(self, args: dict[str, Any]) -> dict[str, Any]:
        paths = args.get("paths")
        if not isinstance(paths, list):
            raise ValueError("'paths' must be a list of file path strings.")
        results: list[dict[str, Any]] = []
        for item in paths:
            raw_path = str(item)
            try:
                res = self._read_text_file({"path": raw_path})
                results.append({"path": raw_path, "content": res["content"]})
            except Exception as exc:
                results.append({"path": raw_path, "error": self._safe_text(str(exc))})
        return {"files": results}

    def _write_file(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", ""))
        content = str(args.get("content", ""))
        target = self._resolve(raw_path)
        if not target.parent.is_dir():
            raise FileNotFoundError(f"Parent directory does not exist: {target.parent}")
        if target.exists():
            self._assert_regular_file(target, raw_path)
            if not os.access(target, os.W_OK):
                raise PermissionError(f"Refusing to overwrite read-only file: {raw_path}")
        with target.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        return {
            "status": "written",
            "path": str(target),
            "bytes": len(content.encode("utf-8")),
        }

    def _append_file(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", ""))
        content = str(args.get("content", ""))
        target = self._resolve(raw_path)
        if not target.parent.is_dir():
            raise FileNotFoundError(f"Parent directory does not exist: {target.parent}")
        if target.exists():
            self._assert_regular_file(target, raw_path)
        with target.open("a", encoding="utf-8", newline="") as handle:
            handle.write(content)
        return {
            "status": "appended",
            "path": str(target),
            "bytes_appended": len(content.encode("utf-8")),
        }

    def _edit_file(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", ""))
        edits = args.get("edits")
        dry_run = bool(args.get("dryRun", False))
        if not isinstance(edits, list) or not edits:
            raise ValueError("'edits' must be a non-empty list of {oldText, newText} operations.")

        target = self._resolve(raw_path)
        self._assert_regular_file(target, raw_path)
        if not dry_run and not os.access(target, os.W_OK):
            raise PermissionError(f"Refusing to edit read-only file: {raw_path}")

        original = target.read_text(encoding="utf-8", errors="replace")
        rel_display = target.relative_to(self.workspace).as_posix()
        updated, diff_text = _apply_file_edits(original, edits, rel_display)
        if not dry_run:
            with target.open("w", encoding="utf-8", newline="") as handle:
                handle.write(updated)
        return {
            "status": "dry_run" if dry_run else "edited",
            "path": str(target),
            "dryRun": dry_run,
            "diff": self._safe_text(diff_text),
        }

    def _create_directory(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", ""))
        target = self._resolve(raw_path)
        if target.exists() and not target.is_dir():
            raise FileExistsError(f"Path exists and is not a directory: {raw_path}")
        target.mkdir(parents=True, exist_ok=True)
        return {"status": "created", "path": str(target)}

    def _list_directory(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", "."))
        target = self._resolve(raw_path)
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {raw_path}")
        entries: list[str] = []
        for child in sorted(target.iterdir(), key=lambda p: p.name):
            try:
                resolved = self._resolve(str(child))
            except (PathSecurityError, PermissionError):
                continue
            prefix = "[DIR]" if resolved.is_dir() else "[FILE]"
            entries.append(f"{prefix} {self._safe_text(child.name)}")
        return {"path": self._safe_text(str(target)), "entries": entries, "listing": "\n".join(entries)}

    def _list_directory_with_sizes(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", "."))
        sort_by = str(args.get("sortBy", "name")).lower()
        if sort_by not in {"name", "size"}:
            raise ValueError("'sortBy' must be 'name' or 'size'.")
        target = self._resolve(raw_path)
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {raw_path}")

        rows: list[tuple[str, bool, int | None]] = []
        file_count = 0
        dir_count = 0
        total_size = 0

        for child in target.iterdir():
            try:
                resolved = self._resolve(str(child))
                st = resolved.stat()
                is_dir = stat.S_ISDIR(st.st_mode)
                size_val = 0 if is_dir else st.st_size
                if is_dir:
                    dir_count += 1
                else:
                    file_count += 1
                    total_size += size_val
                rows.append((self._safe_text(child.name), is_dir, size_val))
            except (PathSecurityError, PermissionError):
                continue
            except OSError:
                rows.append((self._safe_text(child.name), False, None))

        if sort_by == "size":
            rows.sort(key=lambda r: (-(r[2] if r[2] is not None else -1), r[0]))
        else:
            rows.sort(key=lambda r: r[0])

        lines: list[str] = []
        for name, is_dir, entry_size in rows:
            prefix = "[DIR]" if is_dir else "[FILE]"
            size_str = "" if is_dir else f"  ({_format_size(entry_size) if entry_size is not None else 'unknown'})"
            lines.append(f"{prefix} {name}{size_str}")

        summary = f"Total: {file_count} files, {dir_count} directories ({_format_size(total_size)})"
        lines.append("")
        lines.append(summary)
        return {
            "path": str(target),
            "sortBy": sort_by,
            "total_files": file_count,
            "total_directories": dir_count,
            "total_bytes": total_size,
            "listing": "\n".join(lines),
        }

    def _directory_tree(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", "."))
        exclude = [str(p) for p in (args.get("excludePatterns") or [])]
        depth = args.get("depth")
        if depth is not None and (not isinstance(depth, int) or isinstance(depth, bool) or depth < 1):
            raise ValueError("'depth' must be a positive integer.")

        root = self._resolve(raw_path)
        if not root.is_dir():
            raise NotADirectoryError(f"Not a directory: {raw_path}")

        visited = 0
        root_stat = root.stat()
        initial_ancestors: frozenset[tuple[int, int]] = frozenset({(root_stat.st_dev, root_stat.st_ino)})

        def _walk(
            current: Path,
            current_depth: int,
            ancestors: frozenset[tuple[int, int]],
            rel_prefix: str,
        ) -> list[dict[str, Any]]:
            nonlocal visited
            nodes: list[dict[str, Any]] = []
            for child in sorted(current.iterdir(), key=lambda p: p.name):
                rel = f"{rel_prefix}/{child.name}" if rel_prefix else child.name
                if _matches_exclude_pattern(rel, child.name, exclude):
                    continue
                visited += 1
                if visited > MAX_WALK_ENTRIES:
                    raise RuntimeError(
                        f"directory_tree stopped after visiting {MAX_WALK_ENTRIES} entries; narrow path or add excludePatterns."
                    )
                try:
                    resolved = self._resolve(str(child))
                except (PathSecurityError, PermissionError):
                    continue
                safe_name = self._safe_text(child.name)
                if resolved.is_dir():
                    node: dict[str, Any] = {"name": safe_name, "type": "directory"}
                    try:
                        st = resolved.stat()
                        dir_key = (st.st_dev, st.st_ino)
                    except OSError:
                        dir_key = None
                    if dir_key is not None and dir_key in ancestors:
                        node["symlink_cycle"] = True
                    elif depth is None or current_depth < depth:
                        next_ancestors = ancestors | ({dir_key} if dir_key is not None else set())
                        node["children"] = _walk(resolved, current_depth + 1, next_ancestors, rel)
                    nodes.append(node)
                else:
                    nodes.append({"name": safe_name, "type": "file"})
            return nodes

        tree = _walk(root, 1, initial_ancestors, "")
        return {"path": str(root), "tree": tree, "json": json.dumps(tree, indent=2)}

    def _move_file(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_src = str(args.get("source", ""))
        raw_dst = str(args.get("destination", ""))
        src = self._resolve(raw_src)
        dst = self._resolve(raw_dst)
        if not src.exists():
            raise FileNotFoundError(f"Source does not exist: {raw_src}")
        if dst.exists():
            raise FileExistsError(f"Destination already exists: {raw_dst}")
        if not dst.parent.is_dir():
            raise FileNotFoundError(f"Parent directory does not exist: {dst.parent}")
        if src.is_dir():
            try:
                dst.relative_to(src)
                raise ValueError(f"Cannot move a directory into itself: {dst} is inside {src}")
            except ValueError as exc:
                if "Cannot move a directory into itself" in str(exc):
                    raise
        shutil.move(str(src), str(dst))
        return {"status": "moved", "source": str(src), "destination": str(dst)}

    def _copy_file(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_src = str(args.get("source", ""))
        raw_dst = str(args.get("destination", ""))
        src = self._resolve(raw_src)
        dst = self._resolve(raw_dst)
        self._assert_regular_file(src, raw_src)
        if dst.exists():
            raise FileExistsError(f"Destination already exists: {raw_dst}")
        if not dst.parent.is_dir():
            raise FileNotFoundError(f"Parent directory does not exist: {dst.parent}")
        try:
            shutil.copy2(str(src), str(dst))
        except Exception:
            dst.unlink(missing_ok=True)
            raise
        return {"status": "copied", "source": str(src), "destination": str(dst)}

    def _search_files(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", "."))
        pattern = str(args.get("pattern", ""))
        exclude = [str(p) for p in (args.get("excludePatterns") or [])]
        if not pattern.strip():
            raise ValueError("'pattern' cannot be empty.")

        root = self._resolve(raw_path)
        if not root.is_dir():
            raise NotADirectoryError(f"Not a directory: {raw_path}")

        matches: list[str] = []
        unreadable: list[str] = []
        visited = 0
        root_stat = root.stat()
        initial_ancestors: frozenset[tuple[int, int]] = frozenset({(root_stat.st_dev, root_stat.st_ino)})

        def _scan(current: Path, ancestors: frozenset[tuple[int, int]], rel_prefix: str) -> None:
            nonlocal visited
            try:
                children = sorted(current.iterdir(), key=lambda p: p.name)
            except OSError as exc:
                unreadable.append(f"{self._safe_text(str(current))}: {exc.strerror or exc}")
                return

            for child in children:
                rel = f"{rel_prefix}/{child.name}" if rel_prefix else child.name
                if _matches_exclude_pattern(rel, child.name, exclude):
                    continue
                visited += 1
                if visited > MAX_WALK_ENTRIES:
                    raise RuntimeError(
                        f"search_files stopped after visiting {MAX_WALK_ENTRIES} entries; narrow path or add excludePatterns."
                    )
                try:
                    resolved = self._resolve(str(child))
                except (PathSecurityError, PermissionError):
                    continue

                if _matches_search_pattern(rel, child.name, pattern):
                    matches.append(self._safe_text(str(resolved)))

                if resolved.is_dir():
                    try:
                        st = resolved.stat()
                        dir_key = (st.st_dev, st.st_ino)
                    except OSError:
                        continue
                    if dir_key not in ancestors:
                        _scan(resolved, ancestors | {dir_key}, rel)

        _scan(root, initial_ancestors, "")

        if not matches:
            hint = ""
            if "**" not in pattern:
                hint = f" Tip: '{pattern}' matches only one level; try '**/{pattern}' to match at any depth."
            msg = f"No matches found for pattern '{pattern}' under {root}.{hint}"
            if unreadable:
                msg += "\nIncomplete search (unreadable directories): " + "; ".join(unreadable)
            return {"path": str(root), "pattern": pattern, "matches": [], "message": msg}

        result: dict[str, Any] = {"path": str(root), "pattern": pattern, "matches": matches}
        if unreadable:
            result["unreadable_directories"] = unreadable
        return result

    def _get_file_info(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", ""))
        target = self._resolve(raw_path)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {raw_path}")
        st = target.stat()
        kind = "directory" if stat.S_ISDIR(st.st_mode) else "file"

        def _iso(ts: float) -> str:
            return datetime.fromtimestamp(ts, tz=UTC).isoformat()

        return {
            "path": str(target),
            "size": st.st_size,
            "created": _iso(st.st_ctime),
            "modified": _iso(st.st_mtime),
            "accessed": _iso(st.st_atime),
            "type": kind,
            "isDirectory": kind == "directory",
            "isFile": kind == "file",
            "permissions": oct(stat.S_IMODE(st.st_mode)),
            "hardLinks": st.st_nlink,
        }

    def _list_allowed_directories(self, _args: dict[str, Any]) -> dict[str, Any]:
        return {"allowed_directories": [str(self.workspace)]}

    def _grep_search(self, args: dict[str, Any]) -> dict[str, Any]:
        pattern = str(args.get("pattern") or "")
        if not pattern:
            raise ValueError("'pattern' cannot be empty.")
        raw_path = str(args.get("path") or ".")
        glob_filter = str(args.get("glob") or "").strip()
        literal = bool(args.get("literal", False))
        case_insensitive = bool(args.get("case_insensitive", False))
        context_lines = max(0, min(int(args.get("context_lines") or 0), 5))
        max_results = max(1, min(int(args.get("max_results") or 100), 500))

        flags = re.IGNORECASE if case_insensitive else 0
        try:
            rx = re.compile(re.escape(pattern) if literal else pattern, flags)
        except re.error as exc:
            raise ValueError(f"Invalid regex pattern: {exc}") from exc

        root = self._resolve(raw_path)
        if not root.exists():
            raise FileNotFoundError(f"Path does not exist: {raw_path}")

        default_skip = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", "target"}
        matches: list[dict[str, Any]] = []
        files_searched = 0
        truncated = False

        def _scan_file(fpath: Path) -> None:
            nonlocal files_searched, truncated
            if len(matches) >= max_results:
                truncated = True
                return
            try:
                st = fpath.stat()
                if st.st_size > 2 * 1024 * 1024:
                    return
                raw = fpath.read_bytes()
                if b"\x00" in raw[:4096]:
                    return
            except OSError:
                return
            files_searched += 1
            text = raw.decode("utf-8", errors="replace")
            lines = text.splitlines()
            rel = fpath.relative_to(self.workspace).as_posix()
            for idx, line in enumerate(lines):
                if rx.search(line):
                    entry: dict[str, Any] = {
                        "file": self._safe_text(rel),
                        "line": idx + 1,
                        "text": self._safe_text(line[:400]),
                    }
                    if context_lines > 0:
                        lo = max(0, idx - context_lines)
                        hi = min(len(lines), idx + context_lines + 1)
                        entry["context"] = [
                            f"{ln}: {self._safe_text(lines[ln - 1][:300])}"
                            for ln in range(lo + 1, hi + 1)
                        ]
                    matches.append(entry)
                    if len(matches) >= max_results:
                        truncated = True
                        return

        if root.is_file():
            _scan_file(root)
        else:
            visited = 0
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(d for d in dirnames if d not in default_skip)
                for fname in sorted(filenames):
                    visited += 1
                    if visited > MAX_WALK_ENTRIES:
                        truncated = True
                        break
                    if glob_filter and not fnmatch.fnmatch(fname, glob_filter):
                        continue
                    candidate = Path(dirpath) / fname
                    try:
                        resolved = self._resolve(str(candidate))
                    except (PathSecurityError, PermissionError):
                        continue
                    if resolved.is_file():
                        _scan_file(resolved)
                    if truncated:
                        break
                if truncated:
                    break

        return {
            "pattern": pattern,
            "path": str(root),
            "files_searched": files_searched,
            "match_count": len(matches),
            "truncated": truncated,
            "matches": matches,
        }

    def _glob_files(self, args: dict[str, Any]) -> dict[str, Any]:
        pattern = str(args.get("pattern") or "").strip()
        if not pattern:
            raise ValueError("'pattern' cannot be empty.")
        raw_path = str(args.get("path") or ".")
        max_results = max(1, min(int(args.get("max_results") or 200), 1000))
        root = self._resolve(raw_path)
        if not root.is_dir():
            raise NotADirectoryError(f"Not a directory: {raw_path}")

        default_skip = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", "target"}
        norm_pat = pattern.replace("\\", "/")
        found: list[tuple[float, str]] = []
        visited = 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in default_skip)
            for fname in filenames:
                visited += 1
                if visited > MAX_WALK_ENTRIES:
                    break
                full = Path(dirpath) / fname
                try:
                    resolved = self._resolve(str(full))
                    rel_from_root = resolved.relative_to(root).as_posix()
                    rel_from_ws = resolved.relative_to(self.workspace).as_posix()
                except Exception:
                    continue
                if (
                    fnmatch.fnmatch(rel_from_root, norm_pat)
                    or fnmatch.fnmatch(fname, norm_pat)
                    or (norm_pat.startswith("**/") and fnmatch.fnmatch(rel_from_root, norm_pat[3:]))
                ):
                    try:
                        mtime = resolved.stat().st_mtime
                    except OSError:
                        mtime = 0.0
                    found.append((mtime, self._safe_text(rel_from_ws)))
            if visited > MAX_WALK_ENTRIES:
                break

        found.sort(key=lambda item: (-item[0], item[1]))
        files = [rel for _, rel in found[:max_results]]
        return {
            "pattern": pattern,
            "count": len(files),
            "truncated": len(found) > max_results,
            "files": files,
        }

    def _apply_patch(self, args: dict[str, Any]) -> dict[str, Any]:
        patch_text = str(args.get("patch") or "")
        dry_run = bool(args.get("dry_run", False))
        if not patch_text.strip():
            raise ValueError("'patch' cannot be empty.")

        hunk_hdr_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
        lines = _normalize_line_endings(patch_text).splitlines()
        file_patches: list[tuple[str, str, list[list[str]]]] = []
        i = 0
        n = len(lines)
        while i < n:
            line = lines[i]
            if line.startswith("--- "):
                old_file = line[4:].split("\t", 1)[0].strip()
                if i + 1 >= n or not lines[i + 1].startswith("+++ "):
                    raise ValueError(f"Malformed patch: expected '+++' after {line!r}")
                new_file = lines[i + 1][4:].split("\t", 1)[0].strip()
                i += 2
                hunks: list[list[str]] = []
                while i < n and not lines[i].startswith("--- ") and not lines[i].startswith("diff --git "):
                    if lines[i].startswith("@@ "):
                        hunk = [lines[i]]
                        i += 1
                        while i < n and not lines[i].startswith(("@@ ", "--- ", "diff --git ")):
                            if lines[i].startswith((" ", "+", "-", "\\")):
                                hunk.append(lines[i])
                            i += 1
                        hunks.append(hunk)
                    else:
                        i += 1
                file_patches.append((old_file, new_file, hunks))
            else:
                i += 1

        if not file_patches:
            raise ValueError("No valid unified diff file headers ('--- ' / '+++ ') found in patch.")

        def _strip_ab(p: str) -> str:
            if p == "/dev/null":
                return p
            if p.startswith(("a/", "b/")):
                return p[2:]
            return p

        planned_writes: list[tuple[Path, str | None, str]] = []  # (target, new_content_or_None_for_delete, action)
        summaries: list[dict[str, Any]] = []

        for raw_old, raw_new, hunks in file_patches:
            old_rel = _strip_ab(raw_old)
            new_rel = _strip_ab(raw_new)
            is_create = old_rel == "/dev/null"
            is_delete = new_rel == "/dev/null"
            rel_target = old_rel if is_delete else new_rel
            target = self._resolve(rel_target)

            if is_delete:
                if not target.is_file():
                    raise FileNotFoundError(f"Cannot delete missing file in patch: {rel_target}")
                planned_writes.append((target, None, "delete"))
                summaries.append({"file": rel_target, "action": "delete", "hunks": len(hunks)})
                continue

            if is_create:
                if target.exists():
                    raise FileExistsError(f"Cannot create existing file in patch: {rel_target}")
                orig_lines: list[str] = []
                line_ending = "\n"
                had_trailing_nl = True
            else:
                self._assert_regular_file(target, rel_target)
                raw_orig = target.read_text(encoding="utf-8", errors="replace")
                line_ending = _detect_line_ending(raw_orig)
                norm_orig = _normalize_line_endings(raw_orig)
                had_trailing_nl = norm_orig.endswith("\n") or norm_orig == ""
                orig_lines = norm_orig.splitlines()

            out_lines = list(orig_lines)
            offset = 0
            for hunk in hunks:
                m = hunk_hdr_re.match(hunk[0])
                if not m:
                    raise ValueError(f"Malformed hunk header in {rel_target}: {hunk[0]!r}")
                old_start = max(1, int(m.group(1)))
                expected_old: list[str] = []
                replacement: list[str] = []
                for hline in hunk[1:]:
                    if hline.startswith("\\"):
                        continue
                    tag = hline[:1]
                    body = hline[1:]
                    if tag == " ":
                        expected_old.append(body)
                        replacement.append(body)
                    elif tag == "-":
                        expected_old.append(body)
                    elif tag == "+":
                        replacement.append(body)

                if is_create and not expected_old:
                    out_lines.extend(replacement)
                    continue

                pos = old_start - 1 + offset
                matched_pos: int | None = None
                if 0 <= pos <= len(out_lines) and out_lines[pos : pos + len(expected_old)] == expected_old:
                    matched_pos = pos
                else:
                    # Search nearby within +/- 30 lines for shifted context
                    for delta in range(1, 31):
                        for cand in (pos - delta, pos + delta):
                            if 0 <= cand <= len(out_lines) and out_lines[cand : cand + len(expected_old)] == expected_old:
                                matched_pos = cand
                                break
                        if matched_pos is not None:
                            break
                if matched_pos is None:
                    raise ValueError(
                        f"Patch hunk failed to apply cleanly to '{rel_target}' near line {old_start}."
                    )
                out_lines[matched_pos : matched_pos + len(expected_old)] = replacement
                offset += len(replacement) - len(expected_old)

            new_text = line_ending.join(out_lines)
            if out_lines and had_trailing_nl:
                new_text += line_ending
            action = "create" if is_create else "modify"
            planned_writes.append((target, new_text, action))
            summaries.append({"file": rel_target, "action": action, "hunks": len(hunks)})

        if not dry_run:
            for target, new_content, action in planned_writes:
                if action == "delete":
                    target.unlink(missing_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(new_content or "", encoding="utf-8")

        return {
            "status": "dry_run_ok" if dry_run else "applied",
            "dry_run": dry_run,
            "files": summaries,
        }
