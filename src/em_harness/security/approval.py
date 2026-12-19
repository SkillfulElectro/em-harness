"""Tool execution approval policies and safety classification for EM Harness."""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import re
import shlex
from typing import Any, Literal
from urllib.parse import urlparse

ApprovalPolicy = Literal["auto_approve", "auto_safe", "always_review"]
ToolRiskLevel = Literal["safe", "write", "shell", "network", "custom"]

APPROVAL_POLICY_LABELS: dict[ApprovalPolicy, str] = {
    "auto_approve": "Auto Approval",
    "auto_safe": "Auto Safe Approval",
    "always_review": "Always Review",
}

APPROVAL_POLICY_SHORT_LABELS: dict[ApprovalPolicy, str] = {
    "auto_approve": "Auto",
    "auto_safe": "Auto Safe",
    "always_review": "Review",
}

APPROVAL_POLICY_DESCRIPTIONS: dict[ApprovalPolicy, str] = {
    "auto_approve": (
        "Automatically approve all tool calls (filesystem edits, shell commands, fetch, custom tools) "
        "without prompting. Core harness and vault immutability still apply."
    ),
    "auto_safe": (
        "Auto-approve read-only filesystem tools, MarkItDown fetch, and safe inspection/test shell "
        "commands (pytest, ruff, git status/diff/log, ls, rg, etc.). Prompt before writes or risky shell commands."
    ),
    "always_review": (
        "Require explicit approval in a protected modal before running every tool call "
        "(filesystem, shell, fetch, and custom tools)."
    ),
}

# Tools that are inherently handled by dedicated harness HITL modals or mode-isolation meta-tools
HARNESS_META_TOOLS: frozenset[str] = frozenset(
    {
        "request_mode_switch",
        "list_modes",
        "read_mode_file",
        "stage_mode_file",
        "stage_delete_mode_file",
        "list_staged_changes",
        "open_diff_review",
        "get_cta_digest",
        "find_dead_mode_assets",
        "run_mode_eval",
        "get_rsi_archive",
        "compute_rsi_novelty",
        "stage_prune_dead_assets",
    }
)

SAFE_FILESYSTEM_TOOLS: frozenset[str] = frozenset(
    {
        "read_text_file",
        "read_file",
        "read_media_file",
        "read_multiple_files",
        "list_directory",
        "list_directory_with_sizes",
        "directory_tree",
        "search_files",
        "grep_search",
        "glob_files",
        "get_file_info",
        "list_allowed_directories",
    }
)

WRITE_FILESYSTEM_TOOLS: frozenset[str] = frozenset(
    {
        "write_file",
        "append_file",
        "edit_file",
        "create_directory",
        "move_file",
        "copy_file",
        "apply_patch",
    }
)

_SAFE_READONLY_COMMANDS: frozenset[str] = frozenset(
    {
        "ls",
        "dir",
        "pwd",
        "echo",
        "cat",
        "type",
        "head",
        "tail",
        "wc",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "ag",
        "tree",
        "stat",
        "file",
        "which",
        "where",
        "uname",
        "whoami",
        "id",
        "date",
        "true",
        "false",
        "sort",
        "uniq",
        "cut",
        "tr",
        "diff",
        "cmp",
        "realpath",
        "dirname",
        "basename",
        "pytest",
        "py.test",
        "mypy",
        "pyright",
        "flake8",
        "pylint",
        "bandit",
        "vitest",
        "jest",
        "eslint",
    }
)

_SAFE_GIT_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "status",
        "diff",
        "log",
        "show",
        "rev-parse",
        "ls-files",
        "blame",
        "describe",
        "shortlog",
        "grep",
        "check-ignore",
    }
)

_SAFE_PYTHON_MODULES: frozenset[str] = frozenset(
    {
        "pytest",
        "unittest",
        "py_compile",
        "compileall",
        "ruff",
        "mypy",
        "flake8",
        "pylint",
        "json.tool",
    }
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")
_SENSITIVE_PATH_MARKERS: tuple[str, ...] = (
    ".em-harness-vault",
    ".ssh",
    ".aws",
    ".gnupg",
    ".netrc",
    ".env",
    "id_rsa",
    "id_ed25519",
)
_LOCAL_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "localhost",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    }
)


def is_private_or_local_url(url: str) -> bool:
    """Return True if an HTTP(S) URL targets loopback, private, link-local, or cloud metadata hosts."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return True
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return True
    if host in _LOCAL_METADATA_HOSTS or host.endswith(".localhost") or host.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        )
    except ValueError:
        return False


def _arg_escapes_workspace_or_targets_secrets(arg: str) -> bool:
    """Return True if a shell argument appears to reference paths outside workspace or secret files."""
    if not arg:
        return False
    candidates = [arg]
    if arg.startswith("-") and "=" in arg:
        candidates.append(arg.split("=", 1)[1])
    for cand in candidates:
        if not cand or cand.startswith("-"):
            continue
        norm = cand.replace("\\", "/")
        lower = norm.lower()
        if norm.startswith("/") or norm.startswith("~") or _WINDOWS_DRIVE_RE.match(cand):
            return True
        parts = [p for p in norm.split("/") if p]
        if ".." in parts:
            return True
        if any(marker in lower for marker in _SENSITIVE_PATH_MARKERS):
            return True
    return False


@dataclass(slots=True)
class ToolSafetyInfo:
    """Safety classification metadata shown in approval prompts and logs."""

    risk: ToolRiskLevel
    is_safe: bool
    reason: str


def _split_safe_segments(command: str) -> list[str] | None:
    """Split a command on `&&` and `|` outside quotes; reject unsafe shell syntax."""
    segments: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    saw_operator = False
    i = 0
    n = len(command)

    while i < n:
        ch = command[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            escaped = True
            buf.append(ch)
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue

        if not in_single:
            if ch in ("\n", "\r", "`"):
                return None
            if ch == "$" and i + 1 < n and command[i + 1] in ("(", "{"):
                return None

        if not in_single and not in_double:
            if ch in (">", "<", ";", "(", ")"):
                return None
            if ch == "&":
                if i + 1 < n and command[i + 1] == "&":
                    seg = "".join(buf).strip()
                    if not seg:
                        return None
                    segments.append(seg)
                    buf = []
                    saw_operator = True
                    i += 2
                    continue
                return None
            if ch == "|":
                if i + 1 < n and command[i + 1] == "|":
                    return None
                seg = "".join(buf).strip()
                if not seg:
                    return None
                segments.append(seg)
                buf = []
                saw_operator = True
                i += 1
                continue

        buf.append(ch)
        i += 1

    if in_single or in_double or escaped:
        return None
    tail = "".join(buf).strip()
    if not tail:
        if saw_operator or not segments:
            return None
        return segments
    segments.append(tail)
    return segments


def _is_safe_single_command(segment: str) -> tuple[bool, str]:
    try:
        tokens = shlex.split(segment, posix=True)
    except ValueError:
        return False, "Unparseable shell quoting"
    if not tokens:
        return False, "Empty command"

    # Reject inline env-var assignments that could alter execution semantics (e.g. LD_PRELOAD=...)
    if "=" in tokens[0] and not tokens[0].startswith("-"):
        return False, "Environment overrides require approval"

    exe = tokens[0].rsplit("/", 1)[-1].rsplit("\\", 1)[-1].lower()
    if exe.endswith(".exe"):
        exe = exe[:-4]
    args = tokens[1:]

    # Require explicit approval if arguments reference paths outside workspace or sensitive dotdirs
    if any(_arg_escapes_workspace_or_targets_secrets(a) for a in args):
        return False, f"Command '{exe}' references external or sensitive path and requires approval"

    if exe in _SAFE_READONLY_COMMANDS:
        if exe in {"rg", "ripgrep"} and any(
            a == "--pre" or a.startswith("--pre=") or a == "--pre-glob" or a.startswith("--pre-glob=")
            for a in args
        ):
            return False, "'rg --pre' executes external preprocessors and requires approval"
        if exe == "sort" and any(
            a == "-o" or a.startswith("-o") or a == "--output" or a.startswith("--output=")
            for a in args
        ):
            return False, "'sort -o/--output' writes files and requires approval"
        if exe == "eslint" and any(
            a in {"--fix", "--fix-dry-run", "-o", "--output-file"}
            or a.startswith(("--output-file=", "--fix-type"))
            for a in args
        ):
            return False, "'eslint' with --fix or output flag modifies files and requires approval"
        if exe == "uniq":
            pos_args = [a for a in args if not a.startswith("-")]
            if len(pos_args) >= 2:
                return False, "'uniq' with output file argument writes files and requires approval"
        return True, f"Read-only / test command '{exe}'"

    if exe == "find":
        unsafe_find = {
            "-exec",
            "-execdir",
            "-ok",
            "-okdir",
            "-delete",
            "-fprint",
            "-fprint0",
            "-fprintf",
            "-fls",
        }
        if any(a in unsafe_find for a in args):
            return False, "'find' with mutating/exec flags requires approval"
        return True, "Read-only 'find' traversal"

    if exe == "git":
        if not args:
            return True, "Read-only 'git' invocation"
        if args[0] in {"-c", "--config-env", "--git-dir", "--work-tree", "-C"} or args[0].startswith(
            ("--git-dir=", "--work-tree=")
        ):
            return False, "'git' with repository/config override flags requires approval"
        sub = args[0]
        unsafe_git_flags = {"-o", "--output", "--ext-diff", "-O", "--open-files-in-pager"}
        if any(
            a in unsafe_git_flags or a.startswith(("--output=", "--open-files-in-pager="))
            for a in args[1:]
        ):
            return False, f"'git {sub}' with output/pager/ext-diff flags requires approval"
        if sub in _SAFE_GIT_SUBCOMMANDS:
            return True, f"Read-only 'git {sub}'"
        if sub == "branch" and not any(a in {"-d", "-D", "-m", "-M", "-c", "-C", "--delete"} for a in args[1:]):
            return True, "Read-only 'git branch' listing"
        if sub == "tag" and not any(a in {"-d", "-a", "-s", "-f", "--delete"} for a in args[1:]):
            return True, "Read-only 'git tag' listing"
        return False, f"State-changing 'git {sub}' requires approval"

    if exe in {"python", "python3", "py"}:
        if args in (["--version"], ["-V"]):
            return True, "Python version check"
        if len(args) >= 2 and args[0] == "-m" and args[1] in _SAFE_PYTHON_MODULES:
            mod_name = args[1]
            mod_args = args[2:]
            if mod_name == "json.tool":
                pos = [a for a in mod_args if not a.startswith("-")]
                if len(pos) >= 2:
                    return False, "'python -m json.tool' with output file writes to disk and requires approval"
            if mod_name == "ruff" and any(a in {"--fix", "--unsafe-fixes"} for a in mod_args):
                return False, "'python -m ruff --fix' modifies files and requires approval"
            return True, f"Safe Python check module '{mod_name}'"
        return False, "Arbitrary Python execution requires approval"

    if exe == "ruff":
        if not args or args[0] in {"check", "version", "--version", "rule", "linter"}:
            if "--fix" in args or "--unsafe-fixes" in args:
                return False, "'ruff check --fix' modifies files and requires approval"
            return True, "Read-only 'ruff' inspection"
        if args[0] == "format" and ("--check" in args or "--diff" in args):
            return True, "Read-only 'ruff format --check'"
        return False, "Mutating 'ruff' command requires approval"

    if exe in {"black", "isort"}:
        if "--check" in args or "--diff" in args:
            return True, f"Read-only '{exe} --check'"
        return False, f"Mutating '{exe}' command requires approval"

    if exe == "tsc":
        if "--noEmit" in args or "--version" in args or "-v" in args:
            return True, "Read-only TypeScript typecheck"
        return False, "'tsc' emit requires approval"

    if exe == "cargo":
        if args and args[0] in {"test", "check", "clippy", "--version"}:
            return True, f"Cargo verification command 'cargo {args[0]}'"
        if args[:2] == ["fmt", "--check"]:
            return True, "Read-only 'cargo fmt --check'"
        return False, "Mutating 'cargo' command requires approval"

    if exe == "go":
        if args and args[0] in {"test", "vet", "version"}:
            return True, f"Go verification command 'go {args[0]}'"
        return False, "Mutating 'go' command requires approval"

    if exe in {"npm", "pnpm", "yarn", "bun"}:
        if args in (["test"], ["--version"], ["-v"]):
            return True, f"Test/version command '{exe}'"
        if len(args) >= 2 and args[0] == "run" and args[1] in {"test", "lint", "check", "typecheck"}:
            return True, f"Verification script '{exe} run {args[1]}'"
        return False, f"Package manager command '{exe}' requires approval"

    if exe == "node" and args in (["--version"], ["-v"]):
        return True, "Node version check"

    return False, f"Shell command '{exe}' requires explicit review"


def classify_shell_command(command: str) -> tuple[bool, str]:
    """Return (is_safe, reason) for a shell command string under auto_safe policy."""
    stripped = command.strip()
    if not stripped:
        return False, "Empty shell command"
    segments = _split_safe_segments(stripped)
    if segments is None:
        return False, "Shell redirection, chaining, or subshell syntax requires approval"
    reasons: list[str] = []
    for seg in segments:
        ok, why = _is_safe_single_command(seg)
        if not ok:
            return False, why
        reasons.append(why)
    return True, "; ".join(reasons)


_READONLY_MCP_PREFIXES: tuple[str, ...] = (
    "read_",
    "get_",
    "list_",
    "search_",
    "find_",
    "open_",
    "describe_",
    "inspect_",
    "query_",
    "fetch_",
)


def _is_readonly_mcp_tool_name(tool_name: str) -> bool:
    base = tool_name.split("__", 1)[-1].lower()
    return base.startswith(_READONLY_MCP_PREFIXES)


def classify_tool_call(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    mcp_server: str | None = None,
) -> ToolSafetyInfo:
    """Classify a tool invocation for Auto Safe Approval vs Always Review."""
    args = arguments or {}

    if mcp_server:
        if _is_readonly_mcp_tool_name(tool_name):
            return ToolSafetyInfo(
                risk="safe",
                is_safe=True,
                reason=f"Read-only MCP tool on server '{mcp_server}'",
            )
        return ToolSafetyInfo(
            risk="custom",
            is_safe=False,
            reason=f"MCP tool execution on server '{mcp_server}'",
        )

    if tool_name == "read_skill":
        return ToolSafetyInfo(risk="safe", is_safe=True, reason="Read-only Agent Skill lookup")

    if tool_name in SAFE_FILESYSTEM_TOOLS:
        return ToolSafetyInfo(risk="safe", is_safe=True, reason="Read-only filesystem operation")
    from em_harness.tools.codegraph import CODEGRAPH_TOOLS
    if tool_name in CODEGRAPH_TOOLS:
        return ToolSafetyInfo(
            risk="safe",
            is_safe=True,
            reason="Read-only AST & NetworkX CodeGraph analysis inside ${workspace}",
        )
    from em_harness.tools.todo import TODO_TOOLS
    if tool_name in TODO_TOOLS:
        return ToolSafetyInfo(
            risk="safe",
            is_safe=True,
            reason="In-session structured task/plan checklist update",
        )
    if tool_name == "session_search":
        return ToolSafetyInfo(
            risk="safe",
            is_safe=True,
            reason="Read-only FTS5 cross-session recall over past EM Harness chats",
        )
    if tool_name == "context_manage":
        return ToolSafetyInfo(
            risk="safe",
            is_safe=True,
            reason="In-session FreeHand model-managed context inspection/pruning",
        )
    if tool_name == "memory_manage":
        return ToolSafetyInfo(
            risk="safe",
            is_safe=True,
            reason="Hermes curated persistent memory (MEMORY.md / USER.md) with secret redaction & safety scan",
        )
    if tool_name == "skill_manage":
        return ToolSafetyInfo(
            risk="safe",
            is_safe=True,
            reason="Hermes procedural skill library (SKILL.md) with security scan & usage ledger",
        )
    from em_harness.tools.documents import DOCUMENT_READ_ONLY_TOOLS, DOCUMENT_WRITE_TOOLS
    if tool_name in DOCUMENT_READ_ONLY_TOOLS:
        return ToolSafetyInfo(
            risk="safe",
            is_safe=True,
            reason="Read-only workspace document inspection, extraction, or local OCR",
        )
    if tool_name in DOCUMENT_WRITE_TOOLS:
        return ToolSafetyInfo(
            risk="write",
            is_safe=False,
            reason="Creates or modifies a document, presentation, or spreadsheet inside ${workspace}",
        )

    if tool_name == "edit_file" and bool(args.get("dryRun", False)):
        return ToolSafetyInfo(risk="safe", is_safe=True, reason="Dry-run edit preview (no disk write)")
    if tool_name == "apply_patch" and bool(args.get("dry_run", False)):
        return ToolSafetyInfo(risk="safe", is_safe=True, reason="Dry-run unified patch preview (no disk write)")

    if tool_name in WRITE_FILESYSTEM_TOOLS:
        return ToolSafetyInfo(risk="write", is_safe=False, reason="Modifies files or directories in workspace")

    if tool_name == "fetch":
        url = str(args.get("url") or "").strip()
        if url and is_private_or_local_url(url):
            return ToolSafetyInfo(
                risk="network",
                is_safe=False,
                reason="Fetch targets loopback, private network, or metadata endpoint and requires approval",
            )
        return ToolSafetyInfo(
            risk="network",
            is_safe=True,
            reason="Read-only HTTP(S) fetch converted via MarkItDown",
        )

    if tool_name == "markitdown":
        target = str(args.get("uri") or args.get("path") or "").strip()
        is_net = target.lower().startswith(("http://", "https://"))
        if is_net and is_private_or_local_url(target):
            return ToolSafetyInfo(
                risk="network",
                is_safe=False,
                reason="MarkItDown URL targets loopback, private network, or metadata endpoint and requires approval",
            )
        return ToolSafetyInfo(
            risk="network" if is_net else "safe",
            is_safe=True,
            reason=(
                "Read-only MarkItDown HTTP(S) document conversion"
                if is_net
                else "Read-only MarkItDown workspace document conversion"
            ),
        )

    if tool_name in {
        "list_team_agents",
        "inspect_agent_output",
        "stop_team_agent",
        "stop_all_team_agents",
        "dismiss_team_agent",
    }:
        return ToolSafetyInfo(
            risk="safe",
            is_safe=True,
            reason="Boss/Manager team inspection or lifecycle control",
        )

    if tool_name in {"create_team_agent", "assign_agent_task", "broadcast_directive"}:
        worker_mode = str(args.get("mode") or "agent").strip().lower()
        if tool_name == "create_team_agent" and worker_mode == "explorer":
            return ToolSafetyInfo(
                risk="safe",
                is_safe=True,
                reason="Spawn read-only explorer worker agent on shared workspace",
            )
        return ToolSafetyInfo(
            risk="custom",
            is_safe=False,
            reason=f"Boss/Manager delegation '{tool_name}' on shared workspace requires review",
        )

    if tool_name == "spawn_subagent":
        sub_mode = str(args.get("mode") or "explorer").strip().lower()
        isolate = bool(args.get("isolate_workspace", False))
        if sub_mode == "explorer" and not isolate:
            return ToolSafetyInfo(
                risk="safe",
                is_safe=True,
                reason="Read-only ephemeral explorer sub-agent (SAFE_FILESYSTEM_TOOLS only)",
            )
        return ToolSafetyInfo(
            risk="custom",
            is_safe=False,
            reason=f"Ephemeral sub-agent delegation in '{sub_mode}' mode requires review",
        )

    if tool_name == "shell":
        cmd = str(args.get("command", ""))
        safe, why = classify_shell_command(cmd)
        return ToolSafetyInfo(risk="safe" if safe else "shell", is_safe=safe, reason=why)

    return ToolSafetyInfo(risk="custom", is_safe=False, reason="Custom tool execution")


def requires_user_approval(
    policy: ApprovalPolicy,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    mcp_server: str | None = None,
) -> tuple[bool, ToolSafetyInfo]:
    """Determine whether executing `tool_name` requires user modal approval under `policy`."""
    if tool_name in HARNESS_META_TOOLS:
        return (
            False,
            ToolSafetyInfo(
                risk="safe",
                is_safe=True,
                reason="Harness meta-tool with dedicated confirmation flow",
            ),
        )

    info = classify_tool_call(tool_name, arguments, mcp_server=mcp_server)
    if policy == "auto_approve":
        return False, info
    if policy == "always_review":
        return True, info
    # auto_safe
    return (not info.is_safe), info
