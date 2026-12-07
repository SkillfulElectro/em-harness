"""Built-in cancellable workspace shell tool for EM Harness `agent` mode."""

from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path
import signal
from typing import Any

from em_harness.llm.base import ToolDefinition
from em_harness.security.paths import resolve_within_workspace
from em_harness.security.policy import SecurityPolicy
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault, scrub_sensitive_env

MAX_STREAM_OUTPUT_CHARS = 32_768
MAX_PIPE_CAPTURE_BYTES = 2 * 1024 * 1024  # 2 MiB hard RAM cap per stream

SHELL_TOOL_DEFINITION = ToolDefinition(
    name="shell",
    description=(
        "Execute a shell command inside the canonical workspace directory so the agent can run tests, "
        "linters, compilers, git checks, and inspect bugs. Supports optional 'cwd' (within workspace) "
        "and 'timeout_seconds' (1-300)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute"},
            "cwd": {
                "type": "string",
                "description": "Optional working directory relative to workspace (defaults to workspace root)",
            },
            "timeout_seconds": {
                "type": "number",
                "minimum": 1,
                "maximum": 300,
                "description": "Command timeout in seconds (default 30)",
            },
        },
        "required": ["command"],
    },
)


async def _read_stream_capped(
    stream: asyncio.StreamReader | None, limit_bytes: int = MAX_PIPE_CAPTURE_BYTES
) -> tuple[bytes, bool]:
    """Read a subprocess pipe incrementally while capping RAM usage."""
    if stream is None:
        return b"", False
    chunks: list[bytes] = []
    captured = 0
    overflowed = False
    while True:
        chunk = await stream.read(16_384)
        if not chunk:
            break
        if captured < limit_bytes:
            remaining = limit_bytes - captured
            if len(chunk) > remaining:
                chunks.append(chunk[:remaining])
                captured += remaining
                overflowed = True
            else:
                chunks.append(chunk)
                captured += len(chunk)
        else:
            overflowed = True
    return b"".join(chunks), overflowed


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        if os.name != "nt" and proc.pid:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGTERM)
        else:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=1.0)
        except TimeoutError:
            if os.name != "nt" and proc.pid:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
            else:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=1.0)
    transport = getattr(proc, "_transport", None)
    if transport is not None:
        with contextlib.suppress(Exception):
            transport.close()


def _clean_output(raw: bytes, vault: SecretVault, *, pipe_truncated: bool = False) -> tuple[str, bool]:
    decoded = raw.decode("utf-8", errors="replace")
    truncated = pipe_truncated or len(decoded) > MAX_STREAM_OUTPUT_CHARS
    if len(decoded) > MAX_STREAM_OUTPUT_CHARS:
        decoded = decoded[:MAX_STREAM_OUTPUT_CHARS]
    if truncated:
        decoded = decoded + "\n... [output truncated]"
    return sanitize_terminal_text(vault.redact(decoded)), truncated


async def run_shell_tool(
    *,
    workspace: Path,
    arguments: dict[str, Any],
    vault: SecretVault,
    policy: SecurityPolicy | None = None,
    default_timeout: float = 30.0,
) -> dict[str, Any]:
    """Run a shell command asynchronously inside `${workspace}` with clean Stop cancellation."""
    command = str(arguments.get("command", "")).strip()
    if not command:
        raise ValueError("'command' cannot be empty.")

    raw_cwd = str(arguments.get("cwd") or ".")
    target_cwd = resolve_within_workspace(workspace, raw_cwd)
    if policy is not None:
        policy.assert_path_not_protected(target_cwd)
    if not target_cwd.is_dir():
        raise NotADirectoryError(f"Working directory does not exist: {raw_cwd}")

    raw_timeout = arguments.get("timeout_seconds", default_timeout)
    try:
        timeout = max(1.0, min(300.0, float(raw_timeout)))
    except (TypeError, ValueError) as exc:
        raise ValueError("'timeout_seconds' must be a number between 1 and 300.") from exc

    spawn_kwargs: dict[str, Any] = {
        "cwd": str(target_cwd),
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "env": scrub_sensitive_env(),
    }
    if os.name != "nt":
        spawn_kwargs["start_new_session"] = True

    proc = await asyncio.create_subprocess_shell(command, **spawn_kwargs)

    timed_out = False
    out_overflow = False
    err_overflow = False
    try:
        async def _collect() -> tuple[tuple[bytes, bool], tuple[bytes, bool], int]:
            out_task = asyncio.create_task(_read_stream_capped(proc.stdout))
            err_task = asyncio.create_task(_read_stream_capped(proc.stderr))
            try:
                out_res, err_res = await asyncio.gather(out_task, err_task)
                rc = await proc.wait()
                return out_res, err_res, rc
            except BaseException:
                out_task.cancel()
                err_task.cancel()
                with contextlib.suppress(Exception):
                    await asyncio.gather(out_task, err_task, return_exceptions=True)
                raise

        (stdout_bytes, out_overflow), (stderr_bytes, err_overflow), _rc = await asyncio.wait_for(
            _collect(), timeout=timeout
        )
    except TimeoutError:
        timed_out = True
        await _terminate_process(proc)
        stdout_bytes = b""
        stderr_bytes = f"Command timed out after {timeout:.1f}s.".encode()
    except asyncio.CancelledError:
        await _terminate_process(proc)
        raise

    stdout_text, out_trunc = _clean_output(stdout_bytes, vault, pipe_truncated=out_overflow)
    stderr_text, err_trunc = _clean_output(stderr_bytes, vault, pipe_truncated=err_overflow)
    return {
        "command": sanitize_terminal_text(vault.redact(command)),
        "cwd": str(target_cwd),
        "exit_code": proc.returncode if proc.returncode is not None else -1,
        "timed_out": timed_out,
        "truncated": out_trunc or err_trunc,
        "stdout": stdout_text,
        "stderr": stderr_text,
    }
