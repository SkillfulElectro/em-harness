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
        "linters, compilers, git checks, and inspect bugs. Supports optional 'cwd' (within workspace). "
        "Runs without a timeout and can be cancelled anytime via Stop."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute"},
            "cwd": {
                "type": "string",
                "description": "Optional working directory relative to workspace (defaults to workspace root)",
            },
        },
        "required": ["command"],
    },
)

FREEHAND_SHELL_TOOL_DEFINITION = ToolDefinition(
    name="shell",
    description=(
        "Execute a shell command inside the canonical workspace directory. In FreeHand mode, the model "
        "controls optional per-command 'timeout_seconds' (omit for unlimited) and 'detached' background "
        "execution (writes output to a workspace log file and returns pid + log_path immediately)."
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
                "description": "Optional per-command timeout in seconds set by the model (omit or null for unlimited).",
            },
            "detached": {
                "type": "boolean",
                "description": "If true, launch the command detached in the background and return pid + log_path immediately.",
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
    default_timeout: float | None = None,
    rootfs_runner: Any | None = None,
    allow_model_timeout: bool = False,
) -> dict[str, Any]:
    """Run a shell command asynchronously inside `${workspace}` or active daemonless OCI rootfs."""
    command = str(arguments.get("command", "")).strip()
    if not command:
        raise ValueError("'command' cannot be empty.")

    raw_cwd = str(arguments.get("cwd") or ".")
    del default_timeout  # Legacy global timeout ignored unless allow_model_timeout=True (FreeHand mode).
    effective_timeout: float | None = None
    if allow_model_timeout:
        raw_timeout = arguments.get("timeout_seconds")
        if raw_timeout is not None and str(raw_timeout).strip() != "":
            val = float(raw_timeout)
            if val > 0:
                effective_timeout = val
    detached = bool(arguments.get("detached", False))

    if rootfs_runner is not None:
        res = await rootfs_runner.execute(command, cwd=raw_cwd)
        return {
            "command": sanitize_terminal_text(vault.redact(str(res.command))),
            "cwd": sanitize_terminal_text(str(res.cwd)),
            "exit_code": res.exit_code,
            "timed_out": False,
            "truncated": res.truncated,
            "stdout": sanitize_terminal_text(vault.redact(str(res.stdout))),
            "stderr": sanitize_terminal_text(vault.redact(str(res.stderr))),
            "workspace_image": res.image_name,
            "runtime_backend": res.backend,
        }
    target_cwd = resolve_within_workspace(workspace, raw_cwd)
    if policy is not None:
        policy.assert_path_not_protected(target_cwd)
    if not target_cwd.is_dir():
        raise NotADirectoryError(f"Working directory does not exist: {raw_cwd}")

    if detached:
        import subprocess
        import time

        logs_dir = target_cwd / ".em_detached_logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_file = logs_dir / f"job_{int(time.time() * 1000)}.log"
        fh = log_file.open("wb")
        popen_kwargs: dict[str, Any] = {
            "cwd": str(target_cwd),
            "stdout": fh,
            "stderr": subprocess.STDOUT,
            "stdin": subprocess.DEVNULL,
            "env": scrub_sensitive_env(),
            "shell": True,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        else:
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            bg_proc = subprocess.Popen(command, **popen_kwargs)
        finally:
            fh.close()
        return {
            "command": sanitize_terminal_text(vault.redact(command)),
            "cwd": str(target_cwd),
            "detached": True,
            "pid": bg_proc.pid,
            "log_path": str(log_file),
            "exit_code": 0,
            "timed_out": False,
            "truncated": False,
            "stdout": f"Detached job started (pid={bg_proc.pid}, log={log_file})",
            "stderr": "",
        }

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
    stdout_bytes = b""
    stderr_bytes = b""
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

        if effective_timeout is not None:
            try:
                (stdout_bytes, out_overflow), (stderr_bytes, err_overflow), _rc = await asyncio.wait_for(
                    _collect(), timeout=effective_timeout
                )
            except TimeoutError:
                timed_out = True
                await _terminate_process(proc)
        else:
            (stdout_bytes, out_overflow), (stderr_bytes, err_overflow), _rc = await _collect()
    except BaseException:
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
