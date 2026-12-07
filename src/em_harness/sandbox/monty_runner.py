"""Sandboxed Python tool runner using pydantic-monty with strict host capabilities."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import sys
import sysconfig
from typing import Any

from em_harness.security.paths import resolve_within_workspace

MAX_HOST_IO_BYTES = 10 * 1024 * 1024  # 10 MiB cap for host workspace read/write capabilities


class SandboxExecutionError(RuntimeError):
    """Raised when a sandboxed custom tool fails, times out, or violates permissions."""


@dataclass(slots=True)
class SandboxResult:
    output: Any
    capabilities_used: list[str]


def monty_binary_name() -> str:
    return "monty.exe" if os.name == "nt" else "monty"


def resolve_monty_binary(explicit_path: Path | None = None) -> Path:
    """Resolve the monty worker binary cleanly in both dev and PyInstaller frozen modes."""
    if explicit_path is not None:
        resolved = explicit_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Explicit monty binary not found: {resolved}")
        return resolved

    bin_name = monty_binary_name()

    # 1. Frozen PyInstaller onefile bundle: strictly resolve inside sys._MEIPASS
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if not meipass:
            raise FileNotFoundError("PyInstaller sys._MEIPASS is unavailable in frozen runtime.")
        candidates = [
            Path(meipass) / bin_name,
            Path(meipass) / "bin" / bin_name,
            Path(meipass) / "pydantic_monty" / bin_name,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(
            f"Bundled {bin_name} binary was not found inside sys._MEIPASS ({meipass})."
        )

    # 2. Dev/venv mode: check pydantic-monty's own resolver (pydantic-monty >= 1.x runtime wheel),
    # environment scripts directories, package directory, and PATH.
    try:
        from pydantic_monty._binary import find_monty_binary

        found = Path(find_monty_binary())
        if found.is_file():
            return found.resolve()
    except Exception:
        pass

    script_candidates: list[Path] = []
    if sys.executable:
        script_candidates.append(Path(sys.executable).resolve().parent / bin_name)
    scripts_dir = sysconfig.get_path("scripts")
    if scripts_dir:
        script_candidates.append(Path(scripts_dir) / bin_name)
    for candidate in script_candidates:
        if candidate.is_file():
            return candidate.resolve()

    try:
        import pydantic_monty

        pkg_dir = Path(pydantic_monty.__file__).resolve().parent
        for candidate in (pkg_dir / bin_name, pkg_dir / "bin" / bin_name):
            if candidate.is_file():
                return candidate.resolve()
    except ImportError:
        pass

    which_hit = shutil.which(bin_name)
    if which_hit:
        return Path(which_hit).resolve()

    raise FileNotFoundError(
        f"Unable to locate {bin_name}. Install pydantic-monty or bundle {bin_name} with --add-binary."
    )


class MontySandboxRunner:
    """Runs agent-authored Python tools strictly inside pydantic-monty."""

    def __init__(
        self,
        *,
        workspace: Path,
        timeout_seconds: float = 5.0,
        max_memory_mb: int = 64,
        binary_path: Path | None = None,
        monty_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.timeout_seconds = timeout_seconds
        self.max_memory_mb = max_memory_mb
        self.max_memory_bytes = max_memory_mb * 1024 * 1024
        self._explicit_binary_path = binary_path
        self._monty_factory = monty_factory

    def build_host_capabilities(
        self, allowed_capabilities: set[str], audit_log: list[str]
    ) -> dict[str, Callable[..., Any]]:
        """Expose ONLY explicitly permitted host I/O functions anchored to canonical ${workspace}."""
        host_fns: dict[str, Callable[..., Any]] = {}

        if "fs:read_workspace" in allowed_capabilities:

            def read_workspace(rel_path: str) -> str:
                audit_log.append(f"fs:read_workspace({rel_path})")
                target = resolve_within_workspace(self.workspace, rel_path)
                if not target.is_file():
                    raise FileNotFoundError(f"File not found in workspace: {rel_path}")
                size = target.stat().st_size
                if size > MAX_HOST_IO_BYTES:
                    raise ValueError(
                        f"File exceeds sandbox read limit ({size} > {MAX_HOST_IO_BYTES} bytes)."
                    )
                return target.read_text(encoding="utf-8")

            host_fns["read_workspace"] = read_workspace

        if "fs:write_workspace" in allowed_capabilities:

            def write_workspace(rel_path: str, content: str) -> str:
                audit_log.append(f"fs:write_workspace({rel_path})")
                if not isinstance(content, str):
                    raise TypeError("write_workspace content must be a string.")
                encoded = content.encode("utf-8")
                if len(encoded) > MAX_HOST_IO_BYTES:
                    raise ValueError(
                        f"Content exceeds sandbox write limit ({len(encoded)} > {MAX_HOST_IO_BYTES} bytes)."
                    )
                target = resolve_within_workspace(self.workspace, rel_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(encoded)
                return f"wrote {len(encoded)} bytes to {target.relative_to(self.workspace)}"

            host_fns["write_workspace"] = write_workspace

        if "fs:list_workspace" in allowed_capabilities:

            def list_workspace(rel_path: str = ".") -> list[str]:
                audit_log.append(f"fs:list_workspace({rel_path})")
                target = resolve_within_workspace(self.workspace, rel_path)
                if not target.is_dir():
                    return []
                entries: list[str] = []
                for item in sorted(target.iterdir(), key=lambda p: p.name):
                    try:
                        resolve_within_workspace(self.workspace, item)
                        entries.append(item.name)
                    except Exception:
                        continue
                return entries

            host_fns["list_workspace"] = list_workspace

        return host_fns

    def execute(
        self,
        *,
        code: str,
        inputs: dict[str, Any],
        allowed_capabilities: set[str],
    ) -> SandboxResult:
        """Execute custom tool code in pydantic-monty with zero direct OS/network/fs access."""
        audit_log: list[str] = []
        external_functions = self.build_host_capabilities(allowed_capabilities, audit_log)
        pinned_binary = resolve_monty_binary(self._explicit_binary_path)

        monty_cls = self._monty_factory
        if monty_cls is None:
            try:
                from pydantic_monty import Monty

                monty_cls = Monty
            except ImportError as exc:
                raise SandboxExecutionError(
                    "pydantic-monty is required to execute custom tools safely."
                ) from exc

        try:
            if hasattr(monty_cls, "checkout"):
                # pydantic-monty >= 1.x pool/session API
                pool_limits = {
                    "max_feed_duration_secs": self.timeout_seconds,
                    "max_memory": self.max_memory_bytes,
                }
                with monty_cls(
                    binary_path=str(pinned_binary),
                    min_processes=1,
                    max_processes=1,
                ) as pool:
                    with pool.checkout(limits=pool_limits) as session:
                        output = session.feed_run(
                            code,
                            inputs=inputs,
                            external_lookup=external_functions or None,
                        )
            else:
                # Legacy pydantic-monty 0.x API and deterministic test doubles
                sandbox = monty_cls(
                    code,
                    inputs=list(inputs.keys()),
                    external_functions=list(external_functions.keys()),
                    binary_path=str(pinned_binary),
                )
                limits = {
                    "max_duration_secs": self.timeout_seconds,
                    "max_memory": self.max_memory_bytes,
                }
                output = sandbox.run(
                    inputs=inputs,
                    external_functions=external_functions,
                    limits=limits,
                )
            return SandboxResult(output=output, capabilities_used=audit_log)
        except TimeoutError as exc:
            raise SandboxExecutionError(
                f"Custom tool timed out after {self.timeout_seconds:.1f}s."
            ) from exc
        except Exception as exc:
            exc_msg = str(exc)
            if "TimeoutError" in exc_msg or "time limit exceeded" in exc_msg.lower():
                raise SandboxExecutionError(
                    f"Custom tool timed out after {self.timeout_seconds:.1f}s."
                ) from exc
            raise SandboxExecutionError(f"Sandboxed tool execution failed: {exc}") from exc
