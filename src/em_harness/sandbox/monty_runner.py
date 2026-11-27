"""Cross-platform Python tool sandboxing via pydantic-monty.

Never uses raw exec()/eval() or RestrictedPython in CPython.
Resolves and pins the bundled monty/monty.exe worker binary in both frozen PyInstaller
builds (sys._MEIPASS) and development environments.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from em_harness.security.paths import resolve_within_workspace


class SandboxExecutionError(RuntimeError):
    """Raised when sandboxed tool execution fails, violates capabilities, or times out."""


@dataclass(slots=True)
class SandboxResult:
    output: Any
    capabilities_used: list[str]


def monty_binary_name() -> str:
    return "monty.exe" if os.name == "nt" else "monty"


def resolve_monty_binary(explicit_path: Path | None = None) -> Path:
    """Resolve and pin the pydantic-monty worker binary across dev and PyInstaller frozen builds."""
    if explicit_path is not None:
        resolved = explicit_path.expanduser().resolve()
        if resolved.is_file():
            return resolved
        raise FileNotFoundError(f"Configured monty binary not found: {resolved}")

    bin_name = monty_binary_name()

    # 1. PyInstaller frozen single-file executable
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

    # 2. Dev mode: locate binary shipped inside pydantic_monty package or PATH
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
                return target.read_text(encoding="utf-8")

            host_fns["read_workspace"] = read_workspace

        if "fs:write_workspace" in allowed_capabilities:

            def write_workspace(rel_path: str, content: str) -> str:
                audit_log.append(f"fs:write_workspace({rel_path})")
                target = resolve_within_workspace(self.workspace, rel_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                return f"wrote {len(content)} bytes to {target.relative_to(self.workspace)}"

            host_fns["write_workspace"] = write_workspace

        if "fs:list_workspace" in allowed_capabilities:

            def list_workspace(rel_path: str = ".") -> list[str]:
                audit_log.append(f"fs:list_workspace({rel_path})")
                target = resolve_within_workspace(self.workspace, rel_path)
                if not target.is_dir():
                    return []
                return sorted(item.name for item in target.iterdir())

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
            raise SandboxExecutionError(f"Sandboxed tool execution failed: {exc}") from exc
