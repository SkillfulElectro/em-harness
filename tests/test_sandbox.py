"""Tests for pydantic-monty sandboxing, host capability enforcement, and PyInstaller pinning."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from em_harness.sandbox.monty_runner import (
    MontySandboxRunner,
    SandboxExecutionError,
    monty_binary_name,
    resolve_monty_binary,
)
from em_harness.security.paths import PathSecurityError


class _FakeMonty:
    """Deterministic double validating binary_path, limits, and host capability isolation."""

    last_init: dict[str, Any] = {}
    last_limits: dict[str, Any] = {}

    def __init__(
        self,
        code: str,
        *,
        inputs: list[str],
        external_functions: list[str],
        binary_path: str,
    ) -> None:
        self.code = code
        self.external_functions = external_functions
        _FakeMonty.last_init = {
            "inputs": inputs,
            "external_functions": external_functions,
            "binary_path": binary_path,
        }

    def run(
        self,
        *,
        inputs: dict[str, Any],
        external_functions: dict[str, Any],
        limits: dict[str, Any],
    ) -> Any:
        _FakeMonty.last_limits = limits
        if "while True:" in self.code:
            raise TimeoutError("execution exceeded max_duration_secs")
        if "import os" in self.code:
            raise PermissionError("direct OS access is disabled inside pydantic-monty")
        if "read_workspace" in external_functions and "path" in inputs:
            return external_functions["read_workspace"](inputs["path"])
        return {"ok": True}


def test_sandbox_enforces_capabilities_limits_and_workspace_boundary(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("safe workspace data", encoding="utf-8")

    fake_bin = tmp_path / monty_binary_name()
    fake_bin.write_text("binary", encoding="utf-8")

    runner = MontySandboxRunner(
        workspace=ws,
        timeout_seconds=2.5,
        max_memory_mb=32,
        binary_path=fake_bin,
        monty_factory=_FakeMonty,
    )

    result = runner.execute(
        code="read_workspace(path)",
        inputs={"path": "hello.txt"},
        allowed_capabilities={"fs:read_workspace"},
    )
    assert result.output == "safe workspace data"
    assert _FakeMonty.last_init["binary_path"] == str(fake_bin.resolve())
    assert _FakeMonty.last_limits["max_duration_secs"] == 2.5
    assert _FakeMonty.last_limits["max_memory"] == 32 * 1024 * 1024

    # Attempting traversal inside injected host capability MUST fail
    with pytest.raises(SandboxExecutionError) as exc_info:
        runner.execute(
            code="read_workspace(path)",
            inputs={"path": "../../etc/passwd"},
            allowed_capabilities={"fs:read_workspace"},
        )
    assert isinstance(exc_info.value.__cause__, PathSecurityError)

    # Timeout enforcement
    with pytest.raises(SandboxExecutionError, match="timed out"):
        runner.execute(code="while True: pass", inputs={}, allowed_capabilities=set())

    # Direct OS import blocked
    with pytest.raises(SandboxExecutionError, match="direct OS access"):
        runner.execute(code="import os", inputs={}, allowed_capabilities=set())


def test_frozen_pyinstaller_resolves_meipass_monty_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meipass_dir = tmp_path / "meipass"
    meipass_dir.mkdir()
    bundled = meipass_dir / monty_binary_name()
    bundled.write_text("bundled-worker", encoding="utf-8")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass_dir), raising=False)

    resolved = resolve_monty_binary()
    assert resolved == bundled.resolve()
