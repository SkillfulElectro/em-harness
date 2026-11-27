"""Safe stdio MCP client using argument arrays (NEVER shell interpolation)."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from em_harness.security.sanitizer import sanitize_terminal_text


class MCPStdioClient:
    """Spawns a local MCP server directly via create_subprocess_exec (shell=False)."""

    def __init__(
        self,
        *,
        name: str,
        command: str,
        args: list[str],
        env: dict[str, str],
        cwd: str,
    ) -> None:
        self.name = name
        self.command = command
        self.args = args
        self.env = env
        self.cwd = cwd
        self._proc: asyncio.subprocess.Process | None = None
        self._req_id = 0

    async def start(self) -> None:
        merged_env = dict(os.environ)
        merged_env.update(self.env)
        # Strictly argument-array exec (equivalent to subprocess shell=False)
        self._proc = await asyncio.create_subprocess_exec(
            self.command,
            *self.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.cwd,
            env=merged_env,
        )

    async def send_request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self._proc or not self._proc.stdin or not self._proc.stdout:
            raise RuntimeError(f"MCP server {self.name!r} is not running.")
        self._req_id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
            "params": params or {},
        }
        wire = (json.dumps(payload) + "\n").encode("utf-8")
        self._proc.stdin.write(wire)
        await self._proc.stdin.drain()
        line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=15.0)
        if not line:
            raise RuntimeError(f"MCP server {self.name!r} closed stdout unexpectedly.")
        parsed = json.loads(line.decode("utf-8", errors="replace"))
        if isinstance(parsed, dict) and "result" in parsed:
            text = json.dumps(parsed["result"])
            return {"result": sanitize_terminal_text(text)}
        return parsed

    async def stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                self._proc.kill()
                await self._proc.wait()
        self._proc = None
