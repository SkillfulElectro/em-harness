import asyncio
import json
import sys
from pathlib import Path

import pytest

from em_harness.mcp.client import MCPStdioClient
from em_harness.modes.manager import ModeManager
from em_harness.security.secrets import SecretVault
from em_harness.versioning.git_store import DulwichConfigStore


def make_manager(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    return ModeManager(harness_home=home, workspace=tmp_path, vault=SecretVault(),
                       git_store=DulwichConfigStore(home))


def test_json_replacement_validates_before_saving(tmp_path):
    manager = make_manager(tmp_path)
    name = manager.active_mode.metadata.name
    config = {'mcpServers': {'memory': {'command': 'npx', 'args': ['-y', '@modelcontextprotocol/server-memory']}}}
    manager.replace_mode_mcp_servers(name, config)
    assert manager.load_mode(name).mcp_servers['memory'].args == config['mcpServers']['memory']['args']
    with pytest.raises(ValueError):
        manager.replace_mode_mcp_servers(name, {'mcpServers': {'invalid': {'command': ''}}})
    assert 'memory' in manager.load_mode(name).mcp_servers
    manager.replace_mode_mcp_servers(name, {'mcpServers': {}})
    assert not manager.load_mode(name).mcp_servers


@pytest.mark.asyncio
async def test_frozen_subprocess_restores_library_path(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setenv('LD_LIBRARY_PATH', '/bundle')
    monkeypatch.setenv('LD_LIBRARY_PATH_ORIG', '/host')
    client = MCPStdioClient(name='test', command=sys.executable, args=['-c', 'import os; print(os.environ.get("LD_LIBRARY_PATH"), flush=True)'], env={}, cwd=str(tmp_path))
    try:
        await client.start()
        assert (await client._proc.stdout.readline()).decode().strip() == '/host'
    finally:
        await client.stop()


def test_mcp_import_in_fresh_process():
    import subprocess
    result = subprocess.run([sys.executable, '-c', 'from em_harness.mcp.client import MCPStdioClient; from em_harness.mcp import MCPServerManager'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
