"""Comprehensive verification tests for EM Harness v0.4.2 Thermal Guard."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from em_harness import __version__
from em_harness.config import HarnessSettings, load_settings, save_settings
from em_harness.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition
from em_harness.modes.manager import ModeManager
from em_harness.runtime.thermal import (
    ThermalGuard,
    ThermalPauseStatus,
    ThermalReading,
    ThermalSnapshot,
    _read_linux_hwmon,
    _read_linux_thermal_zones,
)
from em_harness.security.secrets import SecretVault
from em_harness.versioning.git_store import DulwichConfigStore


def test_v042_version_and_default_thermal_settings(tmp_path: Path) -> None:
    assert __version__ == "0.4.4"
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    assert 'version = "0.4.4"' in pyproject.read_text(encoding="utf-8")

    settings = HarnessSettings()
    assert settings.thermal_guard_enabled is False
    assert settings.thermal_pause_temp_c == 85.0
    assert settings.thermal_resume_temp_c == 70.0
    assert settings.thermal_poll_interval_seconds == 5.0

    # Hysteresis invariant: resume must stay strictly below pause
    clamped = HarnessSettings(
        thermal_guard_enabled=True,
        thermal_pause_temp_c=80.0,
        thermal_resume_temp_c=85.0,
    )
    assert clamped.thermal_resume_temp_c < clamped.thermal_pause_temp_c
    assert clamped.thermal_resume_temp_c == 79.0

    # Persistence roundtrip
    home = tmp_path / "harness_home"
    configured = HarnessSettings(
        thermal_guard_enabled=True,
        thermal_pause_temp_c=82.5,
        thermal_resume_temp_c=65.0,
        thermal_poll_interval_seconds=2.5,
    )
    save_settings(configured, harness_home=home)
    loaded = load_settings(home)
    assert loaded.thermal_guard_enabled is True
    assert loaded.thermal_pause_temp_c == 82.5
    assert loaded.thermal_resume_temp_c == 65.0
    assert loaded.thermal_poll_interval_seconds == 2.5


@pytest.mark.asyncio
async def test_thermal_guard_disabled_is_noop() -> None:
    read_calls = 0

    def _reader() -> ThermalSnapshot:
        nonlocal read_calls
        read_calls += 1
        return ThermalSnapshot(
            readings=(ThermalReading(kind="gpu", label="GPU 0", temp_c=99.0, source="test"),),
            timestamp=1.0,
        )

    guard = ThermalGuard(
        enabled=False,
        pause_temp_c=80.0,
        resume_temp_c=65.0,
        reader=_reader,
    )
    waited = await guard.wait_if_overheated()
    assert waited == 0.0
    assert read_calls == 0


@pytest.mark.asyncio
async def test_thermal_guard_hysteresis_waits_until_all_cpu_and_gpu_cool() -> None:
    """When any GPU or CPU hits pause_temp_c, guard pauses until ALL sensors <= resume_temp_c."""
    snapshots = iter(
        [
            # 1. Initial check: GPU 0 spikes to 86°C (>= 85°C pause threshold) -> triggers pause
            ThermalSnapshot(
                readings=(
                    ThermalReading(kind="cpu", label="CPU Pkg", temp_c=74.0, source="test"),
                    ThermalReading(kind="gpu", label="GPU 0", temp_c=86.0, source="test"),
                ),
                timestamp=1.0,
            ),
            # 2. Poll 1: GPU 0 drops to 78°C (below pause, still above 70°C resume) -> stay paused
            ThermalSnapshot(
                readings=(
                    ThermalReading(kind="cpu", label="CPU Pkg", temp_c=75.0, source="test"),
                    ThermalReading(kind="gpu", label="GPU 0", temp_c=78.0, source="test"),
                ),
                timestamp=2.0,
            ),
            # 3. Poll 2: GPU 0 cooled to 68°C, BUT CPU is still 72°C (> 70°C resume) -> stay paused
            ThermalSnapshot(
                readings=(
                    ThermalReading(kind="cpu", label="CPU Pkg", temp_c=72.0, source="test"),
                    ThermalReading(kind="gpu", label="GPU 0", temp_c=68.0, source="test"),
                ),
                timestamp=3.0,
            ),
            # 4. Poll 3: Both CPU (69°C) and GPU (66°C) are <= 70°C -> resume!
            ThermalSnapshot(
                readings=(
                    ThermalReading(kind="cpu", label="CPU Pkg", temp_c=69.0, source="test"),
                    ThermalReading(kind="gpu", label="GPU 0", temp_c=66.0, source="test"),
                ),
                timestamp=4.0,
            ),
        ]
    )

    sleeps: list[float] = []
    statuses: list[ThermalPauseStatus] = []

    async def _fake_sleep(secs: float) -> None:
        sleeps.append(secs)

    guard = ThermalGuard(
        enabled=True,
        pause_temp_c=85.0,
        resume_temp_c=70.0,
        poll_interval_seconds=2.0,
        reader=lambda: next(snapshots),
        sleep_fn=_fake_sleep,
    )

    await guard.wait_if_overheated(on_status=statuses.append)

    assert len(sleeps) == 3
    assert all(s == 2.0 for s in sleeps)
    assert statuses[0].paused is True
    assert statuses[0].trigger_reading is not None
    assert statuses[0].trigger_reading.label == "GPU 0"
    assert statuses[-1].paused is False
    assert statuses[-1].hottest_reading is not None
    assert statuses[-1].hottest_reading.temp_c == 69.0


@pytest.mark.asyncio
async def test_thermal_guard_resumes_immediately_if_disabled_live() -> None:
    cfg = HarnessSettings(
        thermal_guard_enabled=True,
        thermal_pause_temp_c=80.0,
        thermal_resume_temp_c=65.0,
        thermal_poll_interval_seconds=1.0,
    )
    statuses: list[ThermalPauseStatus] = []

    async def _sleep_and_disable(_secs: float) -> None:
        nonlocal cfg
        cfg = cfg.model_copy(update={"thermal_guard_enabled": False})

    hot = ThermalSnapshot(
        readings=(ThermalReading(kind="cpu", label="CPU", temp_c=90.0, source="test"),),
        timestamp=1.0,
    )
    guard = ThermalGuard(
        get_settings=lambda: cfg,
        reader=lambda: hot,
        sleep_fn=_sleep_and_disable,
    )
    await guard.wait_if_overheated(on_status=statuses.append)
    assert statuses[0].paused is True
    assert statuses[-1].paused is False


def test_linux_sysfs_hwmon_and_thermal_zone_parsing(tmp_path: Path) -> None:
    hwmon_root = tmp_path / "hwmon"
    cpu_dir = hwmon_root / "hwmon0"
    cpu_dir.mkdir(parents=True)
    (cpu_dir / "name").write_text("coretemp\n", encoding="utf-8")
    (cpu_dir / "temp1_label").write_text("Package id 0\n", encoding="utf-8")
    (cpu_dir / "temp1_input").write_text("73500\n", encoding="utf-8")

    gpu_dir = hwmon_root / "hwmon1"
    gpu_dir.mkdir(parents=True)
    (gpu_dir / "name").write_text("amdgpu\n", encoding="utf-8")
    (gpu_dir / "temp1_label").write_text("edge\n", encoding="utf-8")
    (gpu_dir / "temp1_input").write_text("88000\n", encoding="utf-8")

    readings = _read_linux_hwmon(hwmon_root)
    assert len(readings) == 2
    by_kind = {r.kind: r for r in readings}
    assert by_kind["cpu"].temp_c == 73.5
    assert "Package id 0" in by_kind["cpu"].label
    assert by_kind["gpu"].temp_c == 88.0
    assert "amdgpu:edge" == by_kind["gpu"].label

    tz_root = tmp_path / "thermal"
    tz0 = tz_root / "thermal_zone0"
    tz0.mkdir(parents=True)
    (tz0 / "type").write_text("x86_pkg_temp\n", encoding="utf-8")
    (tz0 / "temp").write_text("64000\n", encoding="utf-8")
    tz_readings = _read_linux_thermal_zones(tz_root)
    assert len(tz_readings) == 1
    assert tz_readings[0].kind == "cpu"
    assert tz_readings[0].temp_c == 64.0


class _DummyProvider(LLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        super().__init__(base_url="http://localhost", model="dummy", api_key="")
        self._responses = list(responses)
        self.calls = 0

    def build_request(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        return ("http://localhost", {}, {})

    def parse_response(self, data: dict[str, Any]) -> LLMResponse:
        return LLMResponse(content="")

    async def complete(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_mode_manager_run_agent_turn_pauses_on_overheat(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    ws.mkdir()
    vault = SecretVault()
    git_store = DulwichConfigStore(home)
    mgr = ModeManager(harness_home=home, workspace=ws, vault=vault, git_store=git_store)
    mgr.conversation.append(Message(role="user", content="hello"))

    events: list[str] = []
    temps = iter([87.0, 68.0])

    def _reader() -> ThermalSnapshot:
        t = next(temps, 60.0)
        return ThermalSnapshot(
            readings=(ThermalReading(kind="gpu", label="GPU 0", temp_c=t, source="test"),),
            timestamp=1.0,
        )

    async def _sleep(_s: float) -> None:
        events.append("cooled_sleep")

    guard = ThermalGuard(
        enabled=True,
        pause_temp_c=85.0,
        resume_temp_c=70.0,
        poll_interval_seconds=1.0,
        reader=_reader,
        sleep_fn=_sleep,
    )
    provider = _DummyProvider([LLMResponse(content="All good!")])
    statuses: list[ThermalPauseStatus] = []

    res = await mgr.run_agent_turn(
        provider=provider,
        stream=False,
        thermal_guard=guard,
        on_thermal_status=statuses.append,
    )
    assert res.final_text == "All good!"
    assert provider.calls == 1
    assert events == ["cooled_sleep"]
    assert statuses[0].paused is True
    assert statuses[-1].paused is False


@pytest.mark.asyncio
async def test_tui_thermal_slash_command_and_settings_modal(tmp_path: Path) -> None:
    from textual.widgets import Checkbox, Input

    from em_harness.tui.app import EMHarnessApp
    from em_harness.tui.modals import SettingsModal

    ws = tmp_path / "ws"
    ws.mkdir()
    home = tmp_path / "home"
    app = EMHarnessApp(workspace=ws, harness_home=home)

    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.settings.thermal_guard_enabled is False

        await app._handle_slash_command("/thermal 82 65 3")
        await pilot.pause()
        assert app.settings.thermal_guard_enabled is True
        assert app.settings.thermal_pause_temp_c == 82.0
        assert app.settings.thermal_resume_temp_c == 65.0
        assert app.settings.thermal_poll_interval_seconds == 3.0
        assert app.settings.effective_api_delay_bounds() == (0.0, 0.0)
        pacer_when_on = app._sync_api_pacer()
        assert pacer_when_on.min_delay_seconds == 0.0
        assert pacer_when_on.max_delay_seconds == 0.0

        await app._handle_slash_command("/thermal off")
        await pilot.pause()
        assert app.settings.thermal_guard_enabled is False
        assert app.settings.effective_api_delay_bounds() == (
            app.settings.api_delay_min_seconds,
            app.settings.api_delay_max_seconds,
        )
        pacer_when_off = app._sync_api_pacer()
        assert pacer_when_off.min_delay_seconds == app.settings.api_delay_min_seconds
        assert pacer_when_off.max_delay_seconds == app.settings.api_delay_max_seconds

        # Open SettingsModal and verify thermal inputs exist and save cleanly
        app.action_open_settings()
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, SettingsModal)
        modal.query_one("#set-thermal-guard-enabled", Checkbox).value = True
        modal.query_one("#set-thermal-pause-temp", Input).value = "84"
        modal.query_one("#set-thermal-resume-temp", Input).value = "66"
        modal.query_one("#set-thermal-poll-interval", Input).value = "4"
        await pilot.click("#save")
        await pilot.pause()

        assert app.settings.thermal_guard_enabled is True
        assert app.settings.thermal_pause_temp_c == 84.0
        assert app.settings.thermal_resume_temp_c == 66.0
        assert app.settings.thermal_poll_interval_seconds == 4.0
