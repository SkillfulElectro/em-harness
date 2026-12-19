"""Cross-platform CPU & GPU thermal monitoring and hysteresis pause guard."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from em_harness.config import HarnessSettings

SensorKind = Literal["cpu", "gpu"]

_MIN_VALID_TEMP_C = 0.5
_MAX_VALID_TEMP_C = 150.0

_GPU_HWMON_DRIVERS = frozenset(
    {
        "amdgpu",
        "radeon",
        "nouveau",
        "nvidia",
        "i915",
        "xe",
    }
)

_CPU_HWMON_HINTS = (
    "coretemp",
    "k10temp",
    "zenpower",
    "cpu",
    "pkg",
    "tctl",
    "tdie",
    "acpitz",
    "soc_thermal",
    "arm_scmi",
    "thinkpad",
    "dell_smm",
    "asus",
    "nct",
    "it87",
    "fam15h",
    "pch",
)

_CPU_THERMAL_ZONE_HINTS = (
    "cpu",
    "x86_pkg",
    "pkg",
    "core",
    "soc",
    "acpitz",
    "tcpu",
    "k10",
    "gpu",
)


@dataclass(frozen=True)
class ThermalReading:
    """A single CPU or GPU temperature measurement in degrees Celsius."""

    kind: SensorKind
    label: str
    temp_c: float
    source: str


@dataclass(frozen=True)
class ThermalSnapshot:
    """Point-in-time collection of all detected CPU and GPU temperatures."""

    readings: tuple[ThermalReading, ...]
    timestamp: float

    @property
    def max_reading(self) -> ThermalReading | None:
        if not self.readings:
            return None
        return max(self.readings, key=lambda r: r.temp_c)

    @property
    def max_temp_c(self) -> float | None:
        hottest = self.max_reading
        return hottest.temp_c if hottest is not None else None

    @property
    def max_cpu_temp_c(self) -> float | None:
        cpus = [r.temp_c for r in self.readings if r.kind == "cpu"]
        return max(cpus) if cpus else None

    @property
    def max_gpu_temp_c(self) -> float | None:
        gpus = [r.temp_c for r in self.readings if r.kind == "gpu"]
        return max(gpus) if gpus else None

    def hot_readings(self, threshold_c: float) -> tuple[ThermalReading, ...]:
        return tuple(r for r in self.readings if r.temp_c >= threshold_c)

    def format_summary(self) -> str:
        if not self.readings:
            return "No CPU/GPU temperature sensors detected."
        parts: list[str] = []
        if self.max_cpu_temp_c is not None:
            parts.append(f"CPU max {self.max_cpu_temp_c:.1f}°C")
        if self.max_gpu_temp_c is not None:
            parts.append(f"GPU max {self.max_gpu_temp_c:.1f}°C")
        hottest = self.max_reading
        if hottest is not None:
            parts.append(f"hottest: {hottest.label} ({hottest.temp_c:.1f}°C)")
        return " | ".join(parts)


@dataclass(frozen=True)
class ThermalPauseStatus:
    """Status payload emitted when ThermalGuard pauses, polls, or resumes."""

    paused: bool
    trigger_reading: ThermalReading | None
    hottest_reading: ThermalReading | None
    pause_temp_c: float
    resume_temp_c: float
    elapsed_seconds: float
    snapshot: ThermalSnapshot


def _is_valid_temp(temp_c: float) -> bool:
    return _MIN_VALID_TEMP_C <= temp_c <= _MAX_VALID_TEMP_C


def _subprocess_no_window_kwargs() -> dict[str, object]:
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if creationflags:
            return {"creationflags": creationflags}
    return {}


def _read_linux_hwmon(sysfs_root: Path = Path("/sys/class/hwmon")) -> list[ThermalReading]:
    """Read CPU and GPU temperatures from Linux sysfs hwmon."""
    if not sysfs_root.is_dir():
        return []
    readings: list[ThermalReading] = []
    try:
        hwmon_dirs = sorted(sysfs_root.iterdir(), key=lambda p: p.name)
    except OSError:
        return []

    for hw_dir in hwmon_dirs:
        if not hw_dir.is_dir():
            continue
        name_file = hw_dir / "name"
        try:
            driver = name_file.read_text(encoding="utf-8", errors="ignore").strip().lower()
        except OSError:
            driver = ""
        if not driver:
            continue

        if driver in _GPU_HWMON_DRIVERS:
            kind: SensorKind = "gpu"
        elif any(hint in driver for hint in _CPU_HWMON_HINTS):
            kind = "cpu"
        else:
            continue

        try:
            temp_inputs = sorted(hw_dir.glob("temp*_input"), key=lambda p: p.name)
        except OSError:
            continue

        for tfile in temp_inputs:
            try:
                raw = tfile.read_text(encoding="utf-8", errors="ignore").strip()
                temp_c = float(raw) / 1000.0
            except (OSError, ValueError):
                continue
            if not _is_valid_temp(temp_c):
                continue

            prefix = tfile.name[: -len("_input")]
            label_file = hw_dir / f"{prefix}_label"
            sensor_label = ""
            try:
                if label_file.is_file():
                    sensor_label = label_file.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                sensor_label = ""
            full_label = f"{driver}:{sensor_label}" if sensor_label else f"{driver}:{prefix}"
            readings.append(
                ThermalReading(
                    kind=kind,
                    label=full_label,
                    temp_c=round(temp_c, 2),
                    source="sysfs:hwmon",
                )
            )
    return readings


def _read_linux_thermal_zones(
    thermal_root: Path = Path("/sys/class/thermal"),
) -> list[ThermalReading]:
    """Read CPU/GPU thermal zones from Linux /sys/class/thermal."""
    if not thermal_root.is_dir():
        return []
    readings: list[ThermalReading] = []
    try:
        zones = sorted(thermal_root.glob("thermal_zone*"), key=lambda p: p.name)
    except OSError:
        return []

    for zone in zones:
        if not zone.is_dir():
            continue
        try:
            ztype = (zone / "type").read_text(encoding="utf-8", errors="ignore").strip()
            raw = (zone / "temp").read_text(encoding="utf-8", errors="ignore").strip()
            temp_c = float(raw) / 1000.0
        except (OSError, ValueError):
            continue
        if not _is_valid_temp(temp_c):
            continue
        ztype_low = ztype.lower()
        if "gpu" in ztype_low:
            kind: SensorKind = "gpu"
        elif any(hint in ztype_low for hint in _CPU_THERMAL_ZONE_HINTS):
            kind = "cpu"
        else:
            continue
        label = ztype or zone.name
        readings.append(
            ThermalReading(
                kind=kind,
                label=label,
                temp_c=round(temp_c, 2),
                source="sysfs:thermal_zone",
            )
        )
    return readings


def _read_nvidia_smi() -> list[ThermalReading]:
    """Read all NVIDIA GPU temperatures via nvidia-smi (Linux & Windows)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=index,name,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
            **_subprocess_no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    readings: list[ThermalReading] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        idx, name, temp_str = parts[0], parts[1], parts[2]
        try:
            temp_c = float(temp_str)
        except ValueError:
            continue
        if not _is_valid_temp(temp_c):
            continue
        label = f"GPU {idx} ({name})" if name else f"GPU {idx}"
        readings.append(
            ThermalReading(
                kind="gpu",
                label=label,
                temp_c=round(temp_c, 2),
                source="nvidia-smi",
            )
        )
    return readings


def _read_rocm_smi() -> list[ThermalReading]:
    """Read AMD GPU temperatures via rocm-smi when available."""
    exe = shutil.which("rocm-smi")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe, "--showtemp", "--json"],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
            **_subprocess_no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    readings: list[ThermalReading] = []
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        return []
    if not isinstance(data, dict):
        return []
    for card_key, card_vals in data.items():
        if not isinstance(card_vals, dict):
            continue
        for metric_name, val in card_vals.items():
            if "temp" not in str(metric_name).lower():
                continue
            try:
                temp_c = float(str(val).strip())
            except ValueError:
                continue
            if not _is_valid_temp(temp_c):
                continue
            readings.append(
                ThermalReading(
                    kind="gpu",
                    label=f"{card_key}:{metric_name}",
                    temp_c=round(temp_c, 2),
                    source="rocm-smi",
                )
            )
    return readings


def _read_windows_wmi() -> list[ThermalReading]:
    """Read CPU/GPU temperatures on Windows via LibreHardwareMonitor/OpenHardwareMonitor/ACPI WMI."""
    if sys.platform != "win32":
        return []
    ps = shutil.which("powershell") or shutil.which("pwsh")
    if not ps:
        return []
    script = (
        "$out = @();"
        "foreach ($ns in @('root/LibreHardwareMonitor','root/OpenHardwareMonitor')) {"
        "  try {"
        "    $sensors = Get-CimInstance -Namespace $ns -ClassName Sensor -ErrorAction Stop | "
        "      Where-Object { $_.SensorType -eq 'Temperature' -and $_.Value -ne $null };"
        "    foreach ($s in $sensors) {"
        "      $id = [string]$s.Identifier;"
        "      $k = if ($id -match 'gpu') { 'gpu' } elseif ($id -match 'cpu') { 'cpu' } else { '' };"
        "      if ($k -ne '') { $out += [PSCustomObject]@{ kind=$k; label=[string]$s.Name; temp=[double]$s.Value; src=$ns } }"
        "    }"
        "    if ($out.Count -gt 0) { break }"
        "  } catch {}"
        "}"
        "if ($out.Count -eq 0) {"
        "  try {"
        "    $zones = Get-CimInstance -Namespace 'root/wmi' -ClassName MSAcpi_ThermalZoneTemperature -ErrorAction Stop;"
        "    foreach ($z in $zones) {"
        "      $c = ([double]$z.CurrentTemperature / 10.0) - 273.15;"
        "      $out += [PSCustomObject]@{ kind='cpu'; label=[string]$z.InstanceName; temp=$c; src='wmi:acpi' }"
        "    }"
        "  } catch {}"
        "}"
        "$out | ConvertTo-Json -Compress"
    )
    try:
        proc = subprocess.run(
            [ps, "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
            **_subprocess_no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        parsed = json.loads(proc.stdout)
    except ValueError:
        return []
    items = [parsed] if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
    readings: list[ThermalReading] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        kind_raw = str(item.get("kind", "")).lower()
        if kind_raw not in ("cpu", "gpu"):
            continue
        try:
            temp_c = float(item.get("temp", 0.0))
        except (TypeError, ValueError):
            continue
        if not _is_valid_temp(temp_c):
            continue
        readings.append(
            ThermalReading(
                kind="gpu" if kind_raw == "gpu" else "cpu",
                label=str(item.get("label") or kind_raw.upper()),
                temp_c=round(temp_c, 2),
                source=str(item.get("src") or "wmi"),
            )
        )
    return readings


def _read_macos_sensors() -> list[ThermalReading]:
    """Read CPU temperature on macOS via osx-cpu-temp when installed."""
    if sys.platform != "darwin":
        return []
    exe = shutil.which("osx-cpu-temp")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*°?\s*C", proc.stdout, flags=re.IGNORECASE)
    if not match:
        return []
    try:
        temp_c = float(match.group(1))
    except ValueError:
        return []
    if not _is_valid_temp(temp_c):
        return []
    return [
        ThermalReading(
            kind="cpu",
            label="CPU",
            temp_c=round(temp_c, 2),
            source="osx-cpu-temp",
        )
    ]


def _read_psutil_fallback() -> list[ThermalReading]:
    """Optional psutil fallback if psutil is installed in the user's Python environment."""
    try:
        import psutil  # type: ignore[import-not-found]
    except Exception:
        return []
    sensors_fn = getattr(psutil, "sensors_temperatures", None)
    if not callable(sensors_fn):
        return []
    try:
        data = sensors_fn(fahrenheit=False) or {}
    except Exception:
        return []

    readings: list[ThermalReading] = []
    for chip, entries in data.items():
        chip_low = str(chip).lower()
        if chip_low in _GPU_HWMON_DRIVERS or "gpu" in chip_low:
            kind: SensorKind = "gpu"
        elif any(hint in chip_low for hint in _CPU_HWMON_HINTS):
            kind = "cpu"
        else:
            continue
        for idx, entry in enumerate(entries):
            cur = getattr(entry, "current", None)
            if cur is None:
                continue
            try:
                temp_c = float(cur)
            except (TypeError, ValueError):
                continue
            if not _is_valid_temp(temp_c):
                continue
            lbl = getattr(entry, "label", "") or f"temp{idx}"
            readings.append(
                ThermalReading(
                    kind=kind,
                    label=f"{chip}:{lbl}",
                    temp_c=round(temp_c, 2),
                    source="psutil",
                )
            )
    return readings


def read_system_temperatures() -> ThermalSnapshot:
    """Collect current temperatures from all detected CPU and GPU sensors."""
    readings: list[ThermalReading] = []

    # 1. NVIDIA GPUs (cross-platform: Linux, Windows)
    readings.extend(_read_nvidia_smi())

    # 2. Platform-native sensors
    if sys.platform.startswith("linux"):
        hwmon = _read_linux_hwmon()
        readings.extend(hwmon)
        if not any(r.kind == "cpu" for r in hwmon):
            readings.extend(_read_linux_thermal_zones())
        if not any(r.kind == "gpu" for r in readings):
            readings.extend(_read_rocm_smi())
    elif sys.platform == "win32":
        readings.extend(_read_windows_wmi())
    elif sys.platform == "darwin":
        readings.extend(_read_macos_sensors())

    # 3. Optional psutil fallback when no CPU sensors were detected
    if not any(r.kind == "cpu" for r in readings):
        readings.extend(_read_psutil_fallback())

    return ThermalSnapshot(readings=tuple(readings), timestamp=time.time())


class ThermalGuard:
    """Async thermal throttle guard with hysteresis (pause >= pause_c, resume <= resume_c)."""

    def __init__(
        self,
        *,
        get_settings: Callable[[], HarnessSettings] | None = None,
        enabled: bool = False,
        pause_temp_c: float = 85.0,
        resume_temp_c: float = 70.0,
        poll_interval_seconds: float = 5.0,
        reader: Callable[[], ThermalSnapshot] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._get_settings = get_settings
        self._enabled = bool(enabled)
        self._pause_temp_c = float(pause_temp_c)
        self._resume_temp_c = float(resume_temp_c)
        self._poll_interval_seconds = max(0.05, float(poll_interval_seconds))
        self._reader = reader or read_system_temperatures
        self._sleep_fn = sleep_fn or asyncio.sleep

    def is_enabled(self) -> bool:
        if self._get_settings is not None:
            return bool(self._get_settings().thermal_guard_enabled)
        return self._enabled

    def thresholds(self) -> tuple[float, float, float]:
        """Return (pause_temp_c, resume_temp_c, poll_interval_seconds)."""
        if self._get_settings is not None:
            cfg = self._get_settings()
            pause_c = float(cfg.thermal_pause_temp_c)
            resume_c = float(cfg.thermal_resume_temp_c)
            poll_s = max(0.05, float(cfg.thermal_poll_interval_seconds))
        else:
            pause_c = self._pause_temp_c
            resume_c = self._resume_temp_c
            poll_s = self._poll_interval_seconds
        if resume_c >= pause_c:
            resume_c = max(10.0, pause_c - 1.0)
        return pause_c, resume_c, poll_s

    def read_snapshot(self) -> ThermalSnapshot:
        return self._reader()

    async def _read_snapshot_async(self) -> ThermalSnapshot:
        if self._reader is read_system_temperatures:
            return await asyncio.to_thread(self._reader)
        return self._reader()

    async def wait_if_overheated(
        self,
        *,
        on_status: Callable[[ThermalPauseStatus], None] | None = None,
    ) -> float:
        """Pause execution if any CPU or GPU is >= pause_temp_c until all are <= resume_temp_c.

        Returns the total number of seconds spent paused (0.0 if not triggered or disabled).
        """
        if not self.is_enabled():
            return 0.0

        pause_c, resume_c, poll_s = self.thresholds()
        snapshot = await self._read_snapshot_async()
        hottest = snapshot.max_reading
        if hottest is None or hottest.temp_c < pause_c:
            return 0.0

        trigger = hottest
        started = time.monotonic()

        if on_status is not None:
            on_status(
                ThermalPauseStatus(
                    paused=True,
                    trigger_reading=trigger,
                    hottest_reading=hottest,
                    pause_temp_c=pause_c,
                    resume_temp_c=resume_c,
                    elapsed_seconds=0.0,
                    snapshot=snapshot,
                )
            )

        while True:
            await self._sleep_fn(poll_s)
            elapsed = max(0.0, time.monotonic() - started)

            # Allow user to disable or adjust Thermal Guard live while paused
            if not self.is_enabled():
                if on_status is not None:
                    on_status(
                        ThermalPauseStatus(
                            paused=False,
                            trigger_reading=trigger,
                            hottest_reading=hottest,
                            pause_temp_c=pause_c,
                            resume_temp_c=resume_c,
                            elapsed_seconds=elapsed,
                            snapshot=snapshot,
                        )
                    )
                return elapsed

            pause_c, resume_c, poll_s = self.thresholds()
            snapshot = await self._read_snapshot_async()
            hottest = snapshot.max_reading

            if hottest is None or hottest.temp_c <= resume_c:
                if on_status is not None:
                    on_status(
                        ThermalPauseStatus(
                            paused=False,
                            trigger_reading=trigger,
                            hottest_reading=hottest,
                            pause_temp_c=pause_c,
                            resume_temp_c=resume_c,
                            elapsed_seconds=elapsed,
                            snapshot=snapshot,
                        )
                    )
                return elapsed

            if on_status is not None:
                on_status(
                    ThermalPauseStatus(
                        paused=True,
                        trigger_reading=trigger,
                        hottest_reading=hottest,
                        pause_temp_c=pause_c,
                        resume_temp_c=resume_c,
                        elapsed_seconds=elapsed,
                        snapshot=snapshot,
                    )
                )


__all__ = [
    "SensorKind",
    "ThermalGuard",
    "ThermalPauseStatus",
    "ThermalReading",
    "ThermalSnapshot",
    "read_system_temperatures",
]
