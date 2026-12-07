"""Zero-dependency memory monitor and idle resource unloader.

Keeps EM Harness extremely lightweight by:
  - Releasing inactive mode bundles and lazy MontySandboxRunner instances.
  - Trimming verbose `thinking` strings from older in-memory turns (still preserved on disk).
  - Running explicit Python garbage collection when switching modes, sessions, or compacting.
  - Measuring process RSS using stdlib only (no psutil bloat).
"""

from __future__ import annotations

import gc
import os
import sys
from dataclasses import dataclass
from typing import Any

from em_harness.llm.base import Message


@dataclass(slots=True)
class MemoryReport:
    rss_mb: float
    thinking_turns_trimmed: int
    unloaded_subsystems: list[str]
    gc_collected: int


def get_process_rss_mb() -> float:
    """Return current process resident set size in MiB using stdlib only."""
    # Linux: /proc/self/statm gives exact current RSS pages
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/statm", encoding="utf-8") as fh:
                parts = fh.read().split()
            if len(parts) >= 2:
                rss_pages = int(parts[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                return round((rss_pages * page_size) / (1024 * 1024), 2)
        except Exception:
            pass

    # Windows: ctypes GetProcessMemoryInfo (zero external packages)
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            windll = getattr(ctypes, "windll", None)
            if windll is not None:
                handle = windll.kernel32.GetCurrentProcess()
                if windll.psapi.GetProcessMemoryInfo(
                    handle, ctypes.byref(counters), counters.cb
                ):
                    return round(counters.WorkingSetSize / (1024 * 1024), 2)
        except Exception:
            pass

    # macOS / POSIX fallback via stdlib resource
    try:
        import resource

        ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux/BSD report KiB
        divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
        return round(ru_maxrss / divisor, 2)
    except Exception:
        return 0.0


class MemoryManager:
    """Actively unloads idle subsystems and trims transient in-memory buffers."""

    def __init__(self, *, keep_recent_thinking_turns: int = 2) -> None:
        self.keep_recent_thinking_turns = max(0, keep_recent_thinking_turns)

    def prune_old_thinking(self, messages: list[Message]) -> int:
        """Drop verbose reasoning traces from older in-memory turns (disk history retains them)."""
        if not messages:
            return 0
        cutoff = max(0, len(messages) - self.keep_recent_thinking_turns)
        trimmed = 0
        for msg in messages[:cutoff]:
            if msg.thinking:
                msg.thinking = ""
                trimmed += 1
        return trimmed

    def unload_unused(
        self,
        *,
        mode_manager: Any | None = None,
        messages: list[Message] | None = None,
        extra_releasers: list[tuple[str, Any]] | None = None,
    ) -> MemoryReport:
        """Release unused objects/caches and run garbage collection."""
        unloaded: list[str] = []

        if mode_manager is not None and hasattr(mode_manager, "unload_idle_resources"):
            unloaded.extend(mode_manager.unload_idle_resources())

        if extra_releasers:
            for label, fn in extra_releasers:
                try:
                    if fn():
                        unloaded.append(label)
                except Exception:
                    continue

        trimmed = self.prune_old_thinking(messages) if messages is not None else 0
        collected = gc.collect()
        return MemoryReport(
            rss_mb=get_process_rss_mb(),
            thinking_turns_trimmed=trimmed,
            unloaded_subsystems=unloaded,
            gc_collected=collected,
        )
