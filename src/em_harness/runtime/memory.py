"""Cross-platform automatic memory monitoring, idle unloading, and OS heap trimming (zero extra deps)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import gc
import os
import sys
import time
from typing import Any, Callable

from em_harness.llm.base import Message


@dataclass(slots=True)
class MemoryReport:
    """Result of an explicit or automatic memory reclamation sweep."""

    rss_mb: float
    thinking_turns_trimmed: int
    unloaded_subsystems: list[str]
    gc_collected: int
    os_trimmed: bool = False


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
                get_proc = windll.kernel32.GetCurrentProcess
                get_proc.restype = wintypes.HANDLE
                get_mem = windll.psapi.GetProcessMemoryInfo
                get_mem.argtypes = [
                    wintypes.HANDLE,
                    ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                    wintypes.DWORD,
                ]
                get_mem.restype = wintypes.BOOL
                handle = get_proc()
                if get_mem(handle, ctypes.byref(counters), counters.cb):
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


def trim_process_heap() -> bool:
    """Ask the OS C allocator to return freed heap arenas (glibc malloc_trim / Windows EmptyWorkingSet)."""
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            malloc_trim = getattr(libc, "malloc_trim", None)
            if malloc_trim is not None:
                return bool(malloc_trim(0))
        except Exception:
            return False
    if os.name == "nt":
        try:
            from ctypes import wintypes

            windll = getattr(ctypes, "windll", None)
            if windll is not None:
                get_proc = windll.kernel32.GetCurrentProcess
                get_proc.restype = wintypes.HANDLE
                empty_ws = windll.psapi.EmptyWorkingSet
                empty_ws.argtypes = [wintypes.HANDLE]
                empty_ws.restype = wintypes.BOOL
                handle = get_proc()
                return bool(empty_ws(handle))
        except Exception:
            return False
    return False


class MemoryManager:
    """Actively and automatically unloads idle subsystems, trims transient buffers, and reclaims OS RAM."""

    def __init__(
        self,
        *,
        keep_recent_thinking_turns: int = 2,
        idle_timeout_seconds: float = 30.0,
    ) -> None:
        self.keep_recent_thinking_turns = max(0, keep_recent_thinking_turns)
        self.idle_timeout_seconds = max(1.0, float(idle_timeout_seconds))
        self._registered_releasers: dict[str, Callable[[], Any]] = {}
        self._last_activity_monotonic: float = time.monotonic()
        self._last_reclaim_monotonic: float = 0.0
        self.reclaim_count: int = 0

    def touch_activity(self) -> None:
        """Record active user/agent work so idle-only releasers wait for inactivity."""
        self._last_activity_monotonic = time.monotonic()

    def register_releaser(self, label: str, fn: Callable[[], Any]) -> None:
        """Register a named reclamation hook executed automatically during memory sweeps."""
        self._registered_releasers[label] = fn

    def unregister_releaser(self, label: str) -> None:
        self._registered_releasers.pop(label, None)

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
        force_idle_shutdown: bool = False,
    ) -> MemoryReport:
        """Release unused objects/caches, trigger full GC, and trim freed OS heap pages."""
        unloaded: list[str] = []

        if mode_manager is not None and hasattr(mode_manager, "unload_idle_resources"):
            try:
                unloaded.extend(
                    mode_manager.unload_idle_resources(force_idle_shutdown=force_idle_shutdown)
                )
            except TypeError:
                unloaded.extend(mode_manager.unload_idle_resources())

        # Always sweep pure-Python BiDi/RTL shaping LRU caches to free transient string memory
        try:
            from em_harness.tui.bidi import clear_bidi_caches

            if clear_bidi_caches():
                unloaded.append("bidi_shaping_cache")
        except Exception:
            pass

        for label, fn in list(self._registered_releasers.items()):
            try:
                if fn():
                    unloaded.append(label)
            except Exception:
                continue

        if extra_releasers:
            for label, fn in extra_releasers:
                try:
                    if fn():
                        unloaded.append(label)
                except Exception:
                    continue

        trimmed = self.prune_old_thinking(messages) if messages is not None else 0
        collected = gc.collect()
        os_trimmed = trim_process_heap()
        self._last_reclaim_monotonic = time.monotonic()
        self.reclaim_count += 1
        return MemoryReport(
            rss_mb=get_process_rss_mb(),
            thinking_turns_trimmed=trimmed,
            unloaded_subsystems=unloaded,
            gc_collected=collected,
            os_trimmed=os_trimmed,
        )

    def auto_reclaim_after_turn(
        self,
        *,
        mode_manager: Any | None = None,
        messages: list[Message] | None = None,
        extra_releasers: list[tuple[str, Any]] | None = None,
    ) -> MemoryReport:
        """Automatically release unneeded memory immediately after every turn or lifecycle boundary."""
        return self.unload_unused(
            mode_manager=mode_manager,
            messages=messages,
            extra_releasers=extra_releasers,
            force_idle_shutdown=False,
        )

    def reclaim_if_idle(
        self,
        *,
        mode_manager: Any | None = None,
        messages: list[Message] | None = None,
        extra_releasers: list[tuple[str, Any]] | None = None,
        now: float | None = None,
    ) -> MemoryReport | None:
        """Automatically reap idle runtimes/caches when the app has been idle past timeout."""
        cur = time.monotonic() if now is None else now
        if (cur - self._last_activity_monotonic) < self.idle_timeout_seconds:
            return None
        return self.unload_unused(
            mode_manager=mode_manager,
            messages=messages,
            extra_releasers=extra_releasers,
            force_idle_shutdown=True,
        )
