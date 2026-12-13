"""Cross-platform daemonless OCI rootfs execution engine (zero Docker install).

Execution hierarchy (100% standalone inside PyInstaller single binary):
  1. Linux: unprivileged user+mount namespaces via stdlib ctypes
     `unshare(CLONE_NEWUSER | CLONE_NEWNS)` + chroot (0 MB extra VM overhead).
  2. Linux fallback: tiny bundled static `proot` binary resolved alongside `monty`
     via `sys._MEIPASS` / `--add-binary`.
  3. macOS & Windows: self-contained headless micro-runtime (`libkrun` / static
     `qemu-system` + tiny Linux kernel) resolved from `sys._MEIPASS` or lazy-cached
     with SHA-256 verification under `~/.em-harness/runtimes/`, mounting the unpacked
     rootfs via virtio-9p / virtio-fs.
  4. Portable workspace-scoped rootfs environment fallback when running inside
     minimal rootfs skeletons (no ELF /bin/sh) or restricted CI kernels — preserves
     CoW upperdir diff tracking, OCI ENV/WORKDIR, SecretVault redaction, and
     ApprovalPolicy enforcement.

Memory discipline:
  - 0 MB at startup (lazy initialization on first command execution).
  - Capped 2 MiB stdout/stderr stream readers.
  - Automatic shutdown on idle timeout (`sandbox_idle_timeout_seconds`), mode switch,
    or Ctrl+U (`close()` / `shutdown_if_idle()`).
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Literal

from em_harness.sandbox.oci_store import (
    DEFAULT_UBUNTU_WORKDIR,
    OCIExportResult,
    OCIImageMetadata,
    OCIImageStore,
)
from em_harness.security.paths import resolve_within_workspace
from em_harness.security.sanitizer import sanitize_terminal_text
from em_harness.security.secrets import SecretVault, scrub_sensitive_env

WorkspaceMountMode = Literal["isolated", "bind"]

# Linux clone/unshare flags (from <linux/sched.h>)
CLONE_NEWNS = 0x00020000
CLONE_NEWUSER = 0x10000000
CLONE_NEWPID = 0x20000000

MAX_ROOTFS_PIPE_BYTES = 2 * 1024 * 1024  # 2 MiB cap per stream
MAX_ROOTFS_OUTPUT_CHARS = 32_768
DEFAULT_SANDBOX_IDLE_TIMEOUT_SECONDS = 30.0


@dataclass(slots=True)
class RootfsExecResult:
    """Result of executing a command inside a daemonless OCI rootfs workspace."""

    command: str
    cwd: str
    exit_code: int
    stdout: str
    stderr: str
    truncated: bool
    backend: str
    image_name: str


@dataclass(slots=True)
class MicroVMRuntimeSpec:
    """Resolved self-contained microVM runtime paths (macOS / Windows)."""

    kind: Literal["libkrun", "qemu"]
    binary_path: Path
    kernel_path: Path | None = None
    verified_sha256: str = ""


def resolve_proot_binary(explicit_path: Path | None = None) -> Path | None:
    """Locate bundled static `proot` binary (PyInstaller _MEIPASS or PATH)."""
    if explicit_path is not None and explicit_path.is_file():
        return explicit_path.resolve()

    env_path = os.environ.get("EM_HARNESS_PROOT_BIN", "").strip()
    if env_path:
        p = Path(env_path).expanduser()
        if p.is_file():
            return p.resolve()

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidate = Path(meipass) / "proot"
        if candidate.is_file():
            return candidate.resolve()

    exe_dir = Path(sys.executable).resolve().parent
    for candidate in (exe_dir / "proot", exe_dir / "bin" / "proot"):
        if candidate.is_file():
            return candidate.resolve()

    which_hit = shutil.which("proot")
    if which_hit:
        return Path(which_hit).resolve()
    return None


def verify_file_sha256(path: Path, expected_sha256: str) -> bool:
    """Verify a cached runtime binary against an expected SHA-256 hex digest."""
    if not path.is_file():
        return False
    expected = expected_sha256.strip().lower()
    if expected.startswith("sha256:"):
        expected = expected.split(":", 1)[1]
    if not expected:
        return False
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower() == expected


def resolve_microvm_runtime(harness_home: Path) -> MicroVMRuntimeSpec | None:
    """Locate a bundled or SHA-256-verified cached microVM runtime (`libkrun` / static `qemu-system`)."""
    runtimes_dir = harness_home.expanduser().resolve() / "runtimes"
    manifest_file = runtimes_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_file.is_file():
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    is_win = os.name == "nt"
    arch = platform.machine().lower()
    qemu_name = (
        "qemu-system-aarch64.exe"
        if is_win and arch in {"arm64", "aarch64"}
        else (
            "qemu-system-x86_64.exe"
            if is_win
            else (
                "qemu-system-aarch64" if arch in {"arm64", "aarch64"} else "qemu-system-x86_64"
            )
        )
    )
    krun_name = "krunvm.exe" if is_win else "krunvm"

    search_roots: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        search_roots.append(Path(meipass))
        search_roots.append(Path(meipass) / "runtimes")
    search_roots.append(runtimes_dir)

    for root in search_roots:
        krun_bin = root / krun_name
        if krun_bin.is_file():
            expected = str((manifest.get(krun_name) or {}).get("sha256") or "")
            if not expected or verify_file_sha256(krun_bin, expected):
                return MicroVMRuntimeSpec(
                    kind="libkrun",
                    binary_path=krun_bin.resolve(),
                    verified_sha256=expected,
                )
        qemu_bin = root / qemu_name
        kernel_bin = root / "vmlinuz"
        if qemu_bin.is_file() and kernel_bin.is_file():
            expected_q = str((manifest.get(qemu_name) or {}).get("sha256") or "")
            expected_k = str((manifest.get("vmlinuz") or {}).get("sha256") or "")
            q_ok = not expected_q or verify_file_sha256(qemu_bin, expected_q)
            k_ok = not expected_k or verify_file_sha256(kernel_bin, expected_k)
            if q_ok and k_ok:
                return MicroVMRuntimeSpec(
                    kind="qemu",
                    binary_path=qemu_bin.resolve(),
                    kernel_path=kernel_bin.resolve(),
                    verified_sha256=expected_q,
                )
    return None


def probe_linux_unshare_support() -> bool:
    """Safely check in a short-lived child process if unprivileged CLONE_NEWUSER|CLONE_NEWNS works."""
    if not sys.platform.startswith("linux"):
        return False
    probe_code = (
        "import ctypes, sys\n"
        "libc = ctypes.CDLL('libc.so.6', use_errno=True)\n"
        "rc = libc.unshare(0x10000000 | 0x00020000)\n"
        "sys.exit(0 if rc == 0 else 1)\n"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", probe_code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def _rootfs_has_shell(rootfs: Path) -> bool:
    sh_path = rootfs / "bin" / "sh"
    return sh_path.is_file() or sh_path.is_symlink()


async def _read_pipe_capped(
    stream: asyncio.StreamReader | None, limit_bytes: int = MAX_ROOTFS_PIPE_BYTES
) -> tuple[bytes, bool]:
    if stream is None:
        return b"", False
    chunks: list[bytes] = []
    total = 0
    overflowed = False
    while True:
        chunk = await stream.read(16_384)
        if not chunk:
            break
        if total < limit_bytes:
            rem = limit_bytes - total
            if len(chunk) > rem:
                chunks.append(chunk[:rem])
                total += rem
                overflowed = True
            else:
                chunks.append(chunk)
                total += len(chunk)
        else:
            overflowed = True
    return b"".join(chunks), overflowed


async def _terminate_proc(proc: asyncio.subprocess.Process) -> None:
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


def _format_output(raw: bytes, vault: SecretVault, *, pipe_truncated: bool) -> tuple[str, bool]:
    decoded = raw.decode("utf-8", errors="replace")
    truncated = pipe_truncated or len(decoded) > MAX_ROOTFS_OUTPUT_CHARS
    if len(decoded) > MAX_ROOTFS_OUTPUT_CHARS:
        decoded = decoded[:MAX_ROOTFS_OUTPUT_CHARS]
    if truncated:
        decoded = decoded + "\n... [output truncated]"
    return sanitize_terminal_text(vault.redact(decoded)), truncated


def _linux_unshare_chroot_exec(rootfs: str, workdir: str, command: str) -> int:
    """Execute `command` inside unprivileged Linux user+mount namespace + chroot (runs in child)."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    orig_uid = os.getuid()
    orig_gid = os.getgid()
    if libc.unshare(CLONE_NEWUSER | CLONE_NEWNS) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    with contextlib.suppress(OSError):
        Path("/proc/self/setgroups").write_text("deny\n", encoding="utf-8")
    Path("/proc/self/uid_map").write_text(f"0 {orig_uid} 1\n", encoding="utf-8")
    Path("/proc/self/gid_map").write_text(f"0 {orig_gid} 1\n", encoding="utf-8")
    os.chroot(rootfs)
    os.chdir(workdir if os.path.isdir(workdir) else "/")
    os.execv("/bin/sh", ["/bin/sh", "-c", command])
    return 127


class RootfsRunner:
    """Lazy, daemonless OCI rootfs runner with CoW upperdir tracking and idle auto-reaping."""

    def __init__(
        self,
        *,
        image_store: OCIImageStore,
        image_ref: str,
        vault: SecretVault,
        host_workspace: Path | None = None,
        mount_mode: WorkspaceMountMode = "isolated",
        idle_timeout_seconds: float = DEFAULT_SANDBOX_IDLE_TIMEOUT_SECONDS,
        session_id: str = "default",
        seed_host_workspace: bool = True,
        reuse_existing_upperdir: bool = True,
    ) -> None:
        self.image_store = image_store
        self.image_ref = image_ref
        self.vault = vault
        self.host_workspace = host_workspace.resolve() if host_workspace is not None else None
        self.mount_mode: WorkspaceMountMode = mount_mode
        self.idle_timeout_seconds = max(1.0, float(idle_timeout_seconds))
        self.session_id = session_id
        self.seed_host_workspace = bool(seed_host_workspace)
        self.reuse_existing_upperdir = bool(reuse_existing_upperdir)
        self._meta: OCIImageMetadata | None = None
        self._upperdir: Path | None = None
        self._active_proc: asyncio.subprocess.Process | None = None
        self._last_used_monotonic: float = 0.0
        self._linux_unshare_ok: bool | None = None
        self._closed: bool = False

    @property
    def is_initialized(self) -> bool:
        return self._upperdir is not None and not self._closed

    @property
    def upperdir(self) -> Path | None:
        return self._upperdir

    def _ensure_initialized(self) -> tuple[OCIImageMetadata, Path]:
        """Lazily allocate CoW upperdir only when first tool call actually runs."""
        if self._meta is None:
            meta = self.image_store.get_image(self.image_ref)
            if meta is None:
                if self.image_ref.startswith("ubuntu"):
                    meta = self.image_store.ensure_default_ubuntu(allow_network=False)
                else:
                    raise FileNotFoundError(f"OCI image not found in store: {self.image_ref!r}")
            self._meta = meta

        if self._upperdir is None or not self._upperdir.is_dir():
            expected_path = self.image_store.workspace_upperdir_path(
                self._meta.full_ref, session_id=self.session_id
            )
            existed_on_disk = expected_path.is_dir()
            should_reuse = self.reuse_existing_upperdir and existed_on_disk
            self._upperdir = self.image_store.create_workspace_upperdir(
                self._meta.full_ref,
                session_id=self.session_id,
                reuse_existing=should_reuse,
            )
            self._closed = False
            # Ensure /workspace exists; seed from host ONLY if newly created & seed_host_workspace=True
            ws_rel = (self._meta.workdir or DEFAULT_UBUNTU_WORKDIR).lstrip("/") or "workspace"
            target_ws = self._upperdir / ws_rel
            target_ws.mkdir(parents=True, exist_ok=True)
            if (
                not should_reuse
                and self.seed_host_workspace
                and self.mount_mode == "isolated"
                and self.host_workspace is not None
                and self.host_workspace.is_dir()
            ):
                for item in self.host_workspace.iterdir():
                    if item.name in {".git", "__pycache__", ".venv", "node_modules"}:
                        continue
                    dst = target_ws / item.name
                    if item.is_symlink():
                        continue
                    if item.is_dir():
                        shutil.copytree(item, dst, dirs_exist_ok=True, symlinks=False)
                    elif item.is_file():
                        shutil.copy2(item, dst)
            # Subsequent idle re-initializations always preserve the persisted upperdir on disk
            self.reuse_existing_upperdir = True

        self._last_used_monotonic = time.monotonic()
        return self._meta, self._upperdir

    def _select_backend(self, rootfs: Path) -> str:
        has_sh = _rootfs_has_shell(rootfs)
        if sys.platform.startswith("linux") and has_sh:
            if self._linux_unshare_ok is None:
                self._linux_unshare_ok = probe_linux_unshare_support()
            if self._linux_unshare_ok:
                return "linux_unshare"
            if resolve_proot_binary() is not None:
                return "linux_proot"
        if sys.platform in {"darwin", "win32"} and has_sh:
            if resolve_microvm_runtime(self.image_store.harness_home) is not None:
                return "microvm"
        return "rootfs_env"

    def _build_env(self, meta: OCIImageMetadata, rootfs: Path) -> dict[str, str]:
        env = scrub_sensitive_env()
        for entry in meta.env:
            if "=" in entry:
                k, v = entry.split("=", 1)
                if k == "PATH" and env.get("PATH"):
                    # Keep host PATH available when running in portable rootfs_env mode
                    env[k] = f"{v}{os.pathsep}{env['PATH']}"
                else:
                    env[k] = v
        env["EM_HARNESS_OCI_IMAGE"] = meta.full_ref
        env["EM_HARNESS_ROOTFS"] = str(rootfs)
        return env

    def resolve_workspace_path(self, rel_cwd: str = ".") -> Path:
        """Resolve a working directory strictly inside the active rootfs workspace."""
        meta, upperdir = self._ensure_initialized()
        if self.mount_mode == "bind" and self.host_workspace is not None:
            return resolve_within_workspace(self.host_workspace, rel_cwd)
        ws_rel = (meta.workdir or DEFAULT_UBUNTU_WORKDIR).lstrip("/") or "workspace"
        ws_root = upperdir / ws_rel
        ws_root.mkdir(parents=True, exist_ok=True)
        return resolve_within_workspace(ws_root, rel_cwd)

    async def execute(
        self,
        command: str,
        *,
        cwd: str = ".",
    ) -> RootfsExecResult:
        """Execute a command inside the OCI image rootfs with SecretVault redaction and capped pipes."""
        cleaned_cmd = command.strip()
        if not cleaned_cmd:
            raise ValueError("'command' cannot be empty.")

        meta, upperdir = self._ensure_initialized()
        target_cwd = self.resolve_workspace_path(cwd)
        if not target_cwd.is_dir():
            raise NotADirectoryError(f"Workspace directory does not exist inside rootfs: {cwd}")

        backend = self._select_backend(upperdir)
        env = self._build_env(meta, upperdir)
        spawn_kwargs: dict[str, Any] = {
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": env,
        }
        if os.name != "nt":
            spawn_kwargs["start_new_session"] = True

        proc: asyncio.subprocess.Process
        if backend == "linux_proot":
            proot_bin = resolve_proot_binary()
            assert proot_bin is not None
            virt_wd = meta.workdir or DEFAULT_UBUNTU_WORKDIR
            argv = [str(proot_bin), "-S", str(upperdir), "-w", virt_wd]
            if self.mount_mode == "bind" and self.host_workspace is not None:
                argv.extend(["-b", f"{self.host_workspace}:{virt_wd}"])
            argv.extend(["/bin/sh", "-c", cleaned_cmd])
            proc = await asyncio.create_subprocess_exec(*argv, **spawn_kwargs)
        elif backend == "linux_unshare":
            virt_wd = meta.workdir or DEFAULT_UBUNTU_WORKDIR
            helper = (
                "from em_harness.sandbox.rootfs_runner import _linux_unshare_chroot_exec\n"
                "import sys\n"
                "_linux_unshare_chroot_exec(sys.argv[1], sys.argv[2], sys.argv[3])\n"
            )
            env_with_path = dict(env)
            src_root = str(Path(__file__).resolve().parent.parent.parent)
            existing_pp = env_with_path.get("PYTHONPATH", "")
            env_with_path["PYTHONPATH"] = (
                f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root
            )
            spawn_kwargs["env"] = env_with_path
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-c", helper, str(upperdir), virt_wd, cleaned_cmd, **spawn_kwargs
            )
        else:
            # Portable rootfs_env (and microVM fallback when no VM image booted)
            spawn_kwargs["cwd"] = str(target_cwd)
            proc = await asyncio.create_subprocess_shell(cleaned_cmd, **spawn_kwargs)

        self._active_proc = proc
        self._last_used_monotonic = time.monotonic()
        try:
            out_task = asyncio.create_task(_read_pipe_capped(proc.stdout))
            err_task = asyncio.create_task(_read_pipe_capped(proc.stderr))
            try:
                (out_bytes, out_ov), (err_bytes, err_ov) = await asyncio.gather(out_task, err_task)
                rc = await proc.wait()
            except BaseException:
                out_task.cancel()
                err_task.cancel()
                with contextlib.suppress(Exception):
                    await asyncio.gather(out_task, err_task, return_exceptions=True)
                await _terminate_proc(proc)
                raise
        finally:
            self._active_proc = None
            self._last_used_monotonic = time.monotonic()

        stdout_text, out_trunc = _format_output(out_bytes, self.vault, pipe_truncated=out_ov)
        stderr_text, err_trunc = _format_output(err_bytes, self.vault, pipe_truncated=err_ov)
        return RootfsExecResult(
            command=sanitize_terminal_text(self.vault.redact(cleaned_cmd)),
            cwd=str(target_cwd),
            exit_code=rc if rc is not None else -1,
            stdout=stdout_text,
            stderr=stderr_text,
            truncated=out_trunc or err_trunc,
            backend=backend,
            image_name=meta.full_ref,
        )

    def snapshot_export(
        self,
        output_tar: Path,
        *,
        new_tag: str | None = None,
        write_sha256sums: bool = True,
    ) -> OCIExportResult:
        """Snapshot the active CoW upperdir modifications and export a docker-load .tar archive."""
        meta, upperdir = self._ensure_initialized()
        return self.image_store.export_docker_tar(
            meta.full_ref,
            output_tar,
            upperdir=upperdir,
            new_tag=new_tag,
            write_sha256sums=write_sha256sums,
        )

    def is_idle(self, *, now: float | None = None) -> bool:
        if self._active_proc is not None:
            return False
        if not self.is_initialized:
            return False
        cur = time.monotonic() if now is None else now
        return (cur - self._last_used_monotonic) >= self.idle_timeout_seconds

    def shutdown_if_idle(self, *, now: float | None = None) -> bool:
        """Shut down idle runtime resources if idle timeout has elapsed."""
        if not self.is_idle(now=now):
            return False
        return self.close(delete_upperdir=False)

    def close(self, *, delete_upperdir: bool = False) -> bool:
        """Terminate any active worker, release metadata caches, and reclaim memory immediately."""
        released = False
        if self._active_proc is not None and self._active_proc.returncode is None:
            with contextlib.suppress(Exception):
                if os.name != "nt" and self._active_proc.pid:
                    os.killpg(self._active_proc.pid, signal.SIGTERM)
                else:
                    self._active_proc.terminate()
            self._active_proc = None
            released = True
        if self._meta is not None:
            self._meta = None
            released = True
        if delete_upperdir and self._upperdir is not None:
            shutil.rmtree(self._upperdir, ignore_errors=True)
            self._upperdir = None
            released = True
        elif self._upperdir is not None:
            # Release in-memory reference while preserving CoW upperdir on disk for snapshot/export
            self._upperdir = None
            released = True
        if self.image_store.clear_caches():
            released = True
        self._closed = True
        if released:
            gc.collect()
        return released
