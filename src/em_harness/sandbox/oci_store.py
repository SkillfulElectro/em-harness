"""Pure-Python daemonless OCI / Docker image store, tar importer/exporter, and Dockerfile runner.

Zero Docker daemon, zero host git, zero host Python, and zero new PyPI dependencies.
Uses only Python stdlib (tarfile, gzip, hashlib, json, shutil, tempfile) + bundled httpx.
All tar and HTTP layer I/O streams in bounded 1 MiB chunks to keep RAM footprint minimal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import posixpath
import re
import secrets
import shlex
import shutil
import stat
import tarfile
import tempfile
from typing import Any

import httpx

from em_harness.security.paths import PathSecurityError, resolve_within_workspace

DEFAULT_UBUNTU_IMAGE = "ubuntu:24.04"
STREAM_CHUNK_BYTES = 1024 * 1024  # 1 MiB bounded streaming chunk
MAX_TAR_MEMBERS = 200_000
MAX_MEMBER_BYTES = 512 * 1024 * 1024  # 512 MiB per single extracted file
WHITEOUT_PREFIX = ".wh."
OPAQUE_WHITEOUT = ".wh..wh..opq"

DEFAULT_DOCKER_REGISTRY = "https://registry-1.docker.io"
DEFAULT_UBUNTU_WORKDIR = "/workspace"
DEFAULT_UBUNTU_USER = "agent"
DEFAULT_UBUNTU_UID = 1000

# Official Ubuntu Noble (24.04) minimal rootfs tarball URLs (fallback to OCI registry v2).
UBUNTU_NOBLE_ROOTFS_URLS: dict[str, str] = {
    "amd64": "https://partner-images.canonical.com/oci/noble/current/ubuntu-noble-oci-amd64-root.tar.gz",
    "arm64": "https://partner-images.canonical.com/oci/noble/current/ubuntu-noble-oci-arm64-root.tar.gz",
}

# Embedded minimal Ubuntu 24.04 template constants for single-executable offline bootstrap.
DEFAULT_UBUNTU_OS_RELEASE = (
    'PRETTY_NAME="Ubuntu 24.04 LTS (EM Harness Workspace)"\n'
    'NAME="Ubuntu"\n'
    'VERSION_ID="24.04"\n'
    'VERSION="24.04 LTS (Noble Numbat)"\n'
    'ID=ubuntu\n'
    'ID_LIKE=debian\n'
    'HOME_URL="https://www.ubuntu.com/"\n'
)
DEFAULT_UBUNTU_PASSWD = (
    "root:x:0:0:root:/root:/bin/sh\n"
    "nobody:x:65534:65534:nobody:/nonexistent:/usr/sbin/nologin\n"
    f"{DEFAULT_UBUNTU_USER}:x:{DEFAULT_UBUNTU_UID}:{DEFAULT_UBUNTU_UID}:EM Harness Agent:/home/{DEFAULT_UBUNTU_USER}:/bin/sh\n"
)
DEFAULT_UBUNTU_GROUP = (
    "root:x:0:\n"
    "nogroup:x:65534:\n"
    f"{DEFAULT_UBUNTU_USER}:x:{DEFAULT_UBUNTU_UID}:\n"
)
DEFAULT_UBUNTU_ENV: list[str] = [
    "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "LANG=C.UTF-8",
    "LC_ALL=C.UTF-8",
    "DEBIAN_FRONTEND=noninteractive",
    f"HOME=/home/{DEFAULT_UBUNTU_USER}",
    f"USER={DEFAULT_UBUNTU_USER}",
]

_SAFE_IMAGE_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_WWW_AUTH_PARAM_RE = re.compile(r'([a-zA-Z0-9_]+)="([^"]*)"')
_OCI_MEDIA_TYPES = (
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
)


class OCIImageError(RuntimeError):
    """Raised when an OCI/Docker image operation fails."""


@dataclass(slots=True)
class VirtualWorkspaceRecord:
    """Metadata describing an existing persisted virtual workspace upperdir on disk."""

    workspace_id: str
    image_ref: str
    upperdir_path: Path
    dir_name: str
    exists_on_disk: bool = True
    file_count: int = 0


@dataclass(slots=True)
class OCIImageMetadata:
    """Indexed metadata for a locally unpacked daemonless OCI/Docker image."""

    name: str
    tag: str
    slug: str
    digest: str
    rootfs_path: Path
    image_dir: Path
    architecture: str = "amd64"
    os_name: str = "linux"
    created_at: str = ""
    env: list[str] = field(default_factory=lambda: list(DEFAULT_UBUNTU_ENV))
    workdir: str = DEFAULT_UBUNTU_WORKDIR
    user: str = DEFAULT_UBUNTU_USER
    cmd: list[str] = field(default_factory=lambda: ["/bin/sh"])
    entrypoint: list[str] = field(default_factory=list)
    layer_digests: list[str] = field(default_factory=list)
    source: str = "local"

    @property
    def full_ref(self) -> str:
        return f"{self.name}:{self.tag}" if self.tag else self.name

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tag": self.tag,
            "slug": self.slug,
            "digest": self.digest,
            "architecture": self.architecture,
            "os_name": self.os_name,
            "created_at": self.created_at,
            "env": list(self.env),
            "workdir": self.workdir,
            "user": self.user,
            "cmd": list(self.cmd),
            "entrypoint": list(self.entrypoint),
            "layer_digests": list(self.layer_digests),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, image_dir: Path) -> OCIImageMetadata:
        return cls(
            name=str(payload.get("name") or "custom"),
            tag=str(payload.get("tag") or "latest"),
            slug=str(payload.get("slug") or image_dir.name),
            digest=str(payload.get("digest") or ""),
            rootfs_path=image_dir / "rootfs",
            image_dir=image_dir,
            architecture=str(payload.get("architecture") or _host_oci_arch()),
            os_name=str(payload.get("os_name") or "linux"),
            created_at=str(payload.get("created_at") or ""),
            env=[str(x) for x in payload.get("env", DEFAULT_UBUNTU_ENV)],
            workdir=str(payload.get("workdir") or DEFAULT_UBUNTU_WORKDIR),
            user=str(payload.get("user") or DEFAULT_UBUNTU_USER),
            cmd=[str(x) for x in payload.get("cmd", ["/bin/sh"])],
            entrypoint=[str(x) for x in payload.get("entrypoint", [])],
            layer_digests=[str(x) for x in payload.get("layer_digests", [])],
            source=str(payload.get("source") or "local"),
        )


@dataclass(slots=True)
class OCIExportResult:
    """Summary of a docker-load-compatible .tar export."""

    tar_path: Path
    sha256_path: Path | None
    tar_sha256: str
    layer_diff_id: str
    added_files: list[str]
    modified_files: list[str]
    deleted_files: list[str]
    whiteout_count: int
    bytes_written: int


def _host_oci_arch() -> str:
    mach = platform.machine().lower()
    if mach in {"aarch64", "arm64"}:
        return "arm64"
    if mach in {"x86_64", "amd64"}:
        return "amd64"
    return mach or "amd64"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_image_ref(image_ref: str) -> tuple[str, str]:
    """Split an image reference like 'ubuntu:24.04' or 'ghcr.io/org/img:v1' into (name, tag)."""
    cleaned = image_ref.strip()
    if not cleaned:
        raise ValueError("Image reference cannot be empty.")
    # Strip optional @sha256:... digest for tag splitting
    if "@" in cleaned:
        cleaned = cleaned.split("@", 1)[0]
    last_slash = cleaned.rfind("/")
    last_colon = cleaned.rfind(":")
    if last_colon > last_slash:
        return cleaned[:last_colon], cleaned[last_colon + 1 :] or "latest"
    return cleaned, "latest"


def slugify_image_ref(image_ref: str) -> str:
    name, tag = parse_image_ref(image_ref)
    raw = f"{name}_{tag}".replace("/", "_").replace(":", "_")
    slug = _SAFE_IMAGE_SLUG_RE.sub("_", raw).strip("._-")
    if not slug or slug in {".", ".."}:
        slug = "image"
    return slug[:120]


def _normalize_tar_member_path(member_name: str) -> str | None:
    """Normalize a tar member path and reject traversal or null bytes."""
    if "\x00" in member_name:
        raise PathSecurityError("Null byte not permitted in OCI archive member path.")
    cleaned = member_name.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    if not cleaned or cleaned == ".":
        return None
    parts = [p for p in cleaned.split("/") if p and p != "."]
    if not parts:
        return None
    if any(p == ".." for p in parts):
        raise PathSecurityError(f"Path traversal rejected in OCI archive member: {member_name!r}")
    return "/".join(parts)


def _safe_rootfs_target(rootfs: Path, rel_posix: str) -> Path:
    """Resolve `rel_posix` strictly inside `rootfs` rejecting symlink escapes."""
    root_canon = Path(os.path.realpath(rootfs))
    parts = [p for p in rel_posix.split("/") if p]
    if not parts or any(p in {".", ".."} for p in parts):
        raise PathSecurityError(f"Unsafe relative rootfs path: {rel_posix!r}")

    # Walk parent components to guarantee no pre-existing symlink escapes rootfs
    cur = root_canon
    for part in parts[:-1]:
        nxt = cur / part
        if nxt.is_symlink():
            resolved = Path(os.path.realpath(nxt))
            try:
                resolved.relative_to(root_canon)
            except ValueError as exc:
                raise PathSecurityError(
                    f"Symlink escape blocked while traversing OCI layer path: {rel_posix!r}"
                ) from exc
            cur = resolved
        else:
            cur = nxt
    final_path = cur / parts[-1]
    # Validate lexical containment
    try:
        final_path.relative_to(root_canon)
    except ValueError as exc:
        raise PathSecurityError(f"Target escapes rootfs: {rel_posix!r}") from exc
    return final_path


def _validate_symlink_within_rootfs(rootfs: Path, rel_posix: str, linkname: str) -> None:
    """Ensure a symlink target stays logically within rootfs when evaluated inside container root."""
    if "\x00" in linkname:
        raise PathSecurityError("Null byte not permitted in symlink target.")
    if linkname.startswith("/"):
        # Inside container rootfs, absolute symlinks anchor to / (which is rootfs).
        # Verify normalized POSIX path has no residual leading '..'.
        norm = posixpath.normpath(linkname)
        if not norm.startswith("/"):
            raise PathSecurityError(f"Invalid absolute symlink target: {linkname!r}")
        return
    # Relative symlink: check it does not climb above container root '/'
    parent_virtual = "/" + posixpath.dirname(rel_posix)
    # posixpath.normpath('/a/../../b') -> '/b', so check depth explicitly
    depth = len([p for p in parent_virtual.split("/") if p])
    for part in linkname.replace("\\", "/").split("/"):
        if part in {"", "."}:
            continue
        if part == "..":
            depth -= 1
            if depth < 0:
                raise PathSecurityError(
                    f"Symlink target {linkname!r} for {rel_posix!r} escapes rootfs boundary."
                )
        else:
            depth += 1


def _remove_path_tree(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
        return
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def _stream_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _stream_copy_fileobj(src: Any, dst: Any, *, max_bytes: int | None = None) -> int:
    written = 0
    while True:
        chunk = src.read(STREAM_CHUNK_BYTES)
        if not chunk:
            break
        written += len(chunk)
        if max_bytes is not None and written > max_bytes:
            raise OCIImageError(f"Extracted member exceeds size limit ({max_bytes} bytes).")
        dst.write(chunk)
    return written


def extract_layer_tar_to_rootfs(layer_stream_or_path: Path | io.BufferedIOBase, rootfs: Path) -> int:
    """Stream-extract a single OCI/Docker layer tarball into `rootfs`, applying OCI whiteouts.

    Returns the count of processed tar members. Rejects path traversal and symlink escapes.
    """
    rootfs.mkdir(parents=True, exist_ok=True)
    processed = 0

    open_kwargs: dict[str, Any] = {"mode": "r|*"}
    if isinstance(layer_stream_or_path, Path):
        open_kwargs["name"] = str(layer_stream_or_path)
    else:
        open_kwargs["fileobj"] = layer_stream_or_path

    with tarfile.open(**open_kwargs) as tf:
        for member in tf:
            processed += 1
            if processed > MAX_TAR_MEMBERS:
                raise OCIImageError(f"Layer archive exceeds max member limit ({MAX_TAR_MEMBERS}).")

            rel = _normalize_tar_member_path(member.name)
            if rel is None:
                continue

            basename = posixpath.basename(rel)
            parent_rel = posixpath.dirname(rel)

            # Handle OCI opaque whiteout (.wh..wh..opq)
            if basename == OPAQUE_WHITEOUT:
                target_dir = rootfs if not parent_rel else _safe_rootfs_target(rootfs, parent_rel)
                if target_dir.is_dir():
                    for child in list(target_dir.iterdir()):
                        _remove_path_tree(child)
                continue

            # Handle OCI file/dir whiteout (.wh.<name>)
            if basename.startswith(WHITEOUT_PREFIX):
                deleted_name = basename[len(WHITEOUT_PREFIX) :]
                if deleted_name and deleted_name not in {".", ".."}:
                    del_rel = f"{parent_rel}/{deleted_name}" if parent_rel else deleted_name
                    del_target = _safe_rootfs_target(rootfs, del_rel)
                    _remove_path_tree(del_target)
                continue

            target = _safe_rootfs_target(rootfs, rel)

            # Skip device nodes and FIFOs so unprivileged extraction works cross-platform
            if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                continue

            if member.isdir():
                if target.is_symlink() or target.is_file():
                    target.unlink(missing_ok=True)
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)

            if member.issym():
                _validate_symlink_within_rootfs(rootfs, rel, member.linkname)
                if target.exists() or target.is_symlink():
                    _remove_path_tree(target)
                try:
                    os.symlink(member.linkname, target)
                except OSError:
                    # Windows without symlink privileges: store regular marker fallback
                    target.write_text(member.linkname, encoding="utf-8")
                continue

            if member.islnk():
                link_rel = _normalize_tar_member_path(member.linkname)
                if link_rel is None:
                    continue
                link_src = _safe_rootfs_target(rootfs, link_rel)
                if target.exists() or target.is_symlink():
                    _remove_path_tree(target)
                if link_src.is_file():
                    try:
                        os.link(link_src, target)
                    except OSError:
                        shutil.copy2(link_src, target)
                continue

            if member.isfile():
                if member.size > MAX_MEMBER_BYTES:
                    raise OCIImageError(
                        f"Layer file {rel!r} exceeds size cap ({member.size} > {MAX_MEMBER_BYTES} bytes)."
                    )
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target)
                elif target.is_symlink():
                    target.unlink(missing_ok=True)
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                with target.open("wb") as out_fh:
                    _stream_copy_fileobj(extracted, out_fh, max_bytes=MAX_MEMBER_BYTES)
                # Preserve non-privileged executable bit safely
                if os.name != "nt":
                    mode = member.mode & 0o777
                    if mode:
                        try:
                            os.chmod(target, mode | 0o600)
                        except OSError:
                            pass

    return processed


def _snapshot_rootfs_index(rootfs: Path) -> dict[str, dict[str, Any]]:
    """Build a lightweight streaming file index {rel_posix: {kind, size, sha256|link}} for CoW diffs."""
    index: dict[str, dict[str, Any]] = {}
    if not rootfs.is_dir():
        return index
    root_canon = rootfs.resolve()
    for walk_root, dirnames, filenames in os.walk(root_canon, followlinks=False):
        dirnames.sort()
        filenames.sort()
        walk_path = Path(walk_root)
        for dname in list(dirnames):
            full = walk_path / dname
            if full.is_symlink():
                rel = full.relative_to(root_canon).as_posix()
                index[rel] = {"kind": "symlink", "link": os.readlink(full)}
                dirnames.remove(dname)
        for fname in filenames:
            full = walk_path / fname
            rel = full.relative_to(root_canon).as_posix()
            if full.is_symlink():
                index[rel] = {"kind": "symlink", "link": os.readlink(full)}
            elif full.is_file():
                st = full.stat()
                index[rel] = {
                    "kind": "file",
                    "size": st.st_size,
                    "sha256": _stream_file_sha256(full),
                }
    return index


def _ensure_nonroot_workspace_layout(rootfs: Path, *, user: str = DEFAULT_UBUNTU_USER, workdir: str = DEFAULT_UBUNTU_WORKDIR) -> None:
    """Ensure /etc/os-release, /etc/passwd, /etc/group, non-root agent home, and /workspace exist."""
    for rel_dir in ("etc", "tmp", "var", "usr/bin", "bin", f"home/{user}", workdir.lstrip("/") or "workspace"):
        (rootfs / rel_dir).mkdir(parents=True, exist_ok=True)
    os_release = rootfs / "etc" / "os-release"
    if not os_release.exists():
        os_release.write_text(DEFAULT_UBUNTU_OS_RELEASE, encoding="utf-8")
    passwd_path = rootfs / "etc" / "passwd"
    if not passwd_path.exists():
        passwd_path.write_text(DEFAULT_UBUNTU_PASSWD, encoding="utf-8")
    else:
        content = passwd_path.read_text(encoding="utf-8", errors="replace")
        if f"{user}:" not in content:
            with passwd_path.open("a", encoding="utf-8") as fh:
                if content and not content.endswith("\n"):
                    fh.write("\n")
                fh.write(
                    f"{user}:x:{DEFAULT_UBUNTU_UID}:{DEFAULT_UBUNTU_UID}:EM Harness Agent:/home/{user}:/bin/sh\n"
                )
    group_path = rootfs / "etc" / "group"
    if not group_path.exists():
        group_path.write_text(DEFAULT_UBUNTU_GROUP, encoding="utf-8")
    else:
        gcontent = group_path.read_text(encoding="utf-8", errors="replace")
        if f"{user}:" not in gcontent:
            with group_path.open("a", encoding="utf-8") as fh:
                if gcontent and not gcontent.endswith("\n"):
                    fh.write("\n")
                fh.write(f"{user}:x:{DEFAULT_UBUNTU_UID}:\n")


class OCIArchiveReader:
    """Streaming reader for docker save (manifest.json) and OCI layout (index.json) .tar archives."""

    def unpack_archive(
        self,
        tar_path: Path,
        dest_image_dir: Path,
        *,
        image_name: str | None = None,
    ) -> OCIImageMetadata:
        src = tar_path.expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"OCI/Docker archive not found: {src}")

        stage_dir = Path(tempfile.mkdtemp(prefix=".oci-import-", dir=str(dest_image_dir.parent)))
        try:
            # First streaming pass: extract archive entries safely into stage_dir
            self._extract_outer_archive(src, stage_dir)

            manifest_file = stage_dir / "manifest.json"
            oci_index_file = stage_dir / "index.json"

            if manifest_file.is_file():
                meta = self._assemble_docker_save(
                    stage_dir, dest_image_dir, image_name=image_name, source_tar=src
                )
            elif oci_index_file.is_file():
                meta = self._assemble_oci_layout(
                    stage_dir, dest_image_dir, image_name=image_name, source_tar=src
                )
            else:
                # Treat as raw rootfs tarball (e.g. ubuntu-noble-oci-amd64-root.tar.gz)
                meta = self._assemble_plain_rootfs(
                    src, dest_image_dir, image_name=image_name or src.stem
                )
            return meta
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    @staticmethod
    def _extract_outer_archive(src: Path, stage_dir: Path) -> None:
        """Extract outer docker-save/OCI tar members safely without loading archive into RAM."""
        with tarfile.open(str(src), mode="r:*") as tf:
            for member in tf:
                rel = _normalize_tar_member_path(member.name)
                if rel is None:
                    continue
                if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                    continue
                target = _safe_rootfs_target(stage_dir, rel)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                if member.issym():
                    _validate_symlink_within_rootfs(stage_dir, rel, member.linkname)
                    if target.exists() or target.is_symlink():
                        _remove_path_tree(target)
                    try:
                        os.symlink(member.linkname, target)
                    except OSError:
                        pass
                    continue
                if member.isfile():
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    with target.open("wb") as out_fh:
                        _stream_copy_fileobj(extracted, out_fh, max_bytes=MAX_MEMBER_BYTES)

    def _assemble_docker_save(
        self,
        stage_dir: Path,
        dest_image_dir: Path,
        *,
        image_name: str | None,
        source_tar: Path,
    ) -> OCIImageMetadata:
        manifest_list = json.loads((stage_dir / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest_list, list) or not manifest_list:
            raise OCIImageError("Invalid docker save manifest.json: expected non-empty list.")
        entry = manifest_list[0]
        repo_tags = entry.get("RepoTags") or []
        chosen_ref = image_name or (str(repo_tags[0]) if repo_tags else source_tar.stem)
        name, tag = parse_image_ref(chosen_ref)
        slug = slugify_image_ref(f"{name}:{tag}")

        config_rel = str(entry.get("Config") or "")
        config_data: dict[str, Any] = {}
        if config_rel:
            cfg_path = _safe_rootfs_target(stage_dir, _normalize_tar_member_path(config_rel) or config_rel)
            if cfg_path.is_file():
                config_data = json.loads(cfg_path.read_text(encoding="utf-8"))

        layer_paths: list[Path] = []
        for raw_layer in entry.get("Layers") or []:
            norm_layer = _normalize_tar_member_path(str(raw_layer))
            if not norm_layer:
                continue
            lp = _safe_rootfs_target(stage_dir, norm_layer)
            if lp.is_file():
                layer_paths.append(lp)

        return self._materialize_layers(
            dest_image_dir=dest_image_dir,
            name=name,
            tag=tag,
            slug=slug,
            config_data=config_data,
            layer_paths=layer_paths,
            source=f"docker-tar:{source_tar.name}",
        )

    def _assemble_oci_layout(
        self,
        stage_dir: Path,
        dest_image_dir: Path,
        *,
        image_name: str | None,
        source_tar: Path,
    ) -> OCIImageMetadata:
        index_data = json.loads((stage_dir / "index.json").read_text(encoding="utf-8"))
        manifests = index_data.get("manifests") or []
        if not isinstance(manifests, list) or not manifests:
            raise OCIImageError("Invalid OCI index.json: no manifests found.")

        desc = manifests[0]
        annotations = desc.get("annotations") or {}
        ref_annotation = (
            annotations.get("org.opencontainers.image.ref.name")
            or annotations.get("io.containerd.image.name")
        )
        chosen_ref = image_name or str(ref_annotation or source_tar.stem)
        name, tag = parse_image_ref(chosen_ref)
        slug = slugify_image_ref(f"{name}:{tag}")

        manifest_digest = str(desc.get("digest") or "")
        manifest_blob = self._blob_path(stage_dir, manifest_digest)
        manifest_data = json.loads(manifest_blob.read_text(encoding="utf-8"))

        # Handle nested image index if manifest points to another index
        if manifest_data.get("manifests"):
            host_arch = _host_oci_arch()
            sub_manifests = manifest_data["manifests"]
            chosen_sub = next(
                (
                    m
                    for m in sub_manifests
                    if (m.get("platform") or {}).get("architecture") == host_arch
                ),
                sub_manifests[0],
            )
            manifest_blob = self._blob_path(stage_dir, str(chosen_sub.get("digest") or ""))
            manifest_data = json.loads(manifest_blob.read_text(encoding="utf-8"))

        config_digest = str((manifest_data.get("config") or {}).get("digest") or "")
        config_data: dict[str, Any] = {}
        if config_digest:
            config_blob = self._blob_path(stage_dir, config_digest)
            if config_blob.is_file():
                config_data = json.loads(config_blob.read_text(encoding="utf-8"))

        layer_paths: list[Path] = []
        for layer_desc in manifest_data.get("layers") or []:
            ldigest = str(layer_desc.get("digest") or "")
            if ldigest:
                layer_paths.append(self._blob_path(stage_dir, ldigest))

        return self._materialize_layers(
            dest_image_dir=dest_image_dir,
            name=name,
            tag=tag,
            slug=slug,
            config_data=config_data,
            layer_paths=layer_paths,
            source=f"oci-tar:{source_tar.name}",
        )

    def _assemble_plain_rootfs(
        self,
        src: Path,
        dest_image_dir: Path,
        *,
        image_name: str,
    ) -> OCIImageMetadata:
        name, tag = parse_image_ref(image_name)
        slug = slugify_image_ref(f"{name}:{tag}")
        return self._materialize_layers(
            dest_image_dir=dest_image_dir,
            name=name,
            tag=tag,
            slug=slug,
            config_data={},
            layer_paths=[src],
            source=f"rootfs-tar:{src.name}",
        )

    @staticmethod
    def _blob_path(stage_dir: Path, digest: str) -> Path:
        if ":" not in digest:
            raise OCIImageError(f"Invalid OCI blob digest: {digest!r}")
        algo, hex_digest = digest.split(":", 1)
        if not re.fullmatch(r"[a-z0-9]+", algo) or not re.fullmatch(r"[0-9a-fA-F]{16,128}", hex_digest):
            raise OCIImageError(f"Unsafe OCI blob digest: {digest!r}")
        rel = f"blobs/{algo}/{hex_digest}"
        path = _safe_rootfs_target(stage_dir, rel)
        if not path.is_file():
            raise OCIImageError(f"Missing OCI blob: {rel}")
        return path

    @staticmethod
    def _materialize_layers(
        *,
        dest_image_dir: Path,
        name: str,
        tag: str,
        slug: str,
        config_data: dict[str, Any],
        layer_paths: list[Path],
        source: str,
    ) -> OCIImageMetadata:
        if dest_image_dir.exists():
            shutil.rmtree(dest_image_dir)
        rootfs = dest_image_dir / "rootfs"
        blobs_dir = dest_image_dir / "layers"
        rootfs.mkdir(parents=True, exist_ok=True)
        blobs_dir.mkdir(parents=True, exist_ok=True)

        layer_digests: list[str] = []
        for idx, layer_path in enumerate(layer_paths):
            layer_sha = _stream_file_sha256(layer_path)
            layer_digests.append(f"sha256:{layer_sha}")
            # Retain compressed base layer reference for fast zero-repack export
            stored_layer = blobs_dir / f"{idx:03d}_{layer_sha}.tar"
            shutil.copy2(layer_path, stored_layer)
            extract_layer_tar_to_rootfs(layer_path, rootfs)

        cfg_inner = config_data.get("config") or {}
        workdir = str(cfg_inner.get("WorkingDir") or DEFAULT_UBUNTU_WORKDIR)
        user = str(cfg_inner.get("User") or DEFAULT_UBUNTU_USER)
        env = [str(e) for e in (cfg_inner.get("Env") or DEFAULT_UBUNTU_ENV)]
        cmd = [str(c) for c in (cfg_inner.get("Cmd") or ["/bin/sh"])]
        entrypoint = [str(e) for e in (cfg_inner.get("Entrypoint") or [])]
        arch = str(config_data.get("architecture") or _host_oci_arch())
        os_name = str(config_data.get("os") or "linux")
        created_at = str(config_data.get("created") or _utc_now_iso())

        _ensure_nonroot_workspace_layout(rootfs, user=user or DEFAULT_UBUNTU_USER, workdir=workdir)

        # Save OCI config + base file index for CoW diffing
        normalized_config = {
            "architecture": arch,
            "os": os_name,
            "created": created_at,
            "config": {
                "Env": env,
                "WorkingDir": workdir,
                "User": user,
                "Cmd": cmd,
                "Entrypoint": entrypoint,
            },
            "rootfs": {
                "type": "layers",
                "diff_ids": list(
                    (config_data.get("rootfs") or {}).get("diff_ids") or layer_digests
                ),
            },
        }
        config_bytes = json.dumps(normalized_config, indent=2, sort_keys=True).encode("utf-8")
        config_digest = f"sha256:{hashlib.sha256(config_bytes).hexdigest()}"
        (dest_image_dir / "oci_config.json").write_bytes(config_bytes)

        base_index = _snapshot_rootfs_index(rootfs)
        (dest_image_dir / "base_index.json").write_text(
            json.dumps(base_index, sort_keys=True), encoding="utf-8"
        )

        meta = OCIImageMetadata(
            name=name,
            tag=tag,
            slug=slug,
            digest=config_digest,
            rootfs_path=rootfs,
            image_dir=dest_image_dir,
            architecture=arch,
            os_name=os_name,
            created_at=created_at,
            env=env,
            workdir=workdir,
            user=user,
            cmd=cmd,
            entrypoint=entrypoint,
            layer_digests=layer_digests,
            source=source,
        )
        (dest_image_dir / "metadata.json").write_text(
            json.dumps(meta.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return meta


class OCIImageStore:
    """Manages ~/.em-harness/images/ with zero Docker daemon dependency."""

    def __init__(self, harness_home: Path) -> None:
        self.harness_home = harness_home.expanduser().resolve()
        self.images_dir = self.harness_home / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._reader = OCIArchiveReader()
        self._metadata_cache: dict[str, OCIImageMetadata] = {}

    def clear_caches(self) -> bool:
        """Release cached metadata dicts so idle memory drops to zero."""
        had_items = bool(self._metadata_cache)
        self._metadata_cache.clear()
        return had_items

    def list_images(self) -> list[OCIImageMetadata]:
        out: list[OCIImageMetadata] = []
        if not self.images_dir.is_dir():
            return out
        for entry in sorted(self.images_dir.iterdir(), key=lambda p: p.name):
            meta_file = entry / "metadata.json"
            if not entry.is_dir() or not meta_file.is_file():
                continue
            try:
                raw = json.loads(meta_file.read_text(encoding="utf-8"))
                meta = OCIImageMetadata.from_dict(raw, image_dir=entry)
                out.append(meta)
            except Exception:
                continue
        return out

    def get_image(self, image_ref_or_slug: str) -> OCIImageMetadata | None:
        cleaned = image_ref_or_slug.strip()
        if not cleaned:
            return None
        if cleaned in self._metadata_cache:
            cached = self._metadata_cache[cleaned]
            if cached.rootfs_path.is_dir():
                return cached
            self._metadata_cache.pop(cleaned, None)

        slug = slugify_image_ref(cleaned)
        for candidate_slug in (cleaned, slug):
            candidate_dir = self.images_dir / candidate_slug
            meta_file = candidate_dir / "metadata.json"
            if meta_file.is_file():
                meta = OCIImageMetadata.from_dict(
                    json.loads(meta_file.read_text(encoding="utf-8")),
                    image_dir=candidate_dir,
                )
                self._metadata_cache[cleaned] = meta
                return meta

        for img in self.list_images():
            if img.full_ref == cleaned or img.slug == slug or img.name == cleaned:
                self._metadata_cache[cleaned] = img
                return img
        return None

    def delete_image(self, image_ref_or_slug: str) -> bool:
        meta = self.get_image(image_ref_or_slug)
        if meta is None:
            return False
        shutil.rmtree(meta.image_dir, ignore_errors=True)
        self._metadata_cache.clear()
        return True

    def import_tar(self, tar_path: Path, *, image_name: str | None = None) -> OCIImageMetadata:
        """Import a docker save, OCI layout, or plain rootfs .tar/.tar.gz archive."""
        # Pre-compute destination slug; if image_name isn't provided, unpack into temp then rename
        if image_name:
            slug = slugify_image_ref(image_name)
            dest_dir = self.images_dir / slug
            meta = self._reader.unpack_archive(tar_path, dest_dir, image_name=image_name)
        else:
            tmp_dest = Path(tempfile.mkdtemp(prefix=".img-stage-", dir=str(self.images_dir)))
            try:
                meta = self._reader.unpack_archive(tar_path, tmp_dest, image_name=None)
                final_dir = self.images_dir / meta.slug
                if final_dir.exists():
                    shutil.rmtree(final_dir)
                shutil.move(str(tmp_dest), str(final_dir))
                meta.image_dir = final_dir
                meta.rootfs_path = final_dir / "rootfs"
            except Exception:
                shutil.rmtree(tmp_dest, ignore_errors=True)
                raise
        self._metadata_cache[meta.full_ref] = meta
        return meta

    def bootstrap_embedded_ubuntu(
        self,
        *,
        image_ref: str = DEFAULT_UBUNTU_IMAGE,
        source: str = "embedded-ubuntu-24.04",
    ) -> OCIImageMetadata:
        """Create a self-contained Ubuntu 24.04 workspace rootfs with non-root UID 1000 agent + /workspace."""
        name, tag = parse_image_ref(image_ref)
        slug = slugify_image_ref(f"{name}:{tag}")
        dest_dir = self.images_dir / slug
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        rootfs = dest_dir / "rootfs"
        layers_dir = dest_dir / "layers"
        rootfs.mkdir(parents=True, exist_ok=True)
        layers_dir.mkdir(parents=True, exist_ok=True)

        _ensure_nonroot_workspace_layout(
            rootfs, user=DEFAULT_UBUNTU_USER, workdir=DEFAULT_UBUNTU_WORKDIR
        )
        # Create base layer tar.gz for export compatibility
        base_layer_path = layers_dir / "000_base.tar.gz"
        diff_id = _write_directory_layer_targz(rootfs, base_layer_path)

        config_obj = {
            "architecture": _host_oci_arch(),
            "os": "linux",
            "created": _utc_now_iso(),
            "config": {
                "Env": list(DEFAULT_UBUNTU_ENV),
                "WorkingDir": DEFAULT_UBUNTU_WORKDIR,
                "User": DEFAULT_UBUNTU_USER,
                "Cmd": ["/bin/sh"],
                "Entrypoint": [],
            },
            "rootfs": {
                "type": "layers",
                "diff_ids": [diff_id],
            },
        }
        cfg_bytes = json.dumps(config_obj, indent=2, sort_keys=True).encode("utf-8")
        cfg_digest = f"sha256:{hashlib.sha256(cfg_bytes).hexdigest()}"
        (dest_dir / "oci_config.json").write_bytes(cfg_bytes)
        (dest_dir / "base_index.json").write_text(
            json.dumps(_snapshot_rootfs_index(rootfs), sort_keys=True), encoding="utf-8"
        )

        meta = OCIImageMetadata(
            name=name,
            tag=tag,
            slug=slug,
            digest=cfg_digest,
            rootfs_path=rootfs,
            image_dir=dest_dir,
            architecture=_host_oci_arch(),
            os_name="linux",
            created_at=config_obj["created"],
            env=list(DEFAULT_UBUNTU_ENV),
            workdir=DEFAULT_UBUNTU_WORKDIR,
            user=DEFAULT_UBUNTU_USER,
            cmd=["/bin/sh"],
            entrypoint=[],
            layer_digests=[diff_id],
            source=source,
        )
        (dest_dir / "metadata.json").write_text(
            json.dumps(meta.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self._metadata_cache[meta.full_ref] = meta
        return meta

    def ensure_default_ubuntu(
        self,
        *,
        allow_network: bool = True,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 45.0,
    ) -> OCIImageMetadata:
        """Return local ubuntu:24.04 workspace image, pulling via pure httpx if online or bootstrapping offline."""
        existing = self.get_image(DEFAULT_UBUNTU_IMAGE)
        if existing is not None:
            return existing
        if allow_network:
            try:
                return self.pull_registry_image(
                    DEFAULT_UBUNTU_IMAGE,
                    transport=transport,
                    timeout=timeout,
                )
            except Exception:
                try:
                    return self._pull_ubuntu_cloud_tarball(transport=transport, timeout=timeout)
                except Exception:
                    pass
        return self.bootstrap_embedded_ubuntu()

    def _pull_ubuntu_cloud_tarball(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 45.0,
    ) -> OCIImageMetadata:
        arch = _host_oci_arch()
        url = UBUNTU_NOBLE_ROOTFS_URLS.get(arch, UBUNTU_NOBLE_ROOTFS_URLS["amd64"])
        tmp_dir = Path(tempfile.mkdtemp(prefix=".ubuntu-pull-", dir=str(self.images_dir)))
        tar_dest = tmp_dir / "ubuntu-noble-root.tar.gz"
        try:
            with httpx.Client(
                transport=transport, timeout=timeout, follow_redirects=True
            ) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with tar_dest.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=STREAM_CHUNK_BYTES):
                            if chunk:
                                fh.write(chunk)
            return self.import_tar(tar_dest, image_name=DEFAULT_UBUNTU_IMAGE)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def pull_registry_image(
        self,
        image_ref: str,
        *,
        registry_url: str = DEFAULT_DOCKER_REGISTRY,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 60.0,
    ) -> OCIImageMetadata:
        """Pull an OCI/Docker image directly from OCI Registry v2 via bundled httpx (streaming 1 MiB chunks)."""
        name, tag = parse_image_ref(image_ref)
        repo = name if "/" in name else f"library/{name}"
        base = registry_url.rstrip("/")
        slug = slugify_image_ref(f"{name}:{tag}")
        tmp_dir = Path(tempfile.mkdtemp(prefix=".oci-pull-", dir=str(self.images_dir)))
        try:
            with httpx.Client(
                transport=transport, timeout=timeout, follow_redirects=True
            ) as client:
                headers = {"Accept": ", ".join(_OCI_MEDIA_TYPES)}
                manifest_url = f"{base}/v2/{repo}/manifests/{tag}"
                resp = client.get(manifest_url, headers=headers)
                if resp.status_code == 401:
                    token = self._fetch_bearer_token(client, resp.headers.get("www-authenticate", ""))
                    if token:
                        headers["Authorization"] = f"Bearer {token}"
                        resp = client.get(manifest_url, headers=headers)
                resp.raise_for_status()
                manifest = resp.json()

                # Resolve multi-arch manifest list / OCI index
                if manifest.get("manifests"):
                    arch = _host_oci_arch()
                    chosen = next(
                        (
                            m
                            for m in manifest["manifests"]
                            if (m.get("platform") or {}).get("os", "linux") == "linux"
                            and (m.get("platform") or {}).get("architecture") == arch
                        ),
                        manifest["manifests"][0],
                    )
                    sub_digest = chosen["digest"]
                    sub_resp = client.get(f"{base}/v2/{repo}/manifests/{sub_digest}", headers=headers)
                    sub_resp.raise_for_status()
                    manifest = sub_resp.json()

                config_digest = str((manifest.get("config") or {}).get("digest") or "")
                config_data: dict[str, Any] = {}
                if config_digest:
                    cfg_path = tmp_dir / "config.json"
                    self._stream_download_blob(
                        client,
                        f"{base}/v2/{repo}/blobs/{config_digest}",
                        cfg_path,
                        expected_digest=config_digest,
                        headers=headers,
                    )
                    config_data = json.loads(cfg_path.read_text(encoding="utf-8"))

                layer_paths: list[Path] = []
                for idx, layer_desc in enumerate(manifest.get("layers") or []):
                    ldigest = str(layer_desc.get("digest") or "")
                    if not ldigest:
                        continue
                    lp = tmp_dir / f"layer_{idx:03d}.tar.gz"
                    self._stream_download_blob(
                        client,
                        f"{base}/v2/{repo}/blobs/{ldigest}",
                        lp,
                        expected_digest=ldigest,
                        headers=headers,
                    )
                    layer_paths.append(lp)

            dest_dir = self.images_dir / slug
            meta = self._reader._materialize_layers(
                dest_image_dir=dest_dir,
                name=name,
                tag=tag,
                slug=slug,
                config_data=config_data,
                layer_paths=layer_paths,
                source=f"registry:{base}/{repo}:{tag}",
            )
            self._metadata_cache[meta.full_ref] = meta
            return meta
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @staticmethod
    def _fetch_bearer_token(client: httpx.Client, www_authenticate: str) -> str | None:
        if not www_authenticate or not www_authenticate.lower().startswith("bearer "):
            return None
        params = dict(_WWW_AUTH_PARAM_RE.findall(www_authenticate))
        realm = params.get("realm")
        if not realm:
            return None
        query: dict[str, str] = {}
        if "service" in params:
            query["service"] = params["service"]
        if "scope" in params:
            query["scope"] = params["scope"]
        resp = client.get(realm, params=query)
        resp.raise_for_status()
        payload = resp.json()
        return str(payload.get("token") or payload.get("access_token") or "") or None

    @staticmethod
    def _stream_download_blob(
        client: httpx.Client,
        url: str,
        dest: Path,
        *,
        expected_digest: str,
        headers: dict[str, str],
    ) -> None:
        hasher = hashlib.sha256()
        with client.stream("GET", url, headers=headers) as resp:
            resp.raise_for_status()
            with dest.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=STREAM_CHUNK_BYTES):
                    if chunk:
                        hasher.update(chunk)
                        fh.write(chunk)
        if expected_digest.startswith("sha256:"):
            actual = f"sha256:{hasher.hexdigest()}"
            if actual != expected_digest:
                dest.unlink(missing_ok=True)
                raise OCIImageError(
                    f"Blob SHA-256 mismatch: expected {expected_digest}, got {actual}"
                )

    def workspace_upperdir_path(
        self,
        image_ref: str,
        *,
        session_id: str | None = None,
    ) -> Path:
        """Return the deterministic disk path for a virtual workspace CoW upperdir."""
        meta = self.get_image(image_ref)
        slug = meta.slug if meta is not None else slugify_image_ref(image_ref)
        tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", session_id or "active")[:48]
        return self.harness_home / "workspaces" / f"{slug}_{tag}"

    def create_workspace_upperdir(
        self,
        image_ref: str,
        *,
        session_id: str | None = None,
        reuse_existing: bool = False,
    ) -> Path:
        """Create (or reuse) an isolated CoW upperdir copy of the image's rootfs for tracking modifications."""
        meta = self.get_image(image_ref)
        if meta is None:
            raise OCIImageError(f"OCI image not found: {image_ref!r}")
        upper_root = self.workspace_upperdir_path(meta.full_ref, session_id=session_id)
        if reuse_existing and upper_root.is_dir():
            return upper_root
        if upper_root.exists():
            shutil.rmtree(upper_root)
        upper_root.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(meta.rootfs_path, upper_root, symlinks=True)
        return upper_root

    def create_empty_ubuntu_workspace(
        self,
        *,
        session_id: str | None = None,
        image_ref: str = DEFAULT_UBUNTU_IMAGE,
        allow_network: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> tuple[OCIImageMetadata, Path]:
        """Create a brand-new, empty Ubuntu Docker/OCI virtual workspace (standalone, zero Docker daemon).

        Uses local Ubuntu OCI image if cached, optionally pulls via pure httpx if ``allow_network=True``,
        or bootstraps the standalone embedded Ubuntu 24.04 rootfs offline. Guarantees a clean empty
        ``/workspace`` directory inside the virtual workspace.
        """
        meta = self.get_image(image_ref)
        if meta is None:
            if image_ref == DEFAULT_UBUNTU_IMAGE or image_ref.startswith("ubuntu"):
                meta = self.ensure_default_ubuntu(allow_network=allow_network, transport=transport)
            else:
                meta = self.bootstrap_embedded_ubuntu(image_ref=image_ref)
        ws_tag = session_id or f"ubuntu_{int(os.getpid())}_{secrets.token_hex(3)}"
        upper_root = self.create_workspace_upperdir(
            meta.full_ref,
            session_id=ws_tag,
            reuse_existing=False,
        )
        ws_rel = (meta.workdir or DEFAULT_UBUNTU_WORKDIR).lstrip("/") or "workspace"
        ws_dir = upper_root / ws_rel
        if ws_dir.exists():
            shutil.rmtree(ws_dir)
        ws_dir.mkdir(parents=True, exist_ok=True)
        return meta, upper_root

    def has_workspace_upperdir(
        self,
        image_ref: str,
        *,
        session_id: str | None = None,
    ) -> bool:
        """Return True if a virtual workspace upperdir exists on disk for (image_ref, session_id)."""
        return self.workspace_upperdir_path(image_ref, session_id=session_id).is_dir()

    def clone_workspace_upperdir(
        self,
        image_ref: str,
        *,
        source_session_id: str,
        target_session_id: str,
        overwrite: bool = True,
    ) -> Path:
        """Clone an existing virtual workspace upperdir into a new independent workspace_id."""
        meta = self.get_image(image_ref)
        resolved_ref = meta.full_ref if meta is not None else image_ref
        src = self.workspace_upperdir_path(resolved_ref, session_id=source_session_id)
        dst = self.workspace_upperdir_path(resolved_ref, session_id=target_session_id)
        if not src.is_dir():
            if meta is None and resolved_ref.startswith("ubuntu"):
                meta = self.ensure_default_ubuntu(allow_network=False)
                resolved_ref = meta.full_ref
            if meta is not None:
                return self.create_workspace_upperdir(
                    resolved_ref,
                    session_id=target_session_id,
                    reuse_existing=not overwrite,
                )
            raise OCIImageError(
                f"Source virtual workspace for {resolved_ref!r} (id={source_session_id!r}) not found on disk."
            )
        if src.resolve() == dst.resolve():
            return dst
        if dst.exists():
            if not overwrite:
                raise OCIImageError(f"Target virtual workspace already exists: {dst}")
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, symlinks=True)
        return dst

    def list_workspaces(self) -> list[Path]:
        """Return existing virtual workspace upperdir directories on disk."""
        ws_root = self.harness_home / "workspaces"
        if not ws_root.is_dir():
            return []
        return sorted(p for p in ws_root.iterdir() if p.is_dir())

    def list_virtual_workspace_records(self) -> list[VirtualWorkspaceRecord]:
        """Inspect persisted virtual workspace upperdirs on disk and pair them with stored images."""
        images = sorted(self.list_images(), key=lambda m: len(m.slug), reverse=True)
        records: list[VirtualWorkspaceRecord] = []
        for ws_dir in self.list_workspaces():
            dname = ws_dir.name
            matched_ref = ""
            matched_id = dname
            for meta in images:
                prefix = f"{meta.slug}_"
                if dname.startswith(prefix):
                    matched_ref = meta.full_ref
                    matched_id = dname[len(prefix) :] or "active"
                    break
            ws_workdir = ws_dir / DEFAULT_UBUNTU_WORKDIR.lstrip("/")
            fcount = 0
            if ws_workdir.is_dir():
                try:
                    for _r, _dirs, _files in os.walk(ws_workdir, followlinks=False):
                        fcount += len(_files)
                except Exception:
                    fcount = 0
            records.append(
                VirtualWorkspaceRecord(
                    workspace_id=matched_id,
                    image_ref=matched_ref,
                    upperdir_path=ws_dir,
                    dir_name=dname,
                    exists_on_disk=True,
                    file_count=fcount,
                )
            )
        return records

    def delete_workspace_upperdir(self, upperdir_path: Path) -> bool:
        """Delete a virtual workspace upperdir strictly under harness_home/workspaces."""
        ws_root = (self.harness_home / "workspaces").resolve()
        target = upperdir_path.resolve()
        try:
            target.relative_to(ws_root)
        except ValueError:
            return False
        if target.exists() and target != ws_root:
            shutil.rmtree(target, ignore_errors=True)
            return True
        return False

    def rename_workspace_upperdir(
        self,
        image_ref: str,
        *,
        old_session_id: str,
        new_session_id: str,
    ) -> Path:
        """Rename a persisted virtual workspace upperdir to a new workspace ID."""
        clean_old = old_session_id.strip()
        clean_new = re.sub(r"[^a-zA-Z0-9_-]+", "_", new_session_id.strip()).strip("_")[:48]
        if not clean_old or not clean_new:
            raise OCIImageError("Both old and new virtual workspace IDs are required.")
        meta = self.get_image(image_ref)
        resolved_ref = meta.full_ref if meta is not None else image_ref.strip()
        src = self.workspace_upperdir_path(resolved_ref, session_id=clean_old)
        dst = self.workspace_upperdir_path(resolved_ref, session_id=clean_new)
        if not src.is_dir():
            raise OCIImageError(
                f"Virtual workspace '{clean_old}' for image '{resolved_ref}' not found on disk."
            )
        if src.resolve() == dst.resolve():
            return dst
        if dst.exists():
            raise OCIImageError(f"A virtual workspace named '{clean_new}' already exists.")
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
        return dst

    def _resolve_workspace_subdir_file(
        self,
        image_ref: str,
        *,
        session_id: str,
        rel_path: str = "",
    ) -> tuple[Path, Path]:
        """Return (workspace_dir, target_path) inside a virtual workspace upperdir's `/workspace`."""
        meta = self.get_image(image_ref)
        resolved_ref = meta.full_ref if meta is not None else image_ref.strip()
        upper = self.workspace_upperdir_path(resolved_ref, session_id=session_id)
        if not upper.is_dir():
            raise OCIImageError(
                f"Virtual workspace '{session_id}' for '{resolved_ref}' does not exist."
            )
        ws_rel = (
            (meta.workdir if meta is not None else DEFAULT_UBUNTU_WORKDIR).lstrip("/")
            or "workspace"
        )
        ws_root = (upper / ws_rel).resolve()
        ws_root.mkdir(parents=True, exist_ok=True)
        clean_rel = rel_path.strip().lstrip("/").replace("\\", "/")
        if not clean_rel:
            return ws_root, ws_root
        candidate = (ws_root / clean_rel).resolve()
        try:
            candidate.relative_to(ws_root)
        except ValueError as exc:
            raise OCIImageError(f"Refusing path outside virtual workspace: {rel_path!r}") from exc
        return ws_root, candidate

    def list_workspace_files(
        self,
        image_ref: str,
        *,
        session_id: str,
        max_files: int = 200,
    ) -> list[str]:
        """List relative file paths stored inside a virtual workspace's `/workspace` directory."""
        ws_root, _ = self._resolve_workspace_subdir_file(image_ref, session_id=session_id)
        files: list[str] = []
        for walk_root, dirnames, filenames in os.walk(ws_root, followlinks=False):
            dirnames.sort()
            filenames.sort()
            wp = Path(walk_root)
            for fname in filenames:
                full = wp / fname
                files.append(full.relative_to(ws_root).as_posix())
                if len(files) >= max_files:
                    return files
        return files

    def read_workspace_file(
        self,
        image_ref: str,
        *,
        session_id: str,
        rel_path: str,
        max_bytes: int = 262_144,
    ) -> str:
        """Read UTF-8 text from a file inside a virtual workspace's `/workspace` directory."""
        _ws_root, target = self._resolve_workspace_subdir_file(
            image_ref, session_id=session_id, rel_path=rel_path
        )
        if not target.is_file():
            raise OCIImageError(f"File not found in virtual workspace: {rel_path!r}")
        raw = target.read_bytes()[:max_bytes]
        return raw.decode("utf-8", errors="replace")

    def write_workspace_file(
        self,
        image_ref: str,
        *,
        session_id: str,
        rel_path: str,
        content: str,
    ) -> Path:
        """Create or modify a text file inside a virtual workspace's `/workspace` directory."""
        ws_root, target = self._resolve_workspace_subdir_file(
            image_ref, session_id=session_id, rel_path=rel_path
        )
        if target == ws_root:
            raise OCIImageError("File path cannot be empty.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
        return target

    def delete_workspace_file(
        self,
        image_ref: str,
        *,
        session_id: str,
        rel_path: str,
    ) -> bool:
        """Delete a file inside a virtual workspace's `/workspace` directory."""
        ws_root, target = self._resolve_workspace_subdir_file(
            image_ref, session_id=session_id, rel_path=rel_path
        )
        if target == ws_root or not target.exists():
            return False
        if target.is_dir():
            shutil.rmtree(target)
            return True
        target.unlink()
        return True

    def diff_rootfs(
        self,
        image_ref: str,
        modified_rootfs: Path,
        *,
        extra_deleted_paths: set[str] | None = None,
    ) -> tuple[list[str], list[str], list[str]]:
        """Diff `modified_rootfs` against the image's base index. Returns (added, modified, deleted)."""
        meta = self.get_image(image_ref)
        if meta is None:
            raise OCIImageError(f"OCI image not found: {image_ref!r}")
        base_index_file = meta.image_dir / "base_index.json"
        if base_index_file.is_file():
            base_index: dict[str, dict[str, Any]] = json.loads(
                base_index_file.read_text(encoding="utf-8")
            )
        else:
            base_index = _snapshot_rootfs_index(meta.rootfs_path)

        cur_index = _snapshot_rootfs_index(modified_rootfs)

        added: list[str] = []
        modified: list[str] = []
        deleted: list[str] = []

        for rel, cur_info in sorted(cur_index.items()):
            prev = base_index.get(rel)
            if prev is None:
                added.append(rel)
            elif prev != cur_info:
                modified.append(rel)

        for rel in sorted(base_index.keys()):
            if rel not in cur_index:
                deleted.append(rel)

        if extra_deleted_paths:
            for dpath in sorted(extra_deleted_paths):
                norm = _normalize_tar_member_path(dpath)
                if norm and norm not in deleted and norm not in cur_index:
                    deleted.append(norm)

        return added, modified, deleted

    def export_docker_tar(
        self,
        image_ref: str,
        output_tar: Path,
        *,
        upperdir: Path | None = None,
        extra_deleted_paths: set[str] | None = None,
        new_tag: str | None = None,
        write_sha256sums: bool = True,
    ) -> OCIExportResult:
        """Diff workspace upperdir against base layers, snapshot a new OCI layer + whiteouts,
        and stream out a standard `docker load -i out.tar`-compatible archive + SHA256SUMS.
        """
        meta = self.get_image(image_ref)
        if meta is None:
            raise OCIImageError(f"OCI image not found: {image_ref!r}")

        target_rootfs = upperdir.resolve() if upperdir is not None else meta.rootfs_path
        added, modified, deleted = self.diff_rootfs(
            image_ref, target_rootfs, extra_deleted_paths=extra_deleted_paths
        )

        out_path = output_tar.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=".oci-export-", dir=str(out_path.parent)))
        try:
            # Load base OCI config
            cfg_file = meta.image_dir / "oci_config.json"
            if cfg_file.is_file():
                oci_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            else:
                oci_cfg = {
                    "architecture": meta.architecture,
                    "os": meta.os_name,
                    "created": meta.created_at or _utc_now_iso(),
                    "config": {
                        "Env": list(meta.env),
                        "WorkingDir": meta.workdir,
                        "User": meta.user,
                        "Cmd": list(meta.cmd),
                        "Entrypoint": list(meta.entrypoint),
                    },
                    "rootfs": {"type": "layers", "diff_ids": []},
                }

            # Gather existing base layers (or synthesize one from base rootfs)
            layer_entries: list[tuple[str, Path]] = []  # (archive_member_path, disk_file)
            diff_ids: list[str] = []
            layers_dir = meta.image_dir / "layers"
            existing_layers = sorted(layers_dir.glob("*.tar*")) if layers_dir.is_dir() else []
            if existing_layers:
                for lp in existing_layers:
                    # Compute uncompressed diff_id & store under <layer_id>/layer.tar
                    l_uncomp_sha, raw_tar_path = _materialize_uncompressed_layer(lp, stage_dir)
                    diff_ids.append(f"sha256:{l_uncomp_sha}")
                    layer_entries.append((f"{l_uncomp_sha}/layer.tar", raw_tar_path))
            else:
                base_layer = stage_dir / "base_layer.tar.gz"
                base_diff_id = _write_directory_layer_targz(meta.rootfs_path, base_layer)
                base_sha = base_diff_id.split(":", 1)[1]
                diff_ids.append(base_diff_id)
                layer_entries.append((f"{base_sha}/layer.tar", base_layer))

            # Build delta layer containing added/modified files + .wh.* whiteout entries
            delta_layer_gz = stage_dir / "delta_layer.tar.gz"
            delta_diff_id, whiteout_count = _write_delta_layer_targz(
                target_rootfs,
                added_and_modified=sorted(set(added + modified)),
                deleted=deleted,
                dest_targz=delta_layer_gz,
            )
            if added or modified or deleted:
                delta_sha = delta_diff_id.split(":", 1)[1]
                diff_ids.append(delta_diff_id)
                layer_entries.append((f"{delta_sha}/layer.tar", delta_layer_gz))

            export_ref = new_tag or meta.full_ref
            exp_name, exp_tag = parse_image_ref(export_ref)
            now_iso = _utc_now_iso()
            oci_cfg["created"] = now_iso
            oci_cfg.setdefault("rootfs", {})["type"] = "layers"
            oci_cfg["rootfs"]["diff_ids"] = diff_ids
            oci_cfg.setdefault("history", []).append(
                {
                    "created": now_iso,
                    "created_by": f"em-harness snapshot (+{len(added)} ~{len(modified)} -{len(deleted)})",
                }
            )

            config_bytes = json.dumps(oci_cfg, sort_keys=True).encode("utf-8")
            config_sha = hashlib.sha256(config_bytes).hexdigest()
            config_filename = f"{config_sha}.json"
            config_disk = stage_dir / config_filename
            config_disk.write_bytes(config_bytes)

            manifest_payload = [
                {
                    "Config": config_filename,
                    "RepoTags": [f"{exp_name}:{exp_tag}"],
                    "Layers": [member_name for member_name, _ in layer_entries],
                }
            ]
            manifest_disk = stage_dir / "manifest.json"
            manifest_disk.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

            top_layer_id = (
                layer_entries[-1][0].split("/", 1)[0] if layer_entries else config_sha
            )
            repos_disk = stage_dir / "repositories"
            repos_disk.write_text(
                json.dumps({exp_name: {exp_tag: top_layer_id}}) + "\n", encoding="utf-8"
            )

            # Stream standard docker save .tar output
            with tarfile.open(str(out_path), mode="w") as out_tf:
                out_tf.add(str(config_disk), arcname=config_filename)
                out_tf.add(str(manifest_disk), arcname="manifest.json")
                out_tf.add(str(repos_disk), arcname="repositories")
                for member_name, disk_file in layer_entries:
                    out_tf.add(str(disk_file), arcname=member_name)

            tar_sha256 = _stream_file_sha256(out_path)
            sha_file: Path | None = None
            if write_sha256sums:
                sha_file = out_path.parent / "SHA256SUMS"
                sha_file.write_text(f"{tar_sha256}  {out_path.name}\n", encoding="utf-8")

            return OCIExportResult(
                tar_path=out_path,
                sha256_path=sha_file,
                tar_sha256=tar_sha256,
                layer_diff_id=delta_diff_id,
                added_files=added,
                modified_files=modified,
                deleted_files=deleted,
                whiteout_count=whiteout_count,
                bytes_written=out_path.stat().st_size,
            )
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    def build_from_dockerfile(
        self,
        dockerfile_text: str,
        *,
        tag: str,
        context_dir: Path | None = None,
        run_executor: Any | None = None,
        allow_network: bool = False,
    ) -> OCIImageMetadata:
        """Pure-Python subset Dockerfile runner (FROM, ENV, WORKDIR, COPY, RUN, USER).

        Builds a new OCI image in ~/.em-harness/images/ with zero Docker daemon.
        """
        instructions = _parse_dockerfile_instructions(dockerfile_text)
        if not instructions or instructions[0][0] != "FROM":
            raise OCIImageError("Dockerfile must start with a FROM instruction.")

        base_ref = instructions[0][1].split()[0]
        base_meta = self.get_image(base_ref)
        if base_meta is None:
            if base_ref.startswith("ubuntu"):
                base_meta = self.ensure_default_ubuntu(allow_network=allow_network)
            elif allow_network:
                base_meta = self.pull_registry_image(base_ref)
            else:
                raise OCIImageError(f"Base image {base_ref!r} not found in local OCI image store.")

        name, parsed_tag = parse_image_ref(tag)
        slug = slugify_image_ref(f"{name}:{parsed_tag}")
        dest_dir = self.images_dir / slug
        stage_rootfs = Path(tempfile.mkdtemp(prefix=".oci-build-", dir=str(self.images_dir)))
        try:
            shutil.copytree(base_meta.rootfs_path, stage_rootfs / "rootfs", symlinks=True)
            rootfs = stage_rootfs / "rootfs"
            env_map = _env_list_to_dict(base_meta.env)
            workdir = base_meta.workdir or DEFAULT_UBUNTU_WORKDIR
            user = base_meta.user or DEFAULT_UBUNTU_USER

            for op, arg in instructions[1:]:
                if op == "ENV":
                    for k, v in _parse_env_arg(arg).items():
                        env_map[k] = v
                elif op == "WORKDIR":
                    wd = arg.strip()
                    if wd.startswith("/"):
                        workdir = posixpath.normpath(wd)
                    else:
                        workdir = posixpath.normpath(posixpath.join(workdir, wd))
                    wd_rel = workdir.lstrip("/")
                    if wd_rel:
                        _safe_rootfs_target(rootfs, wd_rel).mkdir(parents=True, exist_ok=True)
                elif op == "USER":
                    user = arg.strip() or user
                elif op == "COPY":
                    if context_dir is None:
                        raise OCIImageError("Dockerfile COPY requires a build context directory.")
                    parts = shlex.split(arg)
                    if len(parts) < 2:
                        raise OCIImageError(f"Invalid COPY instruction: {arg!r}")
                    src_rel, dst_raw = parts[0], parts[-1]
                    src_path = resolve_within_workspace(context_dir.resolve(), src_rel)
                    dst_virt = (
                        posixpath.normpath(dst_raw)
                        if dst_raw.startswith("/")
                        else posixpath.normpath(posixpath.join(workdir, dst_raw))
                    )
                    dst_rel = dst_virt.lstrip("/")
                    dst_target = rootfs if not dst_rel else _safe_rootfs_target(rootfs, dst_rel)
                    if src_path.is_dir():
                        if dst_target.exists() and dst_target.is_file():
                            dst_target.unlink()
                        shutil.copytree(src_path, dst_target, dirs_exist_ok=True, symlinks=False)
                    elif src_path.is_file():
                        if dst_raw.endswith("/") or dst_target.is_dir():
                            dst_target.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(src_path, dst_target / src_path.name)
                        else:
                            dst_target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(src_path, dst_target)
                    else:
                        raise FileNotFoundError(f"COPY source not found in build context: {src_rel!r}")
                elif op == "RUN":
                    if run_executor is not None:
                        exit_code, stderr_text = run_executor(
                            command=arg,
                            rootfs=rootfs,
                            workdir=workdir,
                            env=dict(env_map),
                            user=user,
                        )
                        if exit_code != 0:
                            raise OCIImageError(
                                f"Dockerfile RUN failed (exit {exit_code}): {arg!r}\n{stderr_text}"
                            )
                else:
                    raise OCIImageError(f"Unsupported Dockerfile instruction: {op}")

            _ensure_nonroot_workspace_layout(rootfs, user=user, workdir=workdir)

            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
            layers_dir = dest_dir / "layers"
            layers_dir.mkdir(parents=True, exist_ok=True)
            final_rootfs = dest_dir / "rootfs"
            shutil.move(str(rootfs), str(final_rootfs))

            layer_gz = layers_dir / "000_built.tar.gz"
            diff_id = _write_directory_layer_targz(final_rootfs, layer_gz)

            env_list = [f"{k}={v}" for k, v in sorted(env_map.items())]
            cfg_obj = {
                "architecture": base_meta.architecture,
                "os": base_meta.os_name,
                "created": _utc_now_iso(),
                "config": {
                    "Env": env_list,
                    "WorkingDir": workdir,
                    "User": user,
                    "Cmd": list(base_meta.cmd),
                    "Entrypoint": list(base_meta.entrypoint),
                },
                "rootfs": {"type": "layers", "diff_ids": [diff_id]},
            }
            cfg_bytes = json.dumps(cfg_obj, indent=2, sort_keys=True).encode("utf-8")
            cfg_digest = f"sha256:{hashlib.sha256(cfg_bytes).hexdigest()}"
            (dest_dir / "oci_config.json").write_bytes(cfg_bytes)
            (dest_dir / "base_index.json").write_text(
                json.dumps(_snapshot_rootfs_index(final_rootfs), sort_keys=True),
                encoding="utf-8",
            )

            meta = OCIImageMetadata(
                name=name,
                tag=parsed_tag,
                slug=slug,
                digest=cfg_digest,
                rootfs_path=final_rootfs,
                image_dir=dest_dir,
                architecture=base_meta.architecture,
                os_name=base_meta.os_name,
                created_at=cfg_obj["created"],
                env=env_list,
                workdir=workdir,
                user=user,
                cmd=list(base_meta.cmd),
                entrypoint=list(base_meta.entrypoint),
                layer_digests=[diff_id],
                source=f"dockerfile:{base_ref}",
            )
            (dest_dir / "metadata.json").write_text(
                json.dumps(meta.to_dict(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            self._metadata_cache[meta.full_ref] = meta
            return meta
        finally:
            shutil.rmtree(stage_rootfs, ignore_errors=True)


def _write_directory_layer_targz(rootfs: Path, dest_targz: Path) -> str:
    """Stream-pack `rootfs` into a gzipped tar layer and return uncompressed sha256 diff_id."""
    uncomp_hash = hashlib.sha256()

    class _HashingGzipStream(io.RawIOBase):
        def __init__(self, gz: gzip.GzipFile) -> None:
            self._gz = gz

        def writable(self) -> bool:
            return True

        def write(self, b: bytes | bytearray | memoryview) -> int:
            raw = bytes(b)
            uncomp_hash.update(raw)
            self._gz.write(raw)
            return len(raw)

    with gzip.open(dest_targz, mode="wb", compresslevel=6) as gz_fh:
        wrapper = _HashingGzipStream(gz_fh)
        with tarfile.open(fileobj=wrapper, mode="w|") as tf:
            root_canon = rootfs.resolve()
            for walk_root, dirnames, filenames in os.walk(root_canon, followlinks=False):
                dirnames.sort()
                filenames.sort()
                walk_path = Path(walk_root)
                for dname in dirnames:
                    full = walk_path / dname
                    rel = full.relative_to(root_canon).as_posix()
                    if full.is_symlink():
                        ti = tarfile.TarInfo(name=rel)
                        ti.type = tarfile.SYMTYPE
                        ti.linkname = os.readlink(full)
                        tf.addfile(ti)
                    else:
                        ti = tarfile.TarInfo(name=rel)
                        ti.type = tarfile.DIRTYPE
                        ti.mode = 0o755
                        tf.addfile(ti)
                for fname in filenames:
                    full = walk_path / fname
                    rel = full.relative_to(root_canon).as_posix()
                    if full.is_symlink():
                        ti = tarfile.TarInfo(name=rel)
                        ti.type = tarfile.SYMTYPE
                        ti.linkname = os.readlink(full)
                        tf.addfile(ti)
                    elif full.is_file():
                        st = full.stat()
                        ti = tarfile.TarInfo(name=rel)
                        ti.size = st.st_size
                        ti.mode = stat.S_IMODE(st.st_mode) or 0o644
                        with full.open("rb") as src_fh:
                            tf.addfile(ti, fileobj=src_fh)

    return f"sha256:{uncomp_hash.hexdigest()}"


def _write_delta_layer_targz(
    rootfs: Path,
    *,
    added_and_modified: list[str],
    deleted: list[str],
    dest_targz: Path,
) -> tuple[str, int]:
    """Stream-pack changed files plus OCI `.wh.<name>` whiteout entries into a gzipped layer."""
    uncomp_hash = hashlib.sha256()
    whiteout_count = 0

    class _HashingGzipStream(io.RawIOBase):
        def __init__(self, gz: gzip.GzipFile) -> None:
            self._gz = gz

        def writable(self) -> bool:
            return True

        def write(self, b: bytes | bytearray | memoryview) -> int:
            raw = bytes(b)
            uncomp_hash.update(raw)
            self._gz.write(raw)
            return len(raw)

    with gzip.open(dest_targz, mode="wb", compresslevel=6) as gz_fh:
        wrapper = _HashingGzipStream(gz_fh)
        with tarfile.open(fileobj=wrapper, mode="w|") as tf:
            for rel in added_and_modified:
                full = _safe_rootfs_target(rootfs, rel)
                if full.is_symlink():
                    ti = tarfile.TarInfo(name=rel)
                    ti.type = tarfile.SYMTYPE
                    ti.linkname = os.readlink(full)
                    tf.addfile(ti)
                elif full.is_file():
                    st = full.stat()
                    ti = tarfile.TarInfo(name=rel)
                    ti.size = st.st_size
                    ti.mode = stat.S_IMODE(st.st_mode) or 0o644
                    with full.open("rb") as src_fh:
                        tf.addfile(ti, fileobj=src_fh)

            for del_rel in deleted:
                parent = posixpath.dirname(del_rel)
                base = posixpath.basename(del_rel)
                wh_name = f"{parent}/{WHITEOUT_PREFIX}{base}" if parent else f"{WHITEOUT_PREFIX}{base}"
                ti = tarfile.TarInfo(name=wh_name)
                ti.size = 0
                ti.mode = 0o644
                tf.addfile(ti, fileobj=io.BytesIO(b""))
                whiteout_count += 1

    return f"sha256:{uncomp_hash.hexdigest()}", whiteout_count


def _materialize_uncompressed_layer(layer_path: Path, stage_dir: Path) -> tuple[str, Path]:
    """Return (uncompressed_sha256, file_path) for an existing stored layer tarball."""
    # Check gzip magic bytes (1f 8b)
    with layer_path.open("rb") as fh:
        magic = fh.read(2)
    hasher = hashlib.sha256()
    if magic == b"\x1f\x8b":
        with gzip.open(layer_path, "rb") as gz:
            while True:
                chunk = gz.read(STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
    else:
        with layer_path.open("rb") as raw:
            while True:
                chunk = raw.read(STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
    return hasher.hexdigest(), layer_path


def _parse_dockerfile_instructions(text: str) -> list[tuple[str, str]]:
    """Parse subset Dockerfile instructions supporting comments and backslash continuations."""
    logical_lines: list[str] = []
    buf = ""
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
        else:
            buf += stripped
            logical_lines.append(buf.strip())
            buf = ""
    if buf.strip():
        logical_lines.append(buf.strip())

    instructions: list[tuple[str, str]] = []
    for line in logical_lines:
        parts = line.split(None, 1)
        if len(parts) < 2:
            raise OCIImageError(f"Malformed Dockerfile instruction: {line!r}")
        instructions.append((parts[0].upper(), parts[1].strip()))
    return instructions


def _env_list_to_dict(env_list: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in env_list:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = v
    return out


def _parse_env_arg(arg: str) -> dict[str, str]:
    tokens = shlex.split(arg)
    if not tokens:
        return {}
    if "=" in tokens[0]:
        out: dict[str, str] = {}
        for tok in tokens:
            if "=" in tok:
                k, v = tok.split("=", 1)
                out[k] = v
        return out
    if len(tokens) >= 2:
        return {tokens[0]: " ".join(tokens[1:])}
    return {}
