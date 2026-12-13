"""Phase 1 tests: Daemonless OCI/Docker .tar import/diff/export, Dockerfile builder,
httpx Registry v2 puller, path-traversal protection, RootfsRunner, and idle unloading.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time

import httpx
import pytest

from em_harness.cli import main as cli_main
from em_harness.sandbox.oci_store import (
    DEFAULT_UBUNTU_IMAGE,
    OCIImageStore,
    extract_layer_tar_to_rootfs,
)
from em_harness.sandbox.rootfs_runner import RootfsRunner
from em_harness.security.paths import PathSecurityError
from em_harness.security.secrets import SecretVault
from em_harness.tools.shell import run_shell_tool


def _make_layer_bytes(entries: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in entries.items():
            raw = data.encode("utf-8") if isinstance(data, str) else data
            ti = tarfile.TarInfo(name=name)
            ti.size = len(raw)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(raw))
    return buf.getvalue()


def _build_docker_save_tar(dest: Path, *, repo_tag: str, layers: list[dict[str, bytes | str]]) -> Path:
    layer_blobs = [_make_layer_bytes(layer) for layer in layers]
    layer_names: list[str] = []
    diff_ids: list[str] = []

    with tarfile.open(str(dest), mode="w") as tf:
        for idx, blob in enumerate(layer_blobs):
            sha = hashlib.sha256(blob).hexdigest()
            member = f"{sha}/layer.tar"
            layer_names.append(member)
            diff_ids.append(f"sha256:{hashlib.sha256(gzip.decompress(blob)).hexdigest()}")
            ti = tarfile.TarInfo(name=member)
            ti.size = len(blob)
            tf.addfile(ti, io.BytesIO(blob))

        cfg = {
            "architecture": "amd64",
            "os": "linux",
            "config": {
                "Env": ["PATH=/usr/bin:/bin", "APP_ENV=prod"],
                "WorkingDir": "/workspace",
                "User": "agent",
            },
            "rootfs": {"type": "layers", "diff_ids": diff_ids},
        }
        cfg_bytes = json.dumps(cfg).encode("utf-8")
        cfg_name = f"{hashlib.sha256(cfg_bytes).hexdigest()}.json"
        ti_cfg = tarfile.TarInfo(name=cfg_name)
        ti_cfg.size = len(cfg_bytes)
        tf.addfile(ti_cfg, io.BytesIO(cfg_bytes))

        manifest = [{"Config": cfg_name, "RepoTags": [repo_tag], "Layers": layer_names}]
        m_bytes = json.dumps(manifest).encode("utf-8")
        ti_m = tarfile.TarInfo(name="manifest.json")
        ti_m.size = len(m_bytes)
        tf.addfile(ti_m, io.BytesIO(m_bytes))

    return dest


def _build_oci_layout_tar(dest: Path, *, ref_name: str, files: dict[str, str]) -> Path:
    layer_blob = _make_layer_bytes(files)
    layer_sha = hashlib.sha256(layer_blob).hexdigest()
    cfg_bytes = json.dumps(
        {
            "architecture": "amd64",
            "os": "linux",
            "config": {"WorkingDir": "/workspace", "Env": ["OCI_TEST=1"]},
            "rootfs": {"type": "layers", "diff_ids": [f"sha256:{layer_sha}"]},
        }
    ).encode("utf-8")
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()

    manifest_bytes = json.dumps(
        {
            "schemaVersion": 2,
            "config": {"digest": f"sha256:{cfg_sha}", "size": len(cfg_bytes)},
            "layers": [{"digest": f"sha256:{layer_sha}", "size": len(layer_blob)}],
        }
    ).encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    index_bytes = json.dumps(
        {
            "schemaVersion": 2,
            "manifests": [
                {
                    "digest": f"sha256:{manifest_sha}",
                    "size": len(manifest_bytes),
                    "annotations": {"org.opencontainers.image.ref.name": ref_name},
                }
            ],
        }
    ).encode("utf-8")

    with tarfile.open(str(dest), mode="w") as tf:
        for arcname, payload in (
            ("oci-layout", b'{"imageLayoutVersion":"1.0.0"}'),
            ("index.json", index_bytes),
            (f"blobs/sha256/{manifest_sha}", manifest_bytes),
            (f"blobs/sha256/{cfg_sha}", cfg_bytes),
            (f"blobs/sha256/{layer_sha}", layer_blob),
        ):
            ti = tarfile.TarInfo(name=arcname)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
    return dest


def test_oci_docker_tar_roundtrip_whiteouts_and_sha256sums(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    store = OCIImageStore(harness_home)

    # Layer 1 creates files; Layer 2 deletes obsolete.txt via OCI whiteout & opaques dir_opq
    src_tar = _build_docker_save_tar(
        tmp_path / "base.tar",
        repo_tag="custom/demo:v1",
        layers=[
            {
                "workspace/hello.txt": "v1\n",
                "workspace/obsolete.txt": "remove me\n",
                "workspace/dir_opq/old.txt": "old\n",
            },
            {
                "workspace/.wh.obsolete.txt": b"",
                "workspace/dir_opq/.wh..wh..opq": b"",
                "workspace/dir_opq/new.txt": "fresh\n",
            },
        ],
    )

    meta = store.import_tar(src_tar)
    assert meta.full_ref == "custom/demo:v1"
    assert (meta.rootfs_path / "workspace/hello.txt").read_text() == "v1\n"
    assert not (meta.rootfs_path / "workspace/obsolete.txt").exists()
    assert not (meta.rootfs_path / "workspace/dir_opq/old.txt").exists()
    assert (meta.rootfs_path / "workspace/dir_opq/new.txt").read_text() == "fresh\n"

    # Mutate CoW upperdir: modify hello.txt, add added.txt, delete dir_opq/new.txt
    upper = store.create_workspace_upperdir("custom/demo:v1", session_id="s1")
    (upper / "workspace/hello.txt").write_text("v2-modified\n", encoding="utf-8")
    (upper / "workspace/added.txt").write_text("brand-new\n", encoding="utf-8")
    (upper / "workspace/dir_opq/new.txt").unlink()

    exported_tar = tmp_path / "out" / "custom-demo-v2.tar"
    exp = store.export_docker_tar(
        "custom/demo:v1",
        exported_tar,
        upperdir=upper,
        new_tag="custom/demo:v2",
        write_sha256sums=True,
    )
    assert exp.tar_path.is_file()
    assert exp.sha256_path is not None and exp.sha256_path.is_file()
    assert exp.tar_sha256 in exp.sha256_path.read_text(encoding="utf-8")
    assert "workspace/added.txt" in exp.added_files
    assert "workspace/hello.txt" in exp.modified_files
    assert "workspace/dir_opq/new.txt" in exp.deleted_files
    assert exp.whiteout_count == 1

    # Re-import exported docker-save .tar into a clean OCIImageStore to verify 100% round-trip
    store2 = OCIImageStore(tmp_path / ".em-harness-reimport")
    meta2 = store2.import_tar(exported_tar)
    assert meta2.full_ref == "custom/demo:v2"
    assert (meta2.rootfs_path / "workspace/hello.txt").read_text() == "v2-modified\n"
    assert (meta2.rootfs_path / "workspace/added.txt").read_text() == "brand-new\n"
    assert not (meta2.rootfs_path / "workspace/dir_opq/new.txt").exists()


def test_oci_layout_import_and_path_traversal_rejection(tmp_path: Path) -> None:
    store = OCIImageStore(tmp_path / ".em-harness")
    oci_tar = _build_oci_layout_tar(
        tmp_path / "oci_layout.tar",
        ref_name="oci-app:1.0",
        files={"workspace/app.py": "print('ok')\n"},
    )
    meta = store.import_tar(oci_tar)
    assert meta.full_ref == "oci-app:1.0"
    assert (meta.rootfs_path / "workspace/app.py").read_text() == "print('ok')\n"

    # Malicious layer attempting ../escape.txt must be blocked
    evil_buf = io.BytesIO()
    with tarfile.open(fileobj=evil_buf, mode="w:gz") as tf:
        data = b"pwned"
        ti = tarfile.TarInfo(name="../../escape.txt")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    evil_buf.seek(0)
    with pytest.raises(PathSecurityError):
        extract_layer_tar_to_rootfs(evil_buf, tmp_path / "safe_rootfs")

    # Malicious relative symlink escaping rootfs must be blocked
    evil_sym = io.BytesIO()
    with tarfile.open(fileobj=evil_sym, mode="w:gz") as tf:
        ti = tarfile.TarInfo(name="workspace/badlink")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "../../../../etc/shadow"
        tf.addfile(ti)
    evil_sym.seek(0)
    with pytest.raises(PathSecurityError):
        extract_layer_tar_to_rootfs(evil_sym, tmp_path / "safe_rootfs_sym")


def test_pure_httpx_registry_pull_and_dockerfile_builder(tmp_path: Path) -> None:
    layer_bytes = _make_layer_bytes({"workspace/from_registry.txt": "hello-oci\n"})
    layer_digest = f"sha256:{hashlib.sha256(layer_bytes).hexdigest()}"
    cfg_bytes = json.dumps(
        {
            "architecture": "amd64",
            "os": "linux",
            "config": {"WorkingDir": "/workspace", "Env": ["PULLED=yes"]},
            "rootfs": {"type": "layers", "diff_ids": [layer_digest]},
        }
    ).encode("utf-8")
    cfg_digest = f"sha256:{hashlib.sha256(cfg_bytes).hexdigest()}"
    manifest_bytes = json.dumps(
        {
            "schemaVersion": 2,
            "config": {"digest": cfg_digest, "size": len(cfg_bytes)},
            "layers": [{"digest": layer_digest, "size": len(layer_bytes)}],
        }
    ).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            return httpx.Response(200, json={"token": "anon-jwt"})
        if request.url.path.endswith("/manifests/24.04"):
            if request.headers.get("authorization") != "Bearer anon-jwt":
                return httpx.Response(
                    401,
                    headers={
                        "Www-Authenticate": 'Bearer realm="https://auth.example/token",service="reg",scope="repo:pull"'
                    },
                )
            return httpx.Response(200, content=manifest_bytes)
        if request.url.path.endswith(f"/blobs/{cfg_digest}"):
            return httpx.Response(200, content=cfg_bytes)
        if request.url.path.endswith(f"/blobs/{layer_digest}"):
            return httpx.Response(200, content=layer_bytes)
        return httpx.Response(404)

    store = OCIImageStore(tmp_path / ".em-harness")
    pulled = store.pull_registry_image(
        DEFAULT_UBUNTU_IMAGE,
        registry_url="https://reg.example",
        transport=httpx.MockTransport(handler),
    )
    assert pulled.full_ref == "ubuntu:24.04"
    assert (pulled.rootfs_path / "workspace/from_registry.txt").read_text() == "hello-oci\n"
    assert "agent:" in (pulled.rootfs_path / "etc/passwd").read_text()

    # Pure-Python subset Dockerfile builder (FROM, ENV, WORKDIR, COPY, RUN, USER)
    ctx = tmp_path / "build_ctx"
    ctx.mkdir()
    (ctx / "hello.py").write_text("print('built')\n", encoding="utf-8")
    run_calls: list[str] = []

    def fake_run(*, command: str, rootfs: Path, workdir: str, env: dict[str, str], user: str):
        run_calls.append(f"{user}@{workdir}:{env.get('CUSTOM_FLAG')}:{command}")
        (rootfs / workdir.lstrip("/") / "ran.marker").write_text("ok", encoding="utf-8")
        return 0, ""

    dockerfile = """
    # Subset Dockerfile test
    FROM ubuntu:24.04
    ENV CUSTOM_FLAG=enabled
    WORKDIR /workspace/app
    USER agent
    COPY hello.py ./hello.py
    RUN echo setup
    """
    built = store.build_from_dockerfile(
        dockerfile,
        tag="custom/env:dev",
        context_dir=ctx,
        run_executor=fake_run,
    )
    assert built.full_ref == "custom/env:dev"
    assert (built.rootfs_path / "workspace/app/hello.py").read_text() == "print('built')\n"
    assert (built.rootfs_path / "workspace/app/ran.marker").read_text() == "ok"
    assert run_calls == ["agent@/workspace/app:enabled:echo setup"]


@pytest.mark.asyncio
async def test_rootfs_runner_shell_redaction_and_idle_unload(tmp_path: Path) -> None:
    harness_home = tmp_path / ".em-harness"
    host_ws = tmp_path / "ws"
    host_ws.mkdir()
    (host_ws / "sample.txt").write_text("from-host\n", encoding="utf-8")

    vault = SecretVault(fallback_path=tmp_path / "vault" / "secrets.json", use_keyring=False)
    vault.set_secret("OCI_TOKEN", "super-secret-oci-value-9876")

    store = OCIImageStore(harness_home)
    ubuntu = store.ensure_default_ubuntu(allow_network=False)
    assert ubuntu.full_ref == "ubuntu:24.04"

    runner = RootfsRunner(
        image_store=store,
        image_ref="ubuntu:24.04",
        vault=vault,
        host_workspace=host_ws,
        mount_mode="isolated",
        idle_timeout_seconds=1.0,
    )
    # 0 MB lazy init before first tool execution
    assert not runner.is_initialized

    res = await run_shell_tool(
        workspace=host_ws,
        arguments={"command": "echo super-secret-oci-value-9876 && cat sample.txt"},
        vault=vault,
        rootfs_runner=runner,
    )
    assert runner.is_initialized
    assert res["exit_code"] == 0
    assert "from-host" in res["stdout"]
    assert "super-secret-oci-value-9876" not in res["stdout"]
    assert "[REDACTED_SECRET]" in res["stdout"]
    assert res["workspace_image"] == "ubuntu:24.04"

    # Idle auto-reaper shuts down runner after idle timeout
    future_now = time.monotonic() + 5.0
    assert runner.shutdown_if_idle(now=future_now) is True
    assert not runner.is_initialized


def test_cli_image_ensure_ubuntu_and_list(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    harness_home = tmp_path / ".em-harness"
    rc = cli_main(["--harness-home", str(harness_home), "image", "ensure-ubuntu", "--offline"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ubuntu:24.04" in out

    rc2 = cli_main(["--harness-home", str(harness_home), "image", "list"])
    assert rc2 == 0
    assert "ubuntu:24.04" in capsys.readouterr().out
