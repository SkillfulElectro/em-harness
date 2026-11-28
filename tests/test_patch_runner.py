from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest


def _load_patch_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "apply_patches.py"
    spec = importlib.util.spec_from_file_location("apply_patches", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_discover_patches_returns_sorted_patch_files_only(tmp_path: Path) -> None:
    mod = _load_patch_module()
    patches_dir = tmp_path / "patches"
    patches_dir.mkdir()
    (patches_dir / "README.md").write_text("# ignored", encoding="utf-8")
    (patches_dir / "0002-second.patch").write_text("diff", encoding="utf-8")
    (patches_dir / "0001-first.patch").write_text("diff", encoding="utf-8")

    found = mod.discover_patches(patches_dir)
    assert [p.name for p in found] == ["0001-first.patch", "0002-second.patch"]


def test_apply_all_patches_noops_when_directory_empty(tmp_path: Path) -> None:
    mod = _load_patch_module()
    patches_dir = tmp_path / "patches"
    patches_dir.mkdir()
    (patches_dir / "README.md").write_text("# docs only", encoding="utf-8")

    applied = mod.apply_all_patches(tmp_path, patches_dir)
    assert applied == []


@pytest.mark.skipif(shutil.which("git") is None, reason="git binary not available")
def test_apply_all_patches_applies_sequential_patches_in_order(tmp_path: Path) -> None:
    mod = _load_patch_module()
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)

    target = repo / "hello.txt"
    target.write_text("line1\n", encoding="utf-8")

    patches_dir = repo / "patches"
    patches_dir.mkdir()
    (patches_dir / "0001-add-line2.patch").write_text(
        "--- a/hello.txt\n"
        "+++ b/hello.txt\n"
        "@@ -1 +1,2 @@\n"
        " line1\n"
        "+line2\n",
        encoding="utf-8",
    )
    (patches_dir / "0002-add-line3.patch").write_text(
        "--- a/hello.txt\n"
        "+++ b/hello.txt\n"
        "@@ -1,2 +1,3 @@\n"
        " line1\n"
        " line2\n"
        "+line3\n",
        encoding="utf-8",
    )

    applied = mod.apply_all_patches(repo, patches_dir)
    assert applied == ["0001-add-line2.patch", "0002-add-line3.patch"]
    assert target.read_text(encoding="utf-8") == "line1\nline2\nline3\n"
