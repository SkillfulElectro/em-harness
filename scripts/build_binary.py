#!/usr/bin/env python3
"""Build a standalone single-file EM Harness executable with bundled pydantic-monty binary."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from em_harness.sandbox.monty_runner import resolve_monty_binary
from em_harness.sandbox.rootfs_runner import resolve_proot_binary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build standalone EM Harness binary with PyInstaller.")
    default_name = "em-harness.exe" if os.name == "nt" else "em-harness"
    parser.add_argument("--output-name", default="", help="Output filename under dist/")
    args = parser.parse_args()

    raw_output_name = (args.output_name or os.environ.get("ARTIFACT_NAME") or default_name).strip()
    if not raw_output_name:
        raw_output_name = default_name

    repo_root = Path(__file__).resolve().parent.parent
    entrypoint = repo_root / "src" / "em_harness" / "__main__.py"
    monty_bin = resolve_monty_binary()

    # PyInstaller --add-binary uses ';' on Windows and ':' on POSIX
    sep = ";" if os.name == "nt" else ":"
    base_name = raw_output_name[:-4] if raw_output_name.lower().endswith(".exe") else raw_output_name
    expected_name = f"{base_name}.exe" if os.name == "nt" else base_name

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onefile",
        "--clean",
        "--noconfirm",
        "--name",
        base_name,
        "--paths",
        str(repo_root / "src"),
        "--add-binary",
        f"{monty_bin}{sep}.",
    ]
    proot_bin = resolve_proot_binary()
    if proot_bin is not None:
        cmd.extend(["--add-binary", f"{proot_bin}{sep}."])
    cmd.extend([
        "--collect-all",
        "textual",
        "--collect-all",
        "rich",
        "--collect-submodules",
        "dulwich",
        "--collect-submodules",
        "keyring",
        "--collect-submodules",
        "markitdown",
        "--collect-submodules",
        "pydantic_monty",
        "--collect-data",
        "magika",
        "--collect-submodules",
        "docx",
        "--collect-submodules",
        "pptx",
        "--collect-submodules",
        "openpyxl",
        "--collect-submodules",
        "pypdf",
        "--collect-submodules",
        "pdfplumber",
        "--collect-all",
        "pypdfium2",
        "--collect-all",
        "rapidocr_onnxruntime",
        "--collect-submodules",
        "networkx",
        "--collect-all",
        "tree_sitter",
        "--collect-all",
        "tree_sitter_python",
        "--collect-all",
        "tree_sitter_javascript",
        "--collect-all",
        "tree_sitter_typescript",
        "--collect-all",
        "tree_sitter_go",
        "--collect-all",
        "tree_sitter_rust",
        "--collect-all",
        "tree_sitter_java",
        "--collect-all",
        "tree_sitter_c",
        "--collect-all",
        "tree_sitter_cpp",
        str(entrypoint),
    ])
    print("Running PyInstaller:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(repo_root))

    expected_binary = repo_root / "dist" / expected_name
    if not expected_binary.is_file():
        dist_dir = repo_root / "dist"
        found = sorted(p.name for p in dist_dir.iterdir()) if dist_dir.exists() else []
        raise FileNotFoundError(
            f"Expected PyInstaller binary at {expected_binary}, but dist/ contains: {found}"
        )
    print(f"Built standalone binary: {expected_binary} ({expected_binary.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
