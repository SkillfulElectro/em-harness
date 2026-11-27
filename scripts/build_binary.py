#!/usr/bin/env python3
"""Build a standalone single-file EM Harness executable with bundled pydantic-monty binary."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from em_harness.sandbox.monty_runner import resolve_monty_binary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build standalone EM Harness binary with PyInstaller.")
    default_name = "em-harness.exe" if os.name == "nt" else "em-harness"
    parser.add_argument("--output-name", default=default_name, help="Output filename under dist/")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    entrypoint = repo_root / "src" / "em_harness" / "__main__.py"
    monty_bin = resolve_monty_binary()

    # PyInstaller --add-binary uses ';' on Windows and ':' on POSIX
    sep = ";" if os.name == "nt" else ":"
    base_name = args.output_name[:-4] if args.output_name.endswith(".exe") else args.output_name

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
        "--collect-all",
        "textual",
        "--collect-all",
        "rich",
        "--collect-submodules",
        "dulwich",
        "--collect-submodules",
        "keyring",
        str(entrypoint),
    ]
    print("Running PyInstaller:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(repo_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
