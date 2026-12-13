#!/usr/bin/env python3
"""Apply all .patch files in patches/ in deterministic sorted order."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def discover_patches(patches_dir: Path) -> list[Path]:
    """Return sorted .patch files strictly contained inside patches_dir."""
    if not patches_dir.exists():
        return []
    canon_dir = patches_dir.resolve()
    patches: list[Path] = []
    for entry in sorted(patches_dir.iterdir(), key=lambda p: p.name):
        if entry.suffix.lower() != ".patch":
            continue
        resolved = entry.resolve()
        try:
            resolved.relative_to(canon_dir)
        except ValueError as exc:
            raise ValueError(
                f"Refusing patch symlink outside '{canon_dir}': {entry}"
            ) from exc
        if not resolved.is_file():
            continue
        patches.append(resolved)
    return patches


def _run_git_apply(repo_root: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "apply", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )


def apply_single_patch(
    repo_root: Path,
    patch_file: Path,
    *,
    check_only: bool = False,
    skip_applied: bool = False,
) -> str:
    """Validate and apply one patch file. Returns status ('applied', 'checked', 'skipped')."""
    raw = patch_file.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        raise ValueError(f"Patch file is empty: {patch_file.name}")

    patch_arg = str(patch_file)

    # Try exact match first, then whitespace-tolerant fallback (handles LF patches on Windows CRLF
    # checkouts; note `git apply` uses `--ignore-space-change`, not `--ignore-space-at-eol`).
    flag_variants = [
        ["--whitespace=nowarn"],
        ["--ignore-space-change", "--whitespace=nowarn"],
    ]

    last_stderr = ""
    for flags in flag_variants:
        check_res = _run_git_apply(repo_root, ["--check", *flags, patch_arg])
        if check_res.returncode == 0:
            if check_only:
                return "checked"
            apply_res = _run_git_apply(repo_root, [*flags, patch_arg])
            if apply_res.returncode != 0:
                detail = (apply_res.stderr or apply_res.stdout).strip()
                raise RuntimeError(f"Failed to apply '{patch_file.name}': {detail}")
            return "applied"
        last_stderr = (check_res.stderr or check_res.stdout).strip()

    if skip_applied:
        rev_res = _run_git_apply(
            repo_root, ["--reverse", "--check", "--whitespace=nowarn", patch_arg]
        )
        if rev_res.returncode == 0:
            return "skipped"

    raise RuntimeError(f"Patch '{patch_file.name}' failed clean check: {last_stderr}")


def apply_all_patches(
    repo_root: Path,
    patches_dir: Path,
    *,
    check_only: bool = False,
    skip_applied: bool = False,
) -> list[str]:
    """Discover and apply all .patch files in sorted order."""
    patches = discover_patches(patches_dir)
    if not patches:
        print(f"No .patch files found in {patches_dir}; continuing with clean source.")
        return []

    applied_names: list[str] = []
    mode_label = "Checking" if check_only else "Applying"
    print(f"{mode_label} {len(patches)} patch(es) from {patches_dir}:")

    if check_only and len(patches) > 1:
        # Stacked patches often edit the same files sequentially. Validate them by applying
        # sequentially inside an isolated temporary staging copy of the touched files so the
        # real working tree is never modified.
        touched_paths: set[Path] = set()
        header_re = re.compile(
            r"^(?:--- a/|\+\+\+ b/|rename from |copy from )(.+?)(?:\t.*)?$"
        )
        diff_git_re = re.compile(r"^diff --git a/(.+?) b/(.+)$")
        for pf in patches:
            content = pf.read_text(encoding="utf-8", errors="replace")
            if not content.strip():
                raise ValueError(f"Patch file is empty: {pf.name}")
            for raw_line in content.splitlines():
                m_git = diff_git_re.match(raw_line)
                if m_git:
                    for rel_str in (m_git.group(1), m_git.group(2)):
                        rel = Path(rel_str.strip('"'))
                        if not rel.is_absolute() and ".." not in rel.parts:
                            touched_paths.add(rel)
                    continue
                m_hdr = header_re.match(raw_line)
                if m_hdr:
                    rel_str = m_hdr.group(1).strip('"')
                    if rel_str != "/dev/null":
                        rel = Path(rel_str)
                        if not rel.is_absolute() and ".." not in rel.parts:
                            touched_paths.add(rel)

        with tempfile.TemporaryDirectory(prefix="em_patch_check_") as tmp_dir:
            stage_root = Path(tmp_dir)
            for rel in touched_paths:
                src = repo_root / rel
                if src.is_file():
                    dst = stage_root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            for patch_file in patches:
                status = apply_single_patch(
                    stage_root,
                    patch_file,
                    check_only=False,
                    skip_applied=skip_applied,
                )
                reported = "checked" if status == "applied" else status
                print(f"  [{reported}] {patch_file.name}")
                if reported == "checked":
                    applied_names.append(patch_file.name)
        return applied_names

    for patch_file in patches:
        status = apply_single_patch(
            repo_root,
            patch_file,
            check_only=check_only,
            skip_applied=skip_applied,
        )
        print(f"  [{status}] {patch_file.name}")
        if status in {"applied", "checked"}:
            applied_names.append(patch_file.name)

    return applied_names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply all .patch files in patches/ in sorted order before building."
    )
    parser.add_argument(
        "--patches-dir",
        default="patches",
        help="Directory containing .patch files (default: patches)",
    )
    parser.add_argument(
        "--repo-root",
        default="",
        help="Repository root directory (defaults to parent of scripts/)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Dry-run check patches without modifying working tree",
    )
    parser.add_argument(
        "--skip-applied",
        action="store_true",
        help="Skip patches that are already applied (for local developer runs)",
    )
    args = parser.parse_args(argv)

    repo_root = (
        Path(args.repo_root).resolve()
        if args.repo_root
        else Path(__file__).resolve().parent.parent
    )
    patches_dir = Path(args.patches_dir)
    if not patches_dir.is_absolute():
        patches_dir = repo_root / patches_dir

    try:
        apply_all_patches(
            repo_root,
            patches_dir,
            check_only=args.check,
            skip_applied=args.skip_applied,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
