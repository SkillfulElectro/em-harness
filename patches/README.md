# EM Harness Patch Directory (`patches/`)

Drop unified diff `.patch` files into this directory to apply source updates automatically at release time without manually re-applying them to the base repository.

## How It Works

1. Upload one or more `.patch` files into `patches/` (use numeric prefixes to control order):
   - `patches/0001-fix-provider-header.patch`
   - `patches/0002-add-custom-flag.patch`
2. Trigger **.github/workflows/release.yml** via `workflow_dispatch`.
3. On every build target (Linux, Windows, macOS), CI automatically runs:
   ```bash
   python scripts/apply_patches.py --patches-dir patches
   ```
   right after checkout and **before** `pip install`, `pytest -v`, and PyInstaller binary builds.
4. All patches are applied strictly in lexicographical filename order (`0001-...`, `0002-...`). If any patch fails to apply cleanly, the workflow stops before publishing broken binaries.

## Creating & Testing Patches Locally

```bash
# Generate a patch from uncommitted changes
git diff > patches/0001-my-change.patch

# Or export commits as numbered patches
git format-patch -1 HEAD -o patches/

# Dry-run check without modifying files
python scripts/apply_patches.py --patches-dir patches --check

# Apply all patches locally
python scripts/apply_patches.py --patches-dir patches
```

Non-`.patch` files (such as this `README.md`) are ignored by `scripts/apply_patches.py`.
