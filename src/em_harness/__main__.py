"""Allow invoking EM Harness via `python -m em_harness`."""

from __future__ import annotations

import sys

from em_harness.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
