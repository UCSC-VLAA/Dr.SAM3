#!/usr/bin/env python3
"""Run (or --dry-run) the external-benchmark model suite."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drsam3.suite import main


if __name__ == "__main__":
    raise SystemExit(main())
