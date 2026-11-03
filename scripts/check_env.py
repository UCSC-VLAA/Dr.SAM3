#!/usr/bin/env python3
"""Check the local environment: packages, checkpoint hashes and (optionally) the GPU."""

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drsam3.preflight import main


if __name__ == "__main__":
    raise SystemExit(main())
