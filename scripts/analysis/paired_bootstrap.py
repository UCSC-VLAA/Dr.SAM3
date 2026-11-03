#!/usr/bin/env python3
"""Paired bootstrap confidence intervals for differences between two models."""

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drsam3.bootstrap import main


if __name__ == "__main__":
    raise SystemExit(main())
