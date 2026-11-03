"""Prepare QUADRA_HC for evaluation from an explicit case manifest."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drsam3.benchmarks.cli import main


if __name__ == "__main__":
    main("quadra")
