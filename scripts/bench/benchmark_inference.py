#!/usr/bin/env python3
"""Benchmark serialized CUDA inference; --dry-run never builds a model."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drsam3.benchmark import benchmark_inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("detector", "tracker"), required=True)
    parser.add_argument("--input-dir", required=True, help="Numeric NPZ inputs only; no reference masks.")
    parser.add_argument("--detector-checkpoint", required=True)
    parser.add_argument("--tracker-checkpoint")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--warmups", type=int, default=2, help="Warmup iterations per case, excluded from reports.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--img-size", type=int, default=504)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--assembly-mode", choices=("confidence", "overwrite"), default="confidence")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs/checkpoint paths and write a plan without Torch/CUDA/model imports.")
    parser.add_argument("--require-idle", action="store_true", help="Fail if nvidia-smi cannot confirm the chosen GPU satisfies the idle limits before model loading.")
    parser.add_argument("--idle-utilization-max", type=float, default=10)
    parser.add_argument("--idle-memory-max-mib", type=float, default=2048)
    args = parser.parse_args()
    result = benchmark_inference(**vars(args))
    if result["status"] == "dry_run":
        print(f"Validated {result['case_count']} cases; no inference timings measured.")
    else:
        print(f"Measured {result['measurement_count']} repeats across {result['case_count']} cases.")


if __name__ == "__main__":
    main()
