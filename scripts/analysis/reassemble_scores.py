"""Re-assemble a semantic label map from saved per-class masks and confidence maps."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drsam3.io import prediction_dtype, reassemble


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--assembly", choices=("confidence", "overwrite"), default="confidence")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    segmentation = reassemble(args.manifest, args.assembly)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, segs=segmentation.astype(prediction_dtype(segmentation)))
    policy = json.loads(args.manifest.read_text())["score_policy"]
    args.output.with_suffix(".json").write_text(json.dumps({"assembly": args.assembly, "score_policy": policy},
                                                           indent=2) + "\n")


if __name__ == "__main__":
    main()
