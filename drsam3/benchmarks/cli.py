"""Common command-line entry point used by the dataset-specific wrappers."""

import argparse

from .convert import convert_manifest


def main(dataset: str) -> None:
    parser = argparse.ArgumentParser(
        description=f"Prepare {dataset.upper()} from explicit case metadata; no dataset discovery or registration."
    )
    parser.add_argument("--manifest", required=True, help="JSON or CSV manifest; paths are relative to this file.")
    parser.add_argument("--output-dir", required=True, help="New/empty directory, or a previous output with --overwrite.")
    parser.add_argument("--overwrite", action="store_true", help="Replace a complete output made by this converter.")
    args = parser.parse_args()
    result = convert_manifest(dataset, args.manifest, args.output_dir, overwrite=args.overwrite)
    print(f"Prepared {result['case_count']} cases: {result['output_dir']}")
    for warning in result["audit_warnings"]:
        print(f"WARNING: {warning}")
