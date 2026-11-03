#!/usr/bin/env python3
"""Merge volume_3d_results.csv files (e.g. one per shard) into modality-level scores.

Semantic volumes report DSC and NSD, instance volumes F1 and DSC-TP; every score is
a mean over volumes, in percent. "Mean" averages the modalities equally (semantic:
CT/MR/US, instance: CT/MR/PET/Microscopy), as in the paper tables.

    python scripts/cvpr_3d_eval/summarize.py outputs/3d_eval/detector --output detector_volumes.csv

The full validation set has 2,143 scored volumes. Volumes listed in a failed_cases.csv
(e.g. out of GPU memory) are missing from the results and are reported as a warning.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

MODALITIES = ("CT", "MR", "Ultrasound", "PET", "Microscopy")


def find_failed(roots):
    failed = []
    for root in roots:
        root = Path(root)
        for path in ([] if root.is_file() else sorted(root.rglob("failed_cases.csv"))):
            with path.open(newline="") as handle:
                failed.extend(row["sample_id"] for row in csv.DictReader(handle))
    return failed


def load_rows(roots):
    rows = {}
    for root in roots:
        root = Path(root)
        files = [root] if root.is_file() else sorted(root.rglob("volume_3d_results.csv"))
        for path in files:
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    previous = rows.setdefault(row["sample_id"], row)
                    if previous is not row and any(previous[k] != row[k] for k in ("vol_dsc", "vol_nsd", "vol_f1", "vol_dsc_tp")):
                        raise ValueError(f"Conflicting results for {row['sample_id']} in {path}")
    return list(rows.values())


def summarize(rows):
    scores = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for metric in ("vol_dsc", "vol_nsd", "vol_f1", "vol_dsc_tp"):
            if row.get(metric, "") != "":
                scores[row["modality"]][metric].append(100 * float(row[metric]))
    table = {}
    for modality, metrics in scores.items():
        table[modality] = {metric: (sum(values) / len(values), len(values)) for metric, values in metrics.items()}
    return table


def _mean_over(table, modalities, metric):
    values = [table[m][metric][0] for m in modalities if metric in table.get(m, {})]
    return sum(values) / len(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Result directories (searched recursively) or CSV files")
    parser.add_argument("--output", help="Also write the merged per-volume rows to this CSV")
    args = parser.parse_args()
    rows = load_rows(args.paths)
    if not rows:
        sys.exit("No volume_3d_results.csv rows found")
    if args.output:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with open(args.output, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: row["sample_id"]))
    failed = [sid for sid in find_failed(args.paths) if sid not in {row["sample_id"] for row in rows}]
    if failed:
        print(f"WARNING: {len(failed)} volume(s) failed and are not included: {', '.join(failed[:5])}"
              + (" ..." if len(failed) > 5 else ""))
    table = summarize(rows)
    order = [m for m in MODALITIES if m in table] + sorted(set(table) - set(MODALITIES))
    print(f"{len(rows)} volumes")
    print(f"{'modality':<12}{'n_sem':>7}{'DSC':>8}{'NSD':>8}{'n_inst':>8}{'F1':>8}{'DSC-TP':>8}")

    def fmt(entry, metric):
        return f"{entry[metric][0]:8.2f}" if metric in entry else f"{'-':>8}"

    for modality in order:
        entry = table[modality]
        n_sem = entry.get("vol_dsc", (0, 0))[1]
        n_inst = entry.get("vol_f1", (0, 0))[1]
        print(f"{modality:<12}{n_sem:>7}{fmt(entry, 'vol_dsc')}{fmt(entry, 'vol_nsd')}"
              f"{n_inst:>8}{fmt(entry, 'vol_f1')}{fmt(entry, 'vol_dsc_tp')}")
    semantic = _mean_over(table, ("CT", "MR", "Ultrasound"), "vol_dsc")
    instance = _mean_over(table, ("CT", "MR", "PET", "Microscopy"), "vol_f1")
    if semantic is not None:
        print(f"Mean semantic DSC (modalities present among CT/MR/US): {semantic:.2f}")
    if instance is not None:
        print(f"Mean instance F1 (modalities present among CT/MR/PET/Microscopy): {instance:.2f}")


if __name__ == "__main__":
    main()
