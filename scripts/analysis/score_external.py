#!/usr/bin/env python3
"""Score external-benchmark predictions without loading a model.

Prepared numeric labels and predictions must share the exact ZYX array grid;
nothing is resampled and missing predictions are reported, not filled in.
QUADRA's automatic (CT MOOSE) references are identified in every report.
For instance rows, dice/nsd pool all foreground (labels > 0); these columns are
not a class macro over instance IDs. Instance F1 and DSC-TP retain ID matching.

Semantic cases with several classes (e.g. all organs of a RAOS-Real case in one
row) are also scored per class: per_class.csv has one row per case and class
present in the reference, and class_aggregate.csv the per-class means and their
unweighted average ("class average"), the summary used in the paper.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drsam3.metrics import (foreground_metrics, instance_metrics, load_manifest, load_numeric_volume,
                            physical_protocol, semantic_metrics, validate_label_volume)


METRICS = ("dice", "nsd", "instance_f1", "dsc_tp")
CLASS_FIELDS = ("case_id", "subject_id", "session", "modality", "model", "reference_kind",
                "class_id", "class_name", "dice", "nsd")
FIELDS = (
    "case_id", "subject_id", "sequence_id", "session", "modality", "organ", "model",
    "reference_kind", "metric_type", "status", "error", "scored", "empty_prediction",
    "empty_ground_truth", "n_instances", "n_pred_instances", "n_classes", "tp", "fp", "fn",
    "dice", "nsd", "instance_f1", "dsc_tp", "spacing_z", "spacing_y", "spacing_x",
    "spacing_unit", "surface_tolerance", "surface_tolerance_unit",
)


def _resolve(path: Any, parent: Path) -> Path:
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Manifest requires label_path")
    candidate = Path(path)
    return candidate if candidate.is_absolute() else parent / candidate


def _class_names(manifest: Path, item: dict[str, Any]) -> dict[int, str]:
    """Prompt text per class ID, read from the prepared input (empty if unavailable)."""
    try:
        with np.load(_resolve(item.get("image_path"), manifest.parent), allow_pickle=False) as archive:
            prompts = json.loads(str(archive["text_prompts_json"].item()))
    except (OSError, ValueError, KeyError):
        return {}
    return {int(key): (value[0] if isinstance(value, list) else str(value))
            for key, value in prompts.items() if str(key).isdigit()}


def score_cases(
    manifest: str | Path, predictions: str | Path, model: str,
    surface_tolerance: float | None = None, surface_tolerance_unit: str | None = None,
    class_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return one explicit status row for every manifest case, including errors.

    class_rows: if a list is given, one row per scored semantic case and reference class is appended.
    """
    manifest, predictions = Path(manifest), Path(predictions)
    rows = []
    for item in load_manifest(manifest):
        row = {field: "" for field in FIELDS}
        row.update({field: item.get(field, "") for field in (
            "case_id", "subject_id", "sequence_id", "session", "modality", "organ",
        )})
        row.update(model=model, reference_kind=item.get("reference_kind", "unspecified"),
                   status="ok", scored=False, empty_prediction=False, empty_ground_truth=False)
        try:
            if item.get("status", "") not in ("", "ok", "prepared", "ready"):
                row["status"] = "manifest_error"
                raise ValueError(f"Preparation status: {item['status']}")
            row["status"] = "protocol_error"
            if str(item.get("instance_label", "")) not in ("0", "1"):
                raise ValueError("instance_label must be 0 (semantic) or 1 (instance)")
            instance_label = int(item["instance_label"])
            row["metric_type"] = "instance" if instance_label else "semantic"
            row["status"] = "protocol_error"
            spacing, tolerance, unit = physical_protocol(
                item, surface_tolerance, surface_tolerance_unit,
            )
            for axis, value in zip("zyx", spacing):
                row[f"spacing_{axis}"] = value
            row.update(spacing_unit=unit, surface_tolerance=tolerance, surface_tolerance_unit=unit)
            row["status"] = "missing_ground_truth"
            label_path = _resolve(item.get("label_path"), manifest.parent)
            if not label_path.is_file():
                raise FileNotFoundError(f"Reference missing: {label_path}")
            row["status"] = "missing_prediction"
            prediction_path = predictions / f"{item['case_id']}.npz"
            if not prediction_path.is_file():
                raise FileNotFoundError(f"Prediction missing: {prediction_path}")
            row["status"] = "invalid_data"
            gt = validate_label_volume(load_numeric_volume(label_path, ("gts", "segs", "masks")),
                                       "ground truth")
            pred = validate_label_volume(load_numeric_volume(prediction_path, ("segs",)),
                                         "prediction")
            # Only the documented numeric segmentation field is accepted. Other
            # archives (e.g. confidence caches) need an explicit conversion.
            with np.load(prediction_path, allow_pickle=False) as archive:
                if archive.files != ["segs"]:
                    raise ValueError("Prediction NPZ must contain only the 'segs' label array")
            if gt.shape != pred.shape:
                raise ValueError(f"Shape mismatch: reference {gt.shape}, prediction {pred.shape}")
            row["empty_ground_truth"] = not bool(np.any(gt))
            row["empty_prediction"] = not bool(np.any(pred))
            if instance_label:
                values = {**foreground_metrics(gt, pred, spacing, tolerance),
                          **instance_metrics(gt, pred)}
            else:
                values = semantic_metrics(gt, pred, spacing, tolerance)
                if class_rows is not None:
                    names = _class_names(manifest, item)
                    for entry in values["per_class"]:
                        class_rows.append({**{field: row[field] for field in (
                            "case_id", "subject_id", "session", "modality", "model", "reference_kind")},
                            "class_id": entry["class_id"], "class_name": names.get(entry["class_id"], ""),
                            "dice": entry["dice"], "nsd": entry["nsd"]})
            row.update({key: value for key, value in values.items() if key in FIELDS})
            expected = METRICS if instance_label else ("dice", "nsd")
            row["scored"] = all(np.isfinite(row[key]) for key in expected)
            if row["empty_ground_truth"]:
                row["status"] = "empty_ground_truth"
            elif row["empty_prediction"]:
                row["status"] = "empty_prediction"
            elif row["scored"]:
                row["status"] = "ok"
            else:
                raise ValueError("Metric calculation returned a nonfinite result")
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            row["error"] = str(error)
            row["scored"] = False
        rows.append(row)
    return rows


def aggregate_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Report complete-case means only when every required case was scored.

    No finite-only headline is emitted for an incomplete group. Per-metric counts
    and failed/empty counts remain available for diagnosing unfinished runs.
    References of different origin and semantic/instance tasks are never pooled.
    """
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (row["model"], row["modality"], row["organ"], row["reference_kind"], row["metric_type"])
        groups[key].append(row)
    output = []
    for key, cases in sorted(groups.items()):
        result = dict(zip(("model", "modality", "organ", "reference_kind", "metric_type"), key))
        n_scored = sum(bool(case["scored"]) for case in cases)
        result.update(n_cases=len(cases), n_scored=n_scored, n_errors=len(cases) - n_scored,
                      n_empty_prediction=sum(bool(case["empty_prediction"]) for case in cases),
                      n_empty_ground_truth=sum(bool(case["empty_ground_truth"]) for case in cases),
                      complete=n_scored == len(cases))
        expected = METRICS if key[-1] == "instance" else ("dice", "nsd")
        for metric in METRICS:
            values = [float(case[metric]) for case in cases
                      if case[metric] != "" and np.isfinite(case[metric])]
            result[f"n_{metric}"] = len(values)
            result[metric] = (float(np.mean(values))
                              if metric in expected and len(values) == len(cases) else "")
        output.append(result)
    return output


def aggregate_classes(class_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-class means over the cases containing the class, then their unweighted average."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in class_rows:
        groups[(row["model"], row["modality"], row["reference_kind"], row["class_id"], row["class_name"])].append(row)
    output, averages = [], defaultdict(list)
    for key, rows in sorted(groups.items(), key=lambda item: (item[0][:3], item[0][3])):
        result = dict(zip(("model", "modality", "reference_kind", "class_id", "class_name"), key))
        result.update(n_cases=len(rows), dice=float(np.mean([float(r["dice"]) for r in rows])),
                      nsd=float(np.mean([float(r["nsd"]) for r in rows])))
        output.append(result)
        averages[key[:3]].append(result)
    for key, results in sorted(averages.items()):
        output.append({**dict(zip(("model", "modality", "reference_kind"), key)), "class_id": "",
                       "class_name": "class average", "n_cases": len(results),
                       "dice": float(np.mean([r["dice"] for r in results])),
                       "nsd": float(np.mean([r["nsd"] for r in results]))})
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames=None) -> None:
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean = {key: ("" if isinstance(value, float) and not np.isfinite(value) else value)
                     for key, value in row.items()}
            writer.writerow(clean)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--surface-tolerance", type=float)
    parser.add_argument("--surface-tolerance-unit", choices=("mm", "um"))
    args = parser.parse_args(argv)
    class_rows: list[dict[str, Any]] = []
    try:
        rows = score_cases(args.manifest, args.predictions, args.model,
                           args.surface_tolerance, args.surface_tolerance_unit, class_rows)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "per_case.csv", rows, FIELDS)
    _write_csv(args.output_dir / "aggregate.csv", aggregate_cases(rows))
    if class_rows:
        _write_csv(args.output_dir / "per_class.csv", class_rows, CLASS_FIELDS)
        _write_csv(args.output_dir / "class_aggregate.csv", aggregate_classes(class_rows))
    failed = sum(not bool(row["scored"]) for row in rows)
    print(json.dumps({"cases": len(rows), "scored": len(rows) - failed, "errors": failed,
                      "reports": str(args.output_dir)}))
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
