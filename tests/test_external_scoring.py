import csv
import json

import numpy as np
import pytest

from drsam3.metrics import load_manifest
from scripts.analysis.score_external import aggregate_cases, main, score_cases
from scripts.analysis.make_qualitative_report import make_report


def prepare(tmp_path, case_ids=("case1",), reference_kind="manual"):
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    rows = []
    for case_id in case_ids:
        gt = np.zeros((5, 6, 7), dtype=np.uint16)
        gt[1:4, 2:5, 2:5] = 1
        np.savez(tmp_path / f"{case_id}_gt.npz", gts=gt)
        np.savez(tmp_path / f"{case_id}_image.npz", imgs=np.arange(gt.size).reshape(gt.shape))
        np.savez(predictions / f"{case_id}.npz", segs=gt)
        rows.append({"case_id": case_id, "image_path": f"{case_id}_image.npz",
                     "label_path": f"{case_id}_gt.npz", "spacing_z": 3,
                     "spacing_y": 1, "spacing_x": 1, "spacing_unit": "mm",
                     "surface_tolerance": 2, "surface_tolerance_unit": "mm",
                     "modality": "MR", "subject_id": "subject1", "sequence_id": "",
                     "session": "test", "reference_kind": reference_kind,
                     "instance_label": 0})
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest, predictions


def test_missing_prediction_is_reported_and_invalidates_aggregate(tmp_path):
    manifest, predictions = prepare(tmp_path, ("case1", "case2"))
    (predictions / "case2.npz").unlink()
    rows = score_cases(manifest, predictions, "drsam3")
    assert rows[0]["dice"] == 1 and rows[0]["status"] == "ok"
    assert rows[1]["status"] == "missing_prediction" and not rows[1]["scored"]
    aggregate = aggregate_cases(rows)[0]
    assert aggregate["n_cases"] == 2 and aggregate["n_scored"] == 1
    assert aggregate["n_dice"] == 1 and aggregate["dice"] == ""
    assert not aggregate["complete"]
    output = tmp_path / "reports"
    assert main(["--manifest", str(manifest), "--predictions", str(predictions),
                 "--model", "drsam3", "--output-dir", str(output)]) == 2
    assert (output / "per_case.csv").is_file() and (output / "aggregate.csv").is_file()


def test_shape_mismatch_never_resampled(tmp_path):
    manifest, predictions = prepare(tmp_path)
    np.savez(predictions / "case1.npz", segs=np.zeros((2, 2, 2), dtype=np.uint8))
    row = score_cases(manifest, predictions, "drsam3")[0]
    assert row["status"] == "invalid_data" and "Shape mismatch" in row["error"]


def test_empty_prediction_counts_and_is_scored_zero(tmp_path):
    manifest, predictions = prepare(tmp_path)
    np.savez(predictions / "case1.npz", segs=np.zeros((5, 6, 7), dtype=np.uint8))
    row = score_cases(manifest, predictions, "drsam3")[0]
    assert row["status"] == "empty_prediction" and row["scored"]
    assert row["dice"] == row["nsd"] == 0
    aggregate = aggregate_cases([row])[0]
    assert aggregate["n_empty_prediction"] == 1 and aggregate["dice"] == 0


def test_empty_reference_is_explicit_and_has_no_semantic_mean(tmp_path):
    manifest, predictions = prepare(tmp_path)
    np.savez(tmp_path / "case1_gt.npz", gts=np.zeros((5, 6, 7), dtype=np.uint8))
    row = score_cases(manifest, predictions, "drsam3")[0]
    assert row["status"] == "empty_ground_truth" and not row["scored"]
    aggregate = aggregate_cases([row])[0]
    assert aggregate["n_empty_ground_truth"] == 1 and aggregate["dice"] == ""


def _instance_manifest(manifest):
    with manifest.open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.update(instance_label=1, modality="Microscopy", reference_kind="benchmark_reference",
                   sequence_id="sequence1", spacing_unit="um", surface_tolerance_unit="um")
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_perfect_instance_case_reports_foreground_and_instance_metrics(tmp_path):
    manifest, predictions = prepare(tmp_path)
    _instance_manifest(manifest)
    gt = np.zeros((5, 6, 7), dtype=np.uint16)
    gt[1:3, 1:3, 1:3] = 300
    gt[3:4, 4:5, 4:5] = 800
    pred = np.zeros_like(gt)
    pred[gt == 300], pred[gt == 800] = 10, 20
    np.savez(tmp_path / "case1_gt.npz", gts=gt)
    np.savez(predictions / "case1.npz", segs=pred)
    row = score_cases(manifest, predictions, "drsam3")[0]
    assert row["scored"] and row["metric_type"] == "instance"
    assert row["reference_kind"] == "benchmark_reference" and row["spacing_unit"] == "um"
    for name in ("dice", "nsd", "instance_f1", "dsc_tp"):
        assert row[name] == 1
        assert aggregate_cases([row])[0][name] == 1


@pytest.mark.parametrize("has_gt,has_pred,foreground", [
    (True, False, 0), (False, True, 0), (False, False, 1),
])
def test_empty_instance_cases_have_explicit_flags_and_all_metric_columns(tmp_path, has_gt, has_pred, foreground):
    manifest, predictions = prepare(tmp_path)
    _instance_manifest(manifest)
    gt = np.zeros((5, 6, 7), dtype=np.uint16)
    pred = np.zeros_like(gt)
    if has_gt:
        gt[1:3, 1:3, 1:3] = 300
    if has_pred:
        pred[1:3, 1:3, 1:3] = 800
    np.savez(tmp_path / "case1_gt.npz", gts=gt)
    np.savez(predictions / "case1.npz", segs=pred)
    row = score_cases(manifest, predictions, "drsam3")[0]
    assert row["scored"] and row["empty_ground_truth"] == (not has_gt)
    assert row["empty_prediction"] == (not has_pred)
    assert row["dice"] == row["nsd"] == foreground
    assert row["instance_f1"] == row["dsc_tp"] == 0
    aggregate = aggregate_cases([row])[0]
    assert aggregate["complete"] and aggregate["n_dice"] == aggregate["n_nsd"] == 1


def test_prediction_object_data_and_extra_arrays_rejected(tmp_path):
    manifest, predictions = prepare(tmp_path)
    np.savez(predictions / "case1.npz", segs=np.array({"malicious": 1}, dtype=object))
    assert score_cases(manifest, predictions, "drsam3")[0]["status"] == "invalid_data"
    np.savez(predictions / "case1.npz", segs=np.zeros((5, 6, 7)), fallback=np.zeros(1))
    row = score_cases(manifest, predictions, "drsam3")[0]
    assert "only the 'segs'" in row["error"]


def test_json_defaults_and_duplicate_case_rejection(tmp_path):
    manifest = tmp_path / "cases.json"
    manifest.write_text(json.dumps({"defaults": {"spacing_unit": "um"},
                                    "cases": [{"case_id": "sequence1_t000"}]}))
    assert load_manifest(manifest)[0]["spacing_unit"] == "um"
    manifest.write_text(json.dumps([{"case_id": "same"}, {"case_id": "same"}]))
    with pytest.raises(ValueError, match="Duplicate"):
        load_manifest(manifest)


def test_qualitative_report_requires_explicit_cases_and_uses_middle_slice(tmp_path):
    manifest, predictions = prepare(tmp_path, ("case1", "case2"), "silver_fused")
    output = tmp_path / "qualitative"
    with pytest.raises(ValueError, match="distinct case ID"):
        make_report(manifest, predictions, "drsam3", [], output)
    records = make_report(manifest, predictions, "drsam3", ["case2"], output)
    assert [record["case_id"] for record in records] == ["case2"]
    assert records[0]["slice_index"] == 2
    assert records[0]["reference_kind"] == "silver_fused"
    assert (output / "case2.png").is_file() and not (output / "case1.png").exists()
    assert "not manual ground truth" in (output / "index.html").read_text()


def test_multi_class_cases_are_scored_per_class(tmp_path):
    from scripts.analysis.score_external import aggregate_classes

    predictions = tmp_path / "predictions"
    predictions.mkdir()
    (tmp_path / "inputs").mkdir()
    rows = []
    for case_id, with_second in (("a", True), ("b", False)):
        gt = np.zeros((4, 8, 8), np.uint8)
        gt[1:3, 1:4, 1:4] = 1
        if with_second:
            gt[1:3, 5:8, 5:8] = 2
        pred = gt.copy()
        pred[pred == 2] = 0  # class 2 missed
        np.savez(tmp_path / f"{case_id}_gt.npz", gts=gt)
        np.savez(predictions / f"{case_id}.npz", segs=pred)
        np.savez(tmp_path / "inputs" / f"{case_id}.npz", imgs=np.zeros(gt.shape, np.uint8),
                 text_prompts_json=np.asarray(json.dumps({"1": "Liver", "2": "Spleen", "instance_label": 0})))
        rows.append({"case_id": case_id, "label_path": f"{case_id}_gt.npz", "image_path": f"inputs/{case_id}.npz",
                     "instance_label": "0", "spacing_z": "1", "spacing_y": "1", "spacing_x": "1",
                     "spacing_unit": "mm", "surface_tolerance": "2", "surface_tolerance_unit": "mm",
                     "modality": "CT", "reference_kind": "manual"})
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    class_rows = []
    score_cases(manifest, predictions, "m", class_rows=class_rows)
    assert [(r["case_id"], r["class_name"], r["dice"]) for r in class_rows] == [
        ("a", "Liver", 1.0), ("a", "Spleen", 0.0), ("b", "Liver", 1.0)]
    summary = {r["class_name"]: (r["n_cases"], r["dice"]) for r in aggregate_classes(class_rows)}
    assert summary == {"Liver": (2, 1.0), "Spleen": (1, 0.0), "class average": (2, 0.5)}
