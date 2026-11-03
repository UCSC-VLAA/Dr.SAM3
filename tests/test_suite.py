import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from drsam3.benchmarks.convert import convert_manifest
from drsam3.metrics import load_manifest
from drsam3.suite import main, make_plan, run_suite


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def prepared_liqa(tmp_path, count=1):
    """Exercise the actual converter contract, rather than fabricating a suite."""
    source = tmp_path / "source"
    source.mkdir()
    cases = []
    labels = {}
    for number in range(count):
        case_id = f"case{number + 1}"
        image = np.zeros((5, 6, 7), dtype=np.uint8)
        image[1:4, 2:5, 2:5] = 128
        gt = (image > 0).astype(np.uint16)
        np.save(source / f"{case_id}_image.npy", image)
        np.save(source / f"{case_id}_label.npy", gt)
        cases.append({"case_id": case_id, "subject_id": f"subject{number + 1}",
                      "image_path": f"{case_id}_image.npy", "label_path": f"{case_id}_label.npy",
                      "axes": "ZYX", "spacing": [3, 1, 1], "spacing_unit": "mm",
                      "normalization": "none", "prompts": {"1": "liver"}})
        labels[case_id] = gt
    raw_manifest = _json(source / "manifest.json", {"dataset": "liqa", "cases": cases})
    prepared = tmp_path / "prepared"
    convert_manifest("liqa", raw_manifest, prepared)
    predictions = tmp_path / "baseline_predictions"
    predictions.mkdir()
    for case_id, gt in labels.items():
        np.savez_compressed(predictions / f"{case_id}.npz", segs=gt)
    models = _json(tmp_path / "models.json", {"models": [
        {"name": "supplied_baseline", "backend": "predictions",
         "predictions_dir": predictions.name,
         "provenance": {"method": "synthetic fixture", "source": "independent fixture prediction"}},
    ]})
    return prepared / "suite_config.json", models, predictions


def test_converter_predictions_backend_end_to_end(tmp_path):
    suite, models, predictions = prepared_liqa(tmp_path, count=2)
    output = tmp_path / "run"
    result = run_suite(suite, models, output)
    assert result["exit_code"] == 0 and result["complete"]
    report = output / "models/supplied_baseline/reports/per_case.csv"
    with report.open() as handle:
        cases = list(csv.DictReader(handle))
    assert len(cases) == 2
    assert cases[0]["status"] == "ok" and float(cases[0]["dice"]) == 1
    assert cases[0]["subject_id"] == "subject1" and cases[0]["reference_kind"] == "benchmark_reference"
    provenance = json.loads((output / "provenance.json").read_text())
    assert len(provenance["environment"]["sha256"]) == 64
    assert "torch" in provenance["environment"]["packages"]
    prepared_case = load_manifest(suite.parent / "prepared_manifest.csv")[0]
    for field in ("image_path", "label_path"):
        actual = hashlib.sha256((suite.parent / prepared_case[field]).read_bytes()).hexdigest()
        assert provenance["data"][0][field]["sha256"] == actual
    assert str(tmp_path) not in json.dumps(provenance)
    assert provenance["models"][0]["verification"] == "supplied_predictions_not_independently_regenerated"
    assert (output / "protocol_manifest.json").is_file()
    assert (output / "models/supplied_baseline/predictions/case1.npz").read_bytes() == (predictions / "case1.npz").read_bytes()


def test_dry_run_missing_checkpoints_is_unverified_and_imports_no_torch(tmp_path):
    suite, models, _ = prepared_liqa(tmp_path)
    _json(models, {"models": [{"name": "detector", "backend": "detector",
                               "detector_checkpoint": "missing.pt"}]})
    output = tmp_path / "plan"
    script = (
        "import json,sys; from drsam3.suite import run_suite; "
        f"r=run_suite({str(suite)!r},{str(models)!r},{str(output)!r},dry_run=True); "
        "assert 'torch' not in sys.modules; print(json.dumps(r))"
    )
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    result = json.loads(completed.stdout)
    assert result["exit_code"] == 0 and not result["executed"]
    model = result["plan"]["models"][0]
    assert model["verification"] == "unverified"
    assert not model["files"]["detector_checkpoint"]["present"]
    assert model["files"]["detector_checkpoint"]["sha256"] is None
    assert [path.name for path in output.iterdir()] == ["suite_plan.json"]


def test_dry_run_does_not_hash_checkpoint_bytes(tmp_path, monkeypatch):
    import drsam3.suite as runner
    suite, models, _ = prepared_liqa(tmp_path)
    checkpoint = tmp_path / "local.pt"
    checkpoint.write_bytes(b"trusted local test checkpoint")
    _json(models, {"models": [{"name": "detector", "backend": "detector",
                               "detector_checkpoint": checkpoint.name}]})
    original = runner._sha256
    def guarded_hash(path):
        assert path != checkpoint
        return original(path)
    monkeypatch.setattr(runner, "_sha256", guarded_hash)
    plan, _ = make_plan(suite, models)
    assert plan["models"][0]["files"]["detector_checkpoint"]["present"]


def test_fake_inference_receives_no_ground_truth_and_records_full_digest(tmp_path):
    suite, models, _ = prepared_liqa(tmp_path)
    checkpoint = tmp_path / "detector.pt"
    checkpoint.write_bytes(b"opaque checkpoint bytes; never torch.load in orchestrator")
    _json(models, {"models": [{"name": "detector", "backend": "detector",
                               "detector_checkpoint": checkpoint.name}]})
    calls = []
    def fake_predictor(**kwargs):
        calls.append(kwargs)
        assert not any("label" in key or "ground_truth" in key or key.startswith("gt") for key in kwargs)
        assert kwargs["input_dir"] == suite.parent / "inputs"
        assert kwargs["detector_checkpoint"] == str(checkpoint)
        destination = kwargs["output_dir"]
        destination.mkdir(parents=True)
        for path in kwargs["input_dir"].rglob("*.npz"):
            with np.load(path, allow_pickle=False) as archive:
                assert "gts" not in archive.files and "masks" not in archive.files
                pred = (archive["imgs"] > 0).astype(np.uint8)
            np.savez_compressed(destination / path.name, segs=pred)
        return 1
    output = tmp_path / "run"
    result = run_suite(suite, models, output, predictor=fake_predictor)
    assert result["complete"] and len(calls) == 1
    checkpoint_record = json.loads((output / "provenance.json").read_text())["models"][0]["checkpoints"]["detector"]
    assert checkpoint_record["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert checkpoint_record["verification"] == "recorded_not_preverified"
    assert checkpoint_record["expected_sha256"] is None


def test_checkpoint_mismatch_preserves_digest_and_never_runs_model(tmp_path):
    suite, models, _ = prepared_liqa(tmp_path)
    checkpoint = tmp_path / "detector.pt"
    checkpoint.write_bytes(b"wrong test weights")
    _json(models, {"models": [{"name": "detector", "backend": "detector",
                               "detector_checkpoint": checkpoint.name,
                               "checkpoint_sha256": {"detector": "0" * 64}}]})
    def must_not_run(**kwargs):
        pytest.fail("A mismatched checkpoint must never be loaded")
    output = tmp_path / "run"
    result = run_suite(suite, models, output, predictor=must_not_run)
    assert result["exit_code"] == 2 and not result["complete"]
    record = json.loads((output / "provenance.json").read_text())["models"][0]["checkpoints"]["detector"]
    assert record["verification"] == "mismatch" and len(record["sha256"]) == 64


def test_missing_prediction_fails_without_finite_only_aggregate(tmp_path):
    suite, models, predictions = prepared_liqa(tmp_path, count=2)
    (predictions / "case2.npz").unlink()
    output = tmp_path / "run"
    result = run_suite(suite, models, output)
    assert result["exit_code"] == 2 and result["models"][0]["n_scored"] == 1
    with (output / "models/supplied_baseline/reports/aggregate.csv").open() as handle:
        aggregate = next(csv.DictReader(handle))
    assert aggregate["dice"] == "" and aggregate["n_cases"] == "2"
    assert result["models"][0]["errors"][0]["status"] == "missing_prediction"


def test_matching_dry_plan_can_execute_once_and_results_cannot_be_reused(tmp_path):
    suite, models, _ = prepared_liqa(tmp_path)
    output = tmp_path / "run"
    assert not run_suite(suite, models, output, dry_run=True)["executed"]
    assert run_suite(suite, models, output)["complete"]
    with pytest.raises(FileExistsError, match="run artifacts"):
        run_suite(suite, models, output)


def test_modified_dry_plan_refuses_reuse(tmp_path):
    suite, models, _ = prepared_liqa(tmp_path)
    output = tmp_path / "plan"
    run_suite(suite, models, output, dry_run=True)
    payload = json.loads(models.read_text())
    payload["models"][0]["provenance"]["source"] = "different inference"
    _json(models, payload)
    with pytest.raises(FileExistsError, match="different"):
        run_suite(suite, models, output)


def test_model_filter_and_failure_do_not_run_unselected_models(tmp_path):
    suite, models, _ = prepared_liqa(tmp_path)
    payload = json.loads(models.read_text())
    payload["models"].insert(0, {"name": "missing_detector", "backend": "detector",
                                "detector_checkpoint": "absent.pt"})
    _json(models, payload)
    result = run_suite(suite, models, tmp_path / "only_baseline", selected=["supplied_baseline"])
    assert result["complete"] and len(result["models"]) == 1
    result = run_suite(suite, models, tmp_path / "all_models")
    assert result["exit_code"] == 2
    assert [model["status"] for model in result["models"]] == ["failed", "complete"]
    assert main(["--suite", str(suite), "--models", str(models), "--output-dir", str(tmp_path / "cli"),
                 "--model", "supplied_baseline"]) == 0


def test_extra_inputs_are_rejected(tmp_path):
    suite, models, _ = prepared_liqa(tmp_path)
    np.savez(suite.parent / "inputs/unlisted.npz", imgs=np.zeros((1, 1, 1)))
    result = run_suite(suite, models, tmp_path / "run")
    assert result["exit_code"] == 2 and "exactly match" in result["suite_error"]


def test_reference_fields_cannot_be_passed_as_inference_inputs(tmp_path):
    suite, models, _ = prepared_liqa(tmp_path)
    row = load_manifest(suite.parent / "prepared_manifest.csv")[0]
    image_path = suite.parent / row["image_path"]
    with np.load(image_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["gts"] = np.ones(arrays["imgs"].shape, dtype=np.uint8)
    np.savez_compressed(image_path, **arrays)
    result = run_suite(suite, models, tmp_path / "run")
    assert result["exit_code"] == 2 and "forbidden reference fields" in result["suite_error"]


def test_shell_wrappers_have_valid_syntax():
    root = Path(__file__).resolve().parents[1]
    for relative in sorted(str(path.relative_to(root)) for path in (root / "launchers").glob("*.sh")):
        subprocess.run(["bash", "-n", str(root / relative)], check=True, capture_output=True)
