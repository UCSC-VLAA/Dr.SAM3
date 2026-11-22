"""CPU tests for the external-benchmark data converters."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from drsam3.benchmarks import convert_manifest


def write_manifest(tmp_path, *, dataset="liqa", rows=None, defaults=None):
    if rows is None:
        image = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        label = np.zeros((2, 3, 4), dtype=np.uint16)
        label[0, :, :] = 1
        np.save(tmp_path / "image.npy", image)
        np.save(tmp_path / "label.npy", label)
        rows = [{"case_id": "case001", "image_path": "image.npy", "label_path": "label.npy"}]
    base = {
        "axes": "XYZ", "spacing": [1, 2, 3], "spacing_unit": "mm",
        "prompts": {"1": "liver", "instance_label": 0},
    }
    if defaults:
        base.update(defaults)
    manifest = tmp_path / "cases.json"
    manifest.write_text(json.dumps({"dataset": dataset, "defaults": base, "cases": rows}), encoding="utf-8")
    return manifest


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_numeric_end_to_end_axes_metadata_hashes_and_gt_separation(tmp_path):
    manifest = write_manifest(tmp_path)
    output = tmp_path / "prepared"
    result = convert_manifest("liqa", manifest, output)
    assert result["case_count"] == 1
    assert any("30" in warning for warning in result["audit_warnings"])
    input_path = output / "inputs/MR/case001.npz"
    with np.load(input_path, allow_pickle=False) as archive:
        assert set(archive.files) == {"imgs", "spacing", "text_prompts_json", "instance_label"}
        np.testing.assert_array_equal(archive["imgs"], np.load(tmp_path / "image.npy").transpose(2, 1, 0))
        np.testing.assert_array_equal(archive["spacing"], [3, 2, 1])
        assert archive["text_prompts_json"].dtype.kind == "U"
        assert json.loads(archive["text_prompts_json"].item()) == {"1": "liver", "instance_label": 0}
        assert int(archive["instance_label"]) == 0
    with np.load(output / "labels/case001.npz", allow_pickle=False) as reference:
        np.testing.assert_array_equal(reference["gts"], np.load(tmp_path / "label.npy").transpose(2, 1, 0))
    row = read_rows(output / "prepared_manifest.csv")[0]
    assert row["image_path"] == "inputs/MR/case001.npz"
    assert row["spacing_unit"] == row["surface_tolerance_unit"] == "mm"
    assert row["status"] == "prepared"
    config = read_json(output / "suite_config.json")
    assert config["bootstrap_unit"] == "case_id"
    assert config["val_npz_path"] == "inputs" and config["gt_npz_path"] == "labels"
    provenance = read_json(output / "provenance.json")
    case = provenance["cases"][0]
    assert case["source_image"]["sha256"] == hashlib.sha256((tmp_path / "image.npy").read_bytes()).hexdigest()
    assert case["input_npz_sha256"] == hashlib.sha256(input_path.read_bytes()).hexdigest()
    assert case["shape_zyx"] == [4, 3, 2]
    assert case["geometry_check"] == "shape_and_spacing_only_no_affines"


def test_quadra_requires_prealigned_reference_and_preserves_subject_sessions(tmp_path):
    manifest = write_manifest(tmp_path, dataset="quadra", defaults={"subject_id": "patient01", "session": "test", "organ": "liver"})
    with pytest.raises(ValueError, match="labels_pre_aligned"):
        convert_manifest("quadra", manifest, tmp_path / "out")
    content = read_json(manifest)
    content["defaults"]["labels_pre_aligned"] = True
    content["cases"].append({**content["cases"][0], "case_id": "case002", "session": "retest"})
    manifest.write_text(json.dumps(content))
    convert_manifest("quadra", manifest, tmp_path / "out")
    rows = read_rows(tmp_path / "out/prepared_manifest.csv")
    assert {row["subject_id"] for row in rows} == {"patient01"}
    assert {row["session"] for row in rows} == {"test", "retest"}
    config = read_json(tmp_path / "out/suite_config.json")
    assert config["bootstrap_unit"] == "subject_id" and config["reference_kind"] == "ct_moose_silver"


def test_quadra_duplicate_subject_session_is_rejected(tmp_path):
    manifest = write_manifest(tmp_path, dataset="quadra", defaults={"subject_id": "patient01", "session": "test", "organ": "liver", "labels_pre_aligned": True})
    content = read_json(manifest)
    content["cases"].append({**content["cases"][0], "case_id": "case002"})
    manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="duplicate subject/session"):
        convert_manifest("quadra", manifest, tmp_path / "out")


def test_explicit_normalization_and_label_map(tmp_path):
    manifest = write_manifest(tmp_path, defaults={
        "normalization": {"method": "uint8_percentile", "lower": 0, "upper": 100, "scope": "slice"},
        "label_map": {"5": 1},
    })
    label = np.load(tmp_path / "label.npy")
    label[0] = 5
    label[1] = 6
    np.save(tmp_path / "label.npy", label)
    convert_manifest("liqa", manifest, tmp_path / "out")
    with np.load(tmp_path / "out/inputs/MR/case001.npz", allow_pickle=False) as archive:
        assert archive["imgs"].dtype == np.uint8
        assert archive["imgs"].min() == 0 and archive["imgs"].max() == 255
    with np.load(tmp_path / "out/labels/case001.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["gts"], (label == 5).transpose(2, 1, 0))
    case = read_json(tmp_path / "out/provenance.json")["cases"][0]
    assert case["normalization"]["scope"] == "slice" and case["label_map"] == {"5": 1}


def test_constant_normalization_and_explicit_bounds(tmp_path):
    manifest = write_manifest(tmp_path, defaults={"normalization": {"method": "uint8_percentile", "lower": 0, "upper": 100}})
    np.save(tmp_path / "image.npy", np.full((2, 3, 4), 7))
    convert_manifest("liqa", manifest, tmp_path / "out")
    with np.load(tmp_path / "out/inputs/MR/case001.npz", allow_pickle=False) as archive:
        assert np.count_nonzero(archive["imgs"]) == 0
    content = read_json(manifest)
    del content["defaults"]["normalization"]["lower"]
    manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="explicit lower and upper"):
        convert_manifest("liqa", manifest, tmp_path / "bad")


def test_case_collisions_are_rejected_including_case_insensitive_filesystems(tmp_path):
    manifest = write_manifest(tmp_path)
    content = read_json(manifest)
    content["cases"].append({**content["cases"][0], "case_id": "CASE001"})
    manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="colliding"):
        convert_manifest("liqa", manifest, tmp_path / "out")


def test_failure_on_later_case_does_not_publish_partial_conversion(tmp_path):
    manifest = write_manifest(tmp_path)
    np.save(tmp_path / "bad.npy", np.full((2, 3, 4), np.nan))
    content = read_json(manifest)
    content["cases"].append({**content["cases"][0], "case_id": "case002", "image_path": "bad.npy"})
    manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="nonfinite"):
        convert_manifest("liqa", manifest, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not list(tmp_path.glob(".out-prepare-*"))


def test_overwrite_only_replaces_converter_owned_complete_outputs(tmp_path):
    manifest = write_manifest(tmp_path)
    output = tmp_path / "out"
    convert_manifest("liqa", manifest, output)
    with pytest.raises(FileExistsError, match="not empty"):
        convert_manifest("liqa", manifest, output)
    convert_manifest("liqa", manifest, output, overwrite=True)
    (output / "user-note.txt").write_text("retain me")
    with pytest.raises(FileExistsError, match="untracked"):
        convert_manifest("liqa", manifest, output, overwrite=True)
    assert (output / "user-note.txt").read_text() == "retain me"


def test_arbitrary_output_and_symlinks_are_not_overwritten(tmp_path):
    manifest = write_manifest(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    (output / "raw.npy").write_bytes(b"raw source")
    with pytest.raises(FileExistsError, match="provenance"):
        convert_manifest("liqa", manifest, output, overwrite=True)
    (tmp_path / "link").symlink_to(output, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        convert_manifest("liqa", manifest, tmp_path / "link", overwrite=True)
    assert (output / "raw.npy").read_bytes() == b"raw source"


def test_csv_manifest_and_raos_wrapper_cli(tmp_path):
    write_manifest(tmp_path)
    manifest = tmp_path / "cases.csv"
    row = {
        "case_id": "raos001", "image_path": "image.npy", "label_path": "label.npy",
        "axes": "XYZ", "spacing": "[1, 2, 3]", "spacing_unit": "mm",
        "prompts": '{"1":"liver","instance_label":0}',
    }
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    wrapper = Path(__file__).resolve().parents[1] / "scripts/data_prep/prepare_raos_3d_eval.py"
    result = subprocess.run([sys.executable, str(wrapper), "--manifest", str(manifest), "--output-dir", str(tmp_path / "out")], capture_output=True, text=True, check=True)
    assert "Prepared 1 cases" in result.stdout
    assert (tmp_path / "out/inputs/CT/raos001.npz").is_file()


def test_npz_uses_explicit_keys_and_refuses_inconsistent_stored_spacing(tmp_path):
    manifest = write_manifest(tmp_path)
    np.savez(tmp_path / "image.npz", data=np.load(tmp_path / "image.npy"), spacing=[1, 2, 4])
    content = read_json(manifest)
    content["cases"][0].update(image_path="image.npz", image_key="data")
    manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="stored spacing"):
        convert_manifest("liqa", manifest, tmp_path / "out")


def test_optional_nifti_dependency_error_is_clear(tmp_path, monkeypatch):
    import builtins

    manifest = write_manifest(tmp_path)
    (tmp_path / "image.nii.gz").write_bytes(b"not loaded before dependency check")
    content = read_json(manifest)
    content["cases"][0]["image_path"] = "image.nii.gz"
    manifest.write_text(json.dumps(content))
    original_import = builtins.__import__

    def without_nibabel(name, *args, **kwargs):
        if name == "nibabel":
            raise ImportError("optional dependency absent")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_nibabel)
    with pytest.raises(ImportError, match="optional nibabel"):
        convert_manifest("liqa", manifest, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("role", ["image", "label"])
@pytest.mark.parametrize("origin", [0.0, 1_000_000.0])
def test_manifest_affine_cannot_hide_a_stored_translation(tmp_path, role, origin):
    baseline = np.diag([1.0, 2.0, 3.0, 1.0])
    baseline[0, 3] = origin
    manifest = write_manifest(tmp_path, defaults={
        "image_affine": baseline.tolist(), "label_affine": baseline.tolist(),
    })
    content = read_json(manifest)
    for source, key in (("image", "imgs"), ("label", "gts")):
        stored = baseline.copy()
        if source == role:
            stored[0, 3] += 10.0
        np.savez(tmp_path / f"{source}.npz", **{key: np.load(tmp_path / f"{source}.npy")},
                 spacing=[1, 2, 3], affine=stored)
        content["cases"][0][f"{source}_path"] = f"{source}.npz"
    manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError, match=f"{role}_affine contradicts stored affine"):
        convert_manifest("liqa", manifest, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("supply_affines", [False, True])
def test_stored_geometry_agrees_with_equal_manifest_affines_or_no_override(tmp_path, supply_affines):
    affine = np.diag([1.0, 2.0, 3.0, 1.0])
    affine[:3, 3] = [10, 20, 30]
    defaults = {"image_affine": affine.tolist(), "label_affine": affine.tolist()} if supply_affines else {}
    manifest = write_manifest(tmp_path, defaults=defaults)
    content = read_json(manifest)
    for source, key in (("image", "imgs"), ("label", "gts")):
        np.savez(tmp_path / f"{source}.npz", **{key: np.load(tmp_path / f"{source}.npy")},
                 spacing=[1, 2, 3], affine=affine)
        content["cases"][0][f"{source}_path"] = f"{source}.npz"
    manifest.write_text(json.dumps(content))
    convert_manifest("liqa", manifest, tmp_path / "out")
    assert read_json(tmp_path / "out/provenance.json")["cases"][0]["geometry_check"] == "shape_spacing_and_affine"


@pytest.mark.parametrize("role", ["image", "label"])
def test_null_manifest_affine_cannot_disable_stored_geometry(tmp_path, role):
    manifest = write_manifest(tmp_path, defaults={f"{role}_affine": None})
    content = read_json(manifest)
    key = "imgs" if role == "image" else "gts"
    np.savez(tmp_path / f"{role}.npz", **{key: np.load(tmp_path / f"{role}.npy")},
             spacing=[1, 2, 3], affine=np.diag([1, 2, 3, 1]))
    content["cases"][0][f"{role}_path"] = f"{role}.npz"
    manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="finite 4x4 matrix"):
        convert_manifest("liqa", manifest, tmp_path / "out")


def test_large_world_origin_cannot_hide_unoverridden_reference_translation(tmp_path):
    manifest = write_manifest(tmp_path)
    content = read_json(manifest)
    for source, key in (("image", "imgs"), ("label", "gts")):
        affine = np.diag([1.0, 2.0, 3.0, 1.0])
        affine[0, 3] = 1_000_000.0 + (10 if source == "label" else 0)
        np.savez(tmp_path / f"{source}.npz", **{key: np.load(tmp_path / f"{source}.npy")},
                 spacing=[1, 2, 3], affine=affine)
        content["cases"][0][f"{source}_path"] = f"{source}.npz"
    manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="image and label affines differ"):
        convert_manifest("liqa", manifest, tmp_path / "out")


def test_window_and_nonzero_percentile_normalization():
    from drsam3.benchmarks.convert import _normalization

    hu = np.array([[[-1000, -160, 40, 240, 1000]]], dtype=np.int16)
    out, record = _normalization(hu, {"method": "uint8_window", "low": -160, "high": 240})
    np.testing.assert_array_equal(out, [[[0, 0, 127, 255, 255]]])
    assert record == {"method": "uint8_window", "low": -160.0, "high": 240.0}
    with pytest.raises(ValueError, match="low < high"):
        _normalization(hu, {"method": "uint8_window", "low": 10, "high": 10})
    mr = np.zeros((1, 10, 10), np.float32)
    mr[0, :5] = np.arange(1, 51, dtype=np.float32).reshape(5, 10)
    out, record = _normalization(mr, {"method": "uint8_percentile", "lower": 0, "upper": 100, "voxels": "nonzero"})
    assert out[0, 0, 0] == 0 and out[0, 4, 9] == 255 and (out[0, 5:] == 0).all()
    assert record["voxels"] == "nonzero"
    with pytest.raises(ValueError, match="nonzero only with scope volume"):
        _normalization(mr, {"method": "uint8_percentile", "lower": 0, "upper": 100, "voxels": "nonzero", "scope": "slice"})
