"""Explicit, geometry-checked conversion to numeric NPZ benchmark inputs.

The manifest is the source of prompts and protocol choices. Labels are read only
for geometry checks and a separate reference archive; they never create prompts,
crop boxes, normalization regions, or image content.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

import numpy as np

from .protocols import PROTOCOLS, Protocol


CONVERTER = "drsam3.benchmarks.convert"
UNIT_MM = {"mm": 1.0, "m": 1000.0, "um": 0.001}
UNIT_ALIASES = {
    "mm": "mm", "millimeter": "mm", "millimetre": "mm",
    "m": "m", "meter": "m", "metre": "m",
    "um": "um", "µm": "um", "micron": "um", "micrometer": "um", "micrometre": "um",
}
PREPARED_FIELDS = (
    "case_id", "image_path", "label_path", "spacing_z", "spacing_y", "spacing_x",
    "spacing_unit", "surface_tolerance", "surface_tolerance_unit", "modality",
    "subject_id", "sequence_id", "session", "reference_kind", "instance_label", "organ", "status",
)
CONVERSION_FIELDS = PREPARED_FIELDS + (
    "source_image", "source_label", "source_axes", "source_label_axes", "raw_spacing",
    "raw_spacing_unit", "spacing_scale_factor", "image_sha256", "label_sha256",
    "geometry_check", "normalization",
)
JSON_FIELDS = (
    "spacing", "label_spacing", "prompts", "image_affine", "label_affine",
    "normalization", "label_map",
)


def _json_dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _sha256(path: Path, cache: dict[Path, str]) -> str:
    if path not in cache:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        cache[path] = digest.hexdigest()
    return cache[path]


def _unit(value: Any, field: str) -> str:
    try:
        return UNIT_ALIASES[str(value).strip().lower()]
    except KeyError:
        raise ValueError(f"{field} must explicitly specify mm, m, or um, got {value!r}") from None


def _bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if value in (1, "1", "true", "True"):
        return True
    if value in (0, "0", "false", "False", "", None):
        return False
    raise ValueError(f"{field} must be true or false")


def _id(value: Any, field: str, *, required: bool = False) -> str:
    if value is None or str(value).strip() == "":
        if required:
            raise ValueError(f"{field} is required")
        return ""
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) or value in (".", ".."):
        raise ValueError(f"{field} must be a safe ID containing only letters, digits, _, -, and .: {value!r}")
    return value


def _axes(value: Any, field: str) -> str:
    value = str(value).upper()
    if len(value) != 3 or set(value) != set("XYZ"):
        raise ValueError(f"{field} must be an explicit permutation of XYZ, got {value!r}")
    return value


def _spacing(value: Any, field: str) -> np.ndarray:
    spacing = np.asarray(value, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError(f"{field} must contain three finite positive values in source-array axis order")
    return spacing


def _affine(value: Any, field: str) -> np.ndarray:
    affine = np.asarray(value, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError(f"{field} must be a finite 4x4 matrix")
    if not np.allclose(affine[3], [0, 0, 0, 1], rtol=0, atol=1e-8):
        raise ValueError(f"{field} must have homogeneous last row [0, 0, 0, 1]")
    norms = np.linalg.norm(affine[:3, :3], axis=0)
    if (norms <= 0).any():
        raise ValueError(f"{field} has a degenerate axis")
    directions = affine[:3, :3] / norms
    if not np.allclose(directions.T @ directions, np.eye(3), rtol=0, atol=1e-5):
        raise ValueError(f"{field} contains shear; resample explicitly before using spacing-only surface metrics")
    return affine


def _prompts(value: Any, default_instance: int) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("prompts must be an explicit JSON object mapping positive class IDs to text")
    instance = value.get("instance_label", default_instance)
    if isinstance(instance, bool) or instance not in (0, 1):
        raise ValueError("prompts.instance_label must be 0 or 1")
    result: dict[str, Any] = {"instance_label": int(instance)}
    for key, text in value.items():
        if key == "instance_label":
            continue
        try:
            label = int(key)
        except (TypeError, ValueError):
            raise ValueError(f"Prompt class ID must be a positive integer: {key!r}") from None
        if str(label) != str(key) or label <= 0 or label > np.iinfo(np.int32).max:
            raise ValueError(f"Prompt class ID must be a canonical positive int32 integer: {key!r}")
        texts = text if isinstance(text, list) else [text]
        if not texts or any(not isinstance(item, str) or not item.strip() for item in texts):
            raise ValueError(f"Prompt {key!r} must be nonempty text or a nonempty text list")
        result[str(label)] = text
    if len(result) == 1:
        raise ValueError("At least one explicit class prompt is required; prompts are never inferred from labels")
    return result


def _read_manifest(path: Path, dataset: str) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, dict):
            if value.get("dataset", dataset).lower() != dataset:
                raise ValueError("Manifest dataset differs from the requested converter")
            defaults = value.get("defaults", {})
            if not isinstance(defaults, dict):
                raise ValueError("Manifest defaults must be an object")
            rows = value.get("cases")
        else:
            rows, defaults = value, {}
        if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
            raise ValueError("JSON manifest must be a nonempty case list or an object containing cases")
        return [{**defaults, **row} for row in rows]
    if path.suffix.lower() != ".csv":
        raise ValueError("Manifest must be a .json or .csv file")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("CSV manifest must contain at least one case")
    for row in rows:
        if None in row:
            raise ValueError("Malformed CSV row; quote JSON fields containing commas")
        for field in JSON_FIELDS:
            if row.get(field):
                row[field] = json.loads(row[field])
            elif field in row:
                del row[field]
    return rows


def _source_path(row: dict[str, Any], field: str, manifest: Path) -> Path:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} is required")
    path = (manifest.parent / value).resolve()
    if not path.is_file():
        raise ValueError(f"{field} is not a readable file: {path}")
    return path


def _read_array(path: Path, key: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Load numeric data without unpickling; NIfTI support is optional and lazy."""
    metadata: dict[str, Any] = {"file_spacing": None, "affine": None, "header_unit": None}
    suffix = path.name.lower()
    if suffix.endswith(".npy"):
        array = np.load(path, allow_pickle=False)
    elif suffix.endswith(".npz"):
        with np.load(path, allow_pickle=False) as archive:
            if key not in archive.files:
                raise ValueError(f"{path}: numeric array key {key!r} is missing")
            array = archive[key]
            if "spacing" in archive.files:
                metadata["file_spacing"] = archive["spacing"]
            if "affine" in archive.files:
                metadata["affine"] = archive["affine"]
            if "spacing_unit" in archive.files:
                unit_array = archive["spacing_unit"]
                if unit_array.shape != () or unit_array.dtype.kind not in "US":
                    raise ValueError(f"{path}: spacing_unit must be a Unicode/string scalar")
                stored_unit = unit_array.item()
                metadata["header_unit"] = stored_unit.decode("ascii") if isinstance(stored_unit, bytes) else str(stored_unit)
    elif suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
        try:
            import nibabel as nib
        except ImportError:
            raise ImportError("NIfTI input requires the optional nibabel package; alternatively supply numeric .npy/.npz arrays.") from None
        image = nib.load(str(path))
        array = np.asanyarray(image.dataobj)
        metadata["file_spacing"] = np.asarray(image.header.get_zooms()[:3], dtype=float)
        metadata["affine"] = np.asarray(image.affine)
        header_unit = image.header.get_xyzt_units()[0]
        metadata["header_unit"] = None if header_unit == "unknown" else header_unit
    else:
        raise ValueError(f"Unsupported input {path}; use .npy, numeric .npz, .nii, or .nii.gz")
    if array.dtype.kind not in "biuf" or array.ndim != 3 or any(size == 0 for size in array.shape):
        raise ValueError(f"{path}: expected a nonempty, numeric, real 3D array, got {array.dtype} {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{path}: array contains nonfinite values")
    return array, metadata


def _geometry(row: dict[str, Any], metadata: dict[str, Any], prefix: str,
              axes: str, fallback_spacing: Any, fallback_unit: str, target_unit: str) -> dict[str, Any]:
    spacing_key = "spacing" if prefix == "image" else "label_spacing"
    unit_key = "spacing_unit" if prefix == "image" else "label_spacing_unit"
    file_spacing = metadata["file_spacing"]
    values = row.get(spacing_key, file_spacing if file_spacing is not None else fallback_spacing)
    spacing = _spacing(values, spacing_key)
    if file_spacing is not None and spacing_key in row:
        if not np.allclose(spacing, _spacing(file_spacing, "file spacing"), rtol=1e-5, atol=1e-10):
            raise ValueError(f"{spacing_key} disagrees with stored spacing; resample or correct the source explicitly")
    unit = _unit(row.get(unit_key, fallback_unit), unit_key)
    header_unit = metadata["header_unit"]
    mismatch = header_unit is not None and _unit(header_unit, "header unit") != unit
    if mismatch and not _bool(row.get("allow_header_unit_override", False), "allow_header_unit_override"):
        raise ValueError(f"{unit_key} differs from the stored header unit; explicitly set allow_header_unit_override=true for a documented unit correction")
    factor = UNIT_MM[unit] / UNIT_MM[target_unit]
    permutation = [axes.index(axis) for axis in "ZYX"]
    affine_key = f"{prefix}_affine"
    stored_affine = _affine(metadata["affine"], f"stored {affine_key}") if metadata["affine"] is not None else None
    supplied_affine = _affine(row[affine_key], affine_key) if affine_key in row else None
    if stored_affine is not None and supplied_affine is not None:
        # A manifest may supply absent geometry, but must never conceal a
        # conflicting source transform. Use absolute physical tolerance so a
        # large world-coordinate origin cannot hide a translated label grid.
        if not np.allclose(stored_affine[:3] * factor, supplied_affine[:3] * factor,
                           rtol=0, atol=1e-4):
            raise ValueError(f"{affine_key} contradicts stored affine; correct or resample the source file explicitly")
    raw_affine = supplied_affine if supplied_affine is not None else stored_affine
    affine = None
    if raw_affine is not None:
        if not np.allclose(np.linalg.norm(raw_affine[:3, :3], axis=0), spacing, rtol=1e-5, atol=1e-10):
            raise ValueError(f"{prefix}_affine axis lengths disagree with {spacing_key}")
        affine = raw_affine.copy()
        affine[:3] *= factor
        affine[:, :3] = affine[:, permutation]
    return {
        "raw_spacing": spacing.tolist(), "raw_spacing_unit": unit,
        "stored_header_unit": header_unit, "header_unit_override": mismatch,
        "spacing_scale_factor": factor, "spacing": spacing[permutation] * factor,
        "permutation": permutation, "affine": affine,
    }


def _normalization(array: np.ndarray, value: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Image-only intensity conversion to uint8.

    uint8_window      clip to [low, high] (e.g. HU) and map linearly to 0..255
    uint8_percentile  clip to the lower/upper percentiles of the volume or of each output-Z slice
                      (``scope``), computed over all voxels or only the nonzero ones (``voxels``)
    Both truncate to uint8 after scaling, as the conversions used for the paper did.
    """
    if value in (None, "none"):
        return array, {"method": "none"}
    method = value.get("method") if isinstance(value, dict) else None
    if method == "uint8_window":
        if "low" not in value or "high" not in value:
            raise ValueError("Window normalization requires explicit low and high values")
        low, high = float(value["low"]), float(value["high"])
        if not (np.isfinite(low) and np.isfinite(high) and low < high):
            raise ValueError("Window normalization requires finite low < high")
        source = array.astype(np.float32)
        scaled = np.clip((source - np.float32(low)) / np.float32(high - low), 0, 1) * np.float32(255)
        return scaled.astype(np.uint8), {"method": "uint8_window", "low": low, "high": high}
    if method != "uint8_percentile":
        raise ValueError("normalization must be 'none', {method: uint8_window, low: ..., high: ...} "
                         "or {method: uint8_percentile, lower: ..., upper: ...}")
    if "lower" not in value or "upper" not in value:
        raise ValueError("Percentile normalization requires explicit lower and upper percentiles")
    lower, upper = float(value["lower"]), float(value["upper"])
    scope = value.get("scope", "volume")
    voxels = value.get("voxels", "all")
    if not (0 <= lower < upper <= 100) or scope not in ("volume", "slice"):
        raise ValueError("Invalid percentile bounds or scope; scope is volume or slice along output Z")
    if voxels not in ("all", "nonzero") or (voxels == "nonzero" and scope != "volume"):
        raise ValueError("voxels is 'all' or 'nonzero' (nonzero only with scope volume)")
    if voxels == "nonzero":
        source = array.astype(np.float32)
        if not (source > 0).any():
            raise ValueError("Nonzero-percentile normalization needs positive voxels")
        low, high = (np.float32(v) for v in np.percentile(source[source > 0], [lower, upper]))
        if not high > low:
            raise ValueError("Nonzero-percentile normalization needs distinct percentiles")
        output = (np.clip((source - low) / (high - low), 0, 1) * np.float32(255)).astype(np.uint8)
        return output, {"method": "uint8_percentile", "lower": lower, "upper": upper, "scope": scope,
                        "voxels": voxels}
    source = array.astype(np.float64)
    percentile_axes = None if scope == "volume" else (1, 2)
    low, high = np.percentile(source, [lower, upper], axis=percentile_axes, keepdims=True)
    scaled = np.zeros_like(source)
    np.divide(source - low, high - low, out=scaled, where=(high > low))
    output = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    return output, {"method": "uint8_percentile", "lower": lower, "upper": upper, "scope": scope}


def _labels(array: np.ndarray, mapping: Any) -> np.ndarray:
    if (array < 0).any() or (array > np.iinfo(np.int32).max).any() or not np.equal(array, np.floor(array)).all():
        raise ValueError("Reference labels must be nonnegative int32-valued integers")
    labels = array.astype(np.int32)
    if mapping is None:
        return labels
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("label_map must be an explicit nonempty source-ID to target-ID JSON object")
    output = np.zeros_like(labels)
    for old, new in mapping.items():
        try:
            old_id, new_id = int(old), int(new)
        except (TypeError, ValueError):
            raise ValueError("label_map IDs must be nonnegative int32 integers") from None
        if str(old_id) != str(old) or isinstance(new, bool) or new_id != new or min(old_id, new_id) < 0 or max(old_id, new_id) > np.iinfo(np.int32).max:
            raise ValueError("label_map IDs must be nonnegative int32 integers")
        if old_id == 0 and new_id != 0:
            raise ValueError("label_map cannot turn background 0 into a foreground class")
        output[labels == old_id] = new_id
    return output


def _validate_rows(rows: list[dict[str, Any]], protocol: Protocol, manifest: Path,
                   output: Path) -> list[dict[str, Any]]:
    seen: set[str] = set()
    validated = []
    for row in rows:
        item = dict(row)
        item["case_id"] = _id(row.get("case_id"), "case_id", required=True)
        collision_key = item["case_id"].casefold()
        if collision_key in seen:
            raise ValueError(f"Duplicate/colliding output case_id: {item['case_id']}")
        seen.add(collision_key)
        for field in ("subject_id", "sequence_id", "session", "organ"):
            required = protocol.name == "QUADRA" and field in ("subject_id", "session", "organ")
            item[field] = _id(row.get(field), field, required=required)
        if protocol.name == "QUADRA":
            if item["session"] not in ("test", "retest"):
                raise ValueError("QUADRA session must explicitly be test or retest")
            if not _bool(row.get("labels_pre_aligned", False), "labels_pre_aligned"):
                raise ValueError("QUADRA requires labels_pre_aligned=true: supply CT reference labels already on the PET grid")
        item["axes"] = _axes(row.get("axes"), "axes")
        item["label_axes"] = _axes(row.get("label_axes", item["axes"]), "label_axes")
        item["spacing_unit"] = _unit(row.get("spacing_unit"), "spacing_unit")
        if item["spacing_unit"] not in protocol.input_units:
            raise ValueError(f"{protocol.name} requires raw spacing unit(s) {protocol.input_units}; got {item['spacing_unit']}")
        if row.get("modality", protocol.modality) != protocol.modality:
            raise ValueError(f"{protocol.name} modality must be {protocol.modality}")
        item["prompts"] = _prompts(row.get("prompts"), 0)
        if item["prompts"]["instance_label"] != 0:
            raise ValueError(f"{protocol.name} protocol requires instance_label=0")
        for field in ("image_path", "label_path"):
            item[f"_{field}"] = _source_path(row, field, manifest)
            if item[f"_{field}"].is_relative_to(output):
                raise ValueError("Source arrays must be outside the output directory")
        tolerance = float(row.get("surface_tolerance", 2.0))
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("surface_tolerance must be finite and positive")
        tolerance_unit = _unit(row.get("surface_tolerance_unit", protocol.spacing_unit), "surface_tolerance_unit")
        if tolerance_unit != protocol.spacing_unit:
            raise ValueError("surface_tolerance_unit must match the prepared spacing unit")
        item["surface_tolerance"] = tolerance
        validated.append(item)
    return validated


def _check_output(output: Path, overwrite: bool) -> None:
    if output.is_symlink():
        raise ValueError("Output must not be a symlink")
    if not output.exists():
        return
    if not output.is_dir():
        raise FileExistsError(f"Output path is not a directory: {output}")
    if not any(output.iterdir()):
        return
    if not overwrite:
        raise FileExistsError(f"Output directory is not empty: {output}; use a new path or --overwrite")
    provenance = output / "provenance.json"
    if not provenance.is_file():
        raise FileExistsError("--overwrite only replaces complete output from this converter; provenance.json is missing")
    record = json.loads(provenance.read_text(encoding="utf-8"))
    if record.get("converter") != CONVERTER or not isinstance(record.get("saved_files"), list):
        raise FileExistsError("Output provenance does not identify this converter")
    if any(path.is_symlink() for path in output.rglob("*")):
        raise FileExistsError("Refusing to replace an output containing symlinks")
    actual = {str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()}
    if actual != set(record["saved_files"]):
        raise FileExistsError("Output contains untracked/missing files; use a new output directory")


def _audit(rows: list[dict[str, Any]], protocol: Protocol) -> list[str]:
    warnings = []
    for field, expected in (("case_id", protocol.expected_cases), ("subject_id", protocol.expected_subjects)):
        if expected is None:
            continue
        actual = len({row[field] for row in rows if row[field]})
        if actual != expected:
            warnings.append(f"Observed {actual} unique {field}; the paper used {expected}. Counts are reported, not enforced.")
    if protocol.name == "QUADRA":
        organs = {row["organ"] for row in rows}
        if organs != {"all"} and len(organs) != 4:
            warnings.append(f"Observed {len(organs)} organs; the paper used 4 (liver, left and right kidney, urinary "
                            "bladder), or one row per volume with organ 'all'.")
        for organ in sorted(organs):
            selected = [row for row in rows if row["organ"] == organ]
            keys = [(row["subject_id"], row["session"]) for row in selected]
            if len(keys) != len(set(keys)):
                raise ValueError(f"QUADRA has duplicate subject/session records for organ {organ}")
            if len(selected) != 96:
                warnings.append(f"QUADRA organ {organ} has {len(selected)} cases; the paper used 96.")
            pairs: dict[str, set[str]] = {}
            for row in selected:
                pairs.setdefault(row["subject_id"], set()).add(row["session"])
            incomplete = sum(sessions != {"test", "retest"} for sessions in pairs.values())
            if incomplete:
                warnings.append(f"QUADRA organ {organ} has {incomplete} subjects without a complete test/retest pair.")
    return warnings


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _convert_case(row: dict[str, Any], protocol: Protocol, staging: Path,
                  hashes: dict[Path, str]) -> tuple[dict[str, Any], dict[str, Any]]:
    image, image_meta = _read_array(row["_image_path"], row.get("image_key", "imgs"))
    label, label_meta = _read_array(row["_label_path"], row.get("label_key", "gts"))
    image_geometry = _geometry(row, image_meta, "image", row["axes"], None,
                               row["spacing_unit"], protocol.spacing_unit)
    label_geometry = _geometry(row, label_meta, "label", row["label_axes"],
                               image_geometry["raw_spacing"], row["spacing_unit"], protocol.spacing_unit)
    # If label_axes differs, a missing label_spacing cannot inherit image-axis
    # values: that would silently reinterpret anisotropic geometry.
    if row["label_axes"] != row["axes"] and "label_spacing" not in row and label_meta["file_spacing"] is None:
        raise ValueError("Different label_axes requires explicit label_spacing or stored label spacing")
    image = np.transpose(image, image_geometry["permutation"])
    label = np.transpose(label, label_geometry["permutation"])
    if image.shape != label.shape:
        raise ValueError(f"{row['case_id']}: image and label shapes differ after axis conversion: {image.shape} vs {label.shape}")
    spacing = image_geometry["spacing"]
    if not np.allclose(spacing, label_geometry["spacing"], rtol=1e-5, atol=1e-8):
        raise ValueError(f"{row['case_id']}: image and label physical spacing differs")
    image_affine, label_affine = image_geometry["affine"], label_geometry["affine"]
    if (image_affine is None) != (label_affine is None):
        raise ValueError(f"{row['case_id']}: geometry is available for only one array; supply both affines or pre-align/export both arrays explicitly")
    geometry_check = "shape_and_spacing_only_no_affines"
    if image_affine is not None:
        if not np.allclose(image_affine, label_affine, rtol=0, atol=1e-4):
            raise ValueError(f"{row['case_id']}: image and label affines differ; align/resample explicitly before conversion")
        geometry_check = "shape_spacing_and_affine"
    if protocol.name == "CETUS" and ((spacing < 0.1).any() or (spacing > 5.0).any()):
        raise ValueError(f"CETUS spacing after m-to-mm conversion must be within 0.1–5 mm, got {spacing.tolist()}")
    label = _labels(label, row.get("label_map"))
    image, normalization = _normalization(image, row.get("normalization"))
    image_path = Path("inputs") / protocol.modality / f"{row['case_id']}.npz"
    label_path = Path("labels") / f"{row['case_id']}.npz"
    (staging / image_path).parent.mkdir(parents=True, exist_ok=True)
    (staging / label_path).parent.mkdir(parents=True, exist_ok=True)
    input_arrays = {
        "imgs": image, "spacing": spacing,
        "text_prompts_json": np.asarray(json.dumps(row["prompts"], sort_keys=True)),
        "instance_label": np.asarray(row["prompts"]["instance_label"], dtype=np.int8),
    }
    reference_arrays = {"gts": label, "spacing": spacing}
    if image_affine is not None:
        input_arrays["affine"] = image_affine
        reference_arrays["affine"] = label_affine
    np.savez_compressed(staging / image_path, **input_arrays)
    np.savez_compressed(staging / label_path, **reference_arrays)
    image_hash = _sha256(row["_image_path"], hashes)
    label_hash = _sha256(row["_label_path"], hashes)
    prepared = {
        "case_id": row["case_id"], "image_path": str(image_path), "label_path": str(label_path),
        "spacing_z": float(spacing[0]), "spacing_y": float(spacing[1]), "spacing_x": float(spacing[2]),
        "spacing_unit": protocol.spacing_unit, "surface_tolerance": row["surface_tolerance"],
        "surface_tolerance_unit": protocol.spacing_unit, "modality": protocol.modality,
        "subject_id": row["subject_id"], "sequence_id": row["sequence_id"], "session": row["session"],
        "reference_kind": protocol.reference_kind, "instance_label": row["prompts"]["instance_label"],
        "organ": row["organ"], "status": "prepared",
        "source_image": row["image_path"], "source_label": row["label_path"],
        "source_axes": row["axes"], "source_label_axes": row["label_axes"],
        "raw_spacing": json.dumps(image_geometry["raw_spacing"]),
        "raw_spacing_unit": image_geometry["raw_spacing_unit"],
        "spacing_scale_factor": image_geometry["spacing_scale_factor"],
        "image_sha256": image_hash, "label_sha256": label_hash,
        "geometry_check": geometry_check, "normalization": json.dumps(normalization, sort_keys=True),
    }
    def geometry_record(geometry: dict[str, Any]) -> dict[str, Any]:
        return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in geometry.items()}
    provenance = {
        **{field: prepared[field] for field in PREPARED_FIELDS},
        "source_image": {"path": row["image_path"], "sha256": image_hash},
        "source_label": {"path": row["label_path"], "sha256": label_hash},
        "shape_zyx": list(image.shape), "source_axes": row["axes"], "source_label_axes": row["label_axes"],
        "image_geometry": geometry_record(image_geometry), "label_geometry": geometry_record(label_geometry),
        "geometry_check": geometry_check, "labels_pre_aligned": _bool(row.get("labels_pre_aligned"), "labels_pre_aligned"),
        "prompts": row["prompts"], "label_map": row.get("label_map"), "normalization": normalization,
        "reference_label_ids": [int(value) for value in np.unique(label)],
        "input_npz_sha256": _sha256(staging / image_path, hashes),
        "label_npz_sha256": _sha256(staging / label_path, hashes),
    }
    return prepared, provenance


def convert_manifest(dataset: str, manifest_path: str | Path, output_dir: str | Path,
                     *, overwrite: bool = False) -> dict[str, Any]:
    """Convert a dataset described by explicit CSV/JSON metadata.

    Work is staged, so invalid arrays never publish a partial conversion. The
    overwrite option only replaces a complete converter-owned output and refuses
    unknown files. Counts are audit warnings rather than fixture-breaking gates.
    """
    dataset = dataset.lower()
    if dataset not in PROTOCOLS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose one of {sorted(PROTOCOLS)}")
    protocol = PROTOCOLS[dataset]
    manifest = Path(manifest_path).resolve()
    # Check the user-provided path before resolving it, so symlink outputs cannot
    # redirect an authorized overwrite to another directory.
    requested_output = Path(output_dir).absolute()
    _check_output(requested_output, overwrite)
    output = requested_output.resolve()
    rows = _validate_rows(_read_manifest(manifest, dataset), protocol, manifest, output)
    warnings = _audit(rows, protocol)
    output.parent.mkdir(parents=True, exist_ok=True)
    hashes: dict[Path, str] = {}
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-prepare-", dir=output.parent) as temporary:
        staging = Path(temporary) / "prepared"
        staging.mkdir()
        prepared_rows, case_provenance = [], []
        for row in rows:
            prepared, provenance = _convert_case(row, protocol, staging, hashes)
            prepared_rows.append(prepared)
            case_provenance.append(provenance)
        _write_csv(staging / "prepared_manifest.csv", prepared_rows, PREPARED_FIELDS)
        _write_csv(staging / "conversion_manifest.csv", prepared_rows, CONVERSION_FIELDS)
        _json_dump(staging / "suite_config.json", {
            "schema_version": 1, "dataset": dataset,
            "prepared_manifest": "prepared_manifest.csv", "val_npz_path": "inputs", "gt_npz_path": "labels",
            "axes": "ZYX", "modality": protocol.modality, "spacing_unit": protocol.spacing_unit,
            "surface_tolerance_unit": protocol.spacing_unit,
            "bootstrap_unit": protocol.bootstrap_unit, "reset_tracker_per_volume": True,
            "reference_kind": protocol.reference_kind, "protocol_notes": list(protocol.notes),
            "surface_tolerance": prepared_rows[0]["surface_tolerance"] if len({row["surface_tolerance"] for row in prepared_rows}) == 1 else None,
            "audit_warnings": warnings,
            "cases": [{field: row[field] for field in PREPARED_FIELDS} for row in prepared_rows],
        })
        saved_files = sorted([str(path.relative_to(staging)) for path in staging.rglob("*") if path.is_file()] + ["provenance.json"])
        _json_dump(staging / "provenance.json", {
            "schema_version": 1, "converter": CONVERTER,
            "dataset": dataset,
            "source_manifest_sha256": _sha256(manifest, hashes), "case_count": len(rows),
            "axes": "ZYX", "saved_files": saved_files, "audit_warnings": warnings,
            "protocol_notes": list(protocol.notes), "cases": case_provenance,
        })
        # Recheck immediately before replacing an existing output in case a file
        # was added while conversion was running.
        _check_output(output, overwrite)
        backup = Path(temporary) / "previous"
        if output.exists():
            os.replace(output, backup)
        try:
            os.replace(staging, output)
        except BaseException:
            if backup.exists():
                os.replace(backup, output)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    return {"case_count": len(rows), "output_dir": str(output), "audit_warnings": warnings}
