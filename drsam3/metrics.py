"""CPU-only metrics for the external benchmarks.

Semantic NSD uses the bundled challenge SurfaceDice implementation (surfel-area
weighting). Instance matching follows the official CVPR-BiomedSegFM evaluator
(Hungarian matching at IoU >= 0.5) with int32 labels, so IDs above 255 are kept.
Array axes, including spacing, are always Z, Y, X.
"""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from . import surface_dice


def validate_label_volume(array: np.ndarray, name: str = "labels") -> np.ndarray:
    """Validate a numeric 3D nonnegative integer label map without narrowing IDs."""
    array = np.asarray(array)
    if array.ndim != 3 or 0 in array.shape:
        raise ValueError(f"{name} must be a nonempty 3D ZYX array; got {array.shape}")
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain numeric integer labels, not {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite labels")
    if np.any(array < 0) or (array.dtype.kind == "f" and np.any(array != np.floor(array))):
        raise ValueError(f"{name} must contain nonnegative integer labels")
    return array


def load_numeric_volume(path: str | Path, keys: Sequence[str]) -> np.ndarray:
    """Load only numeric .npy/.npz data; object arrays are never unpickled.

    A .npz must contain exactly one of the requested keys. This rejects ambiguous
    annotations instead of guessing which label representation to score.
    """
    path = Path(path)
    try:
        if path.suffix.lower() == ".npy":
            array = np.load(path, allow_pickle=False)
        elif path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                matches = [key for key in keys if key in archive.files]
                if len(matches) != 1:
                    raise ValueError(f"{path.name} must contain exactly one of {list(keys)}")
                array = archive[matches[0]]
        else:
            raise ValueError(f"Expected prepared numeric .npy or .npz, got {path.name}")
    except (EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"Invalid numeric archive {path.name}: {error}") from error
    if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
        raise ValueError(f"{path.name} must contain finite numeric data")
    return array


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Read CSV or JSON cases; JSON may include an explicit defaults mapping."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    elif path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        defaults: dict[str, Any] = {}
        if isinstance(payload, dict):
            defaults = payload.get("defaults", {})
            rows = payload.get("cases")
            if not isinstance(defaults, dict):
                raise ValueError("Manifest defaults must be a mapping")
        else:
            rows = payload
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError("JSON manifest must be a case list or {'cases': [...]} object")
        rows = [{**defaults, **row} for row in rows]
    else:
        raise ValueError("Manifest must be CSV or JSON")
    if not rows:
        raise ValueError("Manifest contains no cases")
    seen: set[str] = set()
    for row in rows:
        value = row.get("case_id", "")
        case_id = str(value).strip() if value is not None else ""
        if not case_id or case_id in {".", ".."} or "/" in case_id or "\\" in case_id:
            raise ValueError(f"Invalid case_id {case_id!r}; use a unique filename stem")
        if case_id in seen:
            raise ValueError(f"Duplicate case_id {case_id!r}")
        seen.add(case_id)
        row["case_id"] = case_id
    return rows


def _unit(value: Any) -> str:
    aliases = {"mm": "mm", "um": "um", "µm": "um", "μm": "um"}
    try:
        return aliases[str(value).strip().lower()]
    except KeyError as error:
        raise ValueError("Physical units must be explicitly 'mm' or 'um'") from error


def physical_protocol(
    row: dict[str, Any], tolerance: float | None = None, tolerance_unit: str | None = None,
) -> tuple[tuple[float, float, float], float, str]:
    """Require a positive ZYX spacing and a tolerance in the same explicit unit."""
    spacing = row.get("spacing")
    if isinstance(spacing, str):
        spacing = json.loads(spacing)
    if spacing is None:
        spacing = [row.get(f"spacing_{axis}") for axis in "zyx"]
    try:
        spacing = tuple(float(value) for value in spacing)
    except (TypeError, ValueError) as error:
        raise ValueError("Manifest requires numeric spacing_z, spacing_y, spacing_x") from error
    if len(spacing) != 3 or not np.isfinite(spacing).all() or min(spacing) <= 0:
        raise ValueError("Spacing must contain three positive finite ZYX values")
    spacing_unit = _unit(row.get("spacing_unit"))
    value = row.get("surface_tolerance") if tolerance is None else tolerance
    unit = (row.get("surface_tolerance_unit", row.get("tolerance_unit"))
            if tolerance_unit is None else tolerance_unit)
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("An explicit numeric surface_tolerance is required") from error
    if not np.isfinite(value) or value < 0:
        raise ValueError("Surface tolerance must be finite and nonnegative")
    if _unit(unit) != spacing_unit:
        raise ValueError("Surface tolerance and spacing units must match")
    return spacing, value, spacing_unit


def semantic_metrics(
    ground_truth: np.ndarray, prediction: np.ndarray, spacing: Sequence[float], tolerance: float,
) -> dict[str, Any]:
    """Macro DSC/area-weighted NSD over foreground classes present in GT.

    Empty predictions score zero for present classes. An empty reference has no
    class macro and returns NaN, which callers must report explicitly.
    """
    gt = validate_label_volume(ground_truth, "ground truth")
    pred = validate_label_volume(prediction, "prediction")
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: reference {gt.shape}, prediction {pred.shape}")
    spacing = tuple(float(value) for value in spacing)
    if len(spacing) != 3 or not np.isfinite(spacing).all() or min(spacing) <= 0:
        raise ValueError("Spacing must contain three positive finite ZYX values")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Surface tolerance must be finite and nonnegative")
    classes = np.unique(gt[gt > 0])
    if not classes.size:
        return {"dice": float("nan"), "nsd": float("nan"), "n_classes": 0,
                "per_class": []}
    per_class = []
    for label in classes:
        gt_mask, pred_mask = gt == label, pred == label
        dice = float(surface_dice.compute_dice_coefficient(gt_mask, pred_mask))
        distances = surface_dice.compute_surface_distances(gt_mask, pred_mask, spacing_mm=spacing)
        nsd = float(surface_dice.compute_surface_dice_at_tolerance(distances, tolerance))
        per_class.append({"class_id": int(label), "dice": dice, "nsd": nsd})
    return {"dice": float(np.mean([item["dice"] for item in per_class])),
            "nsd": float(np.mean([item["nsd"] for item in per_class])),
            "n_classes": len(per_class), "per_class": per_class}


def _instance_map(labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Split only {0, 1}/bool foreground; preserve all explicit instance IDs.

    A single positive ID such as 300 remains one instance even if its support
    has disconnected regions. Distinct labeled objects must not be inferred
    from the geometry of an explicitly labeled instance map.
    """
    positive = np.unique(labels[labels > 0])
    if not positive.size or (positive.size == 1 and positive[0] == 1):
        components, count = ndimage.label(labels > 0, ndimage.generate_binary_structure(3, 1))
        return components.astype(np.int64, copy=False), int(count)
    # Searchsorted remaps sparse/large IDs without a uint8 cast or max-ID-sized LUT.
    values = np.unique(labels)
    if values[0] != 0:
        values = np.concatenate((np.zeros(1, dtype=values.dtype), values))
    relabeled = np.searchsorted(values, labels).astype(np.int64, copy=False)
    return relabeled, int(positive.size)


def instance_metrics(ground_truth: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    """Hungarian F1@IoU>=0.5 and mean Dice of true-positive instance pairs.

    Only maps containing values from {0, 1} are split with 3D 6-connectivity.
    Nonbinary maps retain positive instance identity, including a single ID.
    Empty-reference or empty-prediction F1/DSC-TP are zero,
    as in the official evaluator; counts expose these cases.
    """
    gt = validate_label_volume(ground_truth, "ground truth")
    pred = validate_label_volume(prediction, "prediction")
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: reference {gt.shape}, prediction {pred.shape}")
    gt_map, n_gt = _instance_map(gt)
    pred_map, n_pred = _instance_map(pred)
    matched: list[tuple[int, int]] = []
    matched_dice: list[float] = []
    if n_gt and n_pred:
        overlap = np.bincount(
            (gt_map.ravel() * (n_pred + 1) + pred_map.ravel()),
            minlength=(n_gt + 1) * (n_pred + 1),
        ).reshape(n_gt + 1, n_pred + 1)
        gt_sizes = overlap.sum(axis=1)[1:]
        pred_sizes = overlap.sum(axis=0)[1:]
        intersection = overlap[1:, 1:]
        union = gt_sizes[:, None] + pred_sizes[None, :] - intersection
        iou = intersection / union
        # Lexicographically maximize valid matches, then IoU, as in the archive.
        costs = -(iou >= 0.5).astype(float) - iou / (2 * min(n_gt, n_pred))
        gt_indices, pred_indices = linear_sum_assignment(costs)
        for g, p in zip(gt_indices, pred_indices):
            if iou[g, p] >= 0.5:
                matched.append((int(g + 1), int(p + 1)))
                matched_dice.append(float(2 * intersection[g, p] / (gt_sizes[g] + pred_sizes[p])))
    tp = len(matched)
    return {"instance_f1": float(2 * tp / (n_gt + n_pred)) if n_gt + n_pred else 0.0,
            "dsc_tp": float(np.mean(matched_dice)) if matched_dice else 0.0,
            "n_instances": n_gt, "n_pred_instances": n_pred,
            "tp": tp, "fp": n_pred - tp, "fn": n_gt - tp}


def foreground_metrics(
    ground_truth: np.ndarray, prediction: np.ndarray, spacing: Sequence[float], tolerance: float,
) -> dict[str, Any]:
    """Pooled foreground DSC/area-weighted NSD for an instance-label volume.

    Instance identities are discarded only for these two overlap metrics:
    foreground is ``labels > 0``, not a macro over instance IDs. Matching F1 and
    DSC-TP are computed separately by :func:`instance_metrics`. Both-empty masks
    score 1 for foreground DSC/NSD; exactly one empty mask scores 0. Reports must
    retain empty-reference and empty-prediction flags alongside those values.
    """
    gt = validate_label_volume(ground_truth, "ground truth")
    pred = validate_label_volume(prediction, "prediction")
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: reference {gt.shape}, prediction {pred.shape}")
    spacing = tuple(float(value) for value in spacing)
    if len(spacing) != 3 or not np.isfinite(spacing).all() or min(spacing) <= 0:
        raise ValueError("Spacing must contain three positive finite ZYX values")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Surface tolerance must be finite and nonnegative")
    gt_foreground, pred_foreground = gt > 0, pred > 0
    has_gt, has_pred = bool(gt_foreground.any()), bool(pred_foreground.any())
    if not has_gt or not has_pred:
        value = 1.0 if not has_gt and not has_pred else 0.0
        return {"dice": value, "nsd": value, "n_classes": int(has_gt)}
    values = semantic_metrics(gt_foreground, pred_foreground, spacing, tolerance)
    return {key: values[key] for key in ("dice", "nsd", "n_classes")}
