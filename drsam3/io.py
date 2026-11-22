"""Prediction inputs: numeric arrays plus JSON prompts (pickled challenge metadata only when trusted)."""

import json
from pathlib import Path

import numpy as np


def load_prediction_input(path, *, allow_pickle=False, prefix=True):
    """Load an input volume and its prompts.

    prefix=False returns the raw prompt text so callers can canonicalize it against
    the metadata JSON before adding the modality prefix.
    Non-finite voxels are allowed: every inference path applies nan_to_num per slice.
    """
    with np.load(path, allow_pickle=allow_pickle) as data:
        volume = data["imgs"]
        if "text_prompts_json" in data:
            prompts = json.loads(str(data["text_prompts_json"].item()))
        elif allow_pickle:
            prompts = data["text_prompts"].item()
        else:
            raise ValueError("Input needs text_prompts_json; pickled object metadata requires --allow_pickle")
        spacing = data["spacing"].copy() if "spacing" in data else np.ones(3)
    if volume.ndim != 3 or not all(volume.shape) or volume.dtype.kind not in "uif":
        raise ValueError("Image must be a nonempty real numeric 3D array")
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Spacing must contain three finite positive values")
    if not isinstance(prompts, dict) or prompts.get("instance_label", 0) not in (0, 1):
        raise ValueError("Prompts must be a mapping with instance_label 0 or 1")
    labels = []
    for key, value in prompts.items():
        if key in ("instance_label", "background"):
            continue
        if not str(key).isdigit() or not 0 < int(key) <= np.iinfo(np.int32).max:
            raise ValueError("Prompt labels must be positive int32 integers")
        choices = value if isinstance(value, list) else [value]
        if not choices or any(not isinstance(text, str) or not text.strip() for text in choices):
            raise ValueError("Each class requires nonempty text prompts")
        labels.append(int(key))
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("Input requires unique prompt labels")
    return volume, (modality_prefixed_prompts(prompts, path) if prefix else prompts), spacing


MODALITY_WORDS = {"ct": "CT", "mr": "MR", "mri": "MR", "pet": "PET",
                  "us": "ultrasound", "ultrasound": "ultrasound", "microscopy": "microscopy"}


def infer_modality(path):
    """Modality word of a prepared case: file-name prefix (``CT_case.npz``), else the nearest folder name."""
    path = Path(path)
    modality = MODALITY_WORDS.get(path.stem.split("_", 1)[0].lower())
    if modality is None:
        for part in reversed(path.parent.parts):
            if part.lower() in MODALITY_WORDS:
                return MODALITY_WORDS[part.lower()]
    return modality


def modality_prefixed_prompts(prompts, path):
    """Use the same modality prefix for detector and tracker text-only inference."""
    modality = infer_modality(path)
    if modality is None:
        return prompts

    def prefix(text):
        return text if text.lower().startswith(modality.lower() + " ") else f"{modality} {text}"

    return {key: value if key in ("instance_label", "background") else
            [prefix(text) for text in value] if isinstance(value, list) else prefix(value)
            for key, value in prompts.items()}


def prediction_dtype(segmentation):
    maximum = int(np.max(segmentation, initial=0))
    if np.min(segmentation, initial=0) < 0 or maximum > np.iinfo(np.int32).max:
        raise ValueError("Prediction label outside nonnegative int32 range")
    return np.uint8 if maximum <= 255 else np.uint16 if maximum <= 65535 else np.int32


def reassemble(manifest_path, mode="confidence"):
    """Re-assemble a label map from saved per-class masks and confidence maps.

    Slabs without any detection are not saved; slices a class does not cover are
    treated as having no prediction for that class.
    """
    from .assembly import SCORE_POLICIES, SemanticAssembler, file_sha256, load_scored_mask

    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema_version"] != 1 or manifest["score_policy"] not in SCORE_POLICIES:
        raise ValueError("Unsupported score manifest schema or policy")
    shape = tuple(manifest["shape"])
    if len(shape) != 3 or any(not isinstance(v, int) or v <= 0 for v in shape):
        raise ValueError("Manifest shape must contain three positive dimensions")
    assembly = SemanticAssembler(shape, mode)
    labels = manifest.get("labels")
    if not isinstance(labels, list) or not labels or any(not isinstance(v, int) or v <= 0 for v in labels) or len(set(labels)) != len(labels):
        raise ValueError("Manifest requires unique expected positive labels")
    coverage = {label: np.zeros(shape[0], dtype=bool) for label in labels}
    for record in manifest["records"]:
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Score artifact path must stay inside the manifest directory")
        path = manifest_path.parent / relative
        if record.get("sha256") != file_sha256(path):
            raise ValueError("Score artifact SHA256 mismatch")
        label, mask, scores = load_scored_mask(path, expected_policy=manifest["score_policy"])
        if label != record["label_id"]:
            raise ValueError("Artifact label disagrees with manifest")
        start = record["z_start"]
        if label not in coverage or not isinstance(start, int) or start < 0 or start + mask.shape[0] > shape[0]:
            raise ValueError("Unexpected label or slab position")
        covered = coverage[label][start:start + mask.shape[0]]
        if covered.any():
            raise ValueError("Overlapping class slabs in score manifest")
        covered[:] = True
        assembly.add(label, mask, scores, z_start=record["z_start"])
    return assembly.segmentation
