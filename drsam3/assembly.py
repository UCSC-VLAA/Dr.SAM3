"""Confidence-based semantic assembly, independent of SAM3 and CUDA.

Every class is predicted separately; overlapping voxels go to the class with the
highest voxel confidence (exact ties select the smaller positive label ID).

Detector policy ``object-score-x-mask-prob-v1``: a voxel's class confidence is
the maximum, over the accepted objects whose mask covers it, of object score x
pixel mask probability.

Tracker policy ``object-confidence-v1``: the maximum object (seed detection)
score of the tracked objects covering the voxel; the tracker exposes no pixel
probabilities.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

DETECTOR_SCORE_POLICY = "object-score-x-mask-prob-v1"
TRACKER_SCORE_POLICY = "object-confidence-v1"
SCORE_POLICY = TRACKER_SCORE_POLICY  # policy of the tracker outputs
SCORE_POLICIES = (DETECTOR_SCORE_POLICY, TRACKER_SCORE_POLICY)
ASSEMBLY_MODES = ("confidence", "overwrite")


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def object_score_map(masks, scores, shape):
    """Reduce N binary masks and N object probabilities to a union and score map."""
    masks = as_numpy(masks)
    if masks.ndim == len(shape) + 2 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.shape != (len(masks), *shape):
        raise ValueError(f"Object mask shape {masks.shape} does not match (N, {shape})")
    if masks.dtype != np.bool_:
        raise ValueError("Object masks must be binary boolean arrays")
    scores = as_numpy(scores).reshape(-1)
    if scores.shape != (len(masks),):
        raise ValueError("One object confidence is required per mask")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Object confidences must be finite probabilities in [0, 1]")
    union = np.zeros(shape, dtype=bool)
    confidence = np.zeros(shape, dtype=np.float32)
    for mask, score in zip(masks, scores):
        union |= mask
        np.maximum(confidence, np.float32(score), out=confidence, where=mask)
    return union, confidence


def object_prob_score_map(probs, scores, shape, threshold=0.5):
    """Union of N objects (pixel probability > threshold) and the per-voxel maximum of
    object score x pixel probability over the objects covering it (detector policy)."""
    probs = as_numpy(probs).astype(np.float32, copy=False)
    if probs.ndim == len(shape) + 2 and probs.shape[1] == 1:
        probs = probs[:, 0]
    if probs.shape != (len(probs), *shape):
        raise ValueError(f"Object probability shape {probs.shape} does not match (N, {shape})")
    scores = as_numpy(scores).astype(np.float32, copy=False).reshape(-1)
    if scores.shape != (len(probs),):
        raise ValueError("One object confidence is required per mask")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Object confidences must be finite probabilities in [0, 1]")
    union = np.zeros(shape, dtype=bool)
    confidence = np.zeros(shape, dtype=np.float32)
    for prob, score in zip(probs, scores):
        mask = prob > threshold
        union |= mask
        np.maximum(confidence, score * prob, out=confidence, where=mask)
    return union, confidence


def resize_scored_mask(mask, scores, shape):
    """Resize binary support and its scores using the same nearest-neighbor map."""
    if tuple(mask.shape) == tuple(shape):
        return mask, scores
    from PIL import Image

    h, w = shape
    mask = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST), dtype=bool)
    scores = np.asarray(Image.fromarray(scores.astype(np.float32)).resize((w, h), Image.Resampling.NEAREST))
    return mask, scores


def tracker_chunk_scores(first_chunk, second_chunk, shape):
    """Restore midpoint-outward chunks using actual frame IDs, not list positions.

    The reversed first chunk covers slices midpoint..0 and the second midpoint..Z-1.
    The shared middle slice keeps the union of both chunks' foreground, with the
    maximum confidence of the supporting objects.
    ``out_probs`` is the seed detection score, not per-frame tracker objectness.
    """
    depth, height, width = shape
    midpoint = depth // 2
    masks = np.zeros(shape, dtype=bool)
    scores = np.zeros(shape, dtype=np.float32)
    for outputs, direction in ((first_chunk, -1), (second_chunk, 1)):
        for frame_index, output in outputs.items():
            z = midpoint + direction * int(frame_index)
            if not 0 <= z < depth:
                raise ValueError(f"Chunk frame {frame_index} maps outside depth {depth}")
            raw_masks = as_numpy(output["out_binary_masks"])
            mask, score = object_score_map(raw_masks, output["out_probs"], raw_masks.shape[-2:])
            mask, score = resize_scored_mask(mask, score, (height, width))
            masks[z] |= mask
            np.maximum(scores[z], score, out=scores[z], where=mask)
    return masks, scores


class SemanticAssembler:
    """Streaming class assembly using two volumes instead of a class-volume stack."""

    def __init__(self, shape, mode="confidence"):
        if mode not in ASSEMBLY_MODES:
            raise ValueError(f"Unknown assembly mode: {mode}")
        self.mode = mode
        self.segmentation = np.zeros(shape, dtype=np.int32)
        self._best = np.full(shape, -np.inf, dtype=np.float32)

    def add(self, label_id, mask, scores=None, *, z_start=None):
        if isinstance(label_id, (bool, np.bool_)) or int(label_id) != label_id or not 0 < int(label_id) <= np.iinfo(np.int32).max:
            raise ValueError("Class label must be a positive int32 integer")
        label_id = int(label_id)
        mask = as_numpy(mask)
        segmentation, best = self.segmentation, self._best
        if z_start is not None:
            if mask.ndim != 3 or int(z_start) != z_start or not 0 <= z_start < segmentation.shape[0] or z_start + mask.shape[0] > segmentation.shape[0]:
                raise ValueError("Invalid slab position")
            segmentation = segmentation[z_start:z_start + mask.shape[0]]
            best = best[z_start:z_start + mask.shape[0]]
        if mask.shape != segmentation.shape or mask.dtype != np.bool_:
            raise ValueError("Class mask must be boolean with the volume shape")
        if self.mode == "overwrite":
            # Equivalent to painting every class in ascending label-ID order.
            update = mask & (label_id >= segmentation)
            segmentation[update] = label_id
            return
        if scores is None:
            raise ValueError("Confidence assembly requires scores; use overwrite for masks without scores")
        scores = as_numpy(scores).astype(np.float32, copy=False)
        if scores.shape not in ((), mask.shape):
            raise ValueError("Class scores must be scalar or match the mask shape")
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError("Class scores must be finite probabilities in [0, 1]")
        update = mask & ((scores > best) | ((scores == best) & ((segmentation == 0) | (label_id < segmentation))))
        segmentation[update] = label_id
        np.copyto(best, scores, where=update)

    @property
    def scores(self):
        if self.mode != "confidence":
            raise ValueError("Overwrite assembly has no winning confidence map")
        return np.where(self.segmentation > 0, self._best, 0).astype(np.float32)


def _validate_scored_mask(mask, scores, label_id):
    """Same checks SemanticAssembler.add applies, without allocating volume buffers."""
    if isinstance(label_id, (bool, np.bool_)) or int(label_id) != label_id or not 0 < int(label_id) <= np.iinfo(np.int32).max:
        raise ValueError("Class label must be a positive int32 integer")
    if mask.ndim != 3 or mask.dtype != np.bool_:
        raise ValueError("Class mask must be a boolean 3D array")
    if scores.shape not in ((), mask.shape):
        raise ValueError("Class scores must be scalar or match the mask shape")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Class scores must be finite probabilities in [0, 1]")


def save_scored_mask(path, mask, scores, label_id, policy=SCORE_POLICY):
    """Store numeric arrays and Unicode metadata; loading needs no pickle."""
    mask, scores = as_numpy(mask), as_numpy(scores)
    _validate_scored_mask(mask, scores, label_id)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, mask_bits=np.packbits(mask.reshape(-1)), shape=np.asarray(mask.shape),
                        scores=np.where(mask, scores, 0).astype(np.float32), label_id=np.int32(label_id),
                        score_policy=np.asarray(policy), schema_version=np.int32(1))
    return file_sha256(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reserve_score_directory(root, case_id):
    if not case_id or Path(case_id).name != case_id or case_id in (".", ".."):
        raise ValueError("Score case ID must be a filename stem")
    directory = Path(root) / case_id
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def publish_score_manifest(directory, manifest):
    path = Path(directory) / "manifest.json"
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def load_scored_mask(path, expected_policy=None):
    with np.load(path, allow_pickle=False) as data:
        shape = tuple(int(v) for v in data["shape"])
        if len(shape) != 3 or any(v <= 0 for v in shape):
            raise ValueError("Scored mask shape must contain three positive dimensions")
        count = int(np.prod(shape))
        if data["mask_bits"].dtype != np.uint8 or data["mask_bits"].size != (count + 7) // 8:
            raise ValueError("Invalid packed mask size")
        policy = str(data["score_policy"].item())
        if policy not in SCORE_POLICIES or int(data["schema_version"]) != 1:
            raise ValueError("Unsupported scored-mask policy or schema")
        if expected_policy is not None and policy != expected_policy:
            raise ValueError(f"Scored mask policy {policy!r} differs from the manifest policy {expected_policy!r}")
        mask = np.unpackbits(data["mask_bits"], count=count).reshape(shape).astype(bool)
        scores, label_id = data["scores"].copy(), int(data["label_id"])
    _validate_scored_mask(mask, scores, label_id)
    return label_id, mask, scores
