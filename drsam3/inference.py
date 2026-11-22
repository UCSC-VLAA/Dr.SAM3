"""Text-only Dr.SAM3-D/T inference adapters used by the external-benchmark suite.

This module imports no model framework until an inference backend is built.
Reference labels and masks are never accepted by its interface.
"""

import os
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import generate_binary_structure, label

from .assembly import SCORE_POLICY, SemanticAssembler, as_numpy, publish_score_manifest, reserve_score_directory, save_scored_mask
from .io import infer_modality, load_prediction_input, prediction_dtype
from .voting import DEFAULT_CAP, AxialClaims, segment_views, vote, voting_applies


def _build_backend(backend, detector_checkpoint, tracker_checkpoint, img_size, threshold, batch_size,
                   base_checkpoint=None):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("SAM3 inference requires a CUDA GPU; CPU utilities remain available")
    if backend == "detector":
        from scripts.cvpr_3d_eval.predict_submission import DetectorOnly3DPipeline

        return DetectorOnly3DPipeline(detector_checkpoint, img_size, threshold, batch_size, True)
    from scripts.cvpr_3d_eval.pipeline import CVPR3DImagePipeline

    if threshold != 0.5:
        raise ValueError("The tracker uses a fixed detection threshold of 0.5")
    base_checkpoint = base_checkpoint or os.environ.get("SAM3_CHECKPOINT_PATH")
    if not base_checkpoint or not Path(base_checkpoint).is_file():
        raise ValueError("The tracker backend needs the base SAM3 checkpoint (base_checkpoint or SAM3_CHECKPOINT_PATH)")
    # Base SAM3 weights first, then the fine-tuned detector and tracker.
    return CVPR3DImagePipeline(checkpoint_path=base_checkpoint, detector_checkpoint_path=detector_checkpoint,
        tracker_checkpoint_path=tracker_checkpoint, load_from_hf=False, img_size=img_size)


def _tracker_prediction(pipeline, volume, prompts, assembly_mode, score_dir=None, case_id="case",
                        spacing_zyx=None, voting=False, voting_cap=DEFAULT_CAP):
    """voting: cross-view label voting for semantic volumes (needs spacing_zyx); see drsam3.voting."""
    instance = int(prompts.get("instance_label", 0)) == 1
    assembly = None if instance else SemanticAssembler(volume.shape, assembly_mode)
    claims = AxialClaims(volume.shape) if voting and not instance else None
    view_prompts = []
    instances = np.zeros(volume.shape, dtype=np.int32) if instance else None
    score_case = reserve_score_directory(score_dir, case_id) if score_dir is not None and not instance else None
    offset, records = 0, []
    for key in sorted((k for k in prompts if k not in ("background", "instance_label")), key=int):
        text = prompts[key][0] if isinstance(prompts[key], list) else prompts[key]
        output = pipeline.process_3d(volume, text)
        masks = as_numpy(output["masks"])
        if masks.shape != volume.shape:
            raise ValueError("Tracker mask shape differs from input")
        if instance:
            if masks.max(initial=0) <= 1:
                component, _ = label(masks > 0, generate_binary_structure(3, 1))
            else:
                ids = np.unique(masks[masks > 0])
                component = np.zeros(masks.shape, dtype=np.int32)
                component[masks > 0] = np.searchsorted(ids, masks[masks > 0]) + 1
            positive = component > 0
            instances[positive] = component[positive] + offset
            offset = int(instances.max(initial=0))
        else:
            scores = output.get("scores")
            assembly.add(int(key), masks > 0, scores)
            if claims is not None:
                claims.add(int(key), masks > 0, scores)
                view_prompts.append((int(key), text))
            if score_dir is not None:
                path = score_case / f"label_{key}.npz"
                digest = save_scored_mask(path, masks > 0, scores, int(key))
                records.append({"label_id": int(key), "z_start": 0, "path": path.name, "sha256": digest})
    if score_dir is not None and not instance:
        manifest = {"schema_version": 1, "case_id": case_id, "shape": list(volume.shape),
                    "score_policy": SCORE_POLICY, "assembly_mode": assembly_mode, "records": records,
                    "labels": sorted(int(key) for key in prompts if key not in ("background", "instance_label"))}
        publish_score_manifest(score_case, manifest)
    if instance:
        return instances
    if claims is not None and claims.multi_claimed():  # otherwise voting cannot change the label map
        views = segment_views(pipeline, volume, spacing_zyx, view_prompts, cap=voting_cap)
        return vote(claims, views["coronal"], views["sagittal"])[0]
    return assembly.segmentation


def _label_detector_instances(input_path, output_path):
    """The detector writes a binary foreground for instance cases; give each 3D component its own ID."""
    with np.load(input_path, allow_pickle=False) as data:
        prompts = json.loads(str(data["text_prompts_json"].item()))
    if int(prompts.get("instance_label", 0)) != 1:
        return
    with np.load(output_path) as data:
        segs = data["segs"]
    if segs.max(initial=0) > 1:
        return
    components, _ = label(segs > 0, generate_binary_structure(3, 1))
    np.savez_compressed(output_path, segs=components.astype(prediction_dtype(components)))


def predict_directory(backend, input_dir, output_dir, detector_checkpoint=None, tracker_checkpoint=None,
                      img_size=504, threshold=0.5, batch_size=8, assembly_mode="confidence", score_dir=None,
                      base_checkpoint=None, voting=None, voting_cap=DEFAULT_CAP, modality_prefix=True,
                      spacing_order="zyx"):
    """base_checkpoint: base SAM3 weights for the tracker backend (default: $SAM3_CHECKPOINT_PATH).

    voting: cross-view label voting of Dr.SAM3-T on semantic CT, MR and PET cases; None = on for the
    tracker (the paper's Dr.SAM3-T), off for the detector, which does not use it.
    modality_prefix: prepend the modality word (``CT liver``); False passes the prompts unchanged.
    spacing_order: order of the NPZ ``spacing`` values; the converters in scripts/data_prep and
    scripts/predict.py write ``zyx``, MedSegFM/challenge NPZs store ``xyz``.
    """
    base_checkpoint = base_checkpoint or os.environ.get("SAM3_CHECKPOINT_PATH")
    if backend not in ("detector", "tracker"):
        raise ValueError("Backend must be detector or tracker")
    voting = backend == "tracker" if voting is None else voting
    if not isinstance(voting, bool) or (voting and backend != "tracker"):
        raise ValueError("Cross-view label voting is a tracker option (voting: true, false or null)")
    if voting and assembly_mode != "confidence":
        raise ValueError("Cross-view label voting builds on confidence assembly")
    if spacing_order not in ("zyx", "xyz") or not isinstance(voting_cap, int) or voting_cap <= 0:
        raise ValueError("Invalid spacing_order or voting_cap")
    if not isinstance(modality_prefix, bool):
        raise ValueError("modality_prefix must be true or false")
    if assembly_mode not in ("confidence", "overwrite") or img_size <= 0 or batch_size <= 0 or not 0 <= threshold <= 1:
        raise ValueError("Invalid inference settings")
    for role, checkpoint in (("detector", detector_checkpoint), ("tracker", tracker_checkpoint)):
        if (role == "detector" or backend == "tracker") and (not checkpoint or not Path(checkpoint).is_file()):
            raise ValueError(f"A local {role} checkpoint is required")
    if backend == "tracker" and (not base_checkpoint or not Path(base_checkpoint).is_file()):
        raise ValueError("The tracker backend needs the base SAM3 checkpoint (base_checkpoint or SAM3_CHECKPOINT_PATH)")
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    inputs = sorted(input_dir.rglob("*.npz"))
    names = [path.name.casefold() for path in inputs]
    if not inputs or len(names) != len(set(names)):
        raise ValueError("Input directory must contain uniquely named NPZ cases")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Prediction output directory must be empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = _build_backend(backend, str(detector_checkpoint), str(tracker_checkpoint) if tracker_checkpoint else None,
                              img_size, threshold, batch_size, base_checkpoint)
    for path in inputs:
        if backend == "detector":
            from scripts.cvpr_3d_eval.predict_submission import predict_case

            predict_case(pipeline, path, output_dir / path.name, {}, {}, {}, assembly_mode, score_dir,
                         modality_prefix=modality_prefix)
            _label_detector_instances(path, output_dir / path.name)
        else:
            volume, prompts, spacing = load_prediction_input(path, prefix=modality_prefix)
            spacing_zyx = spacing[::-1] if spacing_order == "xyz" else spacing
            use_voting = voting and voting_applies(infer_modality(path))
            segmentation = _tracker_prediction(pipeline, volume, prompts, assembly_mode, score_dir, path.stem,
                                               spacing_zyx, use_voting, voting_cap)
            np.savez_compressed(output_dir / path.name, segs=segmentation.astype(prediction_dtype(segmentation)))
    return len(inputs)
