"""Dr.SAM3-D prediction in the CVPR-BiomedSegFM submission format.

Reads challenge-style input NPZ files (``imgs``, ``spacing``, ``text_prompts``),
segments every prompt slice by slice with the fine-tuned detector, assembles the
semantic classes with confidence-based assembly and writes one ``segs`` array per
case. Microscopy vessel prompts run per in-plane quadrant in FP32.
"""

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import generate_binary_structure, label as nd_label

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drsam3.assembly import (DETECTOR_SCORE_POLICY, SemanticAssembler, object_prob_score_map, resize_scored_mask,
                            publish_score_manifest, reserve_score_directory, save_scored_mask)
from drsam3.io import load_prediction_input, prediction_dtype

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


def default_json_path():
    root = os.environ.get("SAM3_CVPR_DATA_ROOT", "")
    if root:
        return str(Path(root) / "CVPR25_TextSegFMData_with_class.json")
    return "data/CVPR-BiomedSegFM_data/CVPR25_TextSegFMData_with_class.json"


def normalize_slice(slice2d):
    slice2d = np.nan_to_num(slice2d, nan=0.0, posinf=0.0, neginf=0.0)
    low = np.percentile(slice2d, 0.5)
    high = np.percentile(slice2d, 99.5)
    if high > low:
        return np.clip((slice2d - low) / (high - low) * 255, 0, 255).astype(np.uint8)
    return np.zeros_like(slice2d, dtype=np.uint8)


def should_quadrant_split(prompt):
    if os.environ.get("DISABLE_QUADRANT_SPLIT", "0") == "1":
        return False
    prompt = str(prompt).lower()
    return "microscopy" in prompt and "vessel" in prompt


def force_fp32_prompt(prompt):
    prompt = str(prompt).lower()
    return "microscopy" in prompt and "vessel" in prompt


def normalize_prompt_text(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def first_prompt(value):
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value)


def load_json_prompts(json_path):
    json_path = Path(json_path)
    if not json_path.exists():
        return {}, {}, {}
    with open(json_path, "r") as f:
        json_data = json.load(f)
    label_prompt_lookup = {}
    text_prompt_lookup = {}
    for json_key, prompt_dict in json_data.items():
        for label, value in prompt_dict.items():
            if label == "instance_label":
                continue
            values = value if isinstance(value, list) else [value]
            for text in values:
                normalized = normalize_prompt_text(text)
                label_prompt_lookup.setdefault((str(label), normalized), set()).add(json_key)
                text_prompt_lookup.setdefault(normalized, set()).add((json_key, str(label)))
    return json_data, label_prompt_lookup, text_prompt_lookup


PROMPT_OVERRIDE_RULES = (
    ("MR_QIN-PROSTATE-Prostate", {None: "Prostate"}),
)


def prompt_override_for_stem(stem):
    for prefix, prompts in PROMPT_OVERRIDE_RULES:
        if stem.startswith(prefix):
            return prompts
    return None


def override_prompts_as_dict(file_path, npz_prompts):
    prompts = prompt_override_for_stem(Path(file_path).stem)
    if prompts is None:
        return None

    label_ids = []
    instance_label = 0
    if isinstance(npz_prompts, dict):
        instance_label = int(npz_prompts.get("instance_label", 0) or 0)
        for key in npz_prompts.keys():
            if key in ("instance_label", "background"):
                continue
            try:
                label_ids.append(int(key))
            except (TypeError, ValueError):
                pass

    out = {"instance_label": instance_label}
    if None in prompts:
        if not label_ids:
            label_ids = [1]
        for label_id in label_ids:
            out[label_id] = prompts[None]
    else:
        for label_id, prompt in prompts.items():
            out[label_id] = prompt
    return out


def prompt_candidates_by_label(label, value, prompt_lookup):
    candidates = set()
    values = value if isinstance(value, list) else [value]
    for text in values:
        for json_key in prompt_lookup.get((str(label), normalize_prompt_text(text)), set()):
            candidates.add((json_key, str(label)))
    return candidates


def prompt_candidates_by_text(value, text_prompt_lookup):
    candidates = set()
    values = value if isinstance(value, list) else [value]
    for text in values:
        candidates.update(text_prompt_lookup.get(normalize_prompt_text(text), set()))
    return candidates


def select_canonical_prompts(items, json_data, candidate_fn):
    candidate_map = {}
    key_sets = []
    for label, value in items:
        candidates = candidate_fn(label, value)
        if not candidates:
            return None
        candidate_map[label] = candidates
        key_sets.append({json_key for json_key, _ in candidates})

    common_keys = set.intersection(*key_sets)
    if len(common_keys) != 1:
        return None

    json_key = next(iter(common_keys))
    out = {}
    for label, _ in items:
        json_labels = {json_label for key, json_label in candidate_map[label] if key == json_key}
        if len(json_labels) != 1:
            return None
        out[label] = first_prompt(json_data[json_key][next(iter(json_labels))])
    return out


def canonicalize_prompts(prompts, json_data, prompt_lookup, text_prompt_lookup, file_path):
    override_prompts = override_prompts_as_dict(file_path, prompts)
    if override_prompts is not None:
        return override_prompts
    if not isinstance(prompts, dict) or not json_data:
        return prompts

    items = [
        (label, value)
        for label, value in prompts.items()
        if label not in ("instance_label", "background")
    ]
    if not items:
        return prompts

    canonical = select_canonical_prompts(
        items,
        json_data,
        lambda label, value: prompt_candidates_by_label(label, value, prompt_lookup),
    )
    if canonical is None:
        canonical = select_canonical_prompts(
            items,
            json_data,
            lambda label, value: prompt_candidates_by_text(value, text_prompt_lookup),
        )

    out = {"instance_label": prompts.get("instance_label", 0)}
    if canonical is None:
        for label, value in items:
            candidates = prompt_candidates_by_label(label, value, prompt_lookup)
            if len(candidates) != 1:
                candidates = prompt_candidates_by_text(value, text_prompt_lookup)
            if len(candidates) == 1:
                json_key, json_label = next(iter(candidates))
                out[label] = first_prompt(json_data[json_key][json_label])
            else:
                out[label] = first_prompt(value)
        return out

    for label, _ in items:
        out[label] = canonical[label]
    return out


MODALITY_PROMPT_PREFIX = {
    "ct": "CT",
    "mr": "MR",
    "mri": "MR",
    "pet": "PET",
    "ultrasound": "ultrasound",
    "us3d": "ultrasound",
    "microscopy": "microscopy",
}


def infer_modality(file_path):
    text = str(file_path).lower()
    if "microscopy" in text:
        return "Microscopy"
    for part in Path(file_path).parts:
        if part in ["CT", "MR", "Microscopy", "PET", "Ultrasound"]:
            return part
    prefix = Path(file_path).stem.split("_", 1)[0].lower()
    if prefix == "us":
        return "Ultrasound"
    if prefix == "ct":
        return "CT"
    if prefix == "mr":
        return "MR"
    if prefix == "pet":
        return "PET"
    if prefix == "ultrasound":
        return "Ultrasound"
    return None


def apply_modality_prompt_prefix(text, modality):
    key = modality.lower()
    if key not in MODALITY_PROMPT_PREFIX:
        raise ValueError(f"Unknown modality for prompt prefix: {modality!r}")
    prefix = MODALITY_PROMPT_PREFIX[key]
    if str(text).lower().startswith(prefix.lower() + " "):
        return str(text)
    return f"{prefix} {text}"


def apply_modality_prefix(prompts, file_path):
    modality = infer_modality(file_path)
    if modality is None:
        return prompts
    mod_key = "ultrasound" if modality == "Ultrasound" else modality.lower()
    out = {}
    for key, value in prompts.items():
        if key == "instance_label":
            out[key] = value
        elif isinstance(value, list):
            out[key] = [apply_modality_prompt_prefix(str(text), mod_key) for text in value]
        else:
            out[key] = apply_modality_prompt_prefix(str(value), mod_key)
    return out


def connected_components_6(mask):
    labels, n = nd_label(mask.astype(bool), structure=generate_binary_structure(3, 1))
    return labels.astype(np.int32, copy=False), int(n)


def is_oom_error(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or (
        isinstance(error, RuntimeError) and "out of memory" in str(error).lower())


def stitch_quadrants(quads, shape):
    full = np.zeros(shape, dtype=np.int32)
    offset = 0
    for mask, y0, x0 in quads:
        labels, n = connected_components_6(np.asarray(mask) > 0)
        if n <= 0:
            continue
        labels[labels > 0] += offset
        z, h, w = labels.shape
        region = full[:, y0:y0 + h, x0:x0 + w]
        region[labels > 0] = labels[labels > 0]
        offset = int(full.max())
    return full


class DetectorOnly3DPipeline:
    def __init__(self, checkpoint, img_size, threshold, batch_size, amp):
        if batch_size < 1 or img_size < 1 or not 0 <= threshold <= 1:
            raise ValueError("Invalid batch size, image size, or confidence threshold")
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        print("Loading detector checkpoint:", checkpoint, flush=True)
        model = build_sam3_image_model(
            checkpoint_path=checkpoint,
            load_from_HF=False,
            img_size=img_size,
        )
        self.processor = Sam3Processor(model, resolution=img_size, confidence_threshold=threshold)
        self.quadrant_depth = 0
        self.text_cache = {}
        self.batch_size = batch_size
        self.amp = amp
        print("Detector loaded", flush=True)

    def text_outputs(self, prompt, amp):
        prompt = str(prompt)
        key = (prompt, bool(amp))
        if key not in self.text_cache:
            with torch.autocast("cuda", enabled=amp):
                self.text_cache[key] = self.processor.model.backbone.forward_text([prompt], device=self.processor.device)
        return self.text_cache[key]

    def set_cached_text_prompt(self, state, prompt, amp):
        state["backbone_out"].update(self.text_outputs(prompt, amp))
        if "geometric_prompt" not in state:
            state["geometric_prompt"] = self.processor.model._get_dummy_prompt()
        return self.processor._forward_grounding(state)

    def output_prediction(self, output, h, w):
        masks = output.get("masks")
        if masks is None or len(masks) == 0:
            return np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=np.float32)
        # masks == masks_logits > 0.5; the confidence is object score x pixel probability
        mask, scores = object_prob_score_map(output["masks_logits"], output["scores"], tuple(masks.shape[-2:]))
        return resize_scored_mask(mask, scores, (h, w))

    def batch_predictions(self, state, prompt, batch_size, h, w, amp):
        from sam3.model.data_misc import FindStage, interpolate

        device = self.processor.device
        state["backbone_out"].update(self.text_outputs(prompt, amp))
        find_stage = FindStage(
            img_ids=torch.arange(batch_size, device=device, dtype=torch.long),
            text_ids=torch.zeros(batch_size, device=device, dtype=torch.long),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )
        outputs = self.processor.model.forward_grounding(
            backbone_out=state["backbone_out"],
            find_input=find_stage,
            geometric_prompt=self.processor.model._get_dummy_prompt(num_prompts=batch_size),
            find_target=None,
        )
        probs = (
            outputs["pred_logits"].sigmoid()
            * outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
        ).squeeze(-1)
        masks = []
        for i in range(batch_size):
            keep = probs[i] > self.processor.confidence_threshold
            if not bool(keep.any()):
                masks.append((np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=np.float32)))
                continue
            out = interpolate(
                outputs["pred_masks"][i, keep].unsqueeze(1),
                (h, w),
                mode="bilinear",
                align_corners=False,
            ).sigmoid()
            masks.append(object_prob_score_map(out, probs[i, keep], (h, w)))
        return masks

    def process_slice(self, slice2d, prompt, amp, return_scores=False):
        h, w = slice2d.shape[:2]
        image = Image.fromarray(slice2d.astype(np.uint8)).convert("RGB")
        with torch.autocast("cuda", enabled=amp):
            state = self.processor.set_image(image)
            output = self.set_cached_text_prompt(state, prompt, amp)
        prediction = self.output_prediction(output, h, w)
        return prediction if return_scores else prediction[0]

    def process_volume(self, volume, prompt, amp=False, return_scores=False):
        shape = tuple(volume.shape)
        if should_quadrant_split(prompt) and self.quadrant_depth < 1 and min(shape[1], shape[2]) >= 128:
            z, h, w = shape
            hh, ww = h // 2, w // 2
            spans = [(0, hh, 0, ww), (0, hh, ww, w), (hh, h, 0, ww), (hh, h, ww, w)]
            quads = []
            full_scores = np.zeros(shape, dtype=np.float32)
            self.quadrant_depth += 1
            try:
                for y0, y1, x0, x1 in spans:
                    mask, score = self.process_volume(volume[:, y0:y1, x0:x1], prompt, amp=amp, return_scores=True)
                    quads.append((mask, y0, x0))
                    full_scores[:, y0:y1, x0:x1] = score
            finally:
                self.quadrant_depth -= 1
            mask = stitch_quadrants(quads, shape)
            return (mask, full_scores) if return_scores else mask

        pred = np.zeros(shape, dtype=np.uint8)
        scores = np.zeros(shape, dtype=np.float32)
        with torch.inference_mode():
            for z in range(shape[0]):
                mask, score = self.process_slice(normalize_slice(volume[z]), prompt, amp, return_scores=True)
                pred[z], scores[z] = mask, score
        return (pred, scores) if return_scores else pred


def prompt_entries(text_prompts):
    entries = []
    for key, prompt in text_prompts.items():
        if key in ("instance_label", "background"):
            continue
        entries.append((int(key), first_prompt(prompt)))
    return sorted(entries, key=lambda x: x[0])


def predict_case(pipeline, input_path, output_path, json_data, prompt_lookup, text_prompt_lookup,
                 assembly_mode="confidence", score_dir=None, allow_pickle=False, modality_prefix=True):
    if Path(output_path).exists():
        raise FileExistsError("Prediction already exists; choose a new output path")
    # Canonicalize the raw NPZ prompts against the JSON first, then add the modality prefix once.
    volume, prompts, _ = load_prediction_input(input_path, allow_pickle=allow_pickle, prefix=False)
    prompts = canonicalize_prompts(prompts, json_data, prompt_lookup, text_prompt_lookup, input_path)
    if modality_prefix:
        prompts = apply_modality_prefix(prompts, input_path)
    instance_label = int(prompts.get("instance_label", 0))
    entries = prompt_entries(prompts)
    assembly = SemanticAssembler(volume.shape, assembly_mode) if instance_label == 0 else None
    seg = assembly.segmentation if assembly is not None else np.zeros(volume.shape, dtype=np.int32)
    score_case = reserve_score_directory(score_dir, Path(input_path).stem) if score_dir is not None and assembly is not None else None
    score_records = []

    def retain_score(label_id, mask, scores, start_slice=0):
        if score_case is not None:
            path = score_case / f"label_{label_id}__z_{start_slice:06d}.npz"
            digest = save_scored_mask(path, mask, scores, label_id, policy=DETECTOR_SCORE_POLICY)
            score_records.append({"label_id": label_id, "z_start": start_slice, "path": path.name, "sha256": digest})
    offset = 0
    case_amp = pipeline.amp

    if entries and not any(should_quadrant_split(prompt) for _, prompt in entries):
        case_start = time.perf_counter()
        class_times = {label_id: 0.0 for label_id, _ in entries}
        image_time = 0.0
        with torch.inference_mode():
            z = 0
            batch_size = pipeline.batch_size
            while z < volume.shape[0]:
                slice_start = time.perf_counter()
                slices = [normalize_slice(volume[i]) for i in range(z, min(z + batch_size, volume.shape[0]))]
                h, w = slices[0].shape[:2]
                try:
                    with torch.autocast("cuda", enabled=case_amp):
                        state = pipeline.processor.set_image_batch(
                            [Image.fromarray(slice2d.astype(np.uint8)).convert("RGB") for slice2d in slices]
                        )
                    chunk_image_time = time.perf_counter() - slice_start
                    chunk_class_times = {}
                    chunk_predictions = []
                    for label_id, prompt in entries:
                        prompt_start = time.perf_counter()
                        with torch.autocast("cuda", enabled=case_amp):
                            masks = pipeline.batch_predictions(state, prompt, len(slices), h, w, case_amp)
                        chunk_class_times[label_id] = time.perf_counter() - prompt_start
                        chunk_predictions.append((label_id, masks))
                    # Commit a batch only after every class succeeds. An OOM
                    # retry must not retain partially painted previous outputs.
                    for label_id, masks in chunk_predictions:
                        if instance_label == 0:
                            # One slab per batch and label (not one per slice); empty slabs are skipped.
                            slab = np.stack([pred for pred, _ in masks])
                            if slab.any():
                                slab_scores = np.stack([confidence for _, confidence in masks])
                                assembly.add(label_id, slab, slab_scores, z_start=z)
                                retain_score(label_id, slab, slab_scores, z)
                        else:
                            for i, (pred, _) in enumerate(masks):
                                seg[z + i][pred > 0] = 1
                    image_time += chunk_image_time
                    for label_id, seconds in chunk_class_times.items():
                        class_times[label_id] += seconds
                    z += len(slices)
                except Exception as error:
                    if not is_oom_error(error) or batch_size <= 1:
                        raise
                    batch_size = max(1, batch_size // 2)
                    torch.cuda.empty_cache()
                    print(f"  reducing batch_size to {batch_size} after CUDA OOM", flush=True)
        shared_image = image_time / len(entries)
        for label_id, prompt in entries:
            print(
                f"  seconds label={label_id} prompt={prompt} "
                f"class={class_times[label_id]:.2f} shared_image={shared_image:.2f} "
                f"est_total={class_times[label_id] + shared_image:.2f}",
                flush=True,
            )
        print(f"  case_seconds={time.perf_counter() - case_start:.2f}", flush=True)
    else:
        for label_id, prompt in entries:
            class_start = time.perf_counter()
            print(f"  label={label_id} prompt={prompt}", flush=True)
            pred, confidence = pipeline.process_volume(volume, prompt, amp=pipeline.amp and not force_fp32_prompt(prompt), return_scores=True)
            pred = np.asarray(pred)
            if instance_label == 0:
                assembly.add(label_id, pred > 0, confidence)
                retain_score(label_id, pred > 0, confidence)
            elif int(pred.max()) > 1:
                labels = pred.astype(np.int32, copy=False)
                labels[labels > 0] += offset
                seg[labels > 0] = labels[labels > 0]
                offset = int(seg.max())
            else:
                seg[pred > 0] = 1
            print(f"  seconds label={label_id} total={time.perf_counter() - class_start:.2f}", flush=True)
            torch.cuda.empty_cache()
            gc.collect()

    if assembly is not None:
        seg = assembly.segmentation
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, segs=seg.astype(prediction_dtype(seg)))
    if score_dir is not None and assembly is not None:
        manifest = {"schema_version": 1, "case_id": Path(input_path).stem, "shape": list(seg.shape),
                    "score_policy": DETECTOR_SCORE_POLICY, "assembly_mode": assembly_mode, "records": score_records,
                    "labels": [label for label, _ in entries]}
        publish_score_manifest(score_case, manifest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--img_size", type=int, default=504)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=int(os.environ.get("DRSAM3_BATCH_SIZE", "8")))
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=os.environ.get("DRSAM3_AMP", "1") == "1",
                        help="bf16 autocast (default on; microscopy vessel prompts always run in FP32)")
    parser.add_argument("--json_path", default=default_json_path(),
                        help="CVPR25_TextSegFMData_with_class.json, used to map raw prompts to class names")
    parser.add_argument("--assembly_mode", choices=("confidence", "overwrite"), default="confidence")
    parser.add_argument("--score_dir", help="Retain numeric per-class score artifacts for reassembly")
    parser.add_argument("--allow_pickle", action="store_true", help="Read prompts stored as pickled objects (official challenge NPZ files); use only with trusted files")
    args = parser.parse_args()
    if not Path(args.json_path).is_file():
        parser.error(f"class JSON not found: {args.json_path} (set --json_path or SAM3_CVPR_DATA_ROOT)")

    json_data, prompt_lookup, text_prompt_lookup = load_json_prompts(args.json_path)
    pipeline = DetectorOnly3DPipeline(args.checkpoint, args.img_size, args.threshold, args.batch_size, args.amp)
    for input_path in sorted(Path(args.input_dir).rglob("*.npz")):
        output_path = Path(args.output_dir) / input_path.name
        print("Predicting", input_path.name, flush=True)
        predict_case(pipeline, input_path, output_path, json_data, prompt_lookup, text_prompt_lookup,
                     args.assembly_mode, args.score_dir, args.allow_pickle)
        print("Saved", output_path, flush=True)


if __name__ == "__main__":
    main()
