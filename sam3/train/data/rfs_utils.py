"""LVIS-style Repeat Factor Sampling helpers.

Pure-Python implementation, no torch. Called from VolumeAwareSampler.
"""
import math
from collections import defaultdict


def compute_class_frequencies(annotations_by_slice):
    """Class frequency f_c = (# slices where class c is present) / (# slices with any ann).

    annotations_by_slice: dict[slice_id -> list[(class_name, area_px)]].
    A class is 'present' in a slice iff at least one annotation of that class
    Empty slices (no anns) are excluded from the denominator.
    """
    n_slices_with_any = 0
    class_slice_count = defaultdict(int)
    for anns in annotations_by_slice.values():
        if not anns:
            continue
        n_slices_with_any += 1
        present = {name for name, _ in anns}
        for name in present:
            class_slice_count[name] += 1
    if n_slices_with_any == 0:
        return {}, 0
    freqs = {c: n / n_slices_with_any for c, n in class_slice_count.items()}
    return freqs, n_slices_with_any


def compute_class_repeat_factors(freqs, t):
    """r_c = max(1, sqrt(t / f_c)). LVIS Gupta 2019."""
    out = {}
    for c, f in freqs.items():
        if f >= t or f <= 0:
            out[c] = 1.0
        else:
            out[c] = math.sqrt(t / f)
    return out


def compute_slice_repeat_factors(annotations_by_slice, class_repeats):
    """r_slice = max(r_c for c in classes_present_in_slice), or 1 if none present."""
    out = {}
    for sid, anns in annotations_by_slice.items():
        best = 1.0
        for name, _ in anns:
            r = class_repeats.get(name, 1.0)
            if r > best:
                best = r
        out[sid] = best
    return out


def stochastic_round(r, rng):
    """Probabilistic rounding of r to floor(r) or floor(r)+1."""
    base = int(math.floor(r))
    frac = r - base
    if frac > 0 and rng.random() < frac:
        return base + 1
    return base


def expand_with_repeat_factors(indices, repeat_factors, rng, default=1.0):
    """For each dataset index, draw n = stochastic_round(r) copies into output list."""
    out = []
    for idx in indices:
        r = repeat_factors.get(idx, default)
        n = stochastic_round(r, rng)
        out.extend([idx] * n)
    return out


def build_annotations_by_slice_from_coco(coco_dict, id_to_ds_idx, use_modality_prefix):
    """Return dict[ds_idx -> list[(class_name, area_px)]] for every image in id_to_ds_idx.

    Images with zero annotations are still keyed with an empty list so that
    the frequency denominator logic in compute_class_frequencies can decide
    whether to include them.
    """
    from sam3.train.data.coco_json_loaders import apply_modality_prompt_prefix

    cat = {c["id"]: c["name"] for c in coco_dict["categories"]}
    img_modality = {im["id"]: im.get("modality") for im in coco_dict["images"]}
    out = {ds_idx: [] for ds_idx in id_to_ds_idx.values()}
    for ann in coco_dict["annotations"]:
        img_id = ann["image_id"]
        ds_idx = id_to_ds_idx.get(img_id)
        if ds_idx is None:
            continue
        name = cat[ann["category_id"]]
        if use_modality_prefix:
            mod = img_modality.get(img_id)
            if mod:
                name = apply_modality_prompt_prefix(name, mod)
        out[ds_idx].append((name, float(ann.get("area", 0.0))))
    return out
