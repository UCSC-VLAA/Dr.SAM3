"""Per-axis per-volume slice sampler for 2D detector training on 3D volumes.

Each epoch, for every 3D volume and each axis (axial/coronal/sagittal),
randomly sample up to K slices. This ensures training variety while
controlling CT/MR dominance.

The COCO JSON images must have 'volume_name' and 'modality' fields
(written by the data-preparation scripts). Axis is extracted from
the filename suffix (_ax_, _cor_, _sag_).
"""

import math
import os
import pickle
import random
import re
import time
from collections import defaultdict
from collections.abc import Mapping

import torch
import torch.distributed as dist
from torch.utils.data import Sampler


# Default per-axis per-volume max slices per epoch.
DEFAULT_VOLUME_MAX_SLICES = {
    "CT": 8,
    "MR": 20,
    "Ultrasound": 300,
}


_AXIS_RE = re.compile(r"_(ax|cor|sag)_\d+(?:_p\d+)*\.jpg$")


def _extract_axis(file_name):
    """Extract axis tag from filename. Returns 'ax', 'cor', 'sag', or 'unknown'."""
    m = _AXIS_RE.search(file_name)
    return m.group(1) if m else "unknown"


class VolumeAwareSampler(Sampler):
    """DistributedSampler that sub-samples slices per axis per volume each epoch.

    For each volume, slices are grouped by axis (ax/cor/sag). Per axis,
    up to K slices are sampled (K from volume_max_slices[modality]).
    Modalities not listed are unlimited.

    Args:
        dataset: Must expose `.coco` with image metadata containing
                 'volume_name' and 'modality' per image.
        volume_max_slices: dict mapping modality -> max slices per axis per volume.
                          Modalities not listed are unlimited.
        num_replicas: number of distributed processes (default: world_size).
        rank: rank of the current process (default: current rank).
        shuffle: whether to shuffle the final index list.
        seed: random seed for reproducibility.
    """

    def __init__(
        self,
        dataset,
        volume_max_slices=None,
        volume_allowed_axes=None,
        bg_ratio_limit=None,
        exclude_background=False,
        fg_forcing_ratio=None,
        enable_3axis_rule=True,
        rfs_enabled=False,
        rfs_mode="per_slice",
        rfs_t=0.01,
        rfs_use_modality_prefix=True,
        rfs_cache_path=None,
        num_replicas=None,
        rank=None,
        shuffle=True,
        seed=0,
    ):
        if num_replicas is None:
            if dist.is_available() and dist.is_initialized():
                num_replicas = dist.get_world_size()
            else:
                num_replicas = 1
        if rank is None:
            if dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
            else:
                rank = 0

        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.volume_max_slices = (
            DEFAULT_VOLUME_MAX_SLICES if volume_max_slices is None else volume_max_slices
        )
        self.volume_allowed_axes = volume_allowed_axes or {}
        # bg_ratio_limit: float -> applied to all modalities; dict -> per-modality
        # (modalities not listed get no bg cap). e.g. 0.5 means bg <= fg * 0.5,
        # {"PET": 0.25} means only PET has bg <= fg * 0.25.
        self.bg_ratio_limit = bg_ratio_limit
        self.exclude_background = exclude_background
        # nnU-Net style FG forcing: per (vol, axis), force floor(K * r) slices from FG pool,
        # remaining K slots random from the full (fg+bg) group. Fallback: all random if no FG.
        self.fg_forcing_ratio = fg_forcing_ratio
        self.enable_3axis_rule = enable_3axis_rule
        self.rfs_enabled = rfs_enabled
        self.rfs_mode = rfs_mode
        self.rfs_t = rfs_t
        self.rfs_use_modality_prefix = rfs_use_modality_prefix
        self.rfs_cache_path = self._normalize_cache_path(rfs_cache_path)
        if rfs_enabled and rfs_mode not in ("per_slice", "volume_kcap_scale", "volume_kcap_scale_fill"):
            raise ValueError(f"Unknown rfs_mode: {rfs_mode}")

        # Build per-axis volume groups from COCO metadata.
        # axis_groups[modality][(volume_name, axis)] = [dataset_index, ...]
        self.axis_groups = defaultdict(lambda: defaultdict(list))
        coco = dataset.coco

        # Support both pycocotools-style (coco.dataset["images"]) and
        # INST_EASY_COCO_FROM_JSON-style (coco._raw_data[i]["image"]).
        if hasattr(coco, 'dataset'):
            # pycocotools: dataset.ids contains actual COCO image IDs
            id_to_idx = {int(dataset.ids[i]): i for i in range(len(dataset.ids))}
            img_metas = coco.dataset.get("images", [])
        elif hasattr(coco, '_raw_data'):
            # INST_EASY_COCO_FROM_JSON: dataset.ids may be a shuffled subset, so map
            # image id -> dataset index explicitly.
            id_to_idx = {}
            for ds_idx in range(len(dataset.ids)):
                raw_idx = int(dataset.ids[ds_idx])
                img_id = coco._raw_data[raw_idx]["image"]["id"]
                id_to_idx[img_id] = ds_idx
            img_metas = [coco._raw_data[int(dataset.ids[i])]["image"] for i in range(len(dataset.ids))]
        else:
            raise AttributeError(f"Cannot extract image metadata from {type(coco)}")

        # Build foreground index set for bg filtering / bg_ratio_limit
        self.fg_indices = set()
        if self.bg_ratio_limit is not None or self.exclude_background or self.fg_forcing_ratio is not None:
            if hasattr(coco, 'dataset') and hasattr(coco, 'imgToAnns'):
                for img_id, ds_idx in id_to_idx.items():
                    if coco.imgToAnns.get(img_id):
                        self.fg_indices.add(ds_idx)
            elif hasattr(coco, '_raw_data'):
                for ds_idx in range(len(dataset.ids)):
                    raw_idx = int(dataset.ids[ds_idx])
                    if coco._raw_data[raw_idx]["annotations"]:
                        self.fg_indices.add(ds_idx)

        # Pre-scan: infer per-volume 3D shape for 3-axis rule.
        # Count axial slices per volume to get depth; H/W from image meta.
        vol_ax_counts = defaultdict(int)  # volume_name -> axial slice count
        vol_hw = {}  # volume_name -> (H, W)
        for img_meta in img_metas:
            vol_name = img_meta.get("volume_name")
            if not vol_name:
                continue
            axis = _extract_axis(img_meta.get("file_name", ""))
            if axis == "ax":
                vol_ax_counts[vol_name] += 1
                if vol_name not in vol_hw:
                    vol_hw[vol_name] = (img_meta.get("height", 0), img_meta.get("width", 0))

        self._vol_3axis = set()
        if self.enable_3axis_rule:
            for vol_name, depth in vol_ax_counts.items():
                h, w = vol_hw.get(vol_name, (0, 0))
                if h > 0 and w > 0 and depth >= 0.5 * min(h, w):
                    self._vol_3axis.add(vol_name)
        else:
            self._vol_3axis.update(vol_ax_counts.keys())

        matched = 0
        filtered_axis = 0
        filtered_3axis_rule = 0
        missing_volume_name = 0
        unknown_axis = 0
        for img_meta in img_metas:
            img_id = img_meta["id"]
            if img_id not in id_to_idx:
                continue
            vol_name = img_meta.get("volume_name")
            if not vol_name:
                missing_volume_name += 1
                continue
            axis = _extract_axis(img_meta.get("file_name", ""))
            if axis == "unknown":
                unknown_axis += 1
                continue
            modality = img_meta.get("modality", "Unknown")
            # Optional per-modality axis filter (volume_allowed_axes)
            allowed = self.volume_allowed_axes.get(modality)
            if allowed and axis not in allowed:
                filtered_axis += 1
                continue
            # Per-volume 3-axis rule: non-axial only if volume qualifies
            if axis != "ax" and vol_name not in self._vol_3axis:
                filtered_3axis_rule += 1
                continue
            idx = id_to_idx[img_id]
            # Exclude background images (no annotations) from sampler
            if self.exclude_background and idx not in self.fg_indices:
                continue
            self.axis_groups[modality][(vol_name, axis)].append(idx)
            matched += 1

        total_images = len(img_metas)
        if missing_volume_name > 0 or unknown_axis > 0:
            raise ValueError(
                "VolumeAwareSampler requires COCO image metadata with valid "
                f"'volume_name' and axis suffix in 'file_name'. "
                f"missing_volume_name={missing_volume_name}, unknown_axis={unknown_axis}, "
                f"matched={matched}/{total_images}"
            )
        if matched == 0:
            raise ValueError(
                "VolumeAwareSampler matched 0 images. Check COCO metadata and loader wiring."
            )
        fg_count = len(self.fg_indices) if self.bg_ratio_limit is not None else -1
        print(f"[VolumeAwareSampler] Matched {matched}/{total_images} images "
              f"(filtered_axis={filtered_axis}, filtered_3axis_rule={filtered_3axis_rule}, "
              f"3axis_vols={len(self._vol_3axis)}/{len(vol_ax_counts)}, "
              f"fg={fg_count}, bg_ratio_limit={self.bg_ratio_limit})")

        self._base_len = len(dataset)
        self._cached_epoch = -1
        self._cached_indices = None

        # RFS precompute.
        self._rfs_slice_repeats = None
        self._rfs_vol_rmax = {}
        if self.rfs_enabled:
            meta = self._rfs_cache_meta(
                dataset=dataset,
                total_images=total_images,
                matched=matched,
                filtered_axis=filtered_axis,
                filtered_3axis_rule=filtered_3axis_rule,
            )
            payload = None
            if self.rfs_cache_path:
                payload = self._load_rfs_cache(self.rfs_cache_path, meta)

            if payload is None:
                dist_ready = dist.is_available() and dist.is_initialized()
                if self.rfs_cache_path and dist_ready and self.rank != 0:
                    print(
                        f"[VolumeAwareSampler/RFS cache] rank={self.rank} waiting for "
                        f"rank0 to build {self.rfs_cache_path}",
                        flush=True,
                    )
                    dist.barrier()
                    payload = self._load_rfs_cache(self.rfs_cache_path, meta)
                    if payload is None:
                        raise RuntimeError(
                            f"RFS cache was not available after rank0 barrier: {self.rfs_cache_path}"
                        )
                else:
                    payload = self._compute_rfs_payload(dataset=dataset, meta=meta)
                    if self.rfs_cache_path:
                        self._save_rfs_cache(self.rfs_cache_path, payload)
                    if self.rfs_cache_path and dist_ready:
                        dist.barrier()

            self._apply_rfs_payload(payload)

    @staticmethod
    def _normalize_cache_path(path):
        if path is None:
            return None
        path = str(path)
        if path.strip() == "" or path.lower() in {"none", "null"}:
            return None
        return os.path.abspath(os.path.expandvars(os.path.expanduser(path)))

    @staticmethod
    def _freeze_for_cache(value):
        if isinstance(value, Mapping):
            return tuple(
                (str(k), VolumeAwareSampler._freeze_for_cache(v))
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            )
        if isinstance(value, (list, tuple)):
            return tuple(VolumeAwareSampler._freeze_for_cache(v) for v in value)
        if isinstance(value, set):
            return tuple(sorted(VolumeAwareSampler._freeze_for_cache(v) for v in value))
        return value

    def _rfs_cache_meta(
        self,
        dataset,
        total_images,
        matched,
        filtered_axis,
        filtered_3axis_rule,
    ):
        coco = dataset.coco
        ann_file = getattr(coco, "annotation_file", None)
        ann_meta = None
        if ann_file:
            ann_path = os.path.abspath(os.path.expandvars(os.path.expanduser(str(ann_file))))
            try:
                st = os.stat(ann_path)
                ann_meta = {
                    "path": ann_path,
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                }
            except OSError:
                ann_meta = {"path": ann_path, "size": None, "mtime_ns": None}

        ids = getattr(dataset, "ids", [])
        ids_head = tuple(int(x) for x in ids[:16])
        ids_tail = tuple(int(x) for x in ids[-16:]) if len(ids) >= 16 else ids_head

        return {
            "cache_version": 1,
            "axis_regex": _AXIS_RE.pattern,
            "annotation_file": ann_meta,
            "dataset_len": len(dataset),
            "dataset_ids_len": len(ids),
            "dataset_ids_head": ids_head,
            "dataset_ids_tail": ids_tail,
            "total_images": total_images,
            "matched": matched,
            "filtered_axis": filtered_axis,
            "filtered_3axis_rule": filtered_3axis_rule,
            "axis_group_count": sum(len(gdict) for gdict in self.axis_groups.values()),
            "axis_group_indices": sum(
                len(ds_indices)
                for gdict in self.axis_groups.values()
                for ds_indices in gdict.values()
            ),
            "fg_indices_count": len(self.fg_indices),
            "volume_max_slices": self._freeze_for_cache(self.volume_max_slices),
            "volume_allowed_axes": self._freeze_for_cache(self.volume_allowed_axes),
            "bg_ratio_limit": self._freeze_for_cache(self.bg_ratio_limit),
            "exclude_background": self.exclude_background,
            "fg_forcing_ratio": self.fg_forcing_ratio,
            "enable_3axis_rule": self.enable_3axis_rule,
            "rfs_mode": self.rfs_mode,
            "rfs_t": float(self.rfs_t),
            "rfs_use_modality_prefix": self.rfs_use_modality_prefix,
        }

    def _load_rfs_cache(self, cache_path, expected_meta):
        if not cache_path or not os.path.exists(cache_path):
            return None
        try:
            with open(cache_path, "rb") as f:
                payload = pickle.load(f)
        except Exception as e:
            print(f"[VolumeAwareSampler/RFS cache] failed to load {cache_path}: {e}", flush=True)
            return None

        if payload.get("format_version") != 1:
            print(f"[VolumeAwareSampler/RFS cache] ignoring incompatible cache: {cache_path}", flush=True)
            return None
        if payload.get("meta") != expected_meta:
            print(f"[VolumeAwareSampler/RFS cache] ignoring stale cache: {cache_path}", flush=True)
            return None
        try:
            self._validate_rfs_payload(payload)
        except Exception as e:
            print(f"[VolumeAwareSampler/RFS cache] ignoring invalid cache {cache_path}: {e}", flush=True)
            return None

        payload.setdefault("stats", {})["source"] = "cache"
        print(f"[VolumeAwareSampler/RFS cache] loaded {cache_path}", flush=True)
        return payload

    def _save_rfs_cache(self, cache_path, payload):
        cache_dir = os.path.dirname(cache_path)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        tmp_path = f"{cache_path}.rank{self.rank}.tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_path)
        print(f"[VolumeAwareSampler/RFS cache] saved {cache_path}", flush=True)

    def _validate_rfs_payload(self, payload):
        if self.rfs_mode == "per_slice" and payload.get("slice_repeats") is None:
            raise ValueError("missing slice_repeats for per_slice mode")
        if self.rfs_mode in ("volume_kcap_scale", "volume_kcap_scale_fill") and payload.get("vol_rmax") is None:
            raise ValueError(f"missing vol_rmax for {self.rfs_mode}")

    def _compute_rfs_payload(self, dataset, meta):
        t0 = time.time()
        coco = dataset.coco
        from sam3.train.data.rfs_utils import (
            build_annotations_by_slice_from_coco,
            compute_class_frequencies,
            compute_class_repeat_factors,
            compute_slice_repeat_factors,
        )

        # Build a coco_dict view + id_to_ds_idx suitable for rfs_utils.
        if hasattr(coco, "dataset") and coco.dataset.get("categories"):
            coco_dict = coco.dataset
            id_to_ds_idx = {int(dataset.ids[i]): i for i in range(len(dataset.ids))}
        else:
            # INST_EASY_COCO_FROM_JSON (or test stubs) without pycocotools metadata.
            if hasattr(coco, "_rfs_categories"):
                cats = coco._rfs_categories
            elif hasattr(coco, "_cat_idx_to_text"):
                cats = [{"id": k, "name": v} for k, v in coco._cat_idx_to_text.items()]
            elif hasattr(coco, "dataset") and coco.dataset.get("categories"):
                cats = coco.dataset["categories"]
            else:
                cats = []
            images = []
            anns = []
            ann_id = 1
            raw = getattr(coco, "_raw_data", None) or []
            for raw_idx in range(len(raw)):
                im = raw[raw_idx]["image"]
                images.append(im)
                for a in raw[raw_idx]["annotations"]:
                    a2 = dict(a)
                    a2.setdefault("id", ann_id)
                    a2["image_id"] = im["id"]
                    anns.append(a2)
                    ann_id += 1
            coco_dict = {"categories": cats, "images": images, "annotations": anns}
            id_to_ds_idx = {}
            for ds_idx in range(len(dataset.ids)):
                raw_idx = int(dataset.ids[ds_idx])
                id_to_ds_idx[raw[raw_idx]["image"]["id"]] = ds_idx

        ann_by_slice = build_annotations_by_slice_from_coco(
            coco_dict, id_to_ds_idx, self.rfs_use_modality_prefix
        )
        freqs, n_slices_with_any = compute_class_frequencies(ann_by_slice)
        class_repeats = compute_class_repeat_factors(freqs, self.rfs_t)
        slice_repeats = compute_slice_repeat_factors(ann_by_slice, class_repeats)

        n_up_classes = sum(1 for v in class_repeats.values() if v > 1.0)
        n_up_slices = sum(1 for v in slice_repeats.values() if v > 1.0)
        rare = sorted(freqs.items(), key=lambda kv: kv[1])[:10]

        vol_rmax = None
        n_scaled = 0
        if self.rfs_mode in ("volume_kcap_scale", "volume_kcap_scale_fill"):
            vol_rmax = {}
            for mod, gdict in self.axis_groups.items():
                for (vol, axis), ds_indices in gdict.items():
                    rs = [slice_repeats.get(i, 1.0) for i in ds_indices]
                    vol_rmax[(mod, vol, axis)] = max(rs) if rs else 1.0
            n_scaled = sum(1 for v in vol_rmax.values() if v > 1.0)

        stats = {
            "source": "computed",
            "compute_sec": time.time() - t0,
            "n_fg_slices": n_slices_with_any,
            "n_classes": len(freqs),
            "n_upsampled_classes": n_up_classes,
            "n_upsampled_slices": n_up_slices,
            "rarest": [(c, f, class_repeats.get(c, 1.0)) for c, f in rare],
            "n_scaled_vol_groups": n_scaled,
            "n_vol_groups": len(vol_rmax) if vol_rmax is not None else 0,
        }

        payload = {
            "format_version": 1,
            "meta": meta,
            "stats": stats,
            "slice_repeats": slice_repeats if self.rfs_mode == "per_slice" else None,
            "vol_rmax": vol_rmax,
        }
        self._validate_rfs_payload(payload)
        return payload

    def _apply_rfs_payload(self, payload):
        self._validate_rfs_payload(payload)
        self._rfs_slice_repeats = payload.get("slice_repeats")
        self._rfs_vol_rmax = payload.get("vol_rmax") or {}

        stats = payload.get("stats", {})
        source = stats.get("source", "cache")
        compute_sec = stats.get("compute_sec")
        suffix = f" source={source}"
        if compute_sec is not None:
            suffix += f" compute_sec={compute_sec:.1f}"
        print(
            f"[VolumeAwareSampler/RFS] mode={self.rfs_mode} t={self.rfs_t} "
            f"n_fg_slices={stats.get('n_fg_slices')} n_classes={stats.get('n_classes')} "
            f"n_upsampled_classes={stats.get('n_upsampled_classes')} "
            f"n_upsampled_slices={stats.get('n_upsampled_slices')}{suffix}",
            flush=True,
        )
        rare = stats.get("rarest") or []
        print(
            "[VolumeAwareSampler/RFS] 10 rarest: "
            + ", ".join(f"{c}:f={f:.5f},r={r:.2f}" for c, f, r in rare),
            flush=True,
        )
        if self.rfs_mode in ("volume_kcap_scale", "volume_kcap_scale_fill"):
            print(
                f"[VolumeAwareSampler/RFS] {self.rfs_mode} (stoch round): "
                f"{stats.get('n_scaled_vol_groups')}/{stats.get('n_vol_groups')} "
                f"(mod,vol,axis) groups with r>1",
                flush=True,
            )

    def _subsample_indices(self):
        rng = random.Random(self.seed + self.epoch)

        indices = []
        for modality, group_dict in self.axis_groups.items():
            base_max_k = self.volume_max_slices.get(modality, None)
            for (vol_name, axis), group_indices in group_dict.items():
                if (
                    self.rfs_enabled
                    and self.rfs_mode in ("volume_kcap_scale", "volume_kcap_scale_fill")
                    and base_max_k is not None
                ):
                    r = self._rfs_vol_rmax.get((modality, vol_name, axis), 1.0)
                    if r > 1.0:
                        x = base_max_k * r
                        floor_x = int(x)
                        max_k = floor_x + 1 if rng.random() < (x - floor_x) else floor_x
                    else:
                        max_k = base_max_k
                else:
                    max_k = base_max_k
                if isinstance(self.bg_ratio_limit, Mapping):
                    r = self.bg_ratio_limit.get(modality, None)
                else:
                    r = self.bg_ratio_limit
                if r is not None:
                    fg = [i for i in group_indices if i in self.fg_indices]
                    bg = [i for i in group_indices if i not in self.fg_indices]
                    if max_k is not None:
                        # bg <= fg * r and fg + bg <= K
                        # => bg <= K * r / (1 + r)
                        bg_budget = min(len(bg), int(max_k * r / (1 + r)))
                        fg_take = min(len(fg), max_k - bg_budget)
                        bg_take = min(bg_budget, int(fg_take * r))
                    else:
                        fg_take = len(fg)
                        bg_take = min(len(bg), int(fg_take * r))
                    fg_sampled = rng.sample(fg, fg_take) if len(fg) > fg_take else list(fg)
                    bg_sampled = rng.sample(bg, bg_take) if len(bg) > bg_take else list(bg)
                    sampled = fg_sampled + bg_sampled
                elif self.fg_forcing_ratio is not None:
                    # nnU-Net style: k_fg forced from FG pool, remainder random from full group.
                    K_cap = max_k if max_k is not None else len(group_indices)
                    K_eff = min(K_cap, len(group_indices))
                    k_fg = max(1, int(K_eff * self.fg_forcing_ratio)) if K_eff > 0 else 0
                    fg_pool = [i for i in group_indices if i in self.fg_indices]
                    if len(fg_pool) == 0:
                        k_fg = 0
                    else:
                        k_fg = min(k_fg, len(fg_pool))
                    k_rand = K_eff - k_fg
                    fg_sampled = rng.sample(fg_pool, k_fg) if k_fg > 0 else []
                    rand_pool = [i for i in group_indices if i not in fg_sampled] if k_fg > 0 else list(group_indices)
                    if k_rand > 0:
                        if len(rand_pool) > k_rand:
                            rand_sampled = rng.sample(rand_pool, k_rand)
                        else:
                            rand_sampled = list(rand_pool)
                    else:
                        rand_sampled = []
                    sampled = fg_sampled + rand_sampled
                else:
                    if max_k is not None and len(group_indices) > max_k:
                        sampled = rng.sample(group_indices, max_k)
                    else:
                        sampled = list(group_indices)
                        if (
                            self.rfs_enabled
                            and self.rfs_mode == "volume_kcap_scale_fill"
                            and max_k is not None
                            and max_k > len(group_indices)
                        ):
                            sampled += rng.choices(group_indices, k=max_k - len(group_indices))
                indices.extend(sampled)

        if (
            self.rfs_enabled
            and self.rfs_mode == "per_slice"
            and self._rfs_slice_repeats is not None
        ):
            from sam3.train.data.rfs_utils import expand_with_repeat_factors
            indices = expand_with_repeat_factors(indices, self._rfs_slice_repeats, rng)

        if self.shuffle:
            rng.shuffle(indices)
        return indices

    def _get_indices(self):
        if self._cached_epoch != self.epoch:
            self._cached_indices = self._subsample_indices()
            self._cached_epoch = self.epoch
        return self._cached_indices

    def __iter__(self):
        indices = list(self._get_indices())

        # Pad to make evenly divisible by num_replicas
        total_size = math.ceil(len(indices) / self.num_replicas) * self.num_replicas
        padding = total_size - len(indices)
        if padding > 0:
            indices += indices[:padding]

        # Subsample for this rank
        per_rank = total_size // self.num_replicas
        offset = self.rank * per_rank
        indices = indices[offset : offset + per_rank]
        return iter(indices)

    def __len__(self):
        indices = self._get_indices()
        total_size = math.ceil(len(indices) / self.num_replicas) * self.num_replicas
        return total_size // self.num_replicas

    def set_epoch(self, epoch):
        self.epoch = epoch
