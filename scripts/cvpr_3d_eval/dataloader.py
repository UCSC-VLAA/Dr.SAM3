import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


_MODALITY_PROMPT_PREFIX = {
    "ct": "CT",
    "mr": "MR",
    "mri": "MR",
    "pet": "PET",
    "ultrasound": "ultrasound",
    "us3d": "ultrasound",
    "microscopy": "microscopy",
}


def _apply_modality_prompt_prefix(text: str, modality: str) -> str:
    key = modality.lower()
    if key not in _MODALITY_PROMPT_PREFIX:
        raise ValueError(f"Unknown modality for prompt prefix: {modality!r}")
    prefix = _MODALITY_PROMPT_PREFIX[key]
    if str(text).lower().startswith(prefix.lower() + " "):
        return str(text)
    return f"{prefix} {text}"


@contextmanager
def _numpy2_pickle_compat():
    """Temporarily alias NumPy-2 pickle module names for NumPy-1.26.

    Some validation npz object arrays were written with NumPy 2.x and their
    pickles reference ``numpy._core``, which NumPy 1.x calls ``numpy.core``.
    The alias is scoped to the npz read: registering it globally can break
    compiled extensions such as pycocotools that probe NumPy's C API on import.
    """

    import numpy.core as _np_core
    import numpy.core.multiarray as _np_multiarray
    import numpy.core.numeric as _np_numeric

    aliases = {
        "numpy._core": _np_core,
        "numpy._core.multiarray": _np_multiarray,
        "numpy._core.numeric": _np_numeric,
    }
    old = {name: sys.modules.get(name) for name in aliases}
    missing = {name for name in aliases if name not in sys.modules}
    try:
        sys.modules.update(aliases)
        yield
    finally:
        for name in aliases:
            if name in missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old[name]


def _normalize_prompt_text(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _first_prompt(value):
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value)


_PROMPT_OVERRIDE_RULES = (
    ("MR_QIN-PROSTATE-Prostate", {None: "Prostate"}),
)


def _prompt_override_for_stem(stem):
    for prefix, prompts in _PROMPT_OVERRIDE_RULES:
        if stem.startswith(prefix):
            return prompts
    return None


class CVPR3DDataLoader:
    """Loader for CVPR MedSegFM 3D npz files.

    Supports both:
    1) nested structure: val_volumes_3d/<modality>/<subset>/*.npz (GT inside each file)
    2) flat structure: 3D_val_npz/*.npz + separate GT folder
    """

    def __init__(
        self,
        val_npz_path: str = "",
        gt_npz_path: str = "",
        json_path: str = "",
        modality: str = None,
        length: int = None,
        no_tumor: Optional[bool] = None,
        first_prompt_only: bool = False,
        shard_id: int = 0,
        num_shards: int = 1,
        force_json_prompts: bool = False,
        gt_present_only: bool = False,
    ):
        self.val_npz_path = Path(val_npz_path)
        self.gt_npz_path = Path(gt_npz_path) if gt_npz_path else None
        self.modality = modality
        self.no_tumor = no_tumor
        self.first_prompt_only = first_prompt_only
        self.shard_id = shard_id
        self.num_shards = num_shards
        self.force_json_prompts = force_json_prompts
        self.gt_present_only = gt_present_only

        self.json_data: Dict = {}
        if json_path:
            with open(Path(json_path), "r") as f:
                self.json_data = json.load(f)
        self.prompt_to_json_keys, self.text_to_json_labels = self._build_prompt_lookup()

        self.image_files = sorted(self.val_npz_path.glob("**/*.npz"))
        if self.modality is not None:
            self.image_files = [
                p for p in self.image_files if self._infer_modality(p) == self.modality
            ]

        if self.no_tumor is not None:
            filtered = []
            for image_file in self.image_files:
                text_prompts = self._load_text_prompts(image_file)
                if text_prompts is None:
                    continue
                instance_label = int(text_prompts.get("instance_label", 0))
                if self.no_tumor and instance_label == 0:
                    filtered.append(image_file)
                elif (not self.no_tumor) and instance_label == 1:
                    filtered.append(image_file)
            self.image_files = filtered

        if self.num_shards < 1:
            raise ValueError(f"num_shards must be >= 1, got {self.num_shards}")
        if self.shard_id < 0 or self.shard_id >= self.num_shards:
            raise ValueError(f"shard_id must be in [0, {self.num_shards - 1}], got {self.shard_id}")
        if self.num_shards > 1:
            self.image_files = self.image_files[self.shard_id :: self.num_shards]

        if length is not None:
            self.image_files = self.image_files[:length]

    def __len__(self):
        return len(self.image_files)

    def _infer_modality(self, file_path: Path) -> Optional[str]:
        if "microscopy" in str(file_path).lower():
            return "Microscopy"

        for part in file_path.parts:
            if part in ["CT", "MR", "Microscopy", "PET", "Ultrasound"]:
                return part

        stem = file_path.stem
        prefix = stem.split("_", 1)[0].lower()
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

    def _build_prompt_lookup(self):
        by_label = {}
        by_text = {}
        for json_key, prompt_dict in self.json_data.items():
            for label, value in prompt_dict.items():
                if label == "instance_label":
                    continue
                values = value if isinstance(value, list) else [value]
                for text in values:
                    normalized = _normalize_prompt_text(text)
                    by_label.setdefault((str(label), normalized), set()).add(json_key)
                    by_text.setdefault(normalized, set()).add((json_key, str(label)))
        return by_label, by_text

    def _prompt_candidates_by_label(self, label, value):
        candidates = set()
        values = value if isinstance(value, list) else [value]
        for text in values:
            for json_key in self.prompt_to_json_keys.get((str(label), _normalize_prompt_text(text)), set()):
                candidates.add((json_key, str(label)))
        return candidates

    def _prompt_candidates_by_text(self, value):
        candidates = set()
        values = value if isinstance(value, list) else [value]
        for text in values:
            candidates.update(self.text_to_json_labels.get(_normalize_prompt_text(text), set()))
        return candidates

    def _select_canonical_prompts(self, items, candidate_fn):
        candidate_map = {}
        if not self.prompt_to_json_keys and not self.text_to_json_labels:
            return None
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
            out[label] = _first_prompt(self.json_data[json_key][next(iter(json_labels))])
        return out

    def _canonicalize_prompts(self, prompts):
        if not isinstance(prompts, dict) or not self.json_data:
            return prompts

        items = [
            (label, value)
            for label, value in prompts.items()
            if label not in ("instance_label", "background")
        ]
        if not items:
            return prompts

        canonical = self._select_canonical_prompts(
            items,
            lambda label, value: self._prompt_candidates_by_label(label, value),
        )
        if canonical is None:
            canonical = self._select_canonical_prompts(
                items,
                lambda label, value: self._prompt_candidates_by_text(value),
            )

        out = {"instance_label": prompts.get("instance_label", 0)}
        if canonical is None:
            for label, value in items:
                candidates = self._prompt_candidates_by_label(label, value)
                if len(candidates) != 1:
                    candidates = self._prompt_candidates_by_text(value)
                if len(candidates) == 1:
                    json_key, json_label = next(iter(candidates))
                    out[label] = _first_prompt(self.json_data[json_key][json_label])
                else:
                    out[label] = _first_prompt(value)
            return out

        for label, _ in items:
            out[label] = canonical[label]
        return out

    def _load_npz_prompts(self, file_path):
        with _numpy2_pickle_compat(), np.load(file_path, allow_pickle=True) as npz:
            if "text_prompts_json" in npz.files:
                return json.loads(str(npz["text_prompts_json"].item()))
            if "text_prompts" in npz.files:
                text_prompts = npz["text_prompts"]
                if isinstance(text_prompts, np.ndarray) and text_prompts.dtype == object:
                    return text_prompts.item()
                if isinstance(text_prompts, dict):
                    return text_prompts
        return None

    def _override_prompts_as_dict(self, file_path, npz_prompts):
        prompts = _prompt_override_for_stem(file_path.stem)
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

    def _apply_modality_prefix(self, prompts: Optional[Dict], file_path: Path) -> Optional[Dict]:
        if prompts is None:
            return None
        modality = self._infer_modality(file_path)
        if modality is None:
            return prompts
        mod_key = "ultrasound" if modality == "Ultrasound" else modality.lower()
        out = {}
        for k, v in prompts.items():
            if k == "instance_label":
                out[k] = v
            elif isinstance(v, list):
                out[k] = [_apply_modality_prompt_prefix(str(t), mod_key) for t in v]
            else:
                out[k] = _apply_modality_prompt_prefix(str(v), mod_key)
        return out

    def _load_text_prompts(self, file_path: Path) -> Optional[Dict]:
        return self._apply_modality_prefix(self._load_text_prompts_raw(file_path), file_path)

    def _load_text_prompts_raw(self, file_path: Path) -> Optional[Dict]:
        if self.force_json_prompts and self.json_data:
            npz_prompts = self._load_npz_prompts(file_path)
            override_prompts = self._override_prompts_as_dict(file_path, npz_prompts)
            if override_prompts is not None:
                return override_prompts
            return self._canonicalize_prompts(npz_prompts)

        npz_prompts = self._load_npz_prompts(file_path)
        return npz_prompts

    def _load_volume_and_mask(self, file_path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict]]:
        text_prompts = self._load_text_prompts(file_path)
        if text_prompts is None:
            return None, None, None

        with _numpy2_pickle_compat(), np.load(file_path, allow_pickle=True) as npz:
            if "imgs" not in npz.files:
                return None, None, None
            volume = npz["imgs"]
            masks = npz["gts"] if "gts" in npz.files else None
            self._last_spacing = np.array(npz["spacing"]) if "spacing" in npz.files else np.array([1.0, 1.0, 1.0])
            official_prompts = None
            if "text_prompts_json" in npz.files:
                official_prompts = json.loads(str(npz["text_prompts_json"].item()))
            elif "text_prompts" in npz.files:
                tp = npz["text_prompts"]
                if isinstance(tp, np.ndarray) and tp.dtype == object:
                    official_prompts = tp.item()
                elif isinstance(tp, dict):
                    official_prompts = tp
            if isinstance(official_prompts, dict):
                self._last_official_instance_label = int(
                    official_prompts.get("instance_label", 0) or 0
                )
                official_class_ids = []
                for k in official_prompts.keys():
                    if k in ("instance_label", "background"):
                        continue
                    try:
                        official_class_ids.append(int(k))
                    except (TypeError, ValueError):
                        pass
                self._last_official_class_ids = sorted(set(official_class_ids))
            else:
                self._last_official_instance_label = None
                self._last_official_class_ids = None

        # Match CVPR25_text_eval.py: metrics use validation_gts_path/{case}.npz
        # as the ground-truth source.  Prefer that explicit GT folder whenever it
        # is provided, even if the input npz also contains a "gts" key.
        if self.gt_npz_path is not None:
            gt_file_path = self.gt_npz_path / file_path.name
            if gt_file_path.exists():
                with _numpy2_pickle_compat(), np.load(gt_file_path, allow_pickle=True) as gt_npz:
                    if "gts" in gt_npz.files:
                        masks = gt_npz["gts"]

        if masks is None:
            return None, None, None

        while volume.ndim > 3:
            if volume.shape[-1] == 1:
                volume = volume.squeeze(-1)
            else:
                volume = volume[..., 0]

        while masks.ndim > 3:
            if masks.shape[-1] == 1:
                masks = masks.squeeze(-1)
            else:
                masks = masks[..., 0]

        return volume, masks, text_prompts

    def get_item(self, idx: int):
        item_dict = {
            "volume": None,
            "annotations": {},
            "annotation_labels": {},
            "class_ids": [],
            "modality": None,
        }

        img_path = self.image_files[idx]
        subject_id = img_path.stem
        modality = self._infer_modality(img_path)
        item_dict["modality"] = modality if modality is not None else "Unknown"

        volume, masks, text_prompts = self._load_volume_and_mask(img_path)
        if volume is None or masks is None or text_prompts is None:
            return None, subject_id

        instance_label = int(
            getattr(self, "_last_official_instance_label", None)
            if getattr(self, "_last_official_instance_label", None) is not None
            else text_prompts.get("instance_label", 0)
        )
        item_dict["instance_label"] = instance_label
        item_dict["raw_masks"] = masks
        item_dict["spacing"] = getattr(self, "_last_spacing", np.array([1.0, 1.0, 1.0]))
        prompt_items = [
            (label, text_prompt)
            for label, text_prompt in text_prompts.items()
            if label not in ("instance_label", "background")
        ]
        if self.first_prompt_only and len(prompt_items) > 0:
            prompt_items = prompt_items[:1]

        class_ids = []
        for label, text_prompt in prompt_items:
            try:
                label_int = int(label)
            except (TypeError, ValueError):
                continue
            class_ids.append(label_int)

            if isinstance(text_prompt, list):
                text_prompt = text_prompt[0]
            text_prompt = str(text_prompt)

            if instance_label == 1:
                this_mask = (masks > 0).astype(np.uint8)
            else:
                this_mask = (masks == label_int).astype(np.uint8)

            if self.gt_present_only and this_mask.sum() == 0:
                continue
            item_dict["annotations"][text_prompt] = this_mask
            item_dict["annotation_labels"][text_prompt] = label_int
        official_class_ids = getattr(self, "_last_official_class_ids", None)
        item_dict["class_ids"] = (
            list(official_class_ids)
            if official_class_ids is not None
            else sorted(set(class_ids))
        )

        if len(item_dict["annotations"]) == 0:
            return None, subject_id

        item_dict["volume"] = volume
        return item_dict, subject_id
