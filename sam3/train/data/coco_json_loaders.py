# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import json
from collections import defaultdict
from typing import Any, Dict, List, Tuple
import random
import torch
from pycocotools import mask as mask_util


# ============================================================================
# Utility Functions
# ============================================================================

def make_attribute_code(modality: str) -> int:
    """Map a modality name to an integer code (CT=0, MR=1, PET=2, ultrasound=3, microscopy=4)."""
    modality = modality.lower()
    if modality == "ct":
        return 0
    elif modality in {"mr", "mri"}:
        return 1
    elif modality == "pet":
        return 2
    elif modality in {"ultrasound", "us3d"}:
        return 3
    elif modality == 'microscopy':
        return 4
    else:
        raise ValueError("Invalid modality")


MODALITY_PROMPT_PREFIX = {
    "ct": "CT",
    "mr": "MR",
    "mri": "MR",
    "pet": "PET",
    "ultrasound": "ultrasound",
    "us3d": "ultrasound",
    "microscopy": "microscopy",
}


def get_modality_prompt_prefix(modality: str) -> str:
    key = modality.lower()
    if key not in MODALITY_PROMPT_PREFIX:
        raise ValueError(f"Unknown modality for prompt prefix: {modality!r}")
    return MODALITY_PROMPT_PREFIX[key]


def apply_modality_prompt_prefix(text: str, modality: str) -> str:
    """Prepend the modality token to a text prompt, e.g. ("liver", "ct") -> "CT liver"."""
    return f"{get_modality_prompt_prefix(modality)} {text}"

def convert_boxlist_to_normalized_tensor(box_list, image_width, image_height):
    """
    Converts a list of bounding boxes to a normalized PyTorch tensor.

    Args:
        box_list (list of list or tuples): Each box is [x_min, y_min, x_max, y_max].
        image_width (int or float): Width of the image.
        image_height (int or float): Height of the image.

    Returns:
        torch.Tensor: Normalized tensor of shape (N, 4), values in [0, 1].
    """
    boxes = torch.tensor(box_list, dtype=torch.float32)
    boxes[:, [0, 2]] /= image_width  # x_min, x_max
    boxes[:, [1, 3]] /= image_height  # y_min, y_max
    boxes = boxes.clamp(0, 1)
    return boxes


def load_coco_and_group_by_image(json_path: str, torch_serialize: bool = True, specific_modality: str = None) -> Tuple[Any, Dict[int, str]]:
    """
    Load COCO JSON file and group annotations by image.

    Args:
        json_path (str): Path to COCO JSON file.
        torch_serialize (bool): Wrap the grouped list in a TorchSerializedList to
            avoid copy-on-read memory growth in DataLoader workers.
        specific_modality (str, optional): Keep only images with this modality.

    Returns:
        Tuple of (grouped_data, cat_id_to_name, volume_categories).
        volume_categories maps volume_name -> list of category_ids present in that volume.
    """
    from .serialization_utils import TorchSerializedList

    with open(json_path, "r") as f:
        coco = json.load(f)

    if specific_modality == None:
        images = {img["id"]: img for img in coco["images"]}
    else:
        images = {img["id"]: img for img in coco["images"] if img['modality'] == specific_modality}

    anns_by_image = defaultdict(list)
    for ann in coco["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)

    # Build volume_name -> set of category_ids for background negative sampling
    volume_cats = defaultdict(set)
    for image_id, img_info in images.items():
        vol = img_info.get("volume_name", "")
        for ann in anns_by_image.get(image_id, []):
            volume_cats[vol].add(ann["category_id"])
    volume_categories = {vol: sorted(cats) for vol, cats in volume_cats.items()}

    sorted_image_ids = sorted(images.keys())

    grouped = []
    for image_id in sorted_image_ids:
        image_info = images[image_id]
        grouped.append(
            {"image": image_info, "annotations": anns_by_image.get(image_id, [])}
        )

    cat_id_to_name = {cat["id"]: cat["name"] for cat in coco["categories"]}

    if torch_serialize:
        grouped = TorchSerializedList(grouped)

    return grouped, cat_id_to_name, volume_categories

def load_coco_and_group_by_annot(json_path: str) -> Tuple[Any, Dict[int, str]]:
    """Load a COCO JSON file as one entry per annotation: {"image": ..., "annotations": ann}."""
    from .serialization_utils import TorchSerializedList

    with open(json_path, "r") as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}

    annotations = [(ann["image_id"], ann) for ann in coco["annotations"]]

    grouped = []
    for image_id, ann in annotations:
        image_info = images[image_id]
        grouped.append(
            {"image": image_info, "annotations": ann}
        )

    cat_id_to_name = {cat["id"]: cat["name"] for cat in coco["categories"]}

    # Use TorchSerializedList for forkserver/spawn mode
    grouped = TorchSerializedList(grouped)

    return grouped, cat_id_to_name


def ann_to_rle(segm, im_info: Dict) -> Dict:
    """
    Convert annotation which can be polygons or uncompressed RLE to RLE.

    Args:
        segm: Segmentation data (polygon list or RLE dict)
        im_info (dict): Image info containing 'height' and 'width'

    Returns:
        RLE encoded segmentation
    """
    h, w = im_info["height"], im_info["width"]

    if isinstance(segm, list):
        # Polygon - merge all parts into one mask RLE code
        rles = mask_util.frPyObjects(segm, h, w)
        rle = mask_util.merge(rles)
    elif isinstance(segm["counts"], list):
        # Uncompressed RLE
        rle = mask_util.frPyObjects(segm, h, w)
    else:
        # Already RLE
        rle = segm

    return rle


# ============================================================================
# COCO Training API
# ============================================================================


class COCO_FROM_JSON:
    """
    COCO training API for loading box-only annotations from JSON.
    Groups all annotations per image and creates queries per category.
    """

    def __init__(
        self,
        annotation_file,
        prompts=None,
        include_negatives=True,
        category_chunk_size=None,
    ):
        """
        Initialize the COCO training API.

        Args:
            annotation_file (str): Path to COCO JSON annotation file
            prompts: Optional custom prompts for categories
            include_negatives (bool): Whether to include negative examples (categories with no instances)
        """
        self._raw_data, self._cat_idx_to_text, _ = load_coco_and_group_by_image(
            annotation_file
        )
        self._sorted_cat_ids = sorted(list(self._cat_idx_to_text.keys()))
        self.prompts = None
        self.include_negatives = include_negatives
        self.category_chunk_size = (
            category_chunk_size
            if category_chunk_size is not None
            else len(self._sorted_cat_ids)
        )
        self.category_chunks = [
            self._sorted_cat_ids[i : i + self.category_chunk_size]
            for i in range(0, len(self._sorted_cat_ids), self.category_chunk_size)
        ]
        if prompts is not None:
            prompts = eval(prompts)
            self.prompts = {}
            for loc_dict in prompts:
                self.prompts[int(loc_dict["id"])] = loc_dict["name"]
            assert len(self.prompts) == len(
                self._sorted_cat_ids
            ), "Number of prompts must match number of categories"

    def getDatapointIds(self):
        """Return all datapoint indices for training."""
        return list(range(len(self._raw_data) * len(self.category_chunks)))

    def loadQueriesAndAnnotationsFromDatapoint(self, idx):
        """
        Load queries and annotations for a specific datapoint.

        Args:
            idx (int): Datapoint index

        Returns:
            Tuple of (queries, annotations) lists
        """
        img_idx = idx // len(self.category_chunks)
        chunk_idx = idx % len(self.category_chunks)
        cat_chunk = self.category_chunks[chunk_idx]

        queries = []
        annotations = []

        query_template = {
            "id": None,
            "original_cat_id": None,
            "object_ids_output": None,
            "query_text": None,
            "query_processing_order": 0,
            "ptr_x_query_id": None,
            "ptr_y_query_id": None,
            "image_id": 0,  # Single image per datapoint
            "input_box": None,
            "input_box_label": None,
            "input_points": None,
            "is_exhaustive": True,
        }

        annot_template = {
            "image_id": 0,
            "bbox": None,  # Normalized bbox in xywh
            "area": None,  # Unnormalized area
            "segmentation": None,  # RLE encoded
            "object_id": None,
            "is_crowd": None,
            "id": None,
        }

        raw_annotations = self._raw_data[img_idx]["annotations"]
        image_info = self._raw_data[img_idx]["image"]
        width, height = image_info["width"], image_info["height"]

        # Group annotations by category
        cat_id_to_anns = defaultdict(list)
        for ann in raw_annotations:
            cat_id_to_anns[ann["category_id"]].append(ann)

        annotations_by_cat_sorted = [
            (cat_id, cat_id_to_anns[cat_id]) for cat_id in cat_chunk
        ]

        for cat_id, anns in annotations_by_cat_sorted:
            if len(anns) == 0 and not self.include_negatives:
                continue

            cur_ann_ids = []

            # Create annotations for this category
            for ann in anns:
                annotation = annot_template.copy()
                annotation["id"] = len(annotations)
                annotation["object_id"] = annotation["id"]
                annotation["is_crowd"] = ann["iscrowd"]

                normalized_boxes = convert_boxlist_to_normalized_tensor(
                    [ann["bbox"]], width, height
                )
                bbox = normalized_boxes[0]

                annotation["area"] = (bbox[2] * bbox[3]).item()
                annotation["bbox"] = bbox

                if (
                    "segmentation" in ann
                    and ann["segmentation"] is not None
                    and ann["segmentation"] != []
                ):
                    annotation["segmentation"] = ann_to_rle(
                        ann["segmentation"], im_info=image_info
                    )

                annotations.append(annotation)
                cur_ann_ids.append(annotation["id"])

            # Create query for this category
            query = query_template.copy()
            query["id"] = len(queries)
            query["original_cat_id"] = cat_id
            query["query_text"] = (
                self._cat_idx_to_text[cat_id]
                if self.prompts is None
                else self.prompts[cat_id]
            )
            query["object_ids_output"] = cur_ann_ids
            queries.append(query)

        return queries, annotations

    def loadImagesFromDatapoint(self, idx):
        """
        Load image information for a specific datapoint.

        Args:
            idx (int): Datapoint index

        Returns:
            List containing image info dict
        """
        img_idx = idx // len(self.category_chunks)
        img_data = self._raw_data[img_idx]["image"]
        images = [
            {
                "id": 0,
                "file_name": img_data["file_name"],
                "original_img_id": img_data["id"],
                "coco_img_id": img_data["id"],
            }
        ]
        return images


class EASY_COCO_FROM_JSON:
    """
    COCO training API with one datapoint per annotation: each datapoint is a
    single image with a single query for that annotation's category.
    """

    def __init__(
        self,
        annotation_file,
    ):
        """
        Initialize the COCO training API.

        Args:
            annotation_file (str): Path to COCO JSON annotation file
        """
        self._raw_image_group_data, _, _ = load_coco_and_group_by_image(
            annotation_file
        )

        self._raw_data, self._cat_idx_to_text = load_coco_and_group_by_annot(
            annotation_file
        )

    def getDatapointIds(self):
        """Return all datapoint indices for training."""
        return list(range(len(self._raw_data)))

    def loadQueriesAndAnnotationsFromDatapoint(self, idx):
        """
        Load queries and annotations for a specific datapoint.

        Args:
            idx (int): Datapoint index

        Returns:
            Tuple of (queries, annotations) lists
        """

        query_template = {
            "id": None,
            "original_cat_id": None,
            "object_ids_output": [],
            "query_text": None,
            "query_processing_order": 0,
            "ptr_x_query_id": None,
            "ptr_y_query_id": None,
            "image_id": 0,  # Single image per datapoint
            "input_box": None,
            "input_box_label": None,
            "input_points": None,
            "is_exhaustive": True,
        }

        annot_template = {
            "image_id": 0,
            "bbox": None,  # Normalized bbox in xywh
            "area": None,  # Unnormalized area
            "segmentation": None,  # RLE encoded
            "object_id": None,
            "is_crowd": None,
            "id": None,
        }

        raw_annotation = self._raw_data[idx]["annotations"]
        image_info = self._raw_data[idx]["image"]
        width, height = image_info["width"], image_info["height"]

        annotation = annot_template.copy()
        annotation["id"] = 0
        # image_id indexes images within the datapoint, which holds a single image.
        annotation["image_id"] = 0
        annotation["object_id"] = 0
        annotation["is_crowd"] = raw_annotation["iscrowd"]

        normalized_boxes = convert_boxlist_to_normalized_tensor(
            [raw_annotation["bbox"]], width, height
        )
        bbox = normalized_boxes[0]

        annotation["area"] = (bbox[2] * bbox[3]).item()
        annotation["bbox"] = bbox

        if (
            "segmentation" in raw_annotation
            and raw_annotation["segmentation"] is not None
            and raw_annotation["segmentation"] != []
        ):
            annotation["segmentation"] = ann_to_rle(
                raw_annotation["segmentation"], im_info=image_info
            )

        query = query_template.copy()
        query["id"] = 0
        query["original_cat_id"] = raw_annotation["category_id"]
        query["query_text"] = self._cat_idx_to_text[raw_annotation["category_id"]]
        query["object_ids_output"] = [0]  # required by the collator

        return [query], [annotation]

    def loadImagesFromDatapoint(self, idx):
        """
        Load image information for a specific datapoint.

        Args:
            idx (int): Datapoint index

        Returns:
            List containing image info dict
        """
        img_data = self._raw_data[idx]["image"]
        images = [
            {
                "id": 0,
                "file_name": img_data["file_name"],
                "original_img_id": img_data["id"],
                "coco_img_id": img_data["id"],
            }
        ]
        return images

class INST_EASY_COCO_FROM_JSON:
    """
    COCO training API with one datapoint per image and one query per category
    present in that image. Images without annotations get a single negative
    query whose category is sampled from the categories annotated elsewhere in
    the same volume (falling back to all categories).

    Args:
        annotation_file (str): Path to COCO JSON annotation file. Images need a
            "modality" field; "volume_name" is used for negative sampling.
        max_total_anns (int): Max instances kept per category per image.
        use_modality (bool): Attach an integer modality code to each query.
        torch_serialize (bool): Store the grouped data in a TorchSerializedList.
        specific_modality (str, optional): Keep only images with this modality.
        use_modality_prefix (bool): Prepend the modality token (e.g. "CT") to
            each query text.
    """

    def __init__(self, annotation_file, max_total_anns=200, use_modality=False, torch_serialize: bool = True, specific_modality: str = None, use_modality_prefix: bool = False, **kwargs):
        self.annotation_file = annotation_file
        self.max_total_anns = max_total_anns
        self._raw_data, self._cat_idx_to_text, self._volume_categories = load_coco_and_group_by_image(
            annotation_file, torch_serialize=torch_serialize, specific_modality=specific_modality
        )
        self._use_modality = use_modality
        self._use_modality_prefix = use_modality_prefix
        self._sorted_cat_ids = sorted(self._cat_idx_to_text)

    def getDatapointIds(self):
        return list(range(len(self._raw_data)))

    def loadQueriesAndAnnotationsFromDatapoint(self, idx):
        query_template = {
            "id": None,
            "original_cat_id": None,
            "object_ids_output": [],
            "query_text": None,
            "query_processing_order": 0,
            "ptr_x_query_id": None,
            "ptr_y_query_id": None,
            "image_id": 0,  # Single image per datapoint
            "input_box": None,
            "input_box_label": None,
            "input_points": None,
            "is_exhaustive": True,
            "modality": None,
            "modality_code": None,
        }

        annot_template = {
            "image_id": 0,
            "bbox": None,  # Normalized bbox in xywh
            "area": None,  # Unnormalized area
            "segmentation": None,  # RLE encoded
            "object_id": None,
            "is_crowd": None,
            "id": None,
        }

        img_datum = self._raw_data[idx]
        image_info = img_datum["image"]
        raw_annotations = img_datum["annotations"]
        width, height = image_info["width"], image_info["height"]
        modality = image_info["modality"]
        if self._use_modality:
            modality_code = make_attribute_code(modality)
        else:
            modality_code = None

        anns_by_category = defaultdict(list)

        for ann in raw_annotations:
            anns_by_category[ann['category_id']].append(ann)

        final_queries = []
        final_annotations = []
        present_cat_ids = set(anns_by_category)

        # One query per category present in the image.
        for cat_id, category_anns in anns_by_category.items():
            current_target_ids = []

            if len(category_anns) > self.max_total_anns:
                category_anns = random.sample(category_anns, self.max_total_anns)

            for raw_ann in category_anns:
                annotation = annot_template.copy()

                annotation["id"] = len(final_annotations)
                annotation["object_id"] = annotation["id"]
                annotation["is_crowd"] = raw_ann["iscrowd"]

                normalized_boxes = convert_boxlist_to_normalized_tensor(
                    [raw_ann["bbox"]], width, height
                )
                annotation["bbox"] = normalized_boxes[0]
                annotation["area"] = raw_ann["area"]

                if "segmentation" in raw_ann:
                    if raw_ann["segmentation"] is not None and raw_ann["segmentation"] != []:
                        if raw_ann["segmentation"]["counts"] != "":
                            annotation["segmentation"] = ann_to_rle(
                                raw_ann["segmentation"], im_info=image_info
                            )

                final_annotations.append(annotation)
                current_target_ids.append(annotation["id"])

            query = query_template.copy()
            query["id"] = len(final_queries)
            query["original_cat_id"] = cat_id

            query_text = self._cat_idx_to_text[cat_id]
            if self._use_modality_prefix:
                query_text = apply_modality_prompt_prefix(query_text, modality)
            query["query_text"] = query_text

            query["object_ids_output"] = current_target_ids
            query["modality"] = modality
            query["modality_code"] = modality_code

            final_queries.append(query)

        # No annotations: add one negative query, preferring a category that is
        # annotated elsewhere in the same volume.
        if not final_queries:
            vol_name = image_info.get("volume_name", "")
            vol_cats = self._volume_categories.get(vol_name, [])
            if vol_cats:
                neg_cat = random.choice(vol_cats)
            else:
                neg_cat = random.choice(self._sorted_cat_ids)
            query = query_template.copy()
            query["id"] = 0
            query["original_cat_id"] = neg_cat
            neg_query_text = self._cat_idx_to_text[neg_cat]
            if self._use_modality_prefix:
                neg_query_text = apply_modality_prompt_prefix(neg_query_text, modality)
            query["query_text"] = neg_query_text
            query["object_ids_output"] = []
            query["modality"] = modality
            query["modality_code"] = modality_code
            final_queries.append(query)

        return final_queries, final_annotations

    def loadImagesFromDatapoint(self, idx):
        img_data = self._raw_data[idx]["image"]
        images = [
            {
                "id": 0,
                "file_name": img_data["file_name"],
                "original_img_id": img_data["id"],
                "coco_img_id": img_data["id"],
            }
        ]
        return images



# ============================================================================
# SAM3 Evaluation APIs
# ============================================================================


class SAM3_EVAL_API_FROM_JSON_NP:
    """
    SAM3 evaluation API for loading noun phrase queries from JSON.
    """

    def __init__(self, annotation_file):
        """
        Initialize the SAM3 evaluation API.

        Args:
            annotation_file (str): Path to SAM3 JSON annotation file
        """
        with open(annotation_file, "r") as f:
            data = json.load(f)
        self._image_data = data["images"]

    def getDatapointIds(self):
        """Return all datapoint indices."""
        return list(range(len(self._image_data)))

    def loadQueriesAndAnnotationsFromDatapoint(self, idx):
        """
        Load queries and annotations for a specific datapoint.

        Args:
            idx (int): Datapoint index

        Returns:
            Tuple of (queries, annotations) lists
        """
        cur_img_data = self._image_data[idx]
        queries = []
        annotations = []

        query_template = {
            "id": None,
            "original_cat_id": None,
            "object_ids_output": None,
            "query_text": None,
            "query_processing_order": 0,
            "ptr_x_query_id": None,
            "ptr_y_query_id": None,
            "image_id": 0,
            "input_box": None,
            "input_box_label": None,
            "input_points": None,
            "is_exhaustive": True,
        }

        # Create query
        query = query_template.copy()
        query["id"] = len(queries)
        query["original_cat_id"] = int(cur_img_data["queried_category"])
        query["query_text"] = cur_img_data["text_input"]
        query["object_ids_output"] = []
        queries.append(query)

        return queries, annotations

    def loadImagesFromDatapoint(self, idx):
        """
        Load image information for a specific datapoint.

        Args:
            idx (int): Datapoint index

        Returns:
            List containing image info dict
        """
        img_data = self._image_data[idx]
        images = [
            {
                "id": 0,
                "file_name": img_data["file_name"],
                "original_img_id": img_data["id"],
                "coco_img_id": img_data["id"],
            }
        ]
        return images

class SAM3_VIDEO_API_FROM_JSON_NP:
    """
    SAM3 video evaluation API for loading noun phrase queries from JSON.
    """

    def __init__(self, annotation_file):
        """
        Initialize the SAM3 video evaluation API.

        Args:
            annotation_file (str): Path to SAM3 video JSON annotation file
        """
        with open(annotation_file, "r") as f:
            data = json.load(f)

        assert "video_np_pairs" in data, "Incorrect data format"
        self._annotation_data = data["annotations"]

        # video_id -> str(category_id) -> list of annotations
        self._video_np_id_to_anns = defaultdict(dict)
        for annotation in self._annotation_data:
            if str(annotation["category_id"]) not in self._video_np_id_to_anns[annotation["video_id"]]:
                self._video_np_id_to_anns[annotation["video_id"]][str(annotation["category_id"])] = []
            self._video_np_id_to_anns[annotation["video_id"]][str(annotation["category_id"])].append(annotation)

        self._video_data = data["videos"]
        self._video_id_to_np_ids = defaultdict(list)
        self._cat_id_to_np = {}

        for cat_dict in data["categories"]:
            self._cat_id_to_np[cat_dict["id"]] = cat_dict["name"]

        for video_np_dict in data["video_np_pairs"]:
            self._video_id_to_np_ids[video_np_dict["video_id"]].append(
                video_np_dict["category_id"]
            )
            assert (
                self._cat_id_to_np[video_np_dict["category_id"]]
                == video_np_dict["noun_phrase"]
            ), "Category name does not match text input"

    def getDatapointIds(self):
        """Return all datapoint indices."""
        return list(range(len(self._video_data)))

    def loadQueriesAndAnnotationsFromDatapoint(self, idx):
        """
        Load queries and annotations for a specific video datapoint.

        Args:
            idx (int): Datapoint index

        Returns:
            Tuple of (queries, annotations) lists
        """
        cur_vid_data = self._video_data[idx]
        width, height = cur_vid_data["width"], cur_vid_data["height"]

        queries = []
        annotations = []

        query_template = {
            "id": None,
            "original_cat_id": None,
            "object_ids_output": None,
            "query_text": None,
            "query_processing_order": 0,
            "ptr_x_query_id": None,
            "ptr_y_query_id": None,
            "image_id": 0,
            "input_box": None,
            "input_box_label": None,
            "input_points": None,
            "is_exhaustive": True,
            "modality": None,
            "modality_code": None,
        }

        annot_template = {
            "image_id": 0,
            "bbox": None,  # Normalized bbox in xywh
            "area": None,  # Unnormalized area
            "segmentation": None,  # RLE encoded
            "object_id": None,
            "is_crowd": None,
            "id": None,
        }

        all_np_ids = self._video_id_to_np_ids[cur_vid_data["id"]]

        annot_idx = 0

        # One query per (frame, noun phrase).
        for np_id in all_np_ids:
            text_input = self._cat_id_to_np[np_id]
            anns = self._video_np_id_to_anns[cur_vid_data["id"]][str(np_id)]
            # A (video, category) pair can have several annotations; only the
            # first one is used.
            if len(anns) == 0:
                continue
            ann = anns[0]

            bboxes = ann['bboxes']

            annot_idx += 1
            for i, image_path in enumerate[Any](cur_vid_data["file_names"]):
                annotation = annot_template.copy()
                annotation['image_id'] = i
                annotation['id'] = len(annotations)
                annotation["object_id"] = annotation["id"]
                annotation["is_crowd"] = ann["iscrowd"]

                bbox = bboxes[i]
                normalized_box = convert_boxlist_to_normalized_tensor(
                    [bbox], width, height
                )
                current_bbox = normalized_box[0]

                annotation["bbox"] = current_bbox
                annotation["area"] = (current_bbox[2] * current_bbox[3]).item()

                if (
                    "segmentations" in ann
                    and ann["segmentations"] is not None
                    and ann["segmentations"] != []
                ):
                    current_segmentation = ann['segmentations'][i]
                    if current_segmentation is not None and current_segmentation != []:
                        if current_segmentation['counts'] != "":
                            annotation["segmentation"] = ann_to_rle(
                                current_segmentation, im_info=cur_vid_data
                            )

                annotations.append(annotation)

                query = query_template.copy()
                query["id"] = len(queries)
                query["original_cat_id"] = np_id
                query["query_text"] = text_input
                query["image_id"] = i
                query["query_processing_order"] = i
                query["object_ids_output"] = [annotation["id"]]
                queries.append(query)

        return queries, annotations

    def loadImagesFromDatapoint(self, idx):
        """
        Load image information for a specific video datapoint.

        Args:
            idx (int): Datapoint index

        Returns:
            List containing image info dicts for all frames
        """
        video_data = self._video_data[idx]
        images = [
            {
                "id": i,
                "file_name": file_name,
                "original_img_id": video_data["id"],
                "coco_img_id": video_data["id"],
            }
            for i, file_name in enumerate(video_data["file_names"])
        ]
        return images


class SAM3_VIDEO_API_FROM_JSON_NP_SINGLE_NP:
    """
    SAM3 video API with one datapoint per annotation, i.e. per (video, noun
    phrase) pair, with one query per frame.
    """

    def __init__(self, annotation_file, use_modality_prefix: bool = False):
        """
        Initialize the SAM3 video API.

        Args:
            annotation_file (str): Path to SAM3 video JSON annotation file
            use_modality_prefix (bool): Prepend the modality token (e.g. "CT",
                "PET") to each query text, matching the prompt format used when
                the detector is trained with modality prefixes.
        """
        with open(annotation_file, "r") as f:
            data = json.load(f)
        self._annotation_data = data["annotations"]
        self._video_data = data["videos"]
        self._use_modality_prefix = use_modality_prefix

        self._video_id_to_video = {}

        for video_info in self._video_data:
            self._video_id_to_video[video_info["id"]] = video_info

        self._cat_id_to_np = {}

        for cat_dict in data["categories"]:
            self._cat_id_to_np[cat_dict["id"]] = cat_dict["name"]

    def getDatapointIds(self):
        """Return all datapoint indices."""
        return list(range(len(self._annotation_data)))

    def loadQueriesAndAnnotationsFromDatapoint(self, idx):
        cur_ann = self._annotation_data[idx]
        video_id = cur_ann["video_id"]
        video_info = self._video_id_to_video[video_id]
        width = video_info["width"]
        height = video_info["height"]

        queries = []
        annotations = []

        query_template = {
            "id": None,
            "original_cat_id": None,
            "object_ids_output": None,
            "query_text": None,
            "query_processing_order": 0,
            "ptr_x_query_id": None,
            "ptr_y_query_id": None,
            "image_id": 0,
            "input_box": None,
            "input_box_label": None,
            "input_points": None,
            "is_exhaustive": True,
            "modality": None,
            "modality_code": None
        }

        annot_template = {
            "image_id": 0,
            "bbox": None,  # Normalized bbox in xywh
            "area": None,  # Unnormalized area
            "segmentation": None,  # RLE encoded
            "object_id": None,
            "is_crowd": None,
            "id": None,
        }

        text_input = self._cat_id_to_np[cur_ann["category_id"]]
        if self._use_modality_prefix:
            # Frame file_names are expected to look like
            # "<split>_video/<modality>/<dataset>/<video>/<file>.jpg",
            # so path component [1] is the modality.
            modality = video_info["file_names"][0].split("/")[1]
            text_input = apply_modality_prompt_prefix(text_input, modality)
        bboxes = cur_ann["bboxes"]

        for i, image_path in enumerate(video_info["file_names"]):
            cur_ann_ids = []
            annotation = annot_template.copy()
            annotation['image_id'] = i
            annotation['id'] = len(annotations)
            annotation["object_id"] = annotation["id"]
            annotation["is_crowd"] = cur_ann["iscrowd"]

            bbox = bboxes[i]
            normalized_box = convert_boxlist_to_normalized_tensor(
                [bbox], width, height)
            current_bbox = normalized_box[0]

            annotation["bbox"] = current_bbox
            annotation["area"] = (current_bbox[2] * current_bbox[3]).item()

            if (
                "segmentations" in cur_ann
                and cur_ann["segmentations"] is not None
                and cur_ann["segmentations"] != []
            ):
                current_segmentation = cur_ann['segmentations'][i]
                if current_segmentation is not None and current_segmentation != []:
                    if current_segmentation['counts'] != "":
                        annotation["segmentation"] = ann_to_rle(
                            current_segmentation, im_info=video_info
                        )

            annotations.append(annotation)
            cur_ann_ids.append(annotation["id"])

            query = query_template.copy()
            query["id"] = len(queries)
            query["original_cat_id"] = cur_ann["category_id"]
            query["query_text"] = text_input
            query["image_id"] = i
            query["query_processing_order"] = i
            query["object_ids_output"] = cur_ann_ids
            queries.append(query)

        return queries, annotations

    def loadImagesFromDatapoint(self, idx):
        cur_ann = self._annotation_data[idx]
        video_id = cur_ann["video_id"]
        video_info = self._video_id_to_video[video_id]
        images = [
            {
                "id": i,
                "file_name": file_name,
                "original_img_id": video_info["id"],
                "coco_img_id": video_info["id"],
            }
            for i, file_name in enumerate(video_info["file_names"])
        ]
        return images


class SAM3_VEVAL_API_FROM_JSON_NP:
    """
    SAM3 video evaluation API for loading noun phrase queries from JSON.
    """

    def __init__(self, annotation_file):
        """
        Initialize the SAM3 video evaluation API.

        Args:
            annotation_file (str): Path to SAM3 video JSON annotation file
        """
        with open(annotation_file, "r") as f:
            data = json.load(f)

        assert "video_np_pairs" in data, "Incorrect data format"

        self._video_data = data["videos"]
        self._video_id_to_np_ids = defaultdict(list)
        self._cat_id_to_np = {}

        for cat_dict in data["categories"]:
            self._cat_id_to_np[cat_dict["id"]] = cat_dict["name"]

        for video_np_dict in data["video_np_pairs"]:
            self._video_id_to_np_ids[video_np_dict["video_id"]].append(
                video_np_dict["category_id"]
            )
            assert (
                self._cat_id_to_np[video_np_dict["category_id"]]
                == video_np_dict["noun_phrase"]
            ), "Category name does not match text input"

    def getDatapointIds(self):
        """Return all datapoint indices."""
        return list(range(len(self._video_data)))

    def loadQueriesAndAnnotationsFromDatapoint(self, idx):
        """
        Load queries and annotations for a specific video datapoint.

        Args:
            idx (int): Datapoint index

        Returns:
            Tuple of (queries, annotations) lists
        """
        cur_vid_data = self._video_data[idx]
        queries = []
        annotations = []

        query_template = {
            "id": None,
            "original_cat_id": None,
            "object_ids_output": None,
            "query_text": None,
            "query_processing_order": 0,
            "ptr_x_query_id": None,
            "ptr_y_query_id": None,
            "image_id": 0,
            "input_box": None,
            "input_box_label": None,
            "input_points": None,
            "is_exhaustive": True,
        }

        all_np_ids = self._video_id_to_np_ids[cur_vid_data["id"]]

        for np_id in all_np_ids:
            text_input = self._cat_id_to_np[np_id]

            for i, image_path in enumerate(cur_vid_data["file_names"]):
                query = query_template.copy()
                query["id"] = len(queries)
                query["original_cat_id"] = np_id
                query["query_text"] = text_input
                query["image_id"] = i
                query["query_processing_order"] = i
                query["object_ids_output"] = []
                queries.append(query)

        return queries, annotations

    def loadImagesFromDatapoint(self, idx):
        """
        Load image information for a specific video datapoint.

        Args:
            idx (int): Datapoint index

        Returns:
            List containing image info dicts for all frames
        """
        video_data = self._video_data[idx]
        images = [
            {
                "id": i,
                "file_name": file_name,
                "original_img_id": video_data["id"],
                "coco_img_id": video_data["id"],
            }
            for i, file_name in enumerate(video_data["file_names"])
        ]
        return images


import lmdb
import pickle
import json
import torch
from collections import defaultdict
from sam3.model.box_ops import box_xywh_to_xyxy

def ann_to_rle(segm, im_info):
    from pycocotools import mask as mask_utils
    if isinstance(segm, list):
        # Polygon to RLE
        h, w = im_info['height'], im_info['width']
        rles = mask_utils.frPyObjects(segm, h, w)
        rle = mask_utils.merge(rles)
    elif isinstance(segm['counts'], list):
        # Uncompressed RLE to Compressed RLE
        h, w = im_info['height'], im_info['width']
        rle = mask_utils.frPyObjects(segm, h, w)
    else:
        rle = segm
    return rle


class COCO_FROM_LMDB:
    """
    COCO_FROM_JSON equivalent that reads per-image records from an LMDB database.
    Metadata (categories, valid keys) is read from ``<lmdb_path>_meta.json``.
    """

    def __init__(
        self,
        lmdb_path,
        prompts=None,
        include_negatives=True,
        category_chunk_size=None,
        max_total_anns=200,
    ):
        self.lmdb_path = str(lmdb_path)
        self.max_total_anns = max_total_anns

        self.meta_json_path = self.lmdb_path + "_meta.json"
        print(f"Loading metadata from {self.meta_json_path}...")
        with open(self.meta_json_path, 'r') as f:
            self.meta = json.load(f)

        self._cat_idx_to_text = {
            cat['id']: cat['name'] for cat in self.meta['categories']
        }
        self._sorted_cat_ids = sorted(list(self._cat_idx_to_text.keys()))
        self.valid_keys = self.meta['valid_keys']
        self.num_images = len(self.valid_keys)

        self.prompts = None
        self.include_negatives = include_negatives

        self.category_chunk_size = (
            category_chunk_size
            if category_chunk_size is not None
            else len(self._sorted_cat_ids)
        )
        self.category_chunks = [
            self._sorted_cat_ids[i : i + self.category_chunk_size]
            for i in range(0, len(self._sorted_cat_ids), self.category_chunk_size)
        ]

        if prompts is not None:
            prompts = eval(prompts)
            self.prompts = {}
            for loc_dict in prompts:
                self.prompts[int(loc_dict["id"])] = loc_dict["name"]

        self.env = None

    def _get_env(self):
        if self.env is None:
            self.env = lmdb.open(
                self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False
            )
        return self.env

    def getDatapointIds(self):
        return list(range(self.num_images * len(self.category_chunks)))

    def _load_data_from_lmdb(self, img_idx):
        key = self.valid_keys[img_idx]
        env = self._get_env()
        with env.begin(write=False) as txn:
            byte_data = txn.get(key.encode('ascii'))
            if byte_data is None:
                raise ValueError(f"Key {key} not found in LMDB")
            data = pickle.loads(byte_data)
        return data

    def loadQueriesAndAnnotationsFromDatapoint(self, idx):
        img_idx = idx // len(self.category_chunks)
        chunk_idx = idx % len(self.category_chunks)
        cat_chunk = self.category_chunks[chunk_idx]

        raw_data = self._load_data_from_lmdb(img_idx)
        raw_annotations = raw_data["annotations"]
        image_info = raw_data["image_info"]
        width, height = image_info["width"], image_info["height"]

        valid_anns = [ann for ann in raw_annotations if ann["category_id"] in cat_chunk]

        if self.max_total_anns is not None and len(valid_anns) > self.max_total_anns:
            valid_anns = random.sample(valid_anns, self.max_total_anns)

        cat_id_to_anns = defaultdict(list)
        for ann in valid_anns:
            cat_id_to_anns[ann["category_id"]].append(ann)

        queries = []
        annotations = []

        query_template = {
            "id": None, "original_cat_id": None, "object_ids_output": None,
            "query_text": None, "query_processing_order": 0,
            "ptr_x_query_id": None, "ptr_y_query_id": None,
            "image_id": 0, "input_box": None, "input_box_label": None,
            "input_points": None, "is_exhaustive": True,
        }

        annot_template = {
            "image_id": 0, "bbox": None, "area": None, "segmentation": None,
            "object_id": None, "is_crowd": None, "id": None,
        }

        annotations_by_cat_sorted = [
            (cat_id, cat_id_to_anns[cat_id]) for cat_id in cat_chunk
        ]

        for cat_id, anns in annotations_by_cat_sorted:
            if len(anns) == 0:
                if not self.include_negatives:
                    continue

            cur_ann_ids = []

            for ann in anns:
                annotation = annot_template.copy()
                annotation["id"] = len(annotations)
                annotation["object_id"] = annotation["id"]
                annotation["is_crowd"] = ann["iscrowd"]

                bbox = torch.tensor(ann["bbox"], dtype=torch.float32)
                bbox[0] /= width
                bbox[1] /= height
                bbox[2] /= width
                bbox[3] /= height
                annotation["bbox"] = bbox
                annotation["area"] = (bbox[2] * bbox[3]).item()

                if "segmentation" in ann and ann["segmentation"]:
                    annotation["segmentation"] = ann_to_rle(
                        ann["segmentation"], im_info=image_info
                    )

                annotations.append(annotation)
                cur_ann_ids.append(annotation["id"])

            query = query_template.copy()
            query["id"] = len(queries)
            query["original_cat_id"] = cat_id
            query["query_text"] = (
                self._cat_idx_to_text[cat_id]
                if self.prompts is None
                else self.prompts[cat_id]
            )
            query["object_ids_output"] = cur_ann_ids
            queries.append(query)

        return queries, annotations

    def loadImagesFromDatapoint(self, idx):
        img_idx = idx // len(self.category_chunks)
        raw_data = self._load_data_from_lmdb(img_idx)
        img_data = raw_data["image_info"]
        images = [
            {
                "id": 0,
                "file_name": img_data["file_name"],
                "original_img_id": img_data["id"],
                "coco_img_id": img_data["id"],
            }
        ]
        return images
