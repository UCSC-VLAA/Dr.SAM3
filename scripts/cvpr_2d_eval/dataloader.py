"""COCO-format 2D loader: one image with the instance masks of every class name on it."""

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
from pycocotools import mask as mask_util

from sam3.train.data.coco_json_loaders import apply_modality_prompt_prefix

class InstanceMultiLabelCVPRDataLoaderForCOCOProcessedData:
    def __init__(self, val_path: str, val_annotation_path: str, modality: str = None, length: int = None, no_tumor = None, use_modality_prefix: bool = False):
        self.val_path = Path(val_path)
        if modality is not None:
            self.val_path = Path(val_path) / modality
        self.val_annotation_path = Path(val_annotation_path)
        self.no_tumor = no_tumor
        self.modality = modality
        self.use_modality_prefix = use_modality_prefix
        if use_modality_prefix and modality is None:
            raise ValueError("use_modality_prefix=True requires modality to be set")
        print(f"Loading annotations from {self.val_annotation_path}...")
        with open(self.val_annotation_path, 'r') as f:
            self.val_annotation_data = json.load(f)

        # ------------------------------------------------------------------
        # ------------------------------------------------------------------

        # 1. Category ID to Name Mapping (ID -> "Liver", "Tumor"...)
        self.cat_id_to_text = {}
        if 'categories' in self.val_annotation_data:
            for cat in self.val_annotation_data['categories']:
                text = cat['name']
                if self.use_modality_prefix:
                    text = apply_modality_prompt_prefix(text, self.modality)
                self.cat_id_to_text[cat['id']] = text

        # 2. Image ID to File Name Mapping (ID -> "Modality/Dataset/file.jpg")
        self.img_id_to_filename = {}
        self.filename_to_img_id = {}
        if 'images' in self.val_annotation_data:
            for img in self.val_annotation_data['images']:
                self.img_id_to_filename[img['id']] = img['file_name']
                self.filename_to_img_id[img['file_name']] = img['id']

        # 3. Grouping Annotations (Filename -> {Text: RLE})

        self.img_id_text_to_masks = defaultdict(dict)
        if 'annotations' in self.val_annotation_data:
            for ann in self.val_annotation_data['annotations']:
                image_id = ann['image_id']
                category_id = ann['category_id']
                text = self.cat_id_to_text[category_id]
                segmentation = ann['segmentation']
                instance_label = ann['instance_label']

                if self.no_tumor == True and instance_label != 0:
                    continue
                elif self.no_tumor == False and instance_label == 0:
                    continue
                elif self.no_tumor == None:
                    pass

                if text not in self.img_id_text_to_masks[image_id]:
                    self.img_id_text_to_masks[image_id][text] = []
                segmentation_mask = mask_util.decode(segmentation)
                self.img_id_text_to_masks[image_id][text].append(segmentation_mask)

        self.image_files = sorted(list(self.val_path.rglob("**/*.jpg")))
        known_files = set(self.img_id_to_filename.values())
        self.image_files = sorted([file for file in self.image_files if os.path.join(file.parent.parent.name, file.parent.name, file.name) in known_files])

        self.length = length if length is not None else len(self.image_files)

    def __len__(self):
        return self.length


    def normalize(self, slice_data: np.ndarray) -> np.ndarray:
        """Normalize to 0-255 range"""
        slice_data = np.nan_to_num(slice_data)
        low = np.percentile(slice_data, 0.5)
        high = np.percentile(slice_data, 99.5)

        if high > low:
            normalized = np.clip((slice_data - low) / (high - low) * 255, 0, 255)
        else:
            normalized = np.zeros_like(slice_data)

        return normalized.astype(np.uint8)

    def load_image(self, file_path: Path):
        """
        Output:
            - image_array: (H, W) numpy array
            - mask_dict: { 'Liver': [mask_arrays], 'Kidney': [mask_arrays], ... }
        """
        if isinstance(file_path, str):
            file_path = Path(file_path)

        # 1. Load the image
        image = Image.open(file_path).convert('L')
        image_array = np.array(image)

        while image_array.ndim > 2:
            if image_array.shape[-1] == 1:
                image_array = image_array.squeeze(-1)
            else:
                image_array = image_array[..., 0]

        # 2. Get the mask information of the corresponding file
        file_name = os.path.join(file_path.parent.parent.name, file_path.parent.name, file_path.name)
        img_id = self.filename_to_img_id[file_name]
        mask_dict = {}
        this_annot_dict =  self.img_id_text_to_masks[img_id]
        noun_phrases = this_annot_dict.keys()

        for noun_phrase in noun_phrases:
            mask_dict[noun_phrase] = this_annot_dict[noun_phrase]

        return image_array, mask_dict, True


    def get_item(self, idx: int, slice_idx: int = None, axis: int = 0) -> Tuple:
        """
        Get a single sample

        Returns:
            (item_dict, has_mask, subject_id)
        """
        item_dict = {
            'image_slice': None,
            'annotations': {}
        }


        img_path = self.image_files[idx]
        file_name = img_path.stem
        subject_id = file_name
        image_array, mask_dict, has_mask = self.load_image(img_path)

        if not has_mask:
            return item_dict, False, subject_id  # No mask found

        item_dict['image_slice'] = image_array
        item_dict['annotations'] = mask_dict

        return item_dict, True, subject_id
