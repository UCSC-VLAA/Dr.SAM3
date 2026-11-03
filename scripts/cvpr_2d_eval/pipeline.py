"""SAM3 image model wrapper for 2D detector evaluation on COCO-format slices."""

from typing import List, Optional

import numpy as np
import torch
from PIL import Image

from sam3.model.box_ops import box_xywh_to_cxcywh
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model


def normalize_bbox(bbox_xywh, img_w, img_h):
    normalized_bbox = bbox_xywh.clone()
    normalized_bbox[..., 0] /= img_w
    normalized_bbox[..., 1] /= img_h
    normalized_bbox[..., 2] /= img_w
    normalized_bbox[..., 3] /= img_h
    return normalized_bbox


class CVPRImagePipeline:
    def __init__(self, model_checkpoint: Optional[str] = None, img_size=1008):
        """Load the SAM3 image model.

        Args:
            model_checkpoint: fine-tuned detector checkpoint (None: base SAM3 from Hugging Face).
            img_size: input resolution (504 for Dr.SAM3).
        """
        print("Loading SAM3 model...")
        self.model = build_sam3_image_model(checkpoint_path=model_checkpoint, load_from_HF=True, img_size=img_size)
        self.processor = Sam3Processor(self.model, resolution=img_size, confidence_threshold=0.5)
        print("Model loaded successfully!")

    @staticmethod
    def normalize_slice(slice_data: np.ndarray, percentile_low: float = 1.0, percentile_high: float = 99.0) -> np.ndarray:
        """Clip to the given percentiles and scale to uint8 (non-finite values become 0)."""
        slice_data = np.nan_to_num(slice_data, nan=0.0, posinf=0.0, neginf=0.0)
        low = np.percentile(slice_data, percentile_low)
        high = np.percentile(slice_data, percentile_high)
        if high > low:
            normalized = np.clip((slice_data - low) / (high - low) * 255, 0, 255)
        else:
            normalized = np.zeros_like(slice_data)
        return normalized.astype(np.uint8)

    def process_slice(self, slice_data: np.ndarray,
                      text_prompt: str,
                      normalize: bool = True,
                      use_bbox_geometric: bool = False,
                      box_input_xywh: List[List[float]] = None,
                      label: bool = True,
                      rgb_mode: str = "repeat") -> dict:
        """Segment one 2D slice with a text prompt.

        Args:
            slice_data: 2D array.
            text_prompt: class name, e.g. "CT Liver".
            normalize: apply percentile normalization first.
            use_bbox_geometric: also give the model box prompts (``box_input_xywh``, pixel XYWH).
            label: positive (True) or negative (False) box label.
            rgb_mode: "repeat" stacks the grayscale slice three times; "pil" uses PIL's RGB conversion.

        Returns:
            (processor output with masks, boxes and scores, the PIL image fed to the model)
        """
        slice_norm = self.normalize_slice(slice_data) if normalize else slice_data.astype(np.uint8)
        if rgb_mode == "repeat":
            pil_image = Image.fromarray(np.stack([slice_norm] * 3, axis=-1))
        elif rgb_mode == "pil":
            pil_image = Image.fromarray(slice_norm).convert("RGB")
        else:
            raise ValueError(f"Unknown rgb_mode: {rgb_mode}")

        inference_state = self.processor.set_image(pil_image)
        if use_bbox_geometric:
            if "geometric_prompt" not in inference_state:
                inference_state["geometric_prompt"] = self.processor.model._get_dummy_prompt()
            width, height = pil_image.size
            box_input_cxcywh = box_xywh_to_cxcywh(box_input_xywh)
            norm_box_cxcywh = normalize_bbox(box_input_cxcywh, width, height).flatten().tolist()
            boxes = torch.tensor(norm_box_cxcywh, device="cuda", dtype=torch.float32).view(-1, 1, 4)
            labels = torch.tensor([label], device="cuda", dtype=torch.bool).view(1, 1).repeat(boxes.shape[0], 1)
            inference_state["geometric_prompt"].append_boxes(boxes, labels)

        output = self.processor.set_text_prompt(state=inference_state, prompt=text_prompt)
        return output, pil_image
