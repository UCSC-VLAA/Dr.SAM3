"""
Lightweight process-local context for per-batch modality metadata.

``Sam3Image.forward`` stores the batch's modality codes here before running the
model and clears them afterwards, so modules can read them with
``VeRAContext.get_modality_codes()`` without threading them through every call.
"""

from __future__ import annotations

from typing import Optional

import torch


class VeRAContext:
    _modality_codes: Optional[torch.Tensor] = None

    @classmethod
    def set_modality_codes(cls, modality_codes: Optional[torch.Tensor]) -> None:
        cls._modality_codes = modality_codes

    @classmethod
    def get_modality_codes(cls) -> Optional[torch.Tensor]:
        return cls._modality_codes

    @classmethod
    def clear(cls) -> None:
        cls._modality_codes = None
