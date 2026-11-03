"""Manifest-based preparation of the external benchmarks (LiQA, CETUS, QUADRA_HC, RAOS-Real)."""

from .convert import convert_manifest
from .protocols import PROTOCOLS

__all__ = ["PROTOCOLS", "convert_manifest"]
