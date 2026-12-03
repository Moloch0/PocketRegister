"""Rigid registration of unordered three-dimensional point sets."""

__version__ = "2026.12.3"

from .api import align, align_pairs
from .models import Alignment, AlignmentResult, PairAlignmentResult

__all__ = [
    "Alignment",
    "AlignmentResult",
    "PairAlignmentResult",
    "align",
    "align_pairs",
]
