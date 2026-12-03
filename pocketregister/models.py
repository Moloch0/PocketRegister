"""Public result records returned by PocketRegister alignments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray


Objective = Literal["rmsd", "tm"]


@dataclass(frozen=True, slots=True, eq=False)
class Alignment:
    """Rigid transform and source-to-target assignment.

    The transform convention is ``source @ rotation.T + translation``.
    Assignment is indexed by the original source; ``-1`` marks an unmatched
    source point. Nonnegative target indices are unique, so each target point
    is matched to at most one source point.
    """

    rotation: NDArray[np.float64]
    translation: NDArray[np.float64]
    assignment: NDArray[np.intp]


@dataclass(frozen=True, slots=True, eq=False)
class AlignmentResult:
    """Result of one RMSD- or TM-objective alignment."""

    objective: Objective
    rmsd: float
    tm_score: float | None
    loss: float
    matched_count: int
    elapsed_ns: int
    steps: int
    unique_assignments: int
    alignment: Alignment


@dataclass(frozen=True, slots=True, eq=False)
class PairAlignmentResult:
    """Columnar results for sparse indexed point-cloud pairs.

    ``preparation_elapsed_ns`` is the shared wall time used to prepare all
    referenced nodes. Each entry of ``elapsed_ns`` measures only that pair's
    alignment after preparation. Alignment arrays are ``None`` unless
    ``return_alignment=True`` was passed to
    :func:`pocketregister.align_pairs`. In that mode, ``rotation`` has
    shape ``(pair_count, 3, 3)``, ``translation`` has shape
    ``(pair_count, 3)``, and pair ``i``'s assignment is the slice between
    consecutive entries of ``assignment_offsets``.
    """

    objective: Objective
    rmsd: NDArray[np.float64]
    tm_score: NDArray[np.float64] | None
    loss: NDArray[np.float64]
    matched_count: NDArray[np.uint32]
    elapsed_ns: NDArray[np.int64]
    steps: NDArray[np.uint64]
    unique_assignments: NDArray[np.uint64]
    preparation_elapsed_ns: int
    rotation: NDArray[np.float64] | None
    translation: NDArray[np.float64] | None
    assignment: NDArray[np.intp] | None
    assignment_offsets: NDArray[np.uint64] | None


__all__ = ["Alignment", "AlignmentResult", "PairAlignmentResult"]
