"""Public alignment entry points for rigid point-set registration."""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._native import _core
from .models import Alignment, AlignmentResult, PairAlignmentResult


Objective = Literal["rmsd", "tm"]
Relaxation = bool | Literal["auto"]


def align(
    source: ArrayLike,
    target: ArrayLike,
    *,
    objective: Objective = "rmsd",
    coverage: float | None = None,
    d0: float | None = None,
    relaxation: Relaxation = "auto",
    beam_size: int = 1,
    profile_seed: bool = False,
    pca_seeds: int = 4,
    tm_iterations: int = 8,
    tolerance: float = 1e-8,
) -> AlignmentResult:
    """Align one pair of point sets under the RMSD or TM objective.

    ``source`` and ``target`` must have shape ``(N, 3)`` and may have
    different lengths. Coordinates are converted to C-contiguous float32.
    ``coverage=None`` matches every point in the smaller cloud. Explicit
    coverage matches ``ceil(coverage * max(source_count, target_count))``
    points and must be feasible for the smaller cloud.
    """
    options = _options(
        objective=objective,
        coverage=coverage,
        d0=d0,
        relaxation=relaxation,
        beam_size=beam_size,
        profile_seed=profile_seed,
        pca_seeds=pca_seeds,
        tm_iterations=tm_iterations,
        tolerance=tolerance,
    )
    values = _core.align(_coordinates(source), _coordinates(target), options)
    return _alignment_result(values)


def align_pairs(
    coordinates: ArrayLike,
    offsets: ArrayLike,
    pairs: ArrayLike,
    *,
    objective: Objective = "rmsd",
    coverage: float | None = None,
    d0: float | None = None,
    relaxation: Relaxation = "auto",
    beam_size: int = 1,
    profile_seed: bool = False,
    pca_seeds: int = 4,
    tm_iterations: int = 8,
    tolerance: float = 1e-8,
    num_threads: int = 8,
    return_alignment: bool = False,
) -> PairAlignmentResult:
    """Align indexed point-cloud pairs stored in flat sparse form.

    ``coordinates`` is converted to C-contiguous float32.
    ``coordinates[offsets[i]:offsets[i + 1]]`` is node ``i``. Each row of
    ``pairs`` contains a source and target node index. Results follow pair
    order. By default only scores and alignment statistics are returned. With
    ``return_alignment=True``, rotations, translations, and flat assignments
    with assignment offsets are included as well.
    """
    options = _options(
        objective=objective,
        coverage=coverage,
        d0=d0,
        relaxation=relaxation,
        beam_size=beam_size,
        profile_seed=profile_seed,
        pca_seeds=pca_seeds,
        tm_iterations=tm_iterations,
        tolerance=tolerance,
    )
    threads = _integer("num_threads", num_threads, minimum=-1)
    if not isinstance(return_alignment, bool):
        raise TypeError("return_alignment must be a bool")
    values = _core.align_pairs(
        _coordinates(coordinates),
        _indices(offsets, "offsets"),
        _indices(pairs, "pairs"),
        options,
        threads,
        return_alignment,
    )
    return PairAlignmentResult(**values)


def _alignment_result(values: dict) -> AlignmentResult:
    alignment = Alignment(
        rotation=values.pop("rotation"),
        translation=values.pop("translation"),
        assignment=values.pop("assignment"),
    )
    return AlignmentResult(alignment=alignment, **values)


def _options(
    *,
    objective: Objective,
    coverage: float | None,
    d0: float | None,
    relaxation: Relaxation,
    beam_size: int,
    profile_seed: bool,
    pca_seeds: int,
    tm_iterations: int,
    tolerance: float,
) -> dict[str, object]:
    objective = _objective(objective)
    coverage = _optional_real("coverage", coverage)
    if coverage is not None and not 0 < coverage <= 1:
        raise ValueError("coverage must satisfy 0 < coverage <= 1")

    if isinstance(relaxation, str) and relaxation == "auto":
        native_relaxation = None
    elif isinstance(relaxation, bool):
        native_relaxation = relaxation
    else:
        raise TypeError("relaxation must be a bool or 'auto'")
    beam_size = _integer("beam_size", beam_size, minimum=1)
    if not isinstance(profile_seed, bool):
        raise TypeError("profile_seed must be a bool")
    pca_seeds = _integer("pca_seeds", pca_seeds, minimum=1, maximum=4)
    tm_iterations = _integer("tm_iterations", tm_iterations, minimum=0)
    tolerance = _real("tolerance", tolerance)
    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")

    if objective == "rmsd":
        _reject_set("d0", d0, objective)
        _reject_nondefault("tm_iterations", tm_iterations, 8, objective)
        _reject_nondefault("tolerance", tolerance, 1e-8, objective)
        return {
            "objective": objective,
            "coverage": coverage,
            "d0": None,
            "relaxation": native_relaxation,
            "beam_size": beam_size,
            "profile_seed": profile_seed,
            "pca_seeds": pca_seeds,
            "tm_iterations": 8,
            "tolerance": 1e-8,
        }

    _reject_nondefault("relaxation", relaxation, "auto", objective)
    _reject_nondefault("beam_size", beam_size, 1, objective)
    _reject_nondefault("profile_seed", profile_seed, False, objective)
    _reject_nondefault("pca_seeds", pca_seeds, 4, objective)
    if d0 is None:
        raise ValueError("d0 is required for objective='tm'")
    d0 = _real("d0", d0)
    d0_squared = d0 * d0
    if d0 <= 0 or d0_squared <= 0 or not math.isfinite(d0_squared):
        raise ValueError("d0 must be positive with a finite positive square")
    return {
        "objective": objective,
        "coverage": coverage,
        "d0": d0,
        "relaxation": None,
        "beam_size": 1,
        "profile_seed": False,
        "pca_seeds": 4,
        "tm_iterations": tm_iterations,
        "tolerance": tolerance,
    }


def _objective(value: str) -> Objective:
    if not isinstance(value, str):
        raise TypeError("objective must be 'rmsd' or 'tm'")
    if value not in ("rmsd", "tm"):
        raise ValueError("objective must be 'rmsd' or 'tm'")
    return value


def _reject_set(name: str, value: object, objective: str) -> None:
    if value is not None:
        raise ValueError(f"{name} is not used with objective={objective!r}")


def _reject_nondefault(
    name: str, value: object, default: object, objective: str
) -> None:
    if value != default:
        raise ValueError(f"{name} is not used with objective={objective!r}")


def _real(name: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _optional_real(name: str, value: Real | None) -> float | None:
    return None if value is None else _real(name, value)


def _integer(
    name: str,
    value: int,
    *,
    minimum: int,
    maximum: int = 2**31 - 1,
) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return int(value)


def _indices(values: ArrayLike, name: str) -> NDArray[np.int64]:
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise TypeError(f"{name} must have an integer dtype")
    if array.dtype.kind == "u" and array.size and int(array.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} contains an index outside the int64 range")
    return np.require(array, dtype=np.int64, requirements=["C", "A"])


def _coordinates(values: ArrayLike) -> NDArray[np.float32]:
    coordinates = np.asarray(values)
    if np.iscomplexobj(coordinates):
        raise ValueError("coordinates must be real")
    return np.require(coordinates, dtype=np.float32, requirements=["C", "A"])


__all__ = ["align", "align_pairs"]
