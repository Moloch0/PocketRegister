"""Rigid registration flows for unordered three-dimensional point clouds."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import math
from numbers import Integral, Real
import os
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._native import _core, require
from .models import (
    Alignment,
    AlignmentMode,
    AlignmentSearch,
    AssignmentQuery,
    Initialization,
    LandscapeCertificate,
    LandscapeOptions,
    Objective,
    PairAlignmentScores,
    RigidTransform,
    RMSDBasin,
    RMSDClosureStep,
    RMSDRelaxationCandidate,
    RMSDSearch,
    SearchOptions,
    TransportOptions,
    TransportStage,
)


RMSD_RELAXATION_METHODS = (
    "row",
    "column",
    "mutual",
    "collision_balanced",
)


def search(
    source: ArrayLike,
    target: ArrayLike,
    *,
    objective: Literal["rmsd", "tm"] = "rmsd",
    coverage: float | None = None,
    d0: float | None = None,
    relaxation: bool | None = None,
    beam_size: int | None = None,
    profile_seed: bool | None = None,
    pca_seeds: int | None = None,
    cross_seed_beam_size: int | None = None,
    tm_iterations: int | None = None,
    tolerance: float | None = None,
) -> RMSDSearch | AlignmentSearch:
    """Search one rigid registration under an RMSD or TM objective.

    ``objective`` selects the optimization target. Shared input and coverage
    semantics are identical for both objectives. Parameters that only apply to
    the other objective are rejected instead of being silently ignored.
    """
    objective = _objective_name(objective)
    if objective == "rmsd":
        _reject_set("d0", d0, objective)
        _reject_set("tm_iterations", tm_iterations, objective)
        _reject_set("tolerance", tolerance, objective)
        return _search_rmsd(
            source,
            target,
            coverage=coverage,
            relaxation=relaxation,
            beam_size=1 if beam_size is None else beam_size,
            profile_seed=False if profile_seed is None else profile_seed,
            pca_seeds=4 if pca_seeds is None else pca_seeds,
            cross_seed_beam_size=cross_seed_beam_size,
        )

    _reject_set("relaxation", relaxation, objective)
    _reject_set("beam_size", beam_size, objective)
    _reject_set("profile_seed", profile_seed, objective)
    _reject_set("pca_seeds", pca_seeds, objective)
    _reject_set("cross_seed_beam_size", cross_seed_beam_size, objective)
    if d0 is None:
        raise ValueError("d0 is required for objective='tm'")
    return _search_tm(
        source,
        target,
        coverage=coverage,
        d0=d0,
        tm_iterations=8 if tm_iterations is None else tm_iterations,
        tolerance=1e-8 if tolerance is None else tolerance,
    )


def search_pairs(
    coordinates: ArrayLike,
    offsets: ArrayLike,
    pairs: ArrayLike,
    *,
    objective: Literal["rmsd", "tm"] = "rmsd",
    coverage: float | None = None,
    d0: float | None = None,
    relaxation: bool | None = None,
    beam_size: int | None = None,
    profile_seed: bool | None = None,
    pca_seeds: int | None = None,
    cross_seed_beam_size: int | None = None,
    tm_iterations: int | None = None,
    tolerance: float | None = None,
    num_threads: int = 0,
) -> dict[str, NDArray | None]:
    """Search indexed point-cloud pairs stored in flat sparse form.

    ``coordinates[offsets[i]:offsets[i + 1]]`` is node ``i`` and each row of
    ``pairs`` contains two node indices. The returned arrays follow input-pair
    order. RMSD workloads use the native batch kernel whenever it has exactly
    the same semantics as :func:`search`; other workloads use parallel calls
    to the same single-pair implementation.
    """
    objective = _objective_name(objective)
    coordinates, offsets, pairs, source_counts, target_counts = _pair_problem(
        coordinates, offsets, pairs
    )
    threads = _thread_count(num_threads, len(pairs))

    if objective == "rmsd":
        _reject_set("d0", d0, objective)
        _reject_set("tm_iterations", tm_iterations, objective)
        _reject_set("tolerance", tolerance, objective)
        beam_size = 1 if beam_size is None else beam_size
        profile_seed = False if profile_seed is None else profile_seed
        pca_seeds = 4 if pca_seeds is None else pca_seeds
        effective_cross = _rmsd_parameters(
            relaxation, beam_size, profile_seed, pca_seeds,
            cross_seed_beam_size,
        )
        matched_counts = _pair_matched_counts(
            coverage, source_counts, target_counts
        )
        compatible = (
            not profile_seed
            and np.array_equal(source_counts, target_counts)
            and np.array_equal(matched_counts, source_counts)
        )
        effective_relaxation = compatible if relaxation is None else relaxation
        if effective_relaxation and not compatible:
            raise ValueError(
                "relaxation requires every pair to use complete equal-size matching"
            )
        if not effective_relaxation and beam_size != 1:
            raise ValueError("beam_size other than 1 requires relaxation=True")
        if len(pairs) == 0:
            return _pair_results([], objective)

        native_coverage = coverage
        if native_coverage is None and np.array_equal(source_counts, target_counts):
            native_coverage = 1.0
        if native_coverage is not None and not profile_seed:
            relaxation_mask = (
                (1 << len(RMSD_RELAXATION_METHODS)) - 1
                if effective_relaxation else 0
            )
            values = _native_function("search_rmsd_pairs")(
                coordinates,
                offsets,
                pairs,
                float(native_coverage),
                threads,
                pca_seeds,
                effective_cross,
                relaxation_mask,
                beam_size,
            )
            return {
                "rmsd": values["rmsd"],
                "tm_score": None,
                "loss": values["loss"],
                "elapsed_ns": values["elapsed_ns"],
                "matched_count": values["matched_count"],
                "steps": values["steps"],
                "unique_assignments": values["unique_assignments"],
            }
    else:
        _reject_set("relaxation", relaxation, objective)
        _reject_set("beam_size", beam_size, objective)
        _reject_set("profile_seed", profile_seed, objective)
        _reject_set("pca_seeds", pca_seeds, objective)
        _reject_set("cross_seed_beam_size", cross_seed_beam_size, objective)
        if d0 is None:
            raise ValueError("d0 is required for objective='tm'")
        Objective(kind="tm", d0=d0)
        SearchOptions(
            tm_mm_iterations=8 if tm_iterations is None else tm_iterations,
            mm_tolerance=1e-8 if tolerance is None else tolerance,
        )
        if len(pairs) == 0:
            return _pair_results([], objective)

    arguments = dict(
        objective=objective,
        coverage=coverage,
        d0=d0,
        relaxation=relaxation,
        beam_size=beam_size,
        profile_seed=profile_seed,
        pca_seeds=pca_seeds,
        cross_seed_beam_size=cross_seed_beam_size,
        tm_iterations=tm_iterations,
        tolerance=tolerance,
    )

    def run_pair(index: int):
        left, right = pairs[index]
        source = coordinates[offsets[left]:offsets[left + 1]]
        target = coordinates[offsets[right]:offsets[right + 1]]
        return search(source, target, **arguments)

    if len(pairs) == 0:
        results = []
    elif threads == 1:
        results = [run_pair(index) for index in range(len(pairs))]
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            results = list(pool.map(run_pair, range(len(pairs))))
    return _pair_results(results, objective)


def _align_transport(
    source: ArrayLike,
    target: ArrayLike,
    *,
    objective: Objective | None = None,
    initialization: Initialization | None = None,
    options: TransportOptions | None = None,
) -> Alignment:
    """Align equal-size clouds through transport and exact hard closure."""
    objective = _objective(objective)
    initialization = _initialization(initialization)
    options = _transport_options(options)
    _validate_transport(objective, options)
    values = _native_function("align_transport")(
        _coordinates(source), _coordinates(target), asdict(objective),
        asdict(initialization), asdict(options),
    )
    return _alignment(values, objective)


def _search_tm(
    source: ArrayLike,
    target: ArrayLike,
    *,
    coverage: float | None = None,
    d0: float,
    tm_iterations: int,
    tolerance: float,
) -> AlignmentSearch:
    objective = Objective(kind="tm", d0=d0)
    initialization = Initialization()
    options = SearchOptions(
        tm_mm_iterations=tm_iterations,
        mm_tolerance=tolerance,
    )
    values = asdict(options)
    source_coordinates, target_coordinates, swapped = _ordered_search_pair(
        source, target
    )
    matched_count = _coverage_count(
        coverage, len(source_coordinates), len(target_coordinates))
    result = _native_function("search")(
        source_coordinates, target_coordinates, asdict(objective),
        asdict(initialization), values, matched_count,
    )
    best_values = result.pop("best")
    if swapped:
        _reverse_alignment(best_values, len(target_coordinates))
    best = _alignment(best_values, objective)
    queries = tuple(AssignmentQuery(*query) for query in result.pop("queries"))
    return AlignmentSearch(best=best, queries=queries, **result)


def _search_rmsd(
    source: ArrayLike,
    target: ArrayLike,
    *,
    coverage: float | None = None,
    relaxation: bool | None = None,
    beam_size: int = 1,
    profile_seed: bool = False,
    pca_seeds: int = 4,
    cross_seed_beam_size: int | None = None,
) -> RMSDSearch:
    """Run the production four-PCA RMSD search.

    Both clouds are centered and all four proper relative sign choices between
    their eigenvalue-ordered PCA frames are used. Each pose enters exact
    squared-distance LSAP--Horn closure until an assignment repeats.
    For equal-size complete matching, the production default enables the four
    deterministic relaxation proposals with beam size 1 and retains the best
    first-round PCA branch (cross-seed beam size 1). Unequal-size or partial
    matching automatically uses hard closure because relaxation does not yet
    support those cases. Explicit ``relaxation=True`` remains strict and
    rejects an incompatible input; ``relaxation=False`` always disables it.
    ``profile_seed=True`` adds one distance-profile LSAP--Horn pose as an
    independent fifth hard-closure basin for controlled experiments.
    ``pca_seeds`` and ``cross_seed_beam_size`` expose controlled PCA-width
    experiments. The production default evaluates all four first-round PCA
    states and continues only the best branch.
    ``coverage=None`` matches every point in the smaller cloud. A supplied
    coverage selects exactly ``ceil(coverage * max_length)`` pairs at every
    closure query, while every input point remains eligible again at the next
    pose. The optional relaxation extension still requires complete equal-size
    matching.
    """
    effective_cross_seed_beam_size = _rmsd_parameters(
        relaxation,
        beam_size,
        profile_seed,
        pca_seeds,
        cross_seed_beam_size,
    )
    objective = Objective()
    source_coordinates, target_coordinates, swapped = _ordered_search_pair(
        source, target
    )
    matched_count = _coverage_count(
        coverage, len(source_coordinates), len(target_coordinates))
    relaxation_compatible = (
        not profile_seed
        and len(source_coordinates) == len(target_coordinates)
        and matched_count == len(source_coordinates)
    )
    effective_relaxation = (
        relaxation_compatible if relaxation is None else relaxation
    )
    if not effective_relaxation and beam_size != 1:
        raise ValueError("beam_size other than 1 requires relaxation=True")
    if effective_relaxation and len(source_coordinates) != len(target_coordinates):
        raise ValueError("relaxation requires equal point counts")
    if effective_relaxation and matched_count != len(source_coordinates):
        raise ValueError("relaxation requires all source points to be matched")
    relaxation_mask = (
        (1 << len(RMSD_RELAXATION_METHODS)) - 1
        if effective_relaxation else 0
    )
    values = _native_function("search_rmsd")(
        source_coordinates, target_coordinates, matched_count,
        relaxation_mask, beam_size,
        profile_seed, pca_seeds, effective_cross_seed_beam_size,
    )
    best_values = values.pop("best")
    if swapped:
        _reverse_alignment(best_values, len(target_coordinates))
    best = _alignment(best_values, objective)
    basins = tuple(RMSDBasin(**basin) for basin in values.pop("basins"))
    steps = tuple(RMSDClosureStep(*step) for step in values.pop("steps"))
    relaxation_trace = tuple(
        RMSDRelaxationCandidate(**candidate)
        for candidate in values.pop("relaxation_trace")
    )
    return RMSDSearch(
        best=best,
        basins=basins,
        steps=steps,
        relaxation_trace=relaxation_trace,
        **values,
    )


def _certify_landscape(
    source: ArrayLike,
    target: ArrayLike,
    *,
    objective: Objective | None = None,
    options: LandscapeOptions | None = None,
) -> LandscapeCertificate:
    """Certify an equal-size alignment landscape over compact rigid transforms."""
    objective = _objective(objective)
    options = _landscape_options(options)
    values = _native_function("certify_landscape")(
        _coordinates(source), _coordinates(target), asdict(objective), asdict(options),
    )
    best = _alignment(values.pop("best"), objective)
    modes = tuple(
        AlignmentMode(
            mass=mode["mass"],
            alignment=_alignment(mode["alignment"], objective)
            if mode["alignment"] is not None else None,
        )
        for mode in values.pop("modes")
    )
    return LandscapeCertificate(best=best, modes=modes, **values)


def _align_transport_pairs(
    coordinates: ArrayLike,
    offsets: ArrayLike,
    pairs: ArrayLike,
    *,
    objective: Objective | None = None,
    initialization: Initialization | None = None,
    options: TransportOptions | None = None,
    num_threads: int = 0,
) -> PairAlignmentScores:
    """Run :func:`align_transport` for indexed equal-size point-cloud pairs."""
    objective = _objective(objective)
    initialization = _initialization(initialization)
    options = _transport_options(options)
    _validate_transport(objective, options)
    return PairAlignmentScores(**_score_pairs(
        coordinates, offsets, pairs, objective, initialization, options, num_threads,
    ))


def _align_transport_pairs_rmsd_tm(
    coordinates: ArrayLike,
    offsets: ArrayLike,
    pairs: ArrayLike,
    *,
    tm_objective: Objective,
    initialization: Initialization | None = None,
    options: TransportOptions | None = None,
    num_threads: int = 0,
) -> tuple[PairAlignmentScores, PairAlignmentScores]:
    """Align each pair for RMSD and TM while sharing the transport prefix."""
    tm_objective = _objective(tm_objective)
    if tm_objective.kind != "tm":
        raise ValueError("tm_objective must have kind='tm'")
    initialization = _initialization(initialization)
    options = _transport_options(options)
    _validate_transport(tm_objective, options)
    rmsd, tm = _score_pairs(
        coordinates, offsets, pairs, tm_objective, initialization, options,
        num_threads, rmsd_tm=True,
    )
    return PairAlignmentScores(**rmsd), PairAlignmentScores(**tm)


def _search_rmsd_pairs(
    coordinates: ArrayLike,
    offsets: ArrayLike,
    pairs: ArrayLike,
    *,
    coverage: float,
    num_threads: int = 0,
    pca_seed_count: int = 4,
    cross_seed_beam_size: int = 1,
) -> dict[str, NDArray]:
    """Run production RMSD coverage search for indexed cloud pairs.

    Node centering, target axes, and PCA frames are prepared once per node;
    pair searches then run in parallel in the native OpenMP batch kernel.
    Coverage batches currently use hard exact-K closure without relaxation.
    The returned ``trace_offsets``, ``trace_fitted_rmsd``, and
    ``trace_query_count`` arrays encode the ragged per-pair hard-closure trace.
    ``pca_fitted_rmsd`` stores the four screening fits in implementation order.
    """
    if isinstance(coverage, bool) or not isinstance(coverage, Real):
        raise TypeError("coverage must be a real number")
    coverage = float(coverage)
    if not np.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError("coverage must satisfy 0 < coverage <= 1")
    if isinstance(num_threads, bool) or not isinstance(num_threads, Integral):
        raise TypeError("num_threads must be an integer")
    if not 0 <= num_threads <= 2**31 - 1:
        raise ValueError("num_threads must be in [0, 2147483647]")
    if isinstance(pca_seed_count, bool) or not isinstance(pca_seed_count, Integral):
        raise TypeError("pca_seed_count must be an integer")
    if not 1 <= pca_seed_count <= 4:
        raise ValueError("pca_seed_count must be in [1, 4]")
    if isinstance(cross_seed_beam_size, bool) or not isinstance(cross_seed_beam_size, Integral):
        raise TypeError("cross_seed_beam_size must be an integer")
    if not 1 <= cross_seed_beam_size <= pca_seed_count:
        raise ValueError("cross_seed_beam_size must be in [1, pca_seed_count]")
    return _native_function("search_rmsd_pairs")(
        _coordinates(coordinates), _indices(offsets, "offsets"),
        _indices(pairs, "pairs"), coverage, int(num_threads),
        int(pca_seed_count), int(cross_seed_beam_size), 0, 1,
    )


def _objective_name(value: str) -> Literal["rmsd", "tm"]:
    if not isinstance(value, str):
        raise TypeError("objective must be 'rmsd' or 'tm'")
    if value not in ("rmsd", "tm"):
        raise ValueError("objective must be 'rmsd' or 'tm'")
    return value


def _reject_set(name: str, value, objective: str) -> None:
    if value is not None:
        raise ValueError(f"{name} is not used with objective={objective!r}")


def _rmsd_parameters(
    relaxation: bool | None,
    beam_size: int,
    profile_seed: bool,
    pca_seeds: int,
    cross_seed_beam_size: int | None,
) -> int:
    if relaxation is not None and not isinstance(relaxation, bool):
        raise TypeError("relaxation must be a bool or None")
    if not isinstance(profile_seed, bool):
        raise TypeError("profile_seed must be a bool")
    if not isinstance(beam_size, int) or isinstance(beam_size, bool):
        raise TypeError("beam_size must be an int")
    if not isinstance(pca_seeds, int) or isinstance(pca_seeds, bool):
        raise TypeError("pca_seeds must be an int")
    if cross_seed_beam_size is not None and (
        not isinstance(cross_seed_beam_size, int)
        or isinstance(cross_seed_beam_size, bool)
    ):
        raise TypeError("cross_seed_beam_size must be an int or None")
    if beam_size < 1:
        raise ValueError("beam_size must be positive")
    if not 1 <= pca_seeds <= 4:
        raise ValueError("pca_seeds must be in [1, 4]")
    effective_cross = (
        pca_seeds if profile_seed else 1
    ) if cross_seed_beam_size is None else cross_seed_beam_size
    if not 1 <= effective_cross <= pca_seeds:
        raise ValueError("cross_seed_beam_size must be in [1, pca_seeds]")
    if relaxation is True and profile_seed:
        raise ValueError("profile_seed cannot be combined with relaxation")
    if profile_seed and (pca_seeds != 4 or effective_cross != 4):
        raise ValueError(
            "profile_seed requires the default four-PCA cross-seed width"
        )
    return effective_cross


def _pair_problem(
    coordinates: ArrayLike,
    offsets: ArrayLike,
    pairs: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], NDArray, NDArray]:
    coordinates = _coordinates(coordinates)
    offsets = _indices(offsets, "offsets")
    pairs = _indices(pairs, "pairs")
    if coordinates.ndim != 2 or coordinates.shape[1:] != (3,):
        raise ValueError("coordinates must have shape (total_points, 3)")
    if offsets.ndim != 1 or len(offsets) == 0:
        raise ValueError("offsets must have shape (nodes + 1,)")
    if pairs.ndim != 2 or pairs.shape[1:] != (2,):
        raise ValueError("pairs must have shape (pair_count, 2)")
    if offsets[0] != 0 or offsets[-1] != len(coordinates):
        raise ValueError("offsets must span the coordinate array")
    counts = np.diff(offsets)
    if np.any(counts <= 0):
        raise ValueError("offsets must describe nonempty nodes in increasing order")
    if pairs.size and (np.any(pairs < 0) or np.any(pairs >= len(counts))):
        raise ValueError("pairs contains an out-of-range node index")
    return coordinates, offsets, pairs, counts[pairs[:, 0]], counts[pairs[:, 1]]


def _pair_matched_counts(
    coverage: float | None,
    source_counts: NDArray,
    target_counts: NDArray,
) -> NDArray[np.int64]:
    if coverage is None:
        return np.minimum(source_counts, target_counts).astype(np.int64, copy=False)
    if isinstance(coverage, bool) or not isinstance(coverage, Real):
        raise TypeError("coverage must be a real number")
    coverage = float(coverage)
    if not math.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError("coverage must satisfy 0 < coverage <= 1")
    matched = np.ceil(
        coverage * np.maximum(source_counts, target_counts)
    ).astype(np.int64)
    invalid = matched > np.minimum(source_counts, target_counts)
    if np.any(invalid):
        index = int(np.flatnonzero(invalid)[0])
        raise ValueError(f"coverage is infeasible for pair {index}")
    return matched


def _thread_count(value: int, pair_count: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("num_threads must be an integer")
    if not 0 <= value <= 2**31 - 1:
        raise ValueError("num_threads must be in [0, 2147483647]")
    available = os.cpu_count() or 1
    requested = available if value == 0 else int(value)
    return max(1, min(requested, max(1, pair_count)))


def _pair_results(
    results: list[RMSDSearch | AlignmentSearch],
    objective: Literal["rmsd", "tm"],
) -> dict[str, NDArray | None]:
    alignments = [result.best for result in results]
    return {
        "rmsd": np.asarray([item.rmsd for item in alignments], dtype=np.float64),
        "tm_score": (
            np.asarray([item.tm_score for item in alignments], dtype=np.float64)
            if objective == "tm" else None
        ),
        "loss": np.asarray([item.loss for item in alignments], dtype=np.float64),
        "elapsed_ns": np.asarray(
            [result.total_ns for result in results], dtype=np.int64
        ),
        "matched_count": np.asarray(
            [np.count_nonzero(item.assignment >= 0) for item in alignments],
            dtype=np.uint32,
        ),
        "steps": np.asarray(
            [
                len(result.steps) if isinstance(result, RMSDSearch)
                else result.assignment_queries
                for result in results
            ],
            dtype=np.uint64,
        ),
        "unique_assignments": np.asarray(
            [result.unique_assignments for result in results], dtype=np.uint64
        ),
    }


def _alignment(values, objective: Objective) -> Alignment:
    transform = RigidTransform(**values.pop("transform"))
    stages = tuple(TransportStage(**stage) for stage in values.pop("transport_stages"))
    return Alignment(
        objective=objective, transform=transform, transport_stages=stages, **values)


def _ordered_search_pair(
    source: ArrayLike, target: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
    source_coordinates = _coordinates(source)
    target_coordinates = _coordinates(target)
    if (
        source_coordinates.ndim != 2
        or target_coordinates.ndim != 2
        or source_coordinates.shape[1:] != (3,)
        or target_coordinates.shape[1:] != (3,)
    ):
        raise ValueError("alignment coordinates must have shape (N, 3)")
    if len(source_coordinates) <= len(target_coordinates):
        return source_coordinates, target_coordinates, False
    return target_coordinates, source_coordinates, True


def _reverse_alignment(values: dict, source_count: int) -> None:
    transform = values["transform"]
    rotation = np.asarray(transform["rotation"])
    translation = np.asarray(transform["translation"])
    inverse_rotation = rotation.T.copy()
    transform["rotation"] = inverse_rotation
    transform["translation"] = -(inverse_rotation @ translation)

    reverse = np.full(source_count, -1, dtype=np.intp)
    assignment = np.asarray(values["assignment"], dtype=np.intp)
    matched = assignment >= 0
    reverse[assignment[matched]] = np.nonzero(matched)[0]
    values["assignment"] = reverse


def _coverage_count(
    coverage: float | None, source_count: int, target_count: int
) -> int:
    smaller = min(source_count, target_count)
    if coverage is None:
        return smaller
    if isinstance(coverage, bool) or not isinstance(coverage, Real):
        raise TypeError("coverage must be a real number")
    value = float(coverage)
    if not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError("coverage must satisfy 0 < coverage <= 1")
    matched_count = math.ceil(value * max(source_count, target_count))
    if matched_count > smaller:
        maximum = smaller / max(source_count, target_count)
        raise ValueError(
            f"coverage is infeasible for these point counts; maximum is {maximum}"
        )
    return matched_count


def _score_pairs(
    coordinates, offsets, pairs, objective, initialization, options, num_threads,
    *, rmsd_tm=False,
):
    if isinstance(num_threads, bool) or not isinstance(num_threads, Integral):
        raise TypeError("num_threads must be an integer")
    if not 0 <= num_threads <= 2**31 - 1:
        raise ValueError("num_threads must be in [0, 2147483647]")
    args = (
        _coordinates(coordinates), _indices(offsets, "offsets"),
        _indices(pairs, "pairs"), asdict(objective), asdict(initialization),
        asdict(options), int(num_threads),
    )
    name = "align_transport_pairs_rmsd_tm" if rmsd_tm else "align_transport_pairs"
    return _native_function(name)(*args)


def _objective(value: Objective | None) -> Objective:
    if value is None:
        return Objective()
    if not isinstance(value, Objective):
        raise TypeError("objective must be an Objective")
    return value


def _initialization(value: Initialization | None) -> Initialization:
    if value is None:
        return Initialization()
    if not isinstance(value, Initialization):
        raise TypeError("initialization must be an Initialization")
    return value


def _transport_options(value: TransportOptions | None) -> TransportOptions:
    if value is None:
        return TransportOptions()
    if not isinstance(value, TransportOptions):
        raise TypeError("options must be TransportOptions")
    return value


def _search_options(value: SearchOptions | None) -> SearchOptions:
    if value is None:
        return SearchOptions()
    if not isinstance(value, SearchOptions):
        raise TypeError("options must be SearchOptions")
    return value


def _landscape_options(value: LandscapeOptions | None) -> LandscapeOptions:
    if value is None:
        return LandscapeOptions()
    if not isinstance(value, LandscapeOptions):
        raise TypeError("options must be LandscapeOptions")
    return value


def _validate_transport(objective: Objective, options: TransportOptions) -> None:
    if objective.kind != "tm" and options.tm_schedule != "full":
        raise ValueError("tm_schedule is only used with a TM objective")
    if options.tm_schedule != "full" and not options.anneal_scale:
        raise ValueError("a shortened TM schedule requires scale annealing")
    if objective.kind == "tm" and options.anneal_scale and options.tm_schedule != "rmsd_only":
        _validate_scale(objective.d0, 4, "TM transport")


def _validate_scale(d0: float | None, multiplier: int, label: str) -> None:
    scale = multiplier * float(d0)
    if not np.isfinite(scale * scale):
        raise ValueError(f"d0 is too large for the {label} schedule")


def _native_function(name: str):
    require()
    namespace = getattr(_core, "alignment", None)
    function = getattr(namespace, name, None) if namespace is not None else None
    if function is None:
        raise RuntimeError(
            "the PocketRegister C++ core must be rebuilt for this alignment interface"
        )
    return function


def _indices(values: ArrayLike, name: str) -> NDArray[np.int64]:
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers")
    if array.dtype.kind == "u" and array.size and int(array.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} contains an index outside the int64 range")
    return np.require(array, dtype=np.int64, requirements=["C", "A"])


def _coordinates(values: ArrayLike) -> NDArray[np.float64]:
    coordinates = np.asarray(values)
    if np.iscomplexobj(coordinates):
        raise ValueError("coordinates must be real")
    return np.require(coordinates, dtype=np.float64, requirements=["C", "A"])


__all__ = [
    "search",
    "search_pairs",
]
