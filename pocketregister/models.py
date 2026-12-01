"""Domain objects for rigid registration of unordered point clouds."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

ObjectiveKind = Literal["rmsd", "tm"]
InitializationMethod = Literal["profile", "gw"]
TMTransportSchedule = Literal["full", "skip_final", "rmsd_only"]
StopReason = Literal["converged", "budget", "numerical_failure"]


def _finite_number(name: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _nonnegative_number(name: str, value: Real) -> float:
    converted = _finite_number(name, value)
    if converted < 0:
        raise ValueError(f"{name} must be nonnegative")
    return converted


def _integer(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if not minimum <= value <= 2**31 - 1:
        raise ValueError(f"{name} must be in [{minimum}, {2**31 - 1}]")
    return int(value)


@dataclass(frozen=True, slots=True)
class Objective:
    """Mathematical loss model used to evaluate an alignment."""

    kind: ObjectiveKind = "rmsd"
    d0: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("rmsd", "tm"):
            raise ValueError("kind must be 'rmsd' or 'tm'")
        if self.kind == "tm":
            if self.d0 is None:
                raise ValueError("TM alignment requires d0")
            d0 = _finite_number("d0", self.d0)
            if d0 <= 0 or not 0 < d0 * d0 < math.inf:
                raise ValueError("d0 must be positive with a finite positive square")
            object.__setattr__(self, "d0", d0)
        elif self.d0 is not None:
            raise ValueError("d0 is only used with kind='tm'")


@dataclass(frozen=True, slots=True)
class Initialization:
    """How the first assignment and rigid transform are proposed."""

    method: InitializationMethod = "profile"
    profile_quantiles: int = 8
    gw_iterations: int = 5

    def __post_init__(self) -> None:
        if self.method not in ("profile", "gw"):
            raise ValueError("method must be 'profile' or 'gw'")
        object.__setattr__(self, "profile_quantiles", _integer(
            "profile_quantiles", self.profile_quantiles, 1))
        object.__setattr__(self, "gw_iterations", _integer(
            "gw_iterations", self.gw_iterations, 0))


@dataclass(frozen=True, slots=True)
class TransportOptions:
    """Entropy-regularized transport refinement followed by exact closure."""

    anneal_scale: bool = True
    epsilon: float = 1.0
    transform_iterations: int = 8
    sinkhorn_iterations: int = 30
    closure_iterations: int = 8
    marginal_tolerance: float = 1e-6
    transform_tolerance: float = 1e-5
    loss_tolerance: float = 1e-8
    tm_schedule: TMTransportSchedule = "full"

    def __post_init__(self) -> None:
        if self.tm_schedule not in ("full", "skip_final", "rmsd_only"):
            raise ValueError("tm_schedule must be 'full', 'skip_final', or 'rmsd_only'")
        if not isinstance(self.anneal_scale, bool):
            raise TypeError("anneal_scale must be a bool")
        for name, minimum in (
            ("transform_iterations", 1), ("sinkhorn_iterations", 1),
            ("closure_iterations", 0),
        ):
            object.__setattr__(self, name, _integer(name, getattr(self, name), minimum))
        for name in ("epsilon", "marginal_tolerance", "transform_tolerance"):
            value = _finite_number(name, getattr(self, name))
            if value < 0 or (name == "epsilon" and value == 0):
                raise ValueError(f"{name} must be {'positive' if name == 'epsilon' else 'nonnegative'}")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "loss_tolerance", _nonnegative_number(
            "loss_tolerance", self.loss_tolerance))


@dataclass(frozen=True, slots=True)
class SearchOptions:
    """Numerical controls for the production four-PCA TM closure."""

    tm_mm_iterations: int = 8
    mm_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        object.__setattr__(self, "tm_mm_iterations", _integer(
            "tm_mm_iterations", self.tm_mm_iterations, 0))
        object.__setattr__(self, "mm_tolerance", _nonnegative_number(
            "mm_tolerance", self.mm_tolerance))


@dataclass(frozen=True, slots=True)
class LandscapeOptions:
    """Budgets and tolerances for complete transform-landscape certification.

    Temperature, tolerances, split_gap_scale and sublevel_energy are in Å².
    Use ``None`` to disable a stopping tolerance or sublevel decoding.
    """

    temperature: float = 1.0
    optimum_tolerance: float | None = 0.05
    free_energy_tolerance: float | None = 0.05
    max_center_solves: int = 196
    max_splits: int = 96
    fair_interval: int = 8
    split_gap_scale: float = 1.0
    sublevel_energy: float | None = None
    minimum_mass: float = 0.04
    max_mode_refinements: int = 8
    refinement_iterations: int = 8
    refinement_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        for name in ("temperature", "split_gap_scale", "minimum_mass"):
            value = _finite_number(name, getattr(self, name))
            if value <= 0 or (name == "minimum_mass" and value > 1):
                raise ValueError(f"{name} must be positive (and at most 1 for minimum_mass)")
            object.__setattr__(self, name, value)
        for name in ("optimum_tolerance", "free_energy_tolerance", "sublevel_energy"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _nonnegative_number(name, value))
        for name, minimum in (
            ("max_center_solves", 0), ("max_splits", 0), ("fair_interval", 1),
            ("max_mode_refinements", 0), ("refinement_iterations", 0),
        ):
            object.__setattr__(self, name, _integer(name, getattr(self, name), minimum))
        object.__setattr__(self, "refinement_tolerance", _nonnegative_number(
            "refinement_tolerance", self.refinement_tolerance))


@dataclass(frozen=True, slots=True, eq=False)
class RigidTransform:
    """Rotation and translation with ``x' = x @ rotation.T + translation``."""

    rotation: NDArray[np.float64]
    translation: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class TransportStage:
    """One entropy-regularized assignment/transform refinement scale."""

    scale: float
    iterations: int
    sinkhorn_iterations: int
    marginal_error: float | None
    loss: float | None
    stop: StopReason


@dataclass(frozen=True, slots=True, eq=False)
class Alignment:
    """A rigid transform and partial injective source-to-target assignment.

    Search coverage may leave points unmatched on either side. Assignment is
    always restored to original source indexing, with unmatched source entries
    represented by ``-1``.
    """

    objective: Objective
    transform: RigidTransform
    assignment: NDArray[np.intp]
    rmsd: float
    tm_score: float | None
    loss: float
    transport_stages: tuple[TransportStage, ...]
    closure_iterations: int


class AssignmentQuery(NamedTuple):
    """One exact objective assignment evaluated at a candidate transform."""

    source: str
    priority: float | None
    transform_key: int
    assignment_id: int
    new_assignment: bool
    rmsd: float
    best_rmsd: float
    query_loss: float
    fitted_loss: float
    query_tm_score: float | None
    fitted_tm_score: float | None
    best_tm_score: float | None
    elapsed_ns: int


@dataclass(frozen=True, slots=True, eq=False)
class AlignmentSearch:
    """Best alignment and the committed prefix of exact assignment queries."""

    best: Alignment
    assignment_queries: int
    initialization_assignment_calls: int
    unique_assignments: int
    global_query_count: int
    heap_query_count: int
    profile_query_count: int
    initialization_ns: int
    profile_feature_ns: int
    profile_cost_ns: int
    profile_solve_ns: int
    profile_fit_ns: int
    assignment_ns: int
    assignment_cost_ns: int
    assignment_solve_ns: int
    assignment_score_ns: int
    proposal_ns: int
    proposal_priority_ns: int
    proposal_relaxation_ns: int
    annealed_candidate_count: int
    annealed_duplicate_count: int
    annealing_ns: int
    total_ns: int
    stop: Literal["converged", "closure_limit", "singleton", "numerical_failure"]
    queries: tuple[AssignmentQuery, ...]

    @property
    def pca_start_query_count(self) -> int:
        return int(bool(self.queries) and self.queries[0].source == "pca_start")


class RMSDClosureStep(NamedTuple):
    """One rotation-to-assignment-to-Horn step in an RMSD hard closure."""

    basin: int
    iteration: int
    rotation_key: int
    assignment_id: int
    rotation_cache_hit: bool
    assignment_cache_hit: bool
    repeated_assignment: bool
    query_loss: float
    fitted_loss: float
    query_rmsd: float
    fitted_rmsd: float


@dataclass(frozen=True, slots=True)
class RMSDBasin:
    """Summary of the deterministic hard closure from one pose."""

    index: int
    queries: int
    unique_assignments: int
    repeated_assignment_id: int
    best_loss: float
    best_rmsd: float


@dataclass(frozen=True, slots=True)
class RMSDRelaxationCandidate:
    """One optional relaxation proposal and its exact RMSD readout."""

    pca: int
    round: int
    parent_assignment_id: int
    source: str
    resolution: str
    rotation_key: int
    assignment_id: int
    query_loss: float
    fitted_loss: float
    accepted: bool


@dataclass(frozen=True, slots=True, eq=False)
class RMSDSearch:
    """Result of the production four-PCA RMSD hard closure."""

    best: Alignment
    best_pca: int
    best_stage: int
    best_source: str
    pca_candidates: int
    cross_seed_beam_size: int
    cross_seed_screening_queries: int
    profile_seed: bool
    profile_feature_ns: int
    profile_cost_ns: int
    profile_solve_ns: int
    profile_fit_ns: int
    relaxation_beam_size: int
    relaxation_rounds: int
    relaxation_expanded_states: int
    relaxation_candidates: int
    relaxation_dual_certificates: int
    relaxation_row_bijections: int
    relaxation_column_bijections: int
    relaxation_lsap_solves: int
    relaxation_accepted: int
    unique_rotations: int
    unique_assignments: int
    total_ns: int
    basins: tuple[RMSDBasin, ...]
    steps: tuple[RMSDClosureStep, ...]
    relaxation_trace: tuple[RMSDRelaxationCandidate, ...]


@dataclass(frozen=True, slots=True)
class AlignmentMode:
    """Mass interval of one sublevel component and its optional alignment."""

    mass: tuple[float, float]
    alignment: Alignment | None


@dataclass(frozen=True, slots=True)
class LandscapeCertificate:
    """Optimum, free-energy and alignment-mode bounds over rigid transforms."""

    best: Alignment
    energy: tuple[float, float]
    score: tuple[float, float]
    free_energy: tuple[float, float]
    optimum_tolerance_met: bool | None
    free_energy_met: bool | None
    center_solves: int
    cheap_centers: int
    splits: int
    fair_splits: int
    ambiguous_leaves: int
    modes: tuple[AlignmentMode, ...]


@dataclass(frozen=True, slots=True, eq=False)
class PairAlignmentScores:
    """Parallel alignment scores and diagnostic counts in input-pair order."""

    rmsd: NDArray[np.float64]
    tm_score: NDArray[np.float64] | None
    loss: NDArray[np.float64]
    sinkhorn_iterations: NDArray[np.uint64]
    budget_stages: NDArray[np.uint8]
    numerical_failure_stages: NDArray[np.uint8]


__all__ = [
    "Alignment",
    "AlignmentMode",
    "AlignmentSearch",
    "AssignmentQuery",
    "Initialization",
    "LandscapeCertificate",
    "LandscapeOptions",
    "Objective",
    "PairAlignmentScores",
    "RigidTransform",
    "RMSDBasin",
    "RMSDClosureStep",
    "RMSDRelaxationCandidate",
    "RMSDSearch",
    "SearchOptions",
    "TransportOptions",
    "TransportStage",
]
