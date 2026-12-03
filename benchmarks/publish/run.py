"""Compare pair-wise and sparse-batch PocketRegister APIs on one cohort."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import socket
import sys
from time import perf_counter

os.environ.setdefault("OMP_DYNAMIC", "FALSE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
POCKETREGISTER_ROOT = SCRIPT_DIR.parents[1]
PEPCLUST_ROOT = POCKETREGISTER_ROOT.parents[1]
POCKETCLUST_ROOT = PEPCLUST_ROOT / "pocketclust"
for source_root in (POCKETREGISTER_ROOT, POCKETCLUST_ROOT):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

import numpy as np

from pocketclust import read_database_coordinates
import pocketregister
from pocketregister import align, align_pairs
from pocketregister._native import _core


DEFAULT_DATABASE = (
    PEPCLUST_ROOT / "pocketclust/benchmarks/createdb/10k_run/database"
)
DEFAULT_WORKERS = 32
DEFAULT_THREADS = 32
DEFAULT_CAP_PER_LENGTH = 800
DEFAULT_SEED = 20261119
DEFAULT_EXPECTED_PAIRS = 88476
D0 = 0.5
FLOAT_ATOL = 1e-9
OBJECTIVES = ("rmsd", "tm")
FLOAT_FIELDS = ("rmsd", "loss")
INTEGER_FIELDS = ("matched_count", "steps", "unique_assignments")


_worker_coordinates = None
_worker_offsets = None


def group_nodes(offsets: np.ndarray) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = {}
    for node, size in enumerate(np.diff(offsets)):
        groups.setdefault(int(size), []).append(node)
    return groups


def pair_count(nodes: list[int]) -> int:
    return len(nodes) * (len(nodes) - 1) // 2


def sample_pairs(
    nodes: list[int], cap: int | None, seed: int, length: int
) -> list[tuple[int, int]]:
    count = len(nodes)
    possible = pair_count(nodes)
    if cap is None or possible <= cap:
        return list(combinations(nodes, 2))
    rng = np.random.default_rng(np.random.SeedSequence([seed, length]))
    ranks = np.sort(rng.choice(possible, size=cap, replace=False))
    rows = np.arange(count, dtype=np.int64)
    row_starts = rows * (2 * count - rows - 1) // 2
    first = np.searchsorted(row_starts, ranks, side="right") - 1
    second = first + 1 + ranks - row_starts[first]
    node_array = np.asarray(nodes)
    return list(zip(node_array[first].tolist(), node_array[second].tolist()))


def build_cohort(
    offsets: np.ndarray, cap_per_length: int | None, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    batches = {
        length: sample_pairs(nodes, cap_per_length, seed, length)
        for length, nodes in sorted(group_nodes(offsets).items())
        if len(nodes) > 1
    }
    lengths = np.repeat(
        np.fromiter(batches, dtype=np.int64),
        np.fromiter((len(batch) for batch in batches.values()), dtype=np.int64),
    )
    pairs = np.asarray(
        [pair for batch in batches.values() for pair in batch], dtype=np.int64
    ).reshape(-1, 2)
    return lengths, pairs


def cohort_sha256(lengths: np.ndarray, pairs: np.ndarray) -> str:
    digest = hashlib.sha256()
    for length, (left, right) in zip(lengths, pairs):
        digest.update(f"{int(left)},{int(right)},{int(length)}\n".encode())
    return digest.hexdigest()


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def objective_options(objective: str) -> dict[str, object]:
    if objective == "rmsd":
        return {"objective": "rmsd"}
    if objective == "tm":
        return {"objective": "tm", "d0": D0}
    raise ValueError(f"unsupported objective: {objective}")


def initialize_pair_worker(coordinates: np.ndarray, offsets: np.ndarray) -> None:
    global _worker_coordinates, _worker_offsets
    _worker_coordinates = coordinates
    _worker_offsets = offsets


def evaluate_pair(task: tuple[int, int, int, str]) -> tuple[int, dict[str, object]]:
    index, left, right, objective = task
    coordinates = _worker_coordinates
    offsets = _worker_offsets
    source = coordinates[offsets[left] : offsets[left + 1]]
    target = coordinates[offsets[right] : offsets[right + 1]]
    try:
        result = align(source, target, **objective_options(objective))
    except (TypeError, ValueError, RuntimeError, OverflowError) as error:
        return index, {"error": f"{type(error).__name__}: {error}"}
    return index, {
        "rmsd": result.rmsd,
        "tm_score": result.tm_score,
        "loss": result.loss,
        "matched_count": result.matched_count,
        "native_elapsed_ns": result.elapsed_ns,
        "steps": result.steps,
        "unique_assignments": result.unique_assignments,
    }


def collect_pair_mode(
    pool: mp.pool.Pool, pairs: np.ndarray, objective: str
) -> tuple[dict[str, np.ndarray], float]:
    rows: list[dict[str, object] | None] = [None] * len(pairs)
    tasks = (
        (index, int(left), int(right), objective)
        for index, (left, right) in enumerate(pairs)
    )
    started = perf_counter()
    for completed, (index, row) in enumerate(
        pool.imap_unordered(evaluate_pair, tasks, chunksize=1), 1
    ):
        rows[index] = row
        if completed % 250 == 0 or completed == len(pairs):
            print(
                f"pair/{objective}: {completed:,}/{len(pairs):,}",
                flush=True,
            )
    wall_seconds = perf_counter() - started
    failures = [
        (index, row["error"])
        for index, row in enumerate(rows)
        if row is not None and "error" in row
    ]
    if failures:
        index, error = failures[0]
        raise RuntimeError(
            f"pair/{objective} failed for {len(failures)} pair(s); "
            f"first failure at cohort index {index}: {error}"
        )
    if any(row is None for row in rows):
        raise RuntimeError(f"pair/{objective} did not return every cohort row")
    return rows_to_arrays(rows, objective), wall_seconds


def rows_to_arrays(
    rows: list[dict[str, object]], objective: str
) -> dict[str, np.ndarray]:
    result = {
        field: np.asarray([row[field] for row in rows])
        for field in (*FLOAT_FIELDS, *INTEGER_FIELDS, "native_elapsed_ns")
    }
    if objective == "tm":
        result["tm_score"] = np.asarray(
            [row["tm_score"] for row in rows], dtype=np.float64
        )
    return result


def collect_sparse_mode(
    coordinates: np.ndarray,
    offsets: np.ndarray,
    pairs: np.ndarray,
    objective: str,
    threads: int,
) -> tuple[dict[str, np.ndarray], float, int]:
    started = perf_counter()
    result = align_pairs(
        coordinates,
        offsets,
        pairs,
        **objective_options(objective),
        num_threads=threads,
    )
    wall_seconds = perf_counter() - started
    arrays = {
        "rmsd": np.asarray(result.rmsd),
        "loss": np.asarray(result.loss),
        "matched_count": np.asarray(result.matched_count),
        "native_elapsed_ns": np.asarray(result.elapsed_ns),
        "steps": np.asarray(result.steps),
        "unique_assignments": np.asarray(result.unique_assignments),
    }
    if objective == "tm":
        if result.tm_score is None:
            raise RuntimeError("sparse/TM did not return tm_score")
        arrays["tm_score"] = np.asarray(result.tm_score)
    return arrays, wall_seconds, result.preparation_elapsed_ns


def compare_modes(
    pair_values: dict[str, np.ndarray],
    sparse_values: dict[str, np.ndarray],
    objective: str,
    atol: float,
) -> dict[str, object]:
    fields = [*FLOAT_FIELDS, *INTEGER_FIELDS]
    if objective == "tm":
        fields.append("tm_score")
    comparison: dict[str, object] = {}
    for field in fields:
        left = pair_values[field]
        right = sparse_values[field]
        if field in INTEGER_FIELDS:
            mismatches = int(np.count_nonzero(left != right))
            comparison[field] = {"mismatches": mismatches}
            if mismatches:
                raise ValueError(
                    f"{objective} pair and sparse results disagree in {field} "
                    f"for {mismatches} pair(s)"
                )
        else:
            delta = np.abs(left - right)
            max_abs = float(delta.max(initial=0.0))
            mismatches = int(np.count_nonzero(delta > atol))
            comparison[field] = {
                "max_abs_difference": max_abs,
                "mismatches_above_atol": mismatches,
                "atol": atol,
            }
            if mismatches:
                raise ValueError(
                    f"{objective} pair and sparse results disagree in {field} "
                    f"for {mismatches} pair(s); max absolute difference={max_abs:g}"
                )
    return comparison


def write_csv(path: Path, fields: tuple[str, ...], rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def write_outputs(
    output: Path,
    lengths: np.ndarray,
    pairs: np.ndarray,
    results: dict[str, dict[str, dict[str, np.ndarray]]],
    summary: dict[str, object],
) -> None:
    write_csv(
        output / "cohort.csv",
        ("cohort_index", "length", "source_node", "target_node"),
        (
            (index, int(length), int(left), int(right))
            for index, (length, (left, right)) in enumerate(zip(lengths, pairs))
        ),
    )
    score_rows = []
    comparison_rows = []
    for objective in OBJECTIVES:
        pair_values = results[objective]["pair"]
        sparse_values = results[objective]["sparse"]
        for index, (length, (left, right)) in enumerate(zip(lengths, pairs)):
            for mode, values in (("pair", pair_values), ("sparse", sparse_values)):
                score_rows.append(
                    (
                        index,
                        int(length),
                        int(left),
                        int(right),
                        objective,
                        mode,
                        float(values["rmsd"][index]),
                        (
                            float(values["tm_score"][index])
                            if objective == "tm"
                            else ""
                        ),
                        float(values["loss"][index]),
                        int(values["matched_count"][index]),
                        int(values["native_elapsed_ns"][index]),
                        int(values["steps"][index]),
                        int(values["unique_assignments"][index]),
                    )
                )
            comparison_rows.append(
                (
                    index,
                    int(length),
                    int(left),
                    int(right),
                    objective,
                    float(sparse_values["rmsd"][index] - pair_values["rmsd"][index]),
                    (
                        float(
                            sparse_values["tm_score"][index]
                            - pair_values["tm_score"][index]
                        )
                        if objective == "tm"
                        else ""
                    ),
                    float(sparse_values["loss"][index] - pair_values["loss"][index]),
                )
            )
    write_csv(
        output / "pair_scores.csv",
        (
            "cohort_index",
            "length",
            "source_node",
            "target_node",
            "objective",
            "mode",
            "rmsd",
            "tm_score",
            "loss",
            "matched_count",
            "native_elapsed_ns",
            "steps",
            "unique_assignments",
        ),
        score_rows,
    )
    write_csv(
        output / "mode_differences.csv",
        (
            "cohort_index",
            "length",
            "source_node",
            "target_node",
            "objective",
            "sparse_minus_pair_rmsd",
            "sparse_minus_pair_tm_score",
            "sparse_minus_pair_loss",
        ),
        comparison_rows,
    )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report(output / "report.md", summary)


def write_report(path: Path, summary: dict[str, object]) -> None:
    rows = []
    for objective in OBJECTIVES:
        for mode in ("pair", "sparse"):
            timing = summary["timing"][objective][mode]
            rows.append(
                f"| {objective.upper()} | {mode} | {timing['wall_seconds']:.6f} | "
                f"{timing['single_core_pairs_per_second']:.2f} |"
            )
    comparisons = []
    for objective in OBJECTIVES:
        for field, values in summary["mode_comparison"][objective].items():
            if "max_abs_difference" in values:
                detail = f"最大绝对差 {values['max_abs_difference']:.3g}"
            else:
                detail = f"不一致 {values['mismatches']} 对"
            comparisons.append(f"| {objective.upper()} | {field} | {detail} |")
    text = [
        "# PocketRegister pair 与稀疏模式基准",
        "",
        f"同一 cohort 共 {summary['cohort']['pairs']:,} 对，"
        f"pair 模式使用 {summary['configuration']['pair_workers']} 个进程并行调用 `align()`，"
        f"稀疏模式使用 `num_threads={summary['configuration']['sparse_threads']}` 调用 "
        "`align_pairs()`。TM 固定 `d0=0.5`。",
        "",
        "稀疏模式采用公开 API 默认的 `return_alignment=False`；pair 模式的 `align()` "
        "始终构造完整 alignment。墙钟时间包含公开 Python API 调用及结果收集。",
        "",
        "## 性能",
        "",
        "| Objective | 模式 | 32 核总时长（秒） | 单核吞吐量（对/秒） |",
        "| --- | --- | ---: | ---: |",
        *rows,
        "",
        "32 核总时长是公开 API 调用和结果收集的端到端墙钟时间。"
        "单核吞吐量按 `pair_count / summed_native_seconds` 计算，与历史 benchmark "
        "的累计原生耗时口径一致。稀疏模式的逐对 `elapsed_ns` 不包含共享 node "
        "准备时间；该时间单独记录在 `summary.json`。",
        "",
        "## 两种模式结果一致性",
        "",
        "| Objective | 字段 | 对比结果 |",
        "| --- | --- | ---: |",
        *comparisons,
        "",
        "逐对结果见 [pair_scores.csv](pair_scores.csv)，差值见 "
        "[mode_differences.csv](mode_differences.csv)，固定样本见 [cohort.csv](cohort.csv)。",
        "",
    ]
    path.write_text("\n".join(text), encoding="utf-8")


def parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--cap-per-length", type=int, default=DEFAULT_CAP_PER_LENGTH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--expected-pairs",
        type=int,
        default=DEFAULT_EXPECTED_PAIRS,
        help="fail if the generated cohort size differs; use 0 to disable",
    )
    parser.add_argument("--atol", type=float, default=FLOAT_ATOL)
    return parser, parser.parse_args()


def main() -> None:
    parser, args = parse_args()
    affinity = sorted(os.sched_getaffinity(0))
    if not 1 <= args.workers <= len(affinity):
        parser.error("--workers must fit the current CPU affinity")
    if not 1 <= args.threads <= len(affinity):
        parser.error("--threads must fit the current CPU affinity")
    if args.cap_per_length < 1:
        parser.error("--cap-per-length must be positive")
    if args.seed < 0 or args.expected_pairs < 0:
        parser.error("--seed and --expected-pairs must be nonnegative")
    if not np.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol must be finite and nonnegative")
    if args.output.exists():
        parser.error("--output must be a new directory")

    database = read_database_coordinates(args.database)
    offsets = np.asarray(database.node_point_offsets, dtype=np.int64)
    coordinates = np.asarray(database.coordinates, dtype=np.float64, order="C")
    lengths, pairs = build_cohort(offsets, args.cap_per_length, args.seed)
    if not len(pairs):
        parser.error("the generated cohort is empty")
    if args.expected_pairs and len(pairs) != args.expected_pairs:
        raise ValueError(
            f"cohort size changed: expected {args.expected_pairs:,}, got {len(pairs):,}"
        )
    if not np.all(np.diff(offsets)[pairs] == lengths[:, None]):
        raise ValueError("cohort contains a pair whose point counts differ")

    print(
        f"cohort: {len(pairs):,} pairs; pair workers={args.workers}; "
        f"sparse threads={args.threads}",
        flush=True,
    )
    results: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    timing: dict[str, dict[str, dict[str, float | int]]] = {}
    comparisons: dict[str, dict[str, object]] = {}
    started_utc = datetime.now(timezone.utc).isoformat()
    total_started = perf_counter()
    context = mp.get_context("fork")
    with context.Pool(
        args.workers,
        initializer=initialize_pair_worker,
        initargs=(coordinates, offsets),
    ) as pool:
        for objective in OBJECTIVES:
            pair_values, pair_wall = collect_pair_mode(pool, pairs, objective)
            print(
                f"pair/{objective}: {pair_wall:.6f} s, "
                f"{len(pairs) / pair_wall:.2f} pairs/s",
                flush=True,
            )
            sparse_values, sparse_wall, preparation_ns = collect_sparse_mode(
                coordinates, offsets, pairs, objective, args.threads
            )
            print(
                f"sparse/{objective}: {sparse_wall:.6f} s, "
                f"{len(pairs) / sparse_wall:.2f} pairs/s",
                flush=True,
            )
            results[objective] = {"pair": pair_values, "sparse": sparse_values}
            comparisons[objective] = compare_modes(
                pair_values, sparse_values, objective, args.atol
            )
            timing[objective] = {
                "pair": {
                    "wall_seconds": pair_wall,
                    "pairs_per_second": len(pairs) / pair_wall,
                    "summed_native_seconds": float(
                        pair_values["native_elapsed_ns"].sum() * 1e-9
                    ),
                },
                "sparse": {
                    "wall_seconds": sparse_wall,
                    "pairs_per_second": len(pairs) / sparse_wall,
                    "summed_native_seconds": float(
                        sparse_values["native_elapsed_ns"].sum() * 1e-9
                    ),
                    "preparation_elapsed_ns": int(preparation_ns),
                },
            }
            for mode in ("pair", "sparse"):
                timing[objective][mode]["single_core_pairs_per_second"] = (
                    len(pairs) /
                    timing[objective][mode]["summed_native_seconds"]
                )

    summary = {
        "experiment": "pair_vs_sparse_public_api_32_core",
        "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        "database": str(database.path.resolve()),
        "database_fingerprint": database.coordinate_fingerprint,
        "cohort": {
            "pairs": len(pairs),
            "length_strata": int(len(np.unique(lengths))),
            "cap_per_length": args.cap_per_length,
            "seed": args.seed,
            "sha256": cohort_sha256(lengths, pairs),
        },
        "configuration": {
            "pair_api": "align",
            "pair_workers": args.workers,
            "sparse_api": "align_pairs",
            "sparse_threads": args.threads,
            "sparse_return_alignment": False,
            "objectives": {
                "rmsd": objective_options("rmsd"),
                "tm": objective_options("tm"),
            },
            "comparison_atol": args.atol,
        },
        "timing": timing,
        "mode_comparison": comparisons,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pocketregister_version": pocketregister.__version__,
        "native_api_version": _core.NATIVE_API_VERSION,
        "native_path": str(Path(_core.__file__).resolve()),
        "native_sha256": file_sha256(_core.__file__),
        "cpu_affinity": affinity,
        "environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OMP_DYNAMIC",
                "OMP_PROC_BIND",
                "OMP_PLACES",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": perf_counter() - total_started,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write_outputs(args.output, lengths, pairs, results, summary)
    print(f"artifacts: {args.output}", flush=True)


if __name__ == "__main__":
    main()
