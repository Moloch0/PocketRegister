# PocketRegister

PocketRegister performs deterministic rigid registration of unordered
three-dimensional point sets with unknown correspondence. Its public Python
API has two entry points:

```bash
python -m pip install pocketregister
```

```python
from pocketregister import (
    Alignment,
    AlignmentResult,
    PairAlignmentResult,
    align,
    align_pairs,
)
```

## One pair

```python
result = align(source, target, objective="rmsd")
partial = align(source, target, objective="rmsd", coverage=0.8)
tm = align(source, target, objective="tm", d0=0.5)
```

`source` and `target` have shape `(N, 3)` and may have different point
counts. Coordinates are converted to C-contiguous `float32`; fitting,
transforms, and final scores use `float64`. `coverage=None` matches every
point in the smaller cloud. Explicit
coverage selects exactly
`ceil(coverage * max(len(source), len(target)))` pairs and must be feasible for
the smaller cloud. The returned assignment is indexed by the original source;
unmatched source entries are `-1`.

The result and alignment records are public API types:

```python
result.rmsd
result.tm_score
result.loss
result.matched_count
result.elapsed_ns

alignment = result.alignment
alignment.assignment
alignment.rotation
alignment.translation
```

The transform convention is:

```python
aligned_source = source @ rotation.T + translation
```

RMSD-specific controls are `relaxation`, `beam_size`, `profile_seed`, and
`pca_seeds`. Cross-seed retention is an internal strategy rather than public
API. TM-specific controls are `d0`, `tm_iterations`, and `tolerance`.
Non-default values belonging to the other objective are rejected rather than
ignored.

## Indexed pairs

```python
scores = align_pairs(
    coordinates,
    offsets,
    pairs,
    objective="rmsd",
    coverage=0.8,
    num_threads=32,
)
```

The sparse layout is:

```text
coordinates[offsets[i]:offsets[i + 1]]  # node i
pairs[j] = (source_node, target_node)     # requested pair j
```

`align_pairs` shares the same objective, coverage, and algorithm parameters
as `align`. It returns a `PairAlignmentResult` whose NumPy arrays follow input
pair order: `rmsd`, `tm_score`, `loss`, `elapsed_ns`, `matched_count`, `steps`,
and `unique_assignments`. `preparation_elapsed_ns` reports the shared node
feature preparation wall time; each `elapsed_ns` entry covers only the prepared
pair alignment. Every objective and parameter combination executes inside the
native batch kernel. Per-node centering, coordinate axes, PCA frames, and
optional profile features are prepared once and reused by every requested pair
that references that node. Centered coordinates, coordinate axes, and profile
features are stored as `float32`; numerically sensitive fitting and scoring
remain `float64`. `num_threads` defaults to `8`; `-1` uses all available
OpenMP threads, `0` uses one thread, and a positive value sets an explicit
upper bound. The actual count is also limited by OpenMP availability and the
number of pairs.

Complete alignments are optional so score-only workloads do not allocate
batch transform and assignment outputs:

```python
aligned = align_pairs(
    coordinates,
    offsets,
    pairs,
    objective="rmsd",
    return_alignment=True,
)

rotation_i = aligned.rotation[i]
translation_i = aligned.translation[i]
assignment_i = aligned.assignment[
    aligned.assignment_offsets[i]:aligned.assignment_offsets[i + 1]
]
```

Development-only algorithm notes and raw benchmark artifacts are not part of
the release repository or distributions. The reproducible formal publish
benchmark is retained under `benchmarks/publish/`.

## Versioning

PocketRegister uses Calendar Versioning in the PEP 440-compatible form
`YYYY.MM.DD[.N]`. The first release on a date uses `YYYY.MM.DD`; additional
releases on the same date append an incrementing fourth component, such as
`2026.12.3.1`.

The package release version is independent of `NATIVE_API_VERSION`. The native
API number changes only when the compiled extension interface becomes
incompatible; it does not change for every calendar release.

## Build

PocketRegister uses the PEP 517 `scikit-build-core` backend. Python metadata
and distribution contents are declared in `pyproject.toml`; the native
`pocketregister._core` target, its exact source list, C++20 requirement,
OpenMP dependency, and install destination are declared in `CMakeLists.txt`.

Build and install with the configured Python interpreter:

```bash
python -m pip install .
```

Build the source distribution and wheel with a PEP 517 frontend:

```bash
python -m build
```

For an editable development install, rerun the editable installation after
native source or build-configuration changes:

```bash
CMAKE_GENERATOR=Ninja python -m pip install --no-build-isolation --editable .
```

The persistent native build tree is stored under `build/{wheel_tag}`. Native
artifacts are installed through CMake and are not copied into the source
package directory. Ninja is the recommended local incremental generator when
it is available; it remains a developer execution choice rather than a wheel
or source-distribution requirement.

## License

PocketRegister is distributed under the Apache License 2.0. See
[`LICENSE`](LICENSE).
