# PocketRegister

PocketRegister performs deterministic rigid registration of unordered
three-dimensional point sets with unknown correspondence. Its public Python
API has two entry points:

```bash
python -m pip install pocketregister
```

```python
from pocketregister import search, search_pairs
```

## One pair

```python
result = search(source, target, objective="rmsd")
partial = search(source, target, objective="rmsd", coverage=0.8)
tm = search(source, target, objective="tm", d0=0.5)
```

`source` and `target` have shape `(N, 3)` and may have different point
counts. `coverage=None` matches every point in the smaller cloud. Explicit
coverage selects exactly
`ceil(coverage * max(len(source), len(target)))` pairs and must be feasible for
the smaller cloud. The returned assignment is indexed by the original source;
unmatched source entries are `-1`.

The best alignment is available as:

```python
alignment = result.best
alignment.rmsd
alignment.tm_score
alignment.loss
alignment.assignment
alignment.transform.rotation
alignment.transform.translation
```

The transform convention is:

```python
aligned_source = source @ rotation.T + translation
```

RMSD-specific controls are `relaxation`, `beam_size`, `profile_seed`,
`pca_seeds`, and `cross_seed_beam_size`. TM-specific controls are `d0`,
`tm_iterations`, and `tolerance`. Parameters belonging to the other objective
are rejected rather than ignored.

## Indexed pairs

```python
scores = search_pairs(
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

`search_pairs` shares the same objective, coverage, and algorithm parameters
as `search`. It returns NumPy arrays in input-pair order, including `rmsd`,
`tm_score`, `loss`, `elapsed_ns`, `matched_count`, `steps`, and
`unique_assignments`. RMSD workloads use the native batch kernel whenever it
can preserve the exact single-pair semantics.

The historical `pocketclust.posematch` path re-exports the same two entry
points. Development-only algorithm notes and benchmark artifacts are not part
of the release repository or distributions.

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
