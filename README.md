# Q-Core

A general-purpose quantum "core" written in Rust: a small, stable kernel
(circuit IR + execution + results) with pluggable simulation backends, meant to
serve algorithms, simulations and games alike.

Q-Core is a **classical simulator**. It offers no quantum speed-up; state-vector
memory grows as 2^n (about 16 GiB for 30 qubits at complex128).

## Layout

| Path | Role |
|---|---|
| `crates/qcore-ir` | Circuit IR — the instruction-set contract; parametric angles; Pauli observables; classical variables and expressions |
| `crates/qcore-sim` | Backends behind a `Backend` trait (state vector, stabilizer, matrix-product state, density matrix); expectation values, on wide circuits by Pauli propagation; noise models |
| `crates/qcore-rt` | Runtime: `run(circuit, shots, seed) -> Counts`, `expectation(circuit, observable)`, gradients, optimizers, interactive `Session` with shared classical state |
| `crates/qcore-algo` | Reference algorithms (Bell, GHZ, DJ, BV, QFT, Grover, QAOA MaxCut, Simon, amplitude estimation, order finding and Shor) |
| `crates/qcore-qasm` | OpenQASM 3 subset: `parse` (reads `qiskit.qasm3.dumps` output) and `to_qasm3` |
| `crates/qcore-game` | Circuit-puzzle rules for games: `Gate`, `Board`, `Level`, `evaluate` (exact-probability win check, on the density matrix for noisy levels) and twelve built-in levels in four chapters |
| `crates/qcore-director` | Quantum director for games: keyed seed streams, `prepare_distribution`, enemy intent and packs with optional decoherence, world model and loot, and the `Director` with a replay log |
| `bindings/python` | PyO3 module `qcore` (distribution `qcore-sim`), built with maturin (outside the Cargo workspace) |
| `bindings/godot` | Godot 4 extension (GDExtension, gdext) for `Session`, the circuit puzzle and `QCoreDirector`, built with cargo (outside the Cargo workspace) |
| `bindings/c` | C ABI: shared library and `qcore.h` for the interactive `Session` and the quantum `Director` (outside the Cargo workspace) |
| `bindings/wasm` | WebAssembly module with JavaScript classes for the interactive `Session` and the quantum `Director`, made with wasm-bindgen (outside the Cargo workspace) |
| `bindings/godot-web` | WebAssembly build of the Godot extension, for web exports of Godot projects (outside the Cargo workspace) |
| `examples/godot-puzzle` | Godot 4 project: the circuit puzzle campaign on the extension, with a headless check |
| `examples/dungeon` | Godot 4 project: a turn-based roguelike run by `QCoreDirector` (M20, rebalanced in M26), with a headless check |
| `examples/c-director` | C program: one dungeon floor run by the director through `qcore.h`, with replay |
| `tools/` | Aer and SciPy fixture generators, Q-Core vs Aer benchmark, estimator allocation benchmark |

The current release is **v0.25.0** (milestones M0–M33 and their follow-ups; a play-test of M32 is open); see
[CHANGELOG.md](CHANGELOG.md). It is not published to crates.io or PyPI: build
from source as below, or install a prebuilt Python wheel (see
[Python bindings](#python-bindings)).

To get started, read the **[user guide](docs/guide/README.md)**. See
[docs/DESIGN.md](docs/DESIGN.md) for decisions and milestones, and
[docs/benchmarks/m3-statevector.md](docs/benchmarks/m3-statevector.md) for the
current timing baseline against Aer.

## Build

```bash
cargo test --workspace
```

## Python environment

One git-ignored virtual environment serves the fixture generator and the Python
bindings; versions are pinned in `tools/requirements-fixtures.txt`.

```bash
python3 -m venv .venv-fixtures
.venv-fixtures/bin/python -m pip install -r tools/requirements-fixtures.txt
```

## Qiskit Aer reference fixtures

`crates/qcore-algo/tests/aer_fixtures.rs` and `aer_m2_fixtures.rs` compare Q-Core
with `fixtures/aer/*.json`. The JSON is committed, so `cargo test` needs no
Python. To regenerate it:

```bash
.venv-fixtures/bin/python -I tools/gen_aer_fixtures.py
```

## SciPy optimizer fixtures

The Nelder–Mead and strong-Wolfe line-search tests (M22, `docs/optimizer-extensions.md`)
and the Newton-CG, trust-region, L-BFGS-B and `dcsrch` tests (M25,
`docs/newton-cg-lbfgsb.md`) compare Q-Core with `fixtures/scipy/*.json`, written from SciPy and NumPy at the
versions pinned in `tools/requirements-fixtures.txt`. `cobyla.json` (M29,
`docs/cobyla-constraints.md`) is for the COBYLA port; it needs SciPy 1.15.3, since 1.16
replaced the reference code. `cma_es.json` (M30, `docs/cma-es.md`) comes from a CMA-ES
reference in the generator, checked against pycma 4.6.0. To regenerate them:

```bash
.venv-fixtures/bin/python -I tools/gen_scipy_fixtures.py
```

## Python bindings

The Python distribution is named `qcore-sim` (the PyPI name `qcore` belongs to an
unrelated project); the module is imported as `qcore`. Each GitHub release from
v0.2.0 on carries prebuilt wheels for CPython 3.9–3.14 on x86_64 Linux (glibc 2.28
or newer), which install without Rust, and the sdist; see
[Install](docs/guide/install.md).

<!-- example: bindings/python/examples/quickstart.py -->
```python
"""The README's quickstart: sample a Bell pair."""

import qcore

bell = qcore.Circuit(2, 2)
bell.h(0)
bell.cx(0, 1)
bell.measure_all()
print(qcore.run(bell, 1000, seed=1))
```

prints

<!-- output: bindings/python/examples/quickstart.py -->
```text
{'00': 493, '11': 507}
```

The **[user guide](docs/guide/README.md)** covers every feature with runnable,
tested examples: circuits and seeds, the state-vector, stabilizer, MPS and
density-matrix backends and `method="auto"`, exact and shot-based expectation
values, noise models at parity with Qiskit Aer, interactive `Session`s, OpenQASM 3
and Qiskit interop, and the Rust API.

To build from source and run the Python tests:

```bash
cd bindings/python
VIRTUAL_ENV=$PWD/../../.venv-fixtures ../../.venv-fixtures/bin/maturin develop --release --locked
cd ../..
.venv-fixtures/bin/python -I -m unittest discover -s bindings/python/tests -v
```

Amplitudes, probabilities and sampled indices are one-dimensional NumPy arrays
(`complex128`, `float64`, `int64`); the module depends on `numpy`. Type stubs
(`bindings/python/python/qcore/__init__.pyi`) ship with the wheel together with a
`py.typed` marker, so editors and `mypy` see every signature. The stub's docstrings
are generated from the module (`bindings/python/src/lib.rs` is their only source): after
editing a docstring there, rebuild with `maturin develop` and run
`.venv-fixtures/bin/python -I tools/sync_stub_docs.py` (a test fails when the stub is stale).

## Releasing

`.github/workflows/release.yml` builds the Python release artifacts in a
`manylinux_2_28` container: x86_64 wheels for CPython 3.9–3.14 and the sdist. Each
wheel is smoke-tested on its Python version and the full suite runs on 3.12.

1. Set `version` in `bindings/python/pyproject.toml` (and the Cargo manifests),
   update `CHANGELOG.md`, merge.
2. Create the GitHub release with its tag, `vX.Y.Z`, on the merge commit. The tag
   push starts the workflow, which checks that the tag matches the version and
   attaches the wheels, the sdist and `SHA256SUMS` to that release.
3. To publish on PyPI, run the workflow by hand on the same tag with
   `publish: true` (Actions → Release → Run workflow, or
   `gh workflow run release.yml --ref vX.Y.Z -f publish=true`). Upload uses PyPI
   trusted publishing: the PyPI project `qcore-sim` needs a trusted publisher for
   this repository, workflow `release.yml` and environment `pypi`.

## Benchmark

```bash
.venv-fixtures/bin/python -I tools/bench_vs_aer.py --out docs/benchmarks/m3-statevector.md
.venv-fixtures/bin/python -I tools/estimator_allocation.py --out docs/benchmarks/estimator-allocation.md
```

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at
your option.
