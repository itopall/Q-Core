# Q-Core

A general-purpose quantum "core" written in Rust: a small, stable kernel
(circuit IR + execution + results) with pluggable simulation backends, meant to
serve algorithms, simulations and games alike.

Q-Core is a **classical simulator**. It offers no quantum speed-up; state-vector
memory grows as 2^n (about 16 GiB for 30 qubits at complex128).

## Layout

| Path | Role |
|---|---|
| `crates/qcore-ir` | Circuit IR — the instruction-set contract; parametric angles; Pauli observables |
| `crates/qcore-sim` | Backends behind a `Backend` trait (state vector, stabilizer, matrix-product state, density matrix); expectation values; noise models |
| `crates/qcore-rt` | Runtime: `run(circuit, shots, seed) -> Counts`, `expectation(circuit, observable)`, interactive `Session` |
| `crates/qcore-algo` | Reference algorithms (Bell, GHZ, DJ, BV, QFT, Grover, QAOA MaxCut) |
| `crates/qcore-qasm` | OpenQASM 3 subset: `parse` (reads `qiskit.qasm3.dumps` output) and `to_qasm3` |
| `bindings/python` | PyO3 module `qcore` (distribution `qcore-sim`), built with maturin (outside the Cargo workspace) |
| `tools/` | Aer fixture generator, Q-Core vs Aer benchmark |

The current release is **v0.3.0** (milestones M0–M9); see
[CHANGELOG.md](CHANGELOG.md). It is not published to crates.io or PyPI: build
from source as below, or install a prebuilt Python wheel (see
[Python bindings](#python-bindings)).

See [docs/DESIGN.md](docs/DESIGN.md) for decisions and milestones, and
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

## Python bindings

The Python distribution is named `qcore-sim` (the PyPI name `qcore` belongs to an
unrelated project); the module is imported as `qcore`. Each GitHub release from
v0.2.0 on carries prebuilt wheels for CPython 3.9–3.14 on x86_64 Linux (glibc 2.28
or newer), which install without Rust, and the sdist:

```bash
pip install qcore_sim-<version>-cp312-cp312-manylinux_2_28_x86_64.whl
```

To build from source:

```bash
cd bindings/python
VIRTUAL_ENV=$PWD/../../.venv-fixtures ../../.venv-fixtures/bin/maturin develop --release --locked
cd ../..
.venv-fixtures/bin/python -I -m unittest discover -s bindings/python/tests -v
```

```python
import qcore

edges = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)]
ansatz = qcore.qaoa_maxcut(4, edges, reps=1)      # parameters: [γ0, β0]
cut = qcore.maxcut_observable(4, edges)           # [(label, coeff), ...]
print(qcore.expectation(ansatz.bind([0.6, 0.35]), cut))
```

Amplitudes, probabilities and sampled indices are one-dimensional NumPy arrays
(`complex128`, `float64`, `int64`); the module depends on `numpy`. Type stubs
(`bindings/python/python/qcore/__init__.pyi`) ship with the wheel together with a `py.typed`
marker, so editors and `mypy` see every signature:

```python
import numpy as np
import qcore

c = qcore.Circuit(3)
c.h(0)
c.cx(0, 2)
psi = qcore.statevector(c)        # np.ndarray, complex128, shape (8,)
print(np.abs(psi) ** 2)           # ≈ [0.5, 0, 0, 0, 0, 0.5, 0, 0]
```

### Shot-based expectation values

`expectation` is exact. `estimate` measures the observable with shots, as a device
would: terms are grouped into qubit-wise commuting sets, each set is measured
`shots` times after a basis change, and the result carries a standard error:

```python
e = qcore.estimate(ansatz.bind([0.6, 0.35]), cut, shots=4000, seed=1)
print(e["value"], "±", e["std_error"], "from", e["groups"], "groups")
```

It takes the same `noise`, `method` and MPS options as `run`; under noise the basis
change gets gate errors and the measured bits readout errors.

### Interactive sessions

A `Session` keeps one live state for step-by-step programs such as games:

```python
import numpy as np
import qcore

s = qcore.Session(2, seed=7)
bell = qcore.Circuit(2)
bell.h(0)
bell.cx(0, 1)
s.apply(bell)                    # queued; runs at the next measure or peek
print(s.probabilities())         # peek: ≈ [0.5, 0, 0, 0.5], nothing collapses
print(np.bincount(s.sample(1000), minlength=4))   # ≈ [500, 0, 0, 500], still no collapse
a = s.measure(0)                 # collapses; same seed + same calls = same outcomes
print(a, s.measure(1))           # the partner always agrees
```

### Large Clifford circuits

Circuits of Clifford gates (H, S, X/Y/Z, CX, CZ, SWAP, rotations by multiples of π/2)
run on the stabilizer backend, far beyond the state vector's 30 qubits:

```python
import qcore

n = 1000
ghz = qcore.Circuit(n, n)
ghz.h(0)
for q in range(1, n):
    ghz.cx(q - 1, q)
ghz.measure_all()
print(qcore.run(ghz, 10, seed=1, method="stabilizer").keys())   # all 0s or all 1s
```

A non-Clifford gate (e.g. `t`) raises a `ValueError` naming the op.

### Many qubits, little entanglement

Any circuit, Clifford or not, runs on the matrix-product-state backend. Its cost
follows entanglement rather than the qubit count, so chains, shallow
nearest-neighbour layers, Trotter steps and QAOA on sparse graphs reach hundreds of
qubits. Circuits that entangle everything are faster on the state vector.

```python
import qcore

n = 200
c = qcore.Circuit(n, n)
for q in range(n):
    c.ry(0.3, q)
for q in range(n - 1):
    c.rzz(0.5, q, q + 1)
c.measure_all()
counts = qcore.run(c, 100, seed=1, method="mps")
counts, report = qcore.run_mps(c, 100, seed=1, max_bond=32)
print(report)   # discarded_weight, fidelity_lower_bound, max_bond, truncations

s = qcore.Session(n, seed=7, method="mps")   # a 200-qubit interactive session
```

Truncation follows Aer's `matrix_product_state` rules: singular values are dropped
while their squared sum stays within `truncation_threshold` (default 1e-16), and at
most `max_bond` are kept. `fidelity_lower_bound` says how far that moved the state.

### Letting Q-Core choose the backend

`method="auto"` (opt-in; the default stays `"statevector"`) picks the backend from
the circuit and the noise model, and `run_auto` also says which one ran:

```python
counts, method = qcore.run_auto(c, 100, seed=1)   # "mps" for the chain above
```

Clifford circuits without Kraus noise go to the stabilizer, up to 20 qubits to the
state vector, up to 24 to MPS with a bond-dimension cap (the state vector if the cap
is reached) and above that to MPS. Running with the returned method and the same seed
gives the same counts. The thresholds are measured in
`docs/benchmarks/auto-backend.md`; `Session` and `estimate` take explicit methods only.

### Noise

Pauli or relaxation (T1/T2) errors after gates and readout errors, simulated with
quantum trajectories:

```python
import qcore

noise = qcore.NoiseModel()
noise.add_depolarizing(0.01)                 # after every one-qubit gate
noise.add_depolarizing(0.03, num_qubits=2)   # after every two-qubit gate
# and, composed after it on the same gates: T1 = 50, T2 = 30, gate time 0.1
# noise.add_thermal_relaxation(50.0, 30.0, 0.1)
noise.add_readout(0.02, 0.05)                # P(read 1 | 0), P(read 0 | 1)

bell = qcore.Circuit(2, 2)
bell.h(0)
bell.cx(0, 1)
bell.measure_all()
print(qcore.run(bell, 10_000, seed=1, noise=noise))   # mostly 00 / 11, some 01 / 10
```

Errors can also follow named gates (Aer's names, plus `measure`, `reset` and
`mcphase`) or specific qubits, as Qiskit Aer's noise model: errors on the same gate
compose in call order, and errors for specific qubits replace the others there.
Two-qubit Kraus errors take 4×4 operators in Qiskit's order:

```python
import numpy as np

noise = qcore.NoiseModel()
noise.add_depolarizing(0.01)                                    # every one-qubit gate
noise.add_depolarizing(0.05, gates=["h"], qubits=[0])           # h on qubit 0 only
noise.add_thermal_relaxation(50.0, 30.0, 0.1, excited_state_population=0.05,
                             gates=["rx", "ry"])
k0 = np.eye(4, dtype=complex); k0[3, 3] = np.sqrt(0.9)
k1 = np.zeros((4, 4), dtype=complex); k1[0, 3] = np.sqrt(0.1)   # |11> -> |00>
noise.add_kraus([k0, k1], gates=["cx"])
noise.add_thermal_relaxation(50.0, 30.0, 1.0, gates=["measure"])  # before measuring
noise.add_readout(0.1, 0.1, qubits=[1])                         # qubit 1's readout
```

A `Session` takes the same model, so a game can play on noisy qubits. Each session is
one trajectory: gates get errors as they run, readout errors flip the reported bit
(not the state), and the same seed and calls still give the same outcomes:

```python
s = qcore.Session(2, seed=7, noise=noise)
entangle = qcore.Circuit(2)
entangle.h(0)
entangle.cx(0, 1)
s.apply(entangle)
print(s.measure(0), s.measure(1))   # usually equal, sometimes not
```

For exact noisy results without sampling error, the density-matrix method applies
every gate error as a channel to ρ (16 · 4^n bytes: up to 12 qubits by default, 14
at most). It is the reference the trajectory methods are checked against, and
`method="auto"` never picks it:

```python
rho = qcore.density_matrix(entangle, noise=noise)    # (4, 4) complex128 array
counts = qcore.run(bell, 10_000, seed=1, noise=noise, method="density_matrix")
s = qcore.Session(2, seed=7, noise=noise, method="density_matrix")
s.apply(entangle)
print(s.expectation([("ZZ", 1.0)]))                 # exact Tr(ρ ZZ)
```

### Running Qiskit circuits on Q-Core

Transpile to Q-Core's gate set, export with `qiskit.qasm3.dumps`, parse with
`qcore.from_qasm3`:

```python
from qiskit import qasm3, transpile
from qiskit.circuit.random import random_circuit
import qcore

basis = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
         "rx", "ry", "rz", "p", "cx", "cz", "swap", "cp"]
qc = transpile(random_circuit(5, 10, seed=1), basis_gates=basis)
circuit = qcore.from_qasm3(qasm3.dumps(qc))
print(qcore.statevector(circuit)[:4], circuit.to_qasm3()[:60])
```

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
```

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at
your option.
