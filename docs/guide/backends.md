# Choosing a backend

`run`, `estimate` and `Session` take a `method`. The default is the state vector;
the others trade generality for size.

| `method` | Circuits | Size in `run` | Cost grows with |
|---|---|---|---|
| `"statevector"` (default) | any | up to 24 qubits | 2^n (16 · 2^n bytes) |
| `"stabilizer"` | Clifford only | up to 10 000 qubits | n² per gate |
| `"mps"` | any | up to 1024 qubits | entanglement (bond dimension) |
| `"density_matrix"` | any, exact noise | up to 12 qubits | 4^n |
| `"auto"` | any | — | picks one of the first three |

The density matrix is about noise and is covered on the [Noise](noise.md#exact-noisy-results-density-matrix)
page. Every backend gives the same distribution for the same circuit; with the same
seed, the counts differ between backends, since each draws its random numbers in its
own order.

## Stabilizer: large Clifford circuits

Circuits made of Clifford gates (H, S, Sdg, X, Y, Z, CX, CZ, SWAP, and rotations by
multiples of π/2) run on the stabilizer tableau, far beyond the state vector's
reach. A non-Clifford gate raises `ValueError` naming the op.

<!-- example: bindings/python/examples/stabilizer_ghz.py -->
```python
"""A 1000-qubit GHZ state on the stabilizer backend."""

import qcore

n = 1000
ghz = qcore.Circuit(n, n)
ghz.h(0)
for q in range(1, n):
    ghz.cx(q - 1, q)
ghz.measure_all()

counts = qcore.run(ghz, 10, seed=1, method="stabilizer")
for bits, k in sorted(counts.items()):
    print(bits[:8] + "..." + bits[-8:], k)  # all 0s or all 1s

not_clifford = qcore.Circuit(2)
not_clifford.t(0)  # not a Clifford gate
try:
    qcore.run(not_clifford, 1, method="stabilizer")
except ValueError as err:
    print("ValueError:", err)
```

<!-- output: bindings/python/examples/stabilizer_ghz.py -->
```text
00000000...00000000 6
11111111...11111111 4
ValueError: op 0 is not a Clifford operation; use the state-vector backend
```

## Matrix-product state: many qubits, little entanglement

The MPS backend runs any circuit. Its cost follows the entanglement across each cut
of the qubit line rather than the qubit count, so chains, shallow nearest-neighbour
layers, Trotter steps and QAOA on sparse graphs reach hundreds of qubits. Circuits
that entangle everything are faster on the state vector.

`run_mps` returns the counts and a truncation report. Truncation follows Qiskit Aer's
`matrix_product_state` rules: singular values are dropped, smallest first, while
their squared sum stays within `truncation_threshold` (default 1e-16), and at most
`max_bond` are kept. `fidelity_lower_bound` bounds how far that moved the state;
`run(..., method="mps")` takes the same options without the report.

<!-- example: bindings/python/examples/mps_chain.py -->
```python
"""A 200-qubit chain on the matrix-product-state backend, with its truncation report."""

import qcore

n = 200
c = qcore.Circuit(n, n)
for _ in range(3):  # three brick layers: entanglement grows, but slowly
    for q in range(n):
        c.ry(0.3, q)
    for q in range(n - 1):
        c.rzz(0.5, q, q + 1)
c.measure_all()

counts, report = qcore.run_mps(c, 100, seed=1, max_bond=4)
print("distinct bitstrings:", len(counts))
print("max bond:", report["max_bond"])
print("truncations:", report["truncations"])
print(f"discarded weight: {report['discarded_weight']:.1e}")
print(f"fidelity lower bound: {report['fidelity_lower_bound']:.6f}")

_, report = qcore.run_mps(c, 100, seed=1)  # default: no bond cap
print("without a cap, max bond:", report["max_bond"])
```

<!-- output: bindings/python/examples/mps_chain.py -->
```text
distinct bitstrings: 100
max bond: 4
truncations: 195
discarded weight: 1.9e-11
fidelity lower bound: 1.000000
without a cap, max bond: 6
```

## Letting Q-Core choose

`method="auto"` (opt-in) picks the backend from the circuit and the noise model, and
`run_auto` also returns which one ran. Running that method explicitly with the same
seed gives the same counts.

<!-- example: bindings/python/examples/auto_backend.py -->
```python
"""Let Q-Core pick the backend, then reproduce the run explicitly."""

import qcore


def chain(n):
    c = qcore.Circuit(n, n)
    for q in range(n):
        c.ry(0.3, q)
    for q in range(n - 1):
        c.rzz(0.5, q, q + 1)
    c.measure_all()
    return c


def ghz(n):
    c = qcore.Circuit(n, n)
    c.h(0)
    for q in range(1, n):
        c.cx(q - 1, q)
    c.measure_all()
    return c


for name, circuit in [("ghz(50)", ghz(50)), ("chain(8)", chain(8)), ("chain(60)", chain(60))]:
    counts, method = qcore.run_auto(circuit, 200, seed=3)
    same = counts == qcore.run(circuit, 200, seed=3, method=method)
    print(f"{name}: {method}, reproduced explicitly: {same}")
```

<!-- output: bindings/python/examples/auto_backend.py -->
```text
ghz(50): stabilizer, reproduced explicitly: True
chain(8): statevector, reproduced explicitly: True
chain(60): mps, reproduced explicitly: True
```

The rule: Clifford circuits without Kraus noise go to the stabilizer; up to 20
qubits to the state vector; up to 24 qubits to MPS with a bond-dimension cap,
falling back to the state vector if the cap is reached (under gate noise, a cap first
reached after the first shot grows by half instead and the shots already run are
kept, as long as they stay cheaper than the state vector); above that to MPS. The
thresholds are measured in
[docs/benchmarks/auto-backend.md](../benchmarks/auto-backend.md) and may change
between versions. `auto` never picks the density matrix; `estimate` and `Session`
take explicit methods only.

For a single expectation value on more than 100 qubits, without shots, there is also
[Pauli propagation](expectation.md#more-than-100-qubits-pauli-propagation). It is a function
of its own, not a `method`.

Next: [expectation values](expectation.md).
