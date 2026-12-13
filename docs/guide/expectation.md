# Expectation values

An observable is a list of `(label, coefficient)` pairs, each label a Pauli string
over `I X Y Z` with the **rightmost character on qubit 0** (Qiskit's `SparsePauliOp`
order): `[("ZI", 1.0)]` is Z on qubit 1.

A term can also be **sparse**: `(letters, qubits, coefficient)`, the `k`-th letter on
`qubits[k]`, as Qiskit's `SparsePauliOp.from_sparse_list`. Its letters follow the
qubit list, not the reversed dense order: on five qubits `("XZ", [1, 4], 1.0)` is the
dense `("ZIIXI", 1.0)`. Sparse terms need as many letters as qubits and distinct
qubits in range (Qiskit silently zips the two and accepts negative indices; Q-Core
raises `ValueError`), `("", [], c)` is `c` times the identity, and the two forms can be
mixed in one list. Every function and method below takes both.

- `expectation(circuit, terms)` is exact: ⟨ψ|O|ψ⟩ from the state vector, no shots.
- `estimate(circuit, terms, shots, seed=...)` measures the observable as a device
  would: terms are grouped into qubit-wise commuting sets, each set is measured
  `shots` times after a basis change, and the result carries a standard error. It
  takes the same `noise`, `method` and MPS options as `run`; under noise the basis
  change gets gate errors and the measured bits readout errors.

The example builds the QAOA MaxCut ansatz and its cost observable with the built-in
helpers `qaoa_maxcut` and `maxcut_observable`:

<!-- example: bindings/python/examples/expectation.py -->
```python
"""Exact expectation values and the shot-based estimator, on QAOA MaxCut."""

import qcore

edges = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)]  # a 4-ring
ansatz = qcore.qaoa_maxcut(4, edges, reps=1)  # parameters: [gamma0, beta0]
cut = qcore.maxcut_observable(4, edges)  # [(label, coeff), ...]
print(cut[:2])

circuit = ansatz.bind([0.6, 0.35])
exact = qcore.expectation(circuit, cut)
print(f"exact:    {exact:.6f}")

e = qcore.estimate(circuit, cut, shots=4000, seed=1)
print(f"estimate: {e['value']:.4f} +/- {e['std_error']:.4f} ({e['groups']} group, {e['shots']} shots)")
print("within 3 standard errors:", abs(e["value"] - exact) < 3 * e["std_error"])
```

<!-- output: bindings/python/examples/expectation.py -->
```text
[('IIII', 2.0), ('IIZZ', -0.5)]
exact:    2.918478
estimate: 2.8970 +/- 0.0161 (1 group, 4000 shots)
within 3 standard errors: True
```

The estimate returns a `dict` with `value`, `std_error`, `groups` (how many
commuting sets were measured), `shots` (as given) and `group_shots` (the shots each
group ran). All MaxCut terms are diagonal, so they share one group.

By default every group runs `shots` shots. With several groups, a total budget split
by each group's spread gives a smaller error for the same number of shots:

- `allocation="variance"`: `shots` is the total. A pilot round (a tenth of it)
  measures each group's spread, and the rest goes to the groups in proportion to it.
  It lowered the variance on every Hamiltonian benchmarked (to 0.39× on H₂) and is the
  one to use when in doubt.
- `allocation="weighted"`: `shots` is the total, split by each group's `Σ |coeff|`.
  No pilot, but it can be worse than the equal split near an eigenstate, where a
  large group barely fluctuates (1.85× on the H₂ ground state).
- `grouping="largest_first"`: groups terms by decreasing `|coeff|` instead of term
  order, which helps Hamiltonians with many unstructured terms.

Both budgets need at least 2 shots per group. The defaults (`"equal"`,
`"term_order"`) keep the estimates of earlier versions per seed. Measurements:
[`docs/benchmarks/estimator-allocation.md`](../benchmarks/estimator-allocation.md).

A `Session` peeks the same way: `expectation(terms)` sums the terms, and
`expectation_values(terms)` returns one value (`coeff · ⟨P⟩`) per term, which reads a
list of stabilizer checks in one call. Stabilizer and MPS sessions take dense or sparse
terms at any width, past the 64 qubits a full `Observable` holds (see
[sessions](sessions.md)); the state-vector and density-matrix engines stop well
below that.

For noisy exact values, use a density-matrix [`Session`](noise.md#exact-noisy-results-density-matrix)
and its `expectation`.

## Gradients

`qcore.gradient(circuit, terms, values)` returns the exact `⟨O⟩` of a parametric
circuit and its gradient with respect to every parameter (`values[i]` is
`Param(i)`), by adjoint differentiation on the state vector: one pass forward and
one back, whatever the number of parameters. `qcore.parameter_shift` estimates the
same gradient from shots, as hardware would: each parametric gate runs shifted by
±π/2 through the estimator, with its options (`noise`, `allocation`, …), and every
component comes with a standard error. It costs two estimates per parametric gate.

A plain gradient-descent loop is enough for a small VQE:

<!-- example: bindings/python/examples/vqe.py -->
```python
"""A small VQE: minimize a 2-qubit Hamiltonian with exact (adjoint) gradients."""

import math

import qcore

# H = ZZ + 0.5 (XI + IX); its ground energy is -sqrt(2).
hamiltonian = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]

# Ry layer, CX, Ry layer: real amplitudes, 4 parameters.
ansatz = qcore.Circuit(2)
ansatz.ry(qcore.Param(0), 0)
ansatz.ry(qcore.Param(1), 1)
ansatz.cx(0, 1)
ansatz.ry(qcore.Param(2), 0)
ansatz.ry(qcore.Param(3), 1)

values = [0.5, -0.5, 0.5, -0.5]
learning_rate = 0.2
for _ in range(300):
    _, grad = qcore.gradient(ansatz, hamiltonian, values)
    values = [v - learning_rate * d for v, d in zip(values, grad)]

energy, _ = qcore.gradient(ansatz, hamiltonian, values)
print(f"energy after 300 steps: {energy:.9f}")
print(f"exact ground energy: {-math.sqrt(2):.9f}")
```

<!-- output: bindings/python/examples/vqe.py -->
```text
energy after 300 steps: -1.414213562
exact ground energy: -1.414213562
```

Next: [noise](noise.md).
