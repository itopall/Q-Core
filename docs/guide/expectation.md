# Expectation values

An observable is a list of `(label, coefficient)` pairs, each label a Pauli string
over `I X Y Z` with the **rightmost character on qubit 0** (Qiskit's `SparsePauliOp`
order): `[("ZI", 1.0)]` is Z on qubit 1.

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
commuting sets were measured) and `shots` (per group). All MaxCut terms are diagonal,
so they share one group. Every group gets the same number of shots; there is no
allocation by variance.

For noisy exact values, use a density-matrix [`Session`](noise.md#exact-noisy-results-density-matrix)
and its `expectation`.

Next: [noise](noise.md).
