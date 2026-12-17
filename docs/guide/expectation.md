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

## Optimizers

`qcore.minimize(fun, x0, method="lbfgs")` minimizes a cost function and returns an
`OptimizeResult` (`x`, `value`, `iterations`, `evaluations`, `converged`, `reason`,
`history`). `fun(x)` takes a list of floats and returns a float, or with `jac=True`
(the default for every method but SPSA) a `(value, gradient)` pair, so
`lambda x: qcore.gradient(circuit, terms, x)` is a valid `fun`. The methods are
`"gradient_descent"` (with `momentum`), `"adam"`, `"lbfgs"` (exact gradients) and
`"spsa"` (two values per step, no gradient, so it works on shot-based estimates);
options are keyword arguments, and a run is deterministic (SPSA's only randomness
is its `seed`). The learning rates and SPSA gains default to starting points tuned
to the example below, not recommendations.

A small VQE uses L-BFGS on the exact gradient, then SPSA on shot-based energies:

<!-- example: bindings/python/examples/vqe.py -->
```python
"""A small VQE: L-BFGS on exact (adjoint) gradients, then SPSA on shot-based energies."""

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

start = [0.5, -0.5, 0.5, -0.5]

# `qcore.gradient` returns (value, gradient), the pair L-BFGS wants.
result = qcore.minimize(lambda x: qcore.gradient(ansatz, hamiltonian, x), start, method="lbfgs")
print(f"L-BFGS energy after {result.iterations} iterations: {result.value:.9f}")
print(f"exact ground energy: {-math.sqrt(2):.9f}")


# SPSA needs only values, so it can run on shot-based estimates (seed 1000 + call).
calls = 0
std_error = float("nan")


def energy(x):
    global calls, std_error
    calls += 1
    estimate = qcore.estimate(ansatz.bind(x), hamiltonian, shots=4000, seed=1000 + calls)
    std_error = estimate["std_error"]
    return estimate["value"]


noisy = qcore.minimize(energy, start, method="spsa", a=0.6, max_iterations=300, seed=5)
exact, _ = qcore.gradient(ansatz, hamiltonian, list(noisy.x))
print(
    f"SPSA energy estimate (4000 shots): {noisy.value:.4f} ± {std_error:.4f}; "
    f"exact at its parameters: {exact:.4f}"
)
```

<!-- output: bindings/python/examples/vqe.py -->
```text
L-BFGS energy after 16 iterations: -1.414213562
exact ground energy: -1.414213562
SPSA energy estimate (4000 shots): -1.4090 ± 0.0157; exact at its parameters: -1.4072
```

## Hessians, metric tensor and natural gradient

`qcore.hessian(circuit, terms, values)` returns `(value, gradient, hessian)`, the
Hessian exact and as a `(P, P)` array; `qcore.parameter_shift_hessian` estimates it
from shots with standard errors (`2 × occurrences²` estimates, so keep circuits small).
`qcore.metric_tensor(circuit, values)` gives the Fubini–Study metric `g` of the
ansatz (the quantum Fisher information is `4 g`), and
`qcore.natural_gradient(circuit, terms, values, regularization)` returns
`(value, gradient, direction)` with `direction` solving `(g + εI) x = ∇E`. A redundant
parameter makes `g` singular, so `ε = 0` can raise `ValueError`; a small `ε` fixes it.

Descending along the natural gradient with the same step size as plain gradient
descent reaches the VQE ground energy in far fewer steps:

<!-- example: bindings/python/examples/natural_gradient.py -->
```python
"""Plain and natural-gradient descent on the VQE problem of vqe.py.

Both use the same step size; the natural gradient preconditions each step with the
metric tensor of the ansatz, (g + eps*I) x = grad E, and needs far fewer steps to reach
the ground energy of H = ZZ + 0.5 (XI + IX), which is -sqrt(2).
"""

import math

import qcore

STEP = 0.1
REGULARIZATION = 1e-3
TOLERANCE = 1e-6

ansatz = qcore.Circuit(2)
ansatz.ry(qcore.Param(0), 0)
ansatz.ry(qcore.Param(1), 1)
ansatz.cx(0, 1)
ansatz.ry(qcore.Param(2), 0)
ansatz.ry(qcore.Param(3), 1)
hamiltonian = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
ground = -math.sqrt(2)


def descend(natural):
    """Steps until E - E0 < TOLERANCE, and the energy reached."""
    x = [0.5, -0.5, 0.5, -0.5]
    for steps in range(2000):
        if natural:
            value, _, direction = qcore.natural_gradient(ansatz, hamiltonian, x, REGULARIZATION)
        else:
            value, direction = qcore.gradient(ansatz, hamiltonian, x)
        if value - ground < TOLERANCE:
            return steps, value
        x = [xi - STEP * d for xi, d in zip(x, direction)]
    raise RuntimeError("no convergence")


plain, e_plain = descend(natural=False)
natural, e_natural = descend(natural=True)
print(f"ground energy  -√2 = {ground:.6f}")
print(f"plain gradient   {plain:4} steps, E = {e_plain:.6f}")
print(f"natural gradient {natural:4} steps, E = {e_natural:.6f}")
```

<!-- output: bindings/python/examples/natural_gradient.py -->
```text
ground energy  -√2 = -1.414214
plain gradient    353 steps, E = -1.414213
natural gradient   78 steps, E = -1.414213
```

Next: [noise](noise.md).
