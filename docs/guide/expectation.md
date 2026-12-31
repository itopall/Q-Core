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

For circuits too wide for the state vector, see
[below](#more-than-100-qubits-pauli-propagation).

For noisy exact values, use a density-matrix [`Session`](noise.md#exact-noisy-results-density-matrix)
and its `expectation`.

## More than 100 qubits: Pauli propagation

`pauli_propagation(circuit, terms)` computes `⟨O⟩` on up to 10 000 qubits without a state: the
observable's Pauli strings move back through the circuit. Its cost is the number of strings.
Clifford gates leave that number alone, and every other rotation that reaches the observable
can double it, so small strings are dropped on the way: those below `min_coeff` (default
1e-6, in the units of the observable) and the smallest beyond `max_terms` (default 2^20).

**The value is then approximate**, and the result says by how much it can be off:

- `error_bound` is a guarantee: the exact value is no further away than this, up to rounding.
  It is 0 when nothing was dropped. It assumes the worst of every dropped string, so the real
  error is usually far smaller, but how much smaller is not known.
- `bound_is_informative` is `False` when the bound is no smaller than the observable's own
  range (`observable_norm`). Then **the error is not known**. A smaller `min_coeff` or a larger
  `max_terms` may help; if the value still moves when you change them, do not rely on it, and
  if it stops moving, that is a good sign and no proof.

<!-- example: bindings/python/examples/pauli_propagation.py -->
```python
"""One qubit of a 144-qubit grid by Pauli propagation, and how far to trust the value."""

import qcore

SIDE = 12  # a 12 x 12 grid
N = SIDE * SIDE
CENTRE = (SIDE // 2) * SIDE + SIDE // 2


def kicked_ising(steps, kick):
    """Per step an Rx on every qubit and an Rzz on every pair of neighbours."""
    c = qcore.Circuit(N)
    for _ in range(steps):
        for q in range(N):
            c.rx(kick, q)
        for q in range(N):
            if q % SIDE < SIDE - 1:
                c.rzz(0.4, q, q + 1)
            if q + SIDE < N:
                c.rzz(0.4, q, q + SIDE)
    return c


def show(name, circuit, **options):
    p = qcore.pauli_propagation(circuit, [("Z", [CENTRE], 1.0)], **options)
    if p["error_bound"] == 0:
        trust = "nothing was dropped"
    elif p["bound_is_informative"]:
        trust = f"error bound {p['error_bound']:.2g}"
    else:
        trust = "error not known"
    print(f"{name}: {p['value']:.4f}, {trust} ({p['peak_terms']} strings)")


show("2 steps", kicked_ising(2, 0.5), min_coeff=0)
show("4 steps, cut at 1e-4", kicked_ising(4, 0.1), min_coeff=1e-4)
show("4 steps, cut at 1e-6", kicked_ising(4, 0.1), min_coeff=1e-6)
show("8 steps, cut at 1e-3", kicked_ising(8, 0.5), min_coeff=1e-3)
```

<!-- output: bindings/python/examples/pauli_propagation.py -->
```text
2 steps: 0.7382, nothing was dropped (17 strings)
4 steps, cut at 1e-4: 0.9991, error bound 0.075 (473 strings)
4 steps, cut at 1e-6: 0.9997, error bound 0.014 (10852 strings)
8 steps, cut at 1e-3: 0.4392, error not known (56820 strings)
```

Good cases are observables on few qubits after a shallow circuit on any layout, a circuit
close to Clifford, or a short time evolution with small angles; width costs almost nothing.
Deep circuits with large angles are out of reach: the strings multiply with every layer. On a
line of qubits, compare with an MPS [session](sessions.md), which often does better there.
The other keys are `dropped_terms`, `peak_terms` and `rotations` (how many non-Clifford
rotations the circuit came down to). Noise, gradients and shots are not supported.
Measurements: [`docs/benchmarks/pauli-propagation.md`](../benchmarks/pauli-propagation.md).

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
`history`, `max_violation`). `fun(x)` takes a list of floats and returns a float, or with
`jac=True` (the default for every method but SPSA, QN-SPSA, Nelder–Mead, COBYLA and CMA-ES) a
`(value, gradient)` pair, so
`lambda x: qcore.gradient(circuit, terms, x)` is a valid `fun`. The methods are
`"gradient_descent"` (with `momentum`), `"adam"`, `"lbfgs"` (exact gradients),
`"spsa"` (two values per step, no gradient, so it works on shot-based estimates),
`"nelder_mead"` (the downhill simplex, values only), `"cobyla"` (values only, under
inequality and equality constraints), `"cma_es"` (values only, for costs that are noisy or
have no gradient), the second-order `"qng"` and
`"newton"` ([below](#hessians-metric-tensor-and-natural-gradient)), and three methods that
follow SciPy's iterates: `"newton_cg"` and `"trust_ncg"` (Newton steps by conjugate
gradients, with a line search or in a trust region, on the Hessian) and `"lbfgs_b"`
(L-BFGS with box bounds, on the gradient); options are keyword arguments,
and a run is deterministic (the only randomness of SPSA and CMA-ES is their `seed`). The
learning rates and SPSA gains default to starting points tuned to the example below, not
recommendations.

A small VQE uses L-BFGS on the exact gradient; damped Newton, Newton-CG and
trust-region Newton-CG on the exact Hessian; L-BFGS-B with every angle in `[-π, π]`;
COBYLA with the ansatz's entanglement bounded as well; CMA-ES on the exact energy; then, on
shot-based energies, SPSA, once with a hand-tuned gain and once calibrated and resampled,
and CMA-ES (see the options below):

<!-- example: bindings/python/examples/vqe.py -->
```python
"""A small VQE: L-BFGS on exact (adjoint) gradients; damped Newton, Newton-CG and
trust-region Newton-CG on the exact Hessian; L-BFGS-B with box bounds; COBYLA with an
entanglement constraint and box bounds; CMA-ES with box bounds; then, on shot-based
energies, SPSA, plain and with gain calibration and resampling, and CMA-ES."""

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

# `qcore.hessian` returns (value, gradient, hessian), the triple Newton wants.
newton = qcore.minimize(lambda x: qcore.hessian(ansatz, hamiltonian, x), start, method="newton")
print(f"Newton energy after {newton.iterations} iterations: {newton.value:.9f}")

# The same triple feeds SciPy's Newton-CG and trust-ncg, which use the Hessian only in
# products with a vector.
for method, name in [("newton_cg", "Newton-CG"), ("trust_ncg", "trust-region Newton-CG")]:
    run = qcore.minimize(lambda x: qcore.hessian(ansatz, hamiltonian, x), start, method=method)
    print(f"{name} energy after {run.iterations} iterations: {run.value:.9f}")

# L-BFGS-B keeps every angle it evaluates in [-pi, pi].
bounded = qcore.minimize(
    lambda x: qcore.gradient(ansatz, hamiltonian, x), start, method="lbfgs_b",
    bounds=[(-math.pi, math.pi)] * 4,
)
print(f"L-BFGS-B energy in [-π, π] after {bounded.iterations} iterations: {bounded.value:.9f}")

# COBYLA keeps the entanglement down: the concurrence |sin(x0) * cos(x1)| of the ansatz's
# state is at most 1/2, which raises the minimum to -1.375. The constraint and the bounds
# hold at the end; during the run COBYLA may evaluate the energy outside them.
constrained = qcore.minimize(
    lambda x: qcore.expectation(ansatz.bind(x), hamiltonian),
    start,
    method="cobyla",
    initial_radius=0.5,
    bounds=[(-math.pi, math.pi)] * 4,
    constraints=[{"type": "ineq", "fun": lambda x: 0.25 - (math.sin(x[0]) * math.cos(x[1])) ** 2}],
)
print(f"COBYLA energy with concurrence at most 1/2: {constrained.value:.6f}")

# CMA-ES needs only values too, and it evaluates no point outside the bounds.
cma_es = qcore.minimize(
    lambda x: qcore.expectation(ansatz.bind(x), hamiltonian),
    start,
    method="cma_es",
    initial_step=0.5,
    bounds=[(-math.pi, math.pi)] * 4,
)
print(f"CMA-ES energy in [-π, π] after {cma_es.evaluations} evaluations: {cma_es.value:.9f}")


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


# Calibration picks `a` from 10 perturbations at the start (first step about 0.3 per
# parameter) and `resamplings=2` averages two perturbations per step: half the
# iterations for about the same number of evaluations, and no `a` tuned by hand.
calls = 0
calibrated = qcore.minimize(
    energy, start, method="spsa", max_iterations=150, seed=5, resamplings=2,
    calibration_steps=10, target_magnitude=0.3, calibration_seed=3,
)
exact, _ = qcore.gradient(ansatz, hamiltonian, list(calibrated.x))
print(
    f"calibrated SPSA, 2 resamplings: {calibrated.value:.4f} ± {std_error:.4f}; "
    f"exact at its parameters: {exact:.4f}"
)


# CMA-ES on the same energies. Its tolerances cannot tell when noise hides all progress, so
# `max_evaluations` ends the run (about what SPSA spends); a population over the default of
# 8 averages more of the noise. `return_mean` ends with one evaluation at the mean of the distribution, so
# the estimate is not the luckiest of many noisy ones.
calls = 0
evolved = qcore.minimize(
    energy, start, method="cma_es", population=24, max_evaluations=600, seed=5,
    return_mean=True,
)
exact, _ = qcore.gradient(ansatz, hamiltonian, list(evolved.x))
print(
    f"CMA-ES energy estimate (4000 shots): {evolved.value:.4f} ± {std_error:.4f}; "
    f"exact at its parameters: {exact:.4f}"
)
```

<!-- output: bindings/python/examples/vqe.py -->
```text
L-BFGS energy after 16 iterations: -1.414213562
exact ground energy: -1.414213562
Newton energy after 11 iterations: -1.414213562
Newton-CG energy after 5 iterations: -1.414213562
trust-region Newton-CG energy after 11 iterations: -1.414213562
L-BFGS-B energy in [-π, π] after 14 iterations: -1.414213562
COBYLA energy with concurrence at most 1/2: -1.375000
CMA-ES energy in [-π, π] after 961 evaluations: -1.414213562
SPSA energy estimate (4000 shots): -1.4090 ± 0.0157; exact at its parameters: -1.4072
calibrated SPSA, 2 resamplings: -1.4160 ± 0.0158; exact at its parameters: -1.4128
CMA-ES energy estimate (4000 shots): -1.3890 ± 0.0161; exact at its parameters: -1.4138
```

Every option below is off by default, so a call without them gives the same result as
before.

- **Box bounds.** `bounds=[(lower, upper), ...]`, one pair per parameter with `None`
  for an open side (as in SciPy), keeps every point `fun` sees inside the box for
  `"gradient_descent"`, `"adam"`, `"spsa"`, `"nelder_mead"`, `"lbfgs_b"` and `"cma_es"`:
  steps are projected onto the box and the gradient tolerance reads the projected gradient
  (CMA-ES clips its points and penalizes the clipped distance in the ranking). A
  start outside the box is a `ValueError` (it is not clipped silently), and `"lbfgs"`,
  `"qng"`, `"newton"`, `"newton_cg"` and `"trust_ncg"` take no bounds. Near a wall SPSA clips its perturbations too, so its gradient estimate is
  biased there. `"cobyla"` takes `bounds` too, but **evaluates `fun` outside the box**
  (next point).
- **COBYLA and constraints.** `method="cobyla"` follows SciPy 1.15.3's
  `minimize(method="COBYLA")` step for step (`docs/cobyla-constraints.md`; SciPy 1.16 and
  later take other steps). `constraints` is a list of SciPy's dictionaries:
  `{"type": "ineq", "fun": g}` asks for `g(x) >= 0` and `{"type": "eq", "fun": h}` for
  `h(x) = 0`, where the function returns a float or a sequence of floats; no other method
  takes it. Constraints and bounds hold at the end, not during the run: COBYLA evaluates
  `fun` outside the bounds (its first steps alone can leave the box by `initial_radius`),
  so a `fun` that is undefined out there needs another method. The options are `initial_radius` (1, a
  reasonable first change of every parameter), `final_radius` (1e-4, roughly the accuracy
  in `x`), `max_evaluations` (1000) and `feasibility_tolerance` (2e-4).
  `result.max_violation` is the greatest violation at `x`, and a converged result never
  violates a constraint by more than `feasibility_tolerance`. With
  `reason="infeasible"` no evaluated point was within the tolerance; with
  `reason="radius_tolerance"` and `converged=False`, `x` is an earlier point that was, and
  it can be far from the minimum. Try a smaller `final_radius` for both.
- **CMA-ES.** `method="cma_es"` draws a population of points per generation, ranks their
  costs and moves its distribution towards the better ones (`docs/cma-es.md`). Use it when
  `fun` is noisy or has no gradient; with exact gradients L-BFGS stays the better choice (in
  the example above it needs far fewer evaluations). The options are `initial_step` (0.5,
  about a third of the distance within which you expect the minimum), `population` (`None`:
  `4 + floor(3 ln P)`), `max_evaluations`, `value_tolerance` (1e-12), `step_tolerance`
  (1e-11), `seed`, `return_mean` and `bounds`, which no evaluation leaves.
  - **Set `max_evaluations` for a shot-based cost.** The tolerances cannot tell when noise
    hides all progress, and the default limit is large (21588 for 4 parameters). Without a
    limit of your own a run spends thousands of evaluations and then ends with
    `reason="rounding_errors"`, or even `"step_tolerance"` and `converged=True`, which says
    nothing about the minimum when the cost is noisy.
  - **`return_mean`.** The result is the best evaluated point with the cost seen there. For
    a noisy cost that value is biased low, being the least of many noisy ones.
    `return_mean=True` ends with one more evaluation, at the mean of the distribution, and
    returns that point and value instead; it is meant for noisy costs with a `population`
    well above the default.
  - `reason="diverged"` means that the cost has no minimum, or that `initial_step` was far
    too small.
  - **Restarts.** On a cost with many local minima a run can end in one of them. There is no
    restart option: run again with twice the `population` and keep the best result
    ([below](#restarting-cma-es)).
- **Nelder–Mead.** `method="nelder_mead"` follows SciPy's `minimize(method="Nelder-Mead")`
  step for step, with `adaptive` (Gao and Han's dimension-dependent coefficients, meant for
  many parameters), `xatol`, `fatol`, `max_iterations`, `max_evaluations` and
  `initial_simplex`. It stops with `reason="simplex_tolerance"` when the simplex is
  small in both `x` and value, or `"max_evaluations"` before an evaluation that would
  pass the limit. It needs no gradient but many evaluations, so it suits a few
  parameters and an exact (or very smooth) cost.
- **Strong-Wolfe line search.** `line_search="strong_wolfe"` makes `"lbfgs"` accept a
  step only when it meets both strong-Wolfe conditions (SciPy's search), which keeps
  the curvature pairs well conditioned on hard problems; `"armijo"`, the default,
  only backtracks on sufficient decrease.
- **Newton-CG, trust-ncg and L-BFGS-B.** `method="newton_cg"`, `"trust_ncg"` and
  `"lbfgs_b"` follow SciPy's `Newton-CG`, `trust-ncg` and `L-BFGS-B` step for step
  (`docs/newton-cg-lbfgsb.md`). The first two take the `(value, gradient, hessian)`
  triple of `"newton"` and read the Hessian only in products with a vector; `"newton_cg"`
  takes `step_tolerance` (it stops with `reason="step_tolerance"` once a step's 1-norm
  is at most `P · step_tolerance`, SciPy's `xtol`), `max_cg_iterations`, `armijo` and
  `curvature`, and `"trust_ncg"` takes `initial_radius`, `max_radius` and `eta`.
  `"lbfgs_b"` takes `(value, gradient)`, `memory`, `max_evaluations`,
  `max_line_search_steps` and `bounds`; unlike the other methods its `value_tolerance`
  is on by default (SciPy's relative reduction test). Each method keeps SciPy's norm in
  its stop test and its defaults; an option out of range (`eta=0.3`,
  `armijo >= curvature`, `memory=0`, …) is a `ValueError`.
- **SPSA calibration and resampling.** `calibration_steps=k` sets the gain `a` from
  `k` perturbations at the start so that the first step moves each parameter by about
  `target_magnitude` (default 0.1); it has its own `calibration_seed`, so the
  iteration draws stay those of `seed`. `resamplings=r` averages `r` perturbations per
  step (`2r` evaluations), lowering the variance of each gradient estimate.

### Restarting CMA-ES

The loop doubles `population` for each restart and keeps the best run. A run with a large
population can still miss the lowest minimum, so what the loop returns is the best value
found, not a proof that nothing lower exists.

<!-- example: bindings/python/examples/cma_es_restarts.py -->
```python
"""CMA-ES restarted with a doubled population, on a cost with many local minima.

A run follows one distribution into one basin. A larger population ranks more points per
generation and is less easily caught, so each restart doubles it and the best run is kept.
The cost is the Rastrigin function: its minimum is 0 at the origin, surrounded by local
minima near the other points with integer coordinates.
"""

import math

import qcore


def rastrigin(x):
    return sum(v * v + 10.0 * (1.0 - math.cos(2.0 * math.pi * v)) for v in x)


start = [2.0, 2.0, 2.0, 2.0]
best = None
population = 8  # the default for 4 parameters
for restart in range(5):
    result = qcore.minimize(
        rastrigin, start, method="cma_es", initial_step=2.0, population=population, seed=restart
    )
    print(f"population {population:3}: {result.value:.6f} after {result.evaluations} evaluations")
    if best is None or result.value < best.value:
        best = result
    population *= 2

print(f"best value: {best.value:.6f}")
```

<!-- output: bindings/python/examples/cma_es_restarts.py -->
```text
population   8: 4.888516 after 1225 evaluations
population  16: 4.974790 after 1825 evaluations
population  32: 1.989918 after 3137 evaluations
population  64: 0.994959 after 4865 evaluations
population 128: 0.000000 after 6785 evaluations
best value: 0.000000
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

Two methods of `qcore.minimize` use these matrices; `fun` returns a triple, the matrix a
`(P, P)` NumPy array or nested lists, and neither method takes `bounds` or `jac=False`:

- **Quantum natural gradient.** `method="qng"` steps to `x − learning_rate · d` with
  `d` solving `(g + regularization · I) d = ∇E`; `fun` returns
  `(value, gradient, metric)`, which `qcore.metric_evaluation(circuit, terms, x)` gives
  in one call. `backtracking=True` halves the step from `learning_rate` until the
  Armijo condition holds, for a cost where a fixed step overshoots.
- **Damped Newton.** `method="newton"` adds a multiple of the identity to the Hessian
  until it is positive definite (so every step descends, even next to a saddle) and
  backtracks from a full step; `fun` returns `(value, gradient, hessian)`, so
  `lambda x: qcore.hessian(circuit, terms, x)` is a valid `fun`. Near a minimum it
  converges quadratically.

Descending along the natural gradient with the same step size as plain gradient
descent reaches the VQE ground energy in far fewer steps:

<!-- example: bindings/python/examples/natural_gradient.py -->
```python
"""Plain and natural-gradient descent on the VQE problem of vqe.py.

Both use the same step size; the natural gradient (method "qng") preconditions each step
with the metric tensor of the ansatz, (g + eps*I) x = grad E, and needs far fewer steps
to reach the ground energy of H = ZZ + 0.5 (XI + IX), which is -sqrt(2).
"""

import math

import qcore

STEP = 0.1
REGULARIZATION = 1e-3
TOLERANCE = 1e-6
MAX_STEPS = 2000
START = [0.5, -0.5, 0.5, -0.5]

ansatz = qcore.Circuit(2)
ansatz.ry(qcore.Param(0), 0)
ansatz.ry(qcore.Param(1), 1)
ansatz.cx(0, 1)
ansatz.ry(qcore.Param(2), 0)
ansatz.ry(qcore.Param(3), 1)
hamiltonian = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
ground = -math.sqrt(2)


def descend(natural):
    """Steps until E - E0 < TOLERANCE, and the energy reached, read from the history."""
    if natural:
        # `metric_evaluation` returns (value, gradient, metric), what "qng" wants.
        result = qcore.minimize(
            lambda x: qcore.metric_evaluation(ansatz, hamiltonian, x), START, method="qng",
            learning_rate=STEP, regularization=REGULARIZATION, max_iterations=MAX_STEPS,
        )
    else:
        result = qcore.minimize(
            lambda x: qcore.gradient(ansatz, hamiltonian, x), START, method="gradient_descent",
            learning_rate=STEP, max_iterations=MAX_STEPS,
        )
    for steps, value, _ in result.history:
        if value - ground < TOLERANCE:
            return steps, value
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

## Optimizing with shots

On hardware, or on a simulator that samples, every value and gradient costs shots.
`minimize(..., pass_request=True)` calls `fun(x, request)` with a `qcore.Request` that says
what the call needs (the gradient, the metric or Hessian, and how many shots), and `fun`
may return a `qcore.Evaluation` carrying the shots it ran and its standard errors.
`qcore.shot_cost(circuit, terms, default_shots, seed, allocation)` builds such a `fun`
from shot estimates and the parameter-shift rule; `qcore.exact_cost(circuit, terms)` is
the exact counterpart, computing only what each request asks for.

`method="icans"` (iCANS) is gradient descent that picks each parameter's gradient shots
per iteration from running averages of the gradient and its per-shot variance: few shots
far from the minimum, more near it. It needs `lipschitz`, a bound on the gradient's
Lipschitz constant (`Σ|c_k|` for a Hamiltonian under Pauli rotations), and stops on
`shot_budget`. Over `allocation="sampled"`, where each shot measures one term drawn by
`|c_k| / Σ|c_k|`, it is Rosalin. `method="qnspsa"` (quantum-natural SPSA) preconditions
SPSA's step with a running estimate of the metric from four fidelities per iteration;
`qcore.fidelity(circuit, x, y)` gives the overlap exactly, or with `shots` by the
compute–uncompute method. The design is in `docs/shot-aware-optimization.md`.

<!-- example: bindings/python/examples/shot_aware.py -->
```python
"""Shot-aware optimization on the VQE problem of vqe.py.

iCANS picks each parameter's gradient shots per iteration (method="icans" over
qcore.shot_cost), Rosalin is the same optimizer over term sampling
(allocation="sampled"), and QN-SPSA preconditions SPSA's step with a metric
estimated from fidelities (method="qnspsa").
"""

import math

import qcore

terms = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
ansatz = qcore.Circuit(2)
ansatz.ry(qcore.Param(0), 0)
ansatz.ry(qcore.Param(1), 1)
ansatz.cx(0, 1)
ansatz.ry(qcore.Param(2), 0)
ansatz.ry(qcore.Param(3), 1)
start = [0.5, -0.5, 0.5, -0.5]


def gap(x):
    """The exact energy at x above the ground energy -sqrt(2)."""
    return qcore.expectation(ansatz.bind(list(x)), terms) + math.sqrt(2)


for name, allocation in (("iCANS:  ", "equal"), ("Rosalin:", "sampled")):
    cost = qcore.shot_cost(ansatz, terms, 100, seed=7, allocation=allocation)
    result = qcore.minimize(
        cost,
        start,
        method="icans",
        pass_request=True,
        learning_rate=0.5,
        lipschitz=2.0,  # sum of |c_k| bounds it for Pauli rotations
        min_shots=10,
        max_iterations=10_000,
        shot_budget=200_000,  # requested shots, final evaluation included
    )
    print(f"{name} E - E0 = {gap(result.x):.4f}, {result.shots} shots run")

result = qcore.minimize(
    lambda x: qcore.expectation(ansatz.bind(x), terms),
    start,
    method="qnspsa",
    fidelity=lambda x, y: qcore.fidelity(ansatz, x, y),
    a=0.5,
    max_iterations=300,
    seed=5,
)
print(f"QN-SPSA: E - E0 = {gap(result.x):.6f} (exact energy and fidelity)")
```

<!-- output: bindings/python/examples/shot_aware.py -->
```text
iCANS:   E - E0 = 0.0000, 776256 shots run
Rosalin: E - E0 = 0.0002, 387924 shots run
QN-SPSA: E - E0 = 0.000003 (exact energy and fidelity)
```

## Shot-based and block-diagonal metrics

`qcore.metric_tensor(circuit, values, approx=..., shots=..., seed=...)` also computes
the block-diagonal (`approx="block"`, one circuit per layer of commuting generators)
and diagonal (`approx="diag"`) parts of the metric tensor, exact without `shots` or
estimated from `shots` per circuit. `approx="full"` with `shots` applies the
parameter-shift rule to the fidelity; unlike the exact metric or the sample-covariance
parts, a sampled full metric can be indefinite.

With `pass_request=True`, `method="qng"` runs over `qcore.shot_cost` with
`metric="full" | "block" | "diag"`, optional per-call shot counts (`value_shots`,
`gradient_shots`, `metric_shots`) and `shot_budget`. Setting `absolute_metric=True`
solves `(|g| + regularization · I) d = gradient` using the absolute values of `g`'s
eigenvalues, so an indefinite sampled metric still yields a step instead of failing
Cholesky factorisation. The design is in `docs/shot-based-metrics.md`.

<!-- example: bindings/python/examples/qng_shots.py -->
```python
"""Quantum natural gradient from shots on the VQE problem of vqe.py.

Runs method="qng" over qcore.shot_cost with the full metric (fidelity parameter-shift)
and with its block-diagonal approximation (one circuit per layer), plus a standalone
shot estimate of the block-diagonal metric via qcore.metric_tensor.
"""

import math

import numpy as np

import qcore

terms = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
ansatz = qcore.Circuit(2)
ansatz.ry(qcore.Param(0), 0)
ansatz.ry(qcore.Param(1), 1)
ansatz.cx(0, 1)
ansatz.ry(qcore.Param(2), 0)
ansatz.ry(qcore.Param(3), 1)
start = [0.5, -0.5, 0.5, -0.5]
shots = 1000


def gap(x):
    """The exact energy at x above the ground energy -sqrt(2)."""
    return qcore.expectation(ansatz.bind(list(x)), terms) + math.sqrt(2)


exact_block = qcore.metric_tensor(ansatz, start, approx="block")
sampled_block = qcore.metric_tensor(ansatz, start, approx="block", shots=shots, seed=7)
max_diff = float(np.max(np.abs(sampled_block - exact_block)))
print(f"block metric ({shots} shots): max |sampled - exact| = {max_diff:.4f}")

for name, metric in (("QNG full: ", "full"), ("QNG block:", "block")):
    cost = qcore.shot_cost(ansatz, terms, shots, seed=7)
    result = qcore.minimize(
        cost,
        start,
        method="qng",
        pass_request=True,
        metric=metric,
        absolute_metric=True,
        regularization=1e-2,
        learning_rate=0.1,
        max_iterations=60,
        gradient_tolerance=0.0,
    )
    print(f"{name} E - E0 = {gap(result.x):.4f}, {result.shots} shots run")
```

<!-- output: bindings/python/examples/qng_shots.py -->
```text
block metric (1000 shots): max |sampled - exact| = 0.0158
QNG full:  E - E0 = 0.0007, 2806000 shots run
QNG block: E - E0 = 0.0019, 1220000 shots run
```

Next: [noise](noise.md).
