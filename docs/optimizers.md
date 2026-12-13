# Optimizers for variational algorithms (M14): design record

**Status:** approved by the owner (#195, PR #196) with the proposed answer to each
open point (recorded at the end). Implemented so far: the optimizers in
`qcore_rt::optimize` (#197), and `qcore.minimize` with the VQE examples and the guide
page (#199).

**Goal.** Q-Core gains a small optimizer library on top of the M13 gradients: gradient
descent with momentum, Adam, L-BFGS and SPSA, behind one interface over a cost
function, with a result record that keeps the history, the VQE example moved onto it
and the Python API (M14 row in `docs/DESIGN.md`, #193). Natural gradients and
Hessians, new gradient backends, bounds and constraints, and global optimizers are out
of scope.

**Reference.** None outside the repository. Qiskit 2.6 ships no optimizers
(`qiskit-algorithms` is not a fixture dependency), and SciPy is not in the fixture
environment, so every check is analytic (see "Tests").

## D1. Interface

The cost function is a closure over the parameter vector. A variational cost needs
`qcore_rt::gradient` (exact, adjoint), `qcore_rt::parameter_shift` (shots) or just
`estimate` (value only), so the interface lets the function say which it can give.

```rust
pub struct Evaluation { pub value: f64, pub gradient: Option<Vec<f64>> }

pub trait Optimizer {
    fn minimize<E>(
        &self,
        cost: &mut dyn FnMut(&[f64]) -> Result<Evaluation, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>>;
}
```

- `gradient` is `Some` with one entry per parameter, or `None`. Gradient descent, Adam
  and L-BFGS refuse `None` (`OptimizeError::GradientRequired`). SPSA never reads it, so
  it works with a value-only cost.
- `OptimizeResult { x, value, iterations, evaluations, converged, reason, history }`.
  `history` has one `Step { iteration, value, gradient_norm: Option<f64> }` per
  iteration, the start included, with `gradient_norm` the max-norm `‖g‖∞`; for SPSA
  `value` is the mean of the iteration's two perturbed evaluations and the last entry
  is the final evaluation; `evaluations` counts calls of `cost`; `reason` is
  `StopReason::{GradientTolerance, ValueTolerance, MaxIterations}`; `converged` is
  `true` for the first two.
- `OptimizeError<E>`: `Cost(E)` (the cost function's own error, passed through),
  `GradientRequired`, `DimensionMismatch { expected, got }` (a gradient whose length
  is not `start.len()`), `NonFinite` (a value, gradient or parameter that is not
  finite; the result so far is not returned) and `InvalidOptions(String)`.
- Options are plain structs with `Default` (D2), checked before the first evaluation.
  `start` must be non-empty.
- Every optimizer is a plain `Clone` value, holds no state between calls and does no
  I/O.

## D2. Algorithms

Notation: `x_k` the parameters, `g_k` the gradient, `f_k` the value at iteration `k`.

**Gradient descent with momentum** (`GradientDescent { learning_rate: 0.1, momentum:
0.0, max_iterations: 1000, gradient_tolerance: 1e-8, value_tolerance: 0.0 }`):
`v ← μ·v − η·g`, `x ← x + v` (heavy ball). With `momentum = 0` it is the plain loop of
the M13 VQE example.

**Adam** (`Adam { learning_rate: 0.05, beta1: 0.9, beta2: 0.999, epsilon: 1e-8,
max_iterations: 1000, gradient_tolerance: 1e-8, value_tolerance: 0.0 }`):
`m ← β₁m + (1−β₁)g`, `s ← β₂s + (1−β₂)g²`, `x ← x − η·(m/(1−β₁ᵏ)) / (√(s/(1−β₂ᵏ)) + ε)`
with `k` counted from 1 (the bias correction is part of the algorithm; a mutation
check covers it).

**L-BFGS** (`Lbfgs { memory: 10, max_iterations: 200, gradient_tolerance: 1e-8,
value_tolerance: 0.0, max_line_search_steps: 30 }`): the two-loop recursion on the
last `memory` pairs `(s, y)` gives a direction `d`, with a first-step length of
`min(1, 1/‖g‖)` (empty memory) and `1` afterwards. The line search is backtracking on the
Armijo condition `f(x+αd) ≤ f(x) + 10⁻⁴·α·gᵀd`, starting at that length and halving
each time. A pair is stored only when `sᵀy > 10⁻¹⁰·‖s‖·‖y‖`, so the implicit
inverse Hessian stays positive definite without a Wolfe search. If `d` is not a
descent direction (`gᵀd ≥ 0`) the memory is cleared and the step is steepest descent.
A line search that exhausts `max_line_search_steps` stops with `MaxIterations`
(`converged = false`).

**SPSA** (`Spsa { a: 0.2, c: 0.1, big_a: 10.0, alpha: 0.602, gamma: 0.101,
max_iterations: 200, seed: 0 }`, Spall's standard exponents): at iteration `k ≥ 0`,
`a_k = a/(A+k+1)^α`, `c_k = c/(k+1)^γ`; a perturbation `Δ ∈ {−1, +1}ⁿ` with one
Rademacher draw per component from one `SeededRng::new(seed)` (the low bit of
`next_u64()`, components in order); `ĝ = (f(x + c_kΔ) − f(x − c_kΔ)) / (2c_k) · Δ`
(`1/Δᵢ = Δᵢ`); `x ← x − a_k ĝ`. Two evaluations per iteration, whatever `n` is, plus
one at the end for the reported `value`. SPSA has no tolerance stop (its steps are
noisy by design): it ends at `MaxIterations`, and `converged` is `false` for it by
definition.

**Stopping (gradient-based).** After each accepted step the run stops when
`‖g‖∞ ≤ gradient_tolerance` (`GradientTolerance`) or, when `value_tolerance > 0`,
when `|f_k − f_{k−1}| ≤ value_tolerance·max(1, |f_k|)` (`ValueTolerance`); otherwise
at `max_iterations`.

## D3. Determinism

- Every optimizer is single-threaded sequential `f64` arithmetic in a fixed order: no
  parallel reductions, no fused multiply-add written by hand, no hash-ordered
  containers. The same cost function, start and options give the same result bit for
  bit; the cost function's own determinism (the M13 gradient is independent of the
  thread count) carries through.
- SPSA's only randomness is its own `SeededRng` (the seed is an option). A cost
  function that itself samples (`estimate`, `parameter_shift`) gets its seeds from the
  caller; the VQE example derives one per call from a counter (D6). The library never
  seeds the cost function.
- The module adds code and changes no kernel, sampler or RNG use, so counts per seed
  of every existing circuit stay unchanged on every backend, and the existing seed
  tests check it.

## D4. Where it lives

`qcore_rt::optimize` (module `crates/qcore-rt/src/optimize.rs`, re-exported at the
crate root). It needs `SeededRng` from `qcore-sim` and sits beside `gradient`, whose
output it consumes, and the VQE example. `qcore-algo` depends only on `qcore-ir`, and
the optimizers are not circuit algorithms, so they stay out of it. The module does
not name `Circuit` or `Observable`: a cost function over a plain `&[f64]` also serves a
user's own objective.

## D5. Python

One function, in the style of SciPy's `minimize`:

```python
result = qcore.minimize(fun, x0, method="adam", jac=True, **options)
```

- `fun(x)` takes a list of floats and returns a float, or with `jac=True` a
  `(value, gradient)` pair (so `lambda x: qcore.gradient(circuit, terms, x)` is a
  valid `fun`). `jac=False` (the default for `method="spsa"`) means value only.
- `method` is `"gradient_descent"`, `"adam"`, `"lbfgs"` or `"spsa"`; `options` are
  the keyword names of D2 (`learning_rate`, `max_iterations`, `seed`, …). An unknown
  method or option is a `ValueError`; an exception in `fun` propagates unchanged.
- The result is a frozen `OptimizeResult` with `x` (a NumPy array), `value`,
  `iterations`, `evaluations`, `converged`, `reason` and `history` (a list of
  `(iteration, value, gradient_norm)` tuples, `gradient_norm` is `None` for SPSA).
- The stub and docstrings come through the generator (#135).

## D6. The VQE example

`crates/qcore-rt/examples/vqe.rs` and `bindings/python/examples/vqe.py` keep their
ansatz and Hamiltonian (ground energy −√2) and replace the hand-written loop:

- the exact-gradient run uses L-BFGS and prints the iteration count next to the energy;
- a shot-based run uses SPSA on `estimate` values (`shots` per evaluation, the seed of
  evaluation `i` is `base + i`) and prints the energy and the standard error of the
  last evaluation;
- an assertion checks the L-BFGS energy within `1e-6` of the analytic value.

## Tests (implementation)

- **Closed-form first steps.** Gradient descent with and without momentum and Adam
  on `f(x) = ½·Σ cᵢxᵢ²` for two iterations, against values worked out by hand
  (`1e-15`), Adam's included, which is where the bias correction shows.
- **Convex quadratics.** Each gradient-based optimizer reaches the minimum of a
  well- and an ill-conditioned (`c` from 1 to 100) quadratic within `1e-6` in `x`;
  L-BFGS in at most `2n + 5` iterations on the well-conditioned one.
- **Rosenbrock.** L-BFGS reaches `(1, 1)` within `1e-6`; Adam within `1e-3` in
  `10 000` iterations; gradient descent is not run on it (it needs a tuned rate and
  proves nothing).
- **SPSA.** The perturbation sequence of a seed is fixed (a test pins the first draws
  against `SeededRng`); on a noisy quadratic the final value is below 0.05 from
  a start at value 3; two runs with one seed are identical, two seeds differ.
- **VQE.** The Rust example's loop reaches the ground energy within `1e-6`
  (L-BFGS) and within 5σ of the analytic value from the shot-based SPSA run.
- **Errors.** A cost that errs, returns `NaN`, returns a gradient of the wrong length
  or no gradient where one is needed; invalid options; an empty start.
- **Determinism.** A run repeated and a run under 1 and 4 rayon threads give the same
  `x` bitwise (the cost function being the adjoint gradient).
- **Python tests.** They mirror the Rust tests through `qcore.minimize`.
- **Mutation checks.** Each of these must fail a test:
  - Adam without the bias correction;
  - L-BFGS that stores every `(s, y)` pair, without the `sᵀy` check (a double-well
    function with a region of negative curvature, whose run length is pinned; the
    Rosenbrock start `(−1.2, 1)` never reaches such a pair);
  - L-BFGS that drops the Armijo check;
  - SPSA that uses one draw for all components, or a one-sided difference
    `f(x + c_kΔ) − f(x)`;
  - momentum without accumulating the velocity (`v ← −η·g`, `x ← x + v + μ·v_old`),
    which agrees with the heavy ball for two steps, so the hand-worked check runs
    three.

## Out of scope

- Natural gradients, Hessians and quantum natural gradient.
- Bounds, constraints and projection.
- Global and population optimizers (COBYLA, Nelder–Mead, CMA-ES, annealing).
- Automatic choice of the gradient method, shot schedules and adaptive shot counts.
- Gradient noise models (SPSA resampling, gain calibration).
- Gradients on MPS or stabilizer backends (the M13 list).
- A strong-Wolfe line search (owner decision 3).

## Delivery

The PRs follow M11–M13, ordered by what each PR's tests read (`AGENTS.md`). No
fixture is needed, so there is no fixture PR:

1. The design (this record).
2. `qcore_rt::optimize`: the interface, the four optimizers and their tests.
3. Python (`qcore.minimize`), the VQE example on the library, and the guide page.
4. The close-out, then v0.11.0.

## Owner decisions (2026-12-13)

The owner took the proposed answer to each point; the first alternative not taken is
named.

1. **Module location.** `qcore_rt::optimize`. (Not taken: `qcore-algo`, which would
   gain a `qcore-sim` dependency; or a new `qcore-opt` crate with a manifest, a
   release entry and a Python-binding dependency of its own.)
2. **One interface.** One `Optimizer` trait with an optional gradient, as in D1.
   (Not taken: `GradientOptimizer` and `ValueOptimizer` traits, which move the
   `GradientRequired` error to compile time and double the Python surface.)
3. **L-BFGS line search.** Backtracking on the Armijo condition with the `sᵀy`
   curvature check, as in D2. (Not taken: strong Wolfe with zoom, which is longer, has
   more branches to test, and gains little at the 4–20 parameters of a variational
   circuit.)
4. **Python shape.** One `qcore.minimize(fun, x0, method=…)`. (Not taken: one class
   per optimizer, which fits Rust's structs but needs four stubs and four sets of
   docstrings.)
5. **Defaults.** The values in D2: learning rate 0.1 (gradient descent) and 0.05
   (Adam), SPSA's `a = 0.2`, `c = 0.1`, `A = 10`. They are tuned only to the VQE
   example and documented as starting points, never as recommendations.
6. **History.** `history` always on (one small struct per iteration). (Not taken: an
   option to switch it off; a 10 000-iteration run holds under 400 KiB.)
