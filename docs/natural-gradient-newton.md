# Natural-gradient and Newton optimizers (M24): design record

**Status:** approved by the owner (#368, PR #369) with the proposed answer to each open
point (recorded at the end). Scope approved in #366 (2026-12-17). Delivered in #371,
#373, #375 and #377 (see "Delivery record").

**Goal.** The optimizers of M14 and M22 (`qcore_rt::optimize`, `docs/optimizers.md`,
`docs/optimizer-extensions.md`) gain two methods that use second-order information
which M23 already computes (`docs/variational-extensions.md`): quantum natural
gradient (QNG), preconditioned by the Fubini–Study metric tensor, and damped Newton,
on the Hessian. The cost function hands that information over through two new
optional fields of `Evaluation`, so the `Optimizer` trait stays as it is, and with
default options every existing optimizer gives the same result bit for bit (M24 row in
`docs/DESIGN.md`).

**Out of scope** (#366): shot-based metrics and QN-SPSA (M23 keeps the metric exact,
and no independent QN-SPSA is in the fixture environment); trust-region and
Newton-CG methods (SciPy `trust-exact`, `trust-ncg`, `Newton-CG`); metrics and Hessians
on MPS or through measurements and control flow (M23's limits); metric-aware Adam,
diagonal or block-diagonal metric approximations, and L-BFGS-B.

**Reference.** No external fixture. QNG with a fixed step is checked against the loop
of today's `crates/qcore-rt/examples/natural_gradient.rs`, which already matches Aer
through `natural_gradient` (M23 D3); Newton is checked against analytic properties
(one step on a quadratic, quadratic convergence, escape from a saddle). The damping
schedule is Nocedal and Wright, *Numerical Optimization* (2nd ed.), Algorithm 3.3.

## D1. API additions

```rust
pub struct Evaluation {
    pub value: f64,
    pub gradient: Option<Vec<f64>>,
    /// The metric tensor `g`, row-major `P × P`, or `None`. Read by `Qng` only.
    pub metric: Option<Vec<f64>>,
    /// The Hessian, row-major `P × P`, or `None`. Read by `Newton` only.
    pub hessian: Option<Vec<f64>>,
}

impl Evaluation {
    pub fn value_only(value: f64) -> Self;                       // unchanged
    pub fn with_gradient(value: f64, gradient: Vec<f64>) -> Self; // unchanged
    pub fn with_metric(value: f64, gradient: Vec<f64>, metric: Vec<f64>) -> Self;
    pub fn with_hessian(value: f64, gradient: Vec<f64>, hessian: Vec<f64>) -> Self;
}

impl From<qcore_sim::Hessian> for Evaluation { /* value, gradient, hessian */ }
```

- `qcore_rt::metric_evaluation(circuit, observable, values) -> Result<Evaluation,
  SimError>` returns the value, the adjoint gradient and the metric tensor in one
  call (`gradient` then `metric_tensor`, as `natural_gradient` calls them), so a QNG
  cost is one line; `qcore_rt::hessian(...).map(Evaluation::from)` is the Newton cost
  (owner decision 4).
- Two optimizers, both `Clone, Debug` with a `Default`:

  ```rust
  pub struct Qng {
      pub learning_rate: f64,          // η, default 0.1
      pub regularization: f64,         // ε, default 1e-3
      pub backtracking: bool,          // Armijo on η, default false
      pub max_line_search_steps: usize,// default 30, read only with backtracking
      pub max_iterations: usize,       // default 1000
      pub gradient_tolerance: f64,     // default 1e-8
      pub value_tolerance: f64,        // default 0
  }

  pub struct Newton {
      pub max_iterations: usize,       // default 100
      pub gradient_tolerance: f64,     // default 1e-8
      pub value_tolerance: f64,        // default 0
      pub max_line_search_steps: usize,// default 30
  }
  ```

  Neither has a `bounds` field (owner decision 3).
- `OptimizeError` gains `MetricRequired` and `HessianRequired` (beside
  `GradientRequired`, owner decision 1) and `NotPositiveDefinite { pivot: usize }` (QNG's
  `g + εI` not positive definite, as `SimError::NotPositiveDefinite` in M23).
  `DimensionMismatch { expected, got }` also covers a metric or Hessian whose length
  is not `P²`; its message changes from "gradient has …" to name the field.
- `StopReason` gains nothing: QNG and Newton stop on `GradientTolerance`,
  `ValueTolerance` or `MaxIterations` (Newton also on a line search that finds no step,
  as L-BFGS does).
- New public fields and variants break struct literals of `Evaluation` and exhaustive
  matches on `OptimizeError`; the crates are at 0.x, so this ships in a minor release
  and the changelog names it. No code in the repository builds `Evaluation` with a
  struct literal.

## D2. Evaluations and second-order checks

- The `Evaluator` gains a third requirement level beside value-only and gradient: it
  checks `metric` (QNG) or `hessian` (Newton) for presence, length `P²` and finite
  entries, at the start and at every point that becomes an iterate. A missing field at
  the start fails with `MetricRequired` / `HessianRequired` after that one evaluation,
  before any step.
- Only the lower triangle is read (the Cholesky factorisation's own order); symmetry
  is not checked. M23's metric and Hessian are symmetric by construction; a cost that
  passes an asymmetric matrix gets the result of its lower triangle, and the rustdoc
  says so.
- **Trial points.** A line-search trial that is rejected was still evaluated in full,
  because the cost function has no way to learn that only the value is wanted. Its
  metric or Hessian is not read. The accepted trial becomes the next iterate, so its
  second-order part is used. With `backtracking = false` QNG has no trials; Newton's
  first trial `α = 1` is accepted near a minimum. Changing the cost signature to pass
  a request is out of scope (owner decision 5).

## D3. Quantum natural gradient

Per iteration `k` at `x` with value `f`, gradient `∇f` and metric `g`:

1. Stop tests as gradient descent: `‖∇f‖∞ ≤ gradient_tolerance`, the value tolerance,
   or `k = max_iterations`.
2. `d` solves `(g + εI) d = ∇f`: `ε` is added to the diagonal of a copy of `g` in
   index order, then the Cholesky solve of M23 (pivot floor `1e-12` times the largest
   diagonal entry). The solve moves from `gradient.rs` into a crate-private
   `linalg` module, split into a factorisation and a triangular solve so that `Newton`
   can retry the factorisation alone (D4), shared by `natural_gradient`, `Qng` and
   `Newton`, with the same loops, so
   `natural_gradient` stays bitwise unchanged. A failed pivot is
   `NotPositiveDefinite { pivot }`.
3. Fixed step: `x_i ← x_i − η·d_i`, in index order, exactly the update of
   `natural_gradient.rs`. With the same `η`, `ε` and start, `Qng` therefore gives that
   loop's iterates bit for bit.
4. With `backtracking`: `α = η`, then up to `max_line_search_steps` halvings, accepting
   the first `x − α·d` with `f(x − α·d) ≤ f − 10⁻⁴·α·∇fᵀd` (the Armijo constant of
   L-BFGS). `∇fᵀd > 0` whenever `∇f ≠ 0`, because `g + εI` is positive definite.
   Each iteration restarts from `α = η`. No acceptable step stops the run with
   `MaxIterations`, as in L-BFGS.

`history.gradient_norm` is `‖∇f‖∞`, as for the other gradient-based optimizers, not
the natural-gradient norm.

## D4. Damped Newton

Per iteration `k` at `x` with value `f`, gradient `∇f` and Hessian `H`:

1. Stop tests as L-BFGS.
2. Damping (Nocedal and Wright, Alg. 3.3, owner decision 2): `β = 10⁻³ · max(1, maxᵢ|Hᵢᵢ|)`
   (the textbook's `10⁻³` scaled by the Hessian, so the schedule does not depend on
   the cost's units); `τ₀ = 0` if every `Hᵢᵢ > 0`, else `τ₀ = −minᵢ Hᵢᵢ + β`; try the
   Cholesky factorisation of `H + τⱼI` with M23's pivot floor; on failure
   `τⱼ₊₁ = max(2τⱼ, β)`. `τ` starts afresh each iteration, as in the textbook. A
   finite `H` succeeds once `τ` exceeds `−λ_min(H)` by the floor, so the loop ends;
   it is still capped at 64 tries, after which the run fails with
   `NotPositiveDefinite { pivot }` (a guard against a Hessian of `±1e300`, not a
   case the tests can reach otherwise).
3. `p` solves `(H + τI) p = −∇f`. `H + τI` is positive definite, so `∇fᵀp < 0`: `p`
   is a descent direction even where `H` is indefinite, and with `τ = 0` (a positive
   definite `H`) it is the pure Newton step.
4. Armijo backtracking from `α = 1`, halving up to `max_line_search_steps` times,
   accepting `f(x + α·p) ≤ f + 10⁻⁴·α·∇fᵀp`; no acceptable step stops the run with
   `MaxIterations`.

Newton takes no `bounds`: projecting a Newton step is not a convergent method (M22
D1's reason for L-BFGS). At an exact saddle (`∇f = 0`) the gradient test stops the
run, as for every gradient-based method; away from it the damping turns the step
downhill along the negative-curvature directions.

## D5. Determinism

- Both optimizers are sequential `f64` arithmetic in a fixed order, as in M14 D3: the
  same cost, start and options give the same result bit for bit, across runs and
  thread counts. Neither draws random numbers.
- `natural_gradient` keeps its arithmetic (the solve only moves). No kernel, sampler
  or RNG use outside `qcore_rt::optimize` and `qcore_rt::gradient` changes, so counts
  per seed of every existing circuit stay unchanged.

## D6. Python

- `qcore.minimize(fun, x0, method="qng", ...)` with `learning_rate`,
  `regularization`, `backtracking`, `max_line_search_steps`, `max_iterations`,
  `gradient_tolerance`, `value_tolerance`; `fun(x)` returns
  `(value, gradient, metric)`.
- `method="newton"` with `max_iterations`, `gradient_tolerance`, `value_tolerance`,
  `max_line_search_steps`; `fun(x)` returns `(value, gradient, hessian)`, so
  `lambda x: qcore.hessian(circuit, terms, x)` is a valid `fun`.
- The matrix is a `(P, P)` array-like (NumPy array or nested lists), read row-major.
  `jac=False` with either method, `bounds` with either, or a `fun` that returns a
  pair is a `ValueError` naming the method's expected return.
- `qcore.metric_evaluation(circuit, terms, values)` returns
  `(value, gradient, metric)` with `metric` a `(P, P)` `float64` array (D1).
- The stub and docstrings come through the generator (#135).

## Tests (implementation)

- **QNG against the M23 example.** The loop of today's `natural_gradient.rs`
  (`η = 0.1`, `ε = 10⁻³`, start `[0.5, −0.5, 0.5, −0.5]`) is copied into the test as
  the reference; `Qng` with `gradient_tolerance = 0` and `max_iterations` equal to the
  loop's step count gives every iterate and value bitwise. The example itself then
  moves onto `Qng`, and its existing test (`natural_gradient_example_needs_fewer_steps`)
  still holds: fewer steps than gradient descent at the same `η`, ground energy
  within `10⁻⁶`.
- **QNG options.** With `backtracking` on a cost where the fixed step overshoots,
  every accepted step satisfies the Armijo condition and the value decreases
  monotonically; on a circuit with a redundant parameter `ε = 0` fails with
  `NotPositiveDefinite` and `ε > 0` converges; a cost without a metric fails with
  `MetricRequired` after one evaluation; a metric of the wrong length is
  `DimensionMismatch`.
- **Newton, analytic.** A strictly convex quadratic `½xᵀAx − bᵀx` (with
  `A` symmetric positive definite, `P = 5`) reaches `A⁻¹b` in one iteration within
  `10⁻¹²`, with `τ = 0` and `α = 1`; Rosenbrock from `(−1.2, 1)` reaches `(1, 1)`
  within `10⁻⁶`, every accepted step satisfying Armijo; near the minimum
  `‖e_{k+1}‖ / ‖e_k‖²` stays below a fixed bound on the last steps (quadratic
  convergence, where gradient descent's ratio grows without bound).
- **Newton, indefinite.** `f = x² − y² + y⁴` from `(0.5, 0.01)` (next to the saddle at
  the origin, where `H` is indefinite): every step is a descent step, and the run
  reaches a minimum `(0, ±1/√2)` within `10⁻⁶`, not the saddle. A second case has an
  indefinite Hessian with a positive diagonal, so `τ₀ = 0` and the first Cholesky
  fails: `f = x² + y² + 3xy + x⁴ + y⁴` from `(0.1, −0.05)` (Hessian `[[2, 3], [3, 2]]`
  at the origin) descends at every step and reaches the minimum `(1/2, −1/2)` within
  `10⁻⁶`. (A Python prototype of D4 reached all three Newton cases: Rosenbrock in 21
  iterations, the two indefinite cases in 5 and 4.)
- **Newton on VQE.** The VQE problem with `qcore_rt::hessian` as the cost reaches the
  ground energy within `10⁻⁶`.
- **Unchanged.** Pinned M14 and M22 runs give the same `x`, `value`, `evaluations` and
  `history` bitwise as before; `natural_gradient` gives bitwise the same direction on
  the M23 test circuits; the existing tests pass unmodified.
- **Python tests** mirror the Rust tests through `qcore.minimize`, including a `fun`
  that returns a nested list for the matrix and each `ValueError`.
- **Mutation checks.** Each must fail a test:
  - QNG stepping along `∇f` instead of `d` (the bitwise example test);
  - QNG without `ε` on the diagonal (the redundant-parameter test);
  - Newton with `τ` always `0` (the indefinite test: it walks to the saddle or fails);
  - Newton's `τ` grown without the `max(·, β)` floor from `τ₀ = 0` (stalls at `0`);
  - the Armijo test with `+` in place of `−` on the slope term in QNG;
  - an `Evaluator` that skips the length check of the Hessian;
  - `From<Hessian>` dropping the gradient.

## Delivery

Ordered by what each PR's tests read (`AGENTS.md`):

1. The design (this record).
2. `Evaluation::{metric, hessian}` and constructors, `From<Hessian>`,
   `metric_evaluation`, the `OptimizeError` variants, the shared `linalg` solve, and
   the `Evaluator` checks (D1, D2).
3. `Qng` (D3), and `natural_gradient.rs` on it (after 2).
4. `Newton` (D4), and a Newton run in `vqe.rs` (after 2; independent of 3).
5. Python, `natural_gradient.py` and `vqe.py` on the new methods, the guide's
   expectation and Rust pages (`tools/sync_guide.py`) (after 3 and 4).
6. The close-out, then a minor release.

PRs 3 and 4 touch separate parts of `optimize.rs` and can be drafted in parallel once
2 lands.

### Delivery record

| Step | Issue / PR | What landed |
|---|---|---|
| 1 | #366 / #367, #368 / #369 | The proposal, then this record with the owner's decisions. |
| 2 | #370 / #371 | `Evaluation::{metric, hessian}`, `with_metric`, `with_hessian`, `From<Hessian>`, `qcore_rt::metric_evaluation`, `OptimizeError::{MetricRequired, HessianRequired, NotPositiveDefinite}`, the crate-private `linalg` module (`cholesky`, `cholesky_solve`) shared with `natural_gradient`, and the `Evaluator`'s second-order checks (D1, D2). |
| 3 | #372 / #373 | `Qng` (D3), and `natural_gradient.rs` on `GradientDescent` and `Qng` (353 and 78 steps, as before). |
| 4 | #374 / #375 | `Newton` (D4), and a Newton run in `vqe.rs` on `qcore_rt::hessian` (11 iterations to −√2). |
| 5 | #376 / #377 | `qcore.minimize(method="qng" / "newton")`, `qcore.metric_evaluation`, `natural_gradient.py` and `vqe.py` on them, the guide's expectation and Rust pages (D6). |
| 6 | #378 | This close-out. |

Where the delivery departs from or adds to D1–D6:

- **Error text reaches Python.** The new `DimensionMismatch` message ("gradient, metric
  or Hessian has …") changed a `ValueError` that a Python test matched; step 2 updated
  the test after CI caught it.
- **No acceptable step.** When backtracking finds no step within
  `max_line_search_steps` halvings, `Qng` and `Newton` stop with `MaxIterations` at the
  last iterate, as L-BFGS does; neither validates `max_line_search_steps` (0 means one
  trial).
- **Newton's options.** `Newton` checks only its tolerances; a zero `max_iterations`
  returns the start after one evaluation, as the other optimizers do.
- **Quadratic convergence.** On Rosenbrock the ratio `‖e_{k+1}‖ / ‖e_k‖²` near the
  minimum was 2 to 18; the test bounds it by 100 on at least two steps.
- **Python matrices.** `fun`'s matrix is read through `numpy.asarray(..., float64)`, so
  any array-like of numbers works; a matrix that is not two-dimensional and square is a
  `ValueError` naming the method's expected return, and a square one of the wrong size
  is Rust's `DimensionMismatch`. `jac=False` with either method is refused before the
  first evaluation. The `bounds` refusal message is shared by `"lbfgs"`, `"qng"` and
  `"newton"`.
- **The rounding floor.** On the VQE cost, a backtracking QNG run at
  `gradient_tolerance = 1e-8` reaches an energy within about `1e-16` of the ground with
  a gradient still near `1e-8`; there no trial passes the Armijo test, and whether the
  last steps still do depends on the platform's `libm`. The Python test passed locally
  and ended on `max_iterations` on CI, so it stops at `1e-6` (#377). The Rust tests use
  analytic costs for the Armijo runs and are not affected.
- **Mutation checks.** Every mutation listed above failed a test and was reverted:
  stepping along `∇f`, dropping `ε` and flipping the Armijo sign in QNG (#373); `τ`
  always `0`, `τ` grown without the `β` floor, a skipped Hessian length check and
  `From<Hessian>` dropping the gradient (#375). Step 2 also checked a reversed forward
  substitution and a skipped metric length check (#371), and step 5 a swapped metric
  and Hessian dispatch in `minimize` (#377).

## Owner decisions (2026-12-17)

The owner took the proposed answer to each point; the first alternative not taken is
named.

1. **Missing metric or Hessian.** New variants `MetricRequired` and `HessianRequired`,
   like `GradientRequired`. (Alternative: `InvalidOptions` with a message, which
   avoids new variants but makes the error a string to match on.)
2. **Damping schedule.** Nocedal and Wright Alg. 3.3 with `β` scaled by the largest
   diagonal entry, `τ` restarted each iteration, capped at 64 tries (D4).
   (Alternative: carry `τ` over between iterations, Levenberg–Marquardt style, which
   saves factorisations but makes the step depend on the run's past.)
3. **QNG with bounds.** No bounds for QNG, as for L-BFGS and Newton: a projected
   preconditioned step need not descend unless the metric is diagonal, and the method
   that fixes it (Bertsekas' projected Newton, with the active set treated apart) is a
   separate algorithm. This drops the proposal's "bounded runs never leave the box"
   criterion. (Alternative: clip after the step, as gradient descent does, and accept
   that a bounded run may stall or rise.)
4. **A helper for the QNG cost.** `metric_evaluation` in Rust and Python, plus
   `From<Hessian> for Evaluation` (D1). (Alternative: no helper, and the guide shows a
   cost that calls `gradient` and `metric_tensor` itself.)
5. **Wasted work on rejected trials.** Accept it and document it (D2). (Alternative:
   a second cost signature that receives what to compute, which changes the
   `Optimizer` trait the scope keeps.)
