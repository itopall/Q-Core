# Optimizers beyond M14 (M22): design record

**Status:** approved by the owner (#317, PR #320) with the proposed answer to each
open point (recorded at the end). Scope approved in #311 (2026-12-16). Delivered in
#325, #351, #357, #355, #356 and #359 (see "Delivery record").

**Goal.** The M14 optimizers (`qcore_rt::optimize`, `docs/optimizers.md`) gain a
derivative-free simplex method (Nelder–Mead), box bounds by projection, a strong-Wolfe
line search for L-BFGS, and SPSA gain calibration and resampling, with the Python API
and the guide page (M22 row in `docs/DESIGN.md`, #311). Every addition is off by
default: with default options each M14 optimizer gives the same result bit for bit.

**Out of scope** (#311): COBYLA and general constraints (SciPy changed implementations
in 1.16, so no reference pins its iterates); CMA-ES and population optimizers (no
reference in the fixture environment); adaptive shot schedules and automatic choice
of the gradient method (they need a cost function that takes a shot budget, an
interface change to make after M23); L-BFGS-B, natural gradients and Hessians.

**Reference.** SciPy 1.15.3 with NumPy 2.2.6, both already in `.venv-fixtures` as
Qiskit dependencies: `scipy.optimize._optimize._minimize_neldermead` and
`scipy.optimize._linesearch.line_search_wolfe2` (`scalar_search_wolfe2`, `_zoom`,
`_cubicmin`, `_quadmin`). Q-Core follows their arithmetic in the same order, so the
fixture checks are tight (D6). Where Q-Core departs from them, the section says so and
why.

## D1. API additions

```rust
/// A box: one closed interval per parameter, either side may be infinite.
#[derive(Clone, Debug, PartialEq)]
pub struct Bounds { /* lower: Vec<f64>, upper: Vec<f64> */ }

impl Bounds {
    /// `None` for an open side. Fails on NaN or `lower > upper`.
    pub fn new(pairs: &[(Option<f64>, Option<f64>)]) -> Result<Self, String>;
    pub fn lower(&self) -> &[f64];
    pub fn upper(&self) -> &[f64];
}
```

- `GradientDescent`, `Adam`, `Spsa` and the new `NelderMead` gain
  `bounds: Option<Bounds>` (default `None`). `Lbfgs` gains no such field: projecting a
  quasi-Newton step is not a convergent method, and L-BFGS-B is a separate algorithm.
- Checked before the first evaluation: `bounds.len() == start.len()`
  (`InvalidOptions` otherwise), and `start` inside the box (`InvalidOptions`
  otherwise; SciPy clips with a warning, and Q-Core has no warnings, owner decision 5).
  `lower == upper` is allowed and fixes that parameter.
- **Projection** is `x_i ← min(max(x_i, lower_i), upper_i)`, NumPy's `clip` in the
  same order.
- `Lbfgs` gains `line_search: LineSearch` with `LineSearch::{Armijo, StrongWolfe}`
  (default `Armijo`, the M14 search).
- `Spsa` gains `resamplings: usize` (default `1`) and
  `calibration: Option<SpsaCalibration>` (default `None`), with
  `SpsaCalibration { steps: 25, target_magnitude: 0.1, seed: 0 }` as its `Default`,
  and a public `Spsa::calibrated(&self, cost, start) -> Result<Spsa, OptimizeError<E>>`
  that returns a copy with `a` set and `calibration` cleared (D5).
- `StopReason` gains `SimplexTolerance` (Nelder–Mead's `xatol`/`fatol` stop,
  `converged = true`) and `MaxEvaluations` (Nelder–Mead's evaluation limit,
  `converged = false`) (owner decision 7).
- New public fields and variants break struct literals without `..Default::default()`
  and exhaustive matches on `StopReason`; the crates are at 0.x, so this ships in a
  minor release and the changelog names it.

## D2. Nelder–Mead

`NelderMead { adaptive: false, xatol: 1e-4, fatol: 1e-4, max_iterations: None,
max_evaluations: None, initial_simplex: None, bounds: None }`, value-only (a gradient
the cost returns is ignored), SciPy's algorithm step for step:

- **Coefficients.** Standard: `ρ = 1, χ = 2, ψ = 0.5, σ = 0.5`. Adaptive (Gao and Han
  2012): `ρ = 1, χ = 1 + 2/n, ψ = 0.75 − 1/(2n), σ = 1 − 1/n`.
- **Initial simplex.** Vertex 0 is `start`; vertex `k+1` is `start` with component `k`
  multiplied by `1.05`, or set to `0.00025` where it is zero. An `initial_simplex`
  (`n+1` vertices of length `n`) replaces it. With bounds, every vertex component above
  its upper bound is reflected (`2·upper − v`), then the vertex is clipped.
- **Order.** The `n+1` values are evaluated in vertex order, then vertices are sorted
  by value with a stable sort.
- **Stop test** at the top of each iteration: `max |v_j − v_0| ≤ xatol` over all
  components of vertices `1..n` **and** `max |f_0 − f_j| ≤ fatol`, giving
  `SimplexTolerance`.
- **Iteration.** `x̄ = (Σ_{j<n} v_j)/n`, summed in vertex order. Reflection
  `x_r = (1+ρ)x̄ − ρ·v_n`; if `f_r < f_0`, expansion `x_e = (1+ρχ)x̄ − ρχ·v_n`, keep
  the better of `x_e` (strictly) and `x_r`; else if `f_r < f_{n−1}`, keep `x_r`; else
  if `f_r < f_n`, outside contraction `x_c = (1+ψρ)x̄ − ψρ·v_n`, kept if `f_c ≤ f_r`;
  else inside contraction `x_cc = (1−ψ)x̄ + ψ·v_n`, kept if `f_cc < f_n`; a rejected
  contraction shrinks `v_j ← v_0 + σ(v_j − v_0)` for `j = 1..n`, each evaluated in
  order. With bounds every trial point is clipped before its evaluation (SciPy's rule).
  Then the stable sort again. Each product and sum is written in SciPy's order, so the
  trial points agree with SciPy's to rounding of the cost function only.
- **Counting.** `iterations` counts completed simplex updates. SciPy's `nit` starts
  at 1, so `iterations = nit − 1`. `max_iterations` and `max_evaluations` default (both
  `None`) to SciPy's `200·n` for `nit` and for evaluations, that is
  `200·n − 1` updates and `200·n` evaluations. Either limit, when set, applies alone, as
  in SciPy.
- **Departure: the evaluation limit inside an iteration.** SciPy aborts the iteration at
  the evaluation that would pass `maxfev`, after it may already have moved shrink
  vertices whose values are then stale. Q-Core stops before that evaluation and moves
  no vertex it has not evaluated, so the reported simplex is always consistent
  (`MaxEvaluations`). Runs that end on the tolerance or the iteration limit are
  unaffected (owner decision 6).
- **Result.** `x = v_0`, `value = f_0`. `history` has one `Step` per iteration, the
  sorted initial simplex included, with `value = f_0` and `gradient_norm = None`.

## D3. Bounds on gradient descent, Adam and SPSA

- **Gradient descent.** `v ← μ·v − η·g`, `x' ← clip(x + v)`, then `v ← x' − x` (the
  step actually taken). A wall therefore stops the velocity instead of letting it build
  up through the wall. With `bounds = None` the code path is the M14 one.
- **Adam.** `x' ← clip(x − η·m̂/(√ŝ + ε))`; the moments are unchanged.
- **SPSA.** The iterate is clipped after its step. Each perturbed point `x ± c_kΔ` is
  also clipped, so the cost never sees a point outside the box; the gradient estimate
  keeps the nominal `2c_k` denominator, which biases it next to a wall (owner decision 3).
- **Gradient tolerance.** With bounds the stop test and `history.gradient_norm` read
  the projected gradient: component `i` is `0` where `x_i = lower_i` and `g_i > 0`, or
  `x_i = upper_i` and `g_i < 0`, and `g_i` otherwise. At a box-constrained minimum it is
  zero (the KKT conditions for a box).

## D4. Strong-Wolfe line search for L-BFGS

`LineSearch::StrongWolfe` replaces only the backtracking loop of D2 in
`docs/optimizers.md`. The direction, the descent check, the first-step length and the
`sᵀy` pair check stay as they are.

- The direction is scaled first, `d ← t·d` with `t` the M14 first length
  (`min(1, 1/‖g‖₂)` with empty memory, `1` afterwards), and the search starts at
  `α₁ = 1` on the scaled direction. This is exactly SciPy's `line_search_wolfe2` called
  with `pk = t·d`, `old_fval = f_k` and `old_old_fval = None` (which makes its
  `α₁ = 1`). SciPy's rule `α₁ = min(1, 2.02·(f_k − f_{k−1})/φ'(0))` is not used: Nocedal
  and Wright recommend `α₁ = 1` for quasi-Newton methods, and it keeps the M14 first
  step.
- The search is `scalar_search_wolfe2` with `c₁ = 10⁻⁴`, `c₂ = 0.9`, no `amax`, at
  most 10 bracketing steps (doubling `α`), and `_zoom` with at most 10 steps: cubic
  interpolation through `(α_lo, α_hi, α_rec)` with the `0.2·Δα` safeguard, else
  quadratic with the `0.1·Δα` safeguard, else bisection. Each formula follows SciPy's
  order of operations (`_cubicmin`, `_quadmin`), and an interpolation that fails
  (division by zero, non-finite) falls back as SciPy's `ArithmeticError` path does.
- A trial point is `x_i + α·d_i`. Q-Core's cost returns the value and the gradient in
  one call, so every trial costs one evaluation, where SciPy counts `φ` and `φ'`
  calls apart. The sequence of trial step lengths is the same, and `evaluations` grows
  by SciPy's `φ`-call count.
- A search that ends without a step meeting both conditions stops the run with
  `MaxIterations` and `converged = false`, like an exhausted Armijo search. In SciPy
  that is an exhausted zoom (`None` step) or 10 bracketing steps without a
  conclusion (a step with no derivative returned).
  `max_line_search_steps` applies to `Armijo` only.
- With `Armijo` (the default) nothing changes.

## D5. SPSA calibration and resampling

- **Resampling.** Each iteration draws `r = resamplings` perturbations
  `Δ⁽¹⁾…Δ⁽ʳ⁾` in order from the iteration stream (each as in M14), evaluates
  `f(x + c_kΔ⁽ʲ⁾)` then `f(x − c_kΔ⁽ʲ⁾)` for `j = 1..r`, and steps with
  `ĝ_i = (Σ_j s_j Δ⁽ʲ⁾_i)/r`, `s_j = (f₊⁽ʲ⁾ − f₋⁽ʲ⁾)/(2c_k)`, summed in order of `j`.
  `history.value` is the mean of the `2r` evaluations, summed in evaluation order. With
  `r = 1` both formulas round exactly as M14's do (`Δ_i = ±1` and the division by 1 or 2
  are exact), so M14 results stay bit for bit. `2r` evaluations per iteration.
- **Calibration** (Spall 1998, "Implementation of the simultaneous perturbation
  algorithm"). At `start`, for `steps` draws from its own
  `SeededRng::new(calibration.seed)`: a perturbation `Δ` as above and
  `m_j = |f(x₀ + cΔ) − f(x₀ − cΔ)|/(2c)` with `c` the option (`c₀ = c`). Then
  `a = target_magnitude · (A + 1)^α / m̄` with `m̄ = (Σ_j m_j)/steps`, so the first
  step moves each parameter by about `target_magnitude`. A flat cost (`m̄ = 0`) is an
  `InvalidOptions` error naming the calibration. The `2·steps` evaluations count in
  `evaluations` and add no `history` entry.
- The calibration stream is separate from the iteration stream (owner decision 4), so
  `minimize` with `calibration` set is exactly `calibrated()` followed by `minimize`,
  and the iteration draws do not depend on whether `a` was calibrated. Qiskit's
  `SPSA.calibrate` (in `qiskit-algorithms`, not in the fixture environment) is not
  reproduced.

## D6. Fixtures

A new generator, `tools/gen_scipy_fixtures.py`, writes `fixtures/scipy/*.json` from
the same environment, with `scipy==1.15.3` and `numpy==2.2.6` pinned in
`tools/requirements-fixtures.txt` (owner decision 1). The test functions are written as
scalar Python expressions in the order the Rust tests evaluate them, so that the cost
values agree bit for bit:

- **`nelder_mead.json`.** For each case (2-D and 4-D convex quadratics, 2-D Rosenbrock
  from `(−1.2, 1)`, a quadratic whose minimum lies outside a box, standard and
  adaptive coefficients, one with an `initial_simplex`): the options, the sequence of
  evaluated points and values (recorded by wrapping the cost), `nit`, `nfev`, `x`,
  `fun` and the final simplex. NumPy's `argsort` is not stable, so the generator runs
  SciPy through an argsort that fails when NumPy's order of tied vertices differs from a
  stable sort (Q-Core's); ties do occur once a simplex collapses.
- **`wolfe.json`.** For fixed functions, points and directions (Rosenbrock, a
  quadratic, a direction too long for `α = 1`, one needing the zoom and the cubic step):
  the trial step lengths, the accepted `α`, `φ`-call count, and the cases where SciPy
  returns `None`.

Tolerances: `1e-12` on points, values and step lengths. Comparisons agree bitwise in
practice (the decisions read cost values computed identically); the margin covers
NumPy's `dot`, which may use fused multiply-add where Q-Core never does (`AGENTS.md`).

## D7. Determinism

- All additions are sequential `f64` arithmetic in a fixed order, as in M14 D3. The
  same cost function, start and options give the same result bit for bit, across runs
  and thread counts.
- SPSA's randomness stays in its own `SeededRng` streams (iteration and calibration);
  Nelder–Mead and the line search use none.
- No kernel, sampler or RNG use outside `qcore_rt::optimize` changes, so counts per
  seed of every existing circuit stay unchanged.

## D8. Python

- `qcore.minimize(..., method="nelder_mead")` with the options `adaptive`, `xatol`,
  `fatol`, `max_iterations`, `max_evaluations`, `initial_simplex`; `jac` defaults to
  `False` for it.
- `bounds=[(lower, upper), ...]` with `None` for an open side, as in SciPy, for
  `gradient_descent`, `adam`, `spsa` and `nelder_mead`; with `lbfgs` it is a
  `ValueError`.
- `line_search="armijo" | "strong_wolfe"` for `lbfgs`; `resamplings`,
  `calibration_steps`, `target_magnitude`, `calibration_seed` for `spsa` (calibration
  runs when `calibration_steps > 0`).
- `reason` gains `"simplex_tolerance"` and `"max_evaluations"`. The stub and
  docstrings come through the generator (#135).

## Tests (implementation)

- **Nelder–Mead against SciPy.** Every case of `nelder_mead.json`: the evaluated
  points and values in order, `iterations = nit − 1`, `evaluations = nfev`, `x`,
  `value` and the final simplex within `1e-12`. Plus an analytic check that adaptive
  coefficients reach a 10-D quadratic's minimum within `1e-4` in `x`, and a run that
  hits `max_evaluations` mid-shrink leaving a consistent simplex (D2's departure).
- **Strong Wolfe against SciPy.** Every case of `wolfe.json`: trial step lengths and
  the accepted `α` within `1e-12`, evaluation counts equal. On Rosenbrock from
  `(−1.2, 1)` every accepted step satisfies both strong-Wolfe conditions and the run
  reaches `(1, 1)` within `1e-6`.
- **Bounds.** Gradient descent, Adam and SPSA on separable quadratics whose minimum
  lies on a face and on a corner of the box reach the clipped analytic minimum
  (`1e-6`, SPSA `1e-3`); on a non-separable quadratic the projected gradient at the
  result is below the tolerance; no evaluated point leaves the box (the cost asserts
  it); invalid bounds and a start outside the box are errors; L-BFGS has no bounds.
- **SPSA calibration.** In one dimension `m_j = |g|` exactly on a quadratic, so `a`
  equals `target·(A+1)^α/|g|` within `1e-12`; in several dimensions the test recomputes
  `m̄` from the seed's draws; `minimize` with `calibration` equals `calibrated()` then
  `minimize` bitwise.
- **SPSA resampling.** On `f = ½Σ c_i x_i²` the difference is exact
  (`f₊ − f₋ = 2c_k Σ c_i x_i Δ_i`), so `Var(ĝ_i) = Σ_{j≠i} (c_j x_j)²/r`; over
  many seeds the empirical variance for `r = 1, 4` matches it within 5σ.
- **Unchanged.** Pinned M14 runs (each optimizer, default options) give the same `x`,
  `value`, `evaluations` and `history` bitwise as before the change; the existing M14
  tests pass unmodified.
- **VQE.** The example adds a calibrated SPSA run with `resamplings = 2`, within 5σ of
  the ground energy.
- **Python tests** mirror the Rust tests through `qcore.minimize`.
- **Mutation checks.** Each must fail a test:
  - Nelder–Mead with an unstable sort, with `≤` in place of `<` at the expansion
    choice, or without the reflection of the bounded initial simplex;
  - the zoom without the cubic step (always quadratic), or with `c₂` applied without
    the absolute value (weak Wolfe);
  - gradient descent that keeps the unclipped velocity;
  - the gradient tolerance read from the raw gradient instead of the projected one;
  - SPSA resampling that reuses one `Δ` for all `r` estimates;
  - calibration without the `(A + 1)^α` factor.

## Delivery

Ordered by what each PR's tests read (`AGENTS.md`):

1. The design (this record).
2. SciPy fixtures: `tools/gen_scipy_fixtures.py`, the pins, `fixtures/scipy/*.json`,
   the README regeneration note.
3. `Bounds` and projection for gradient descent, Adam and SPSA.
4. Nelder–Mead (after 2 and 3).
5. Strong-Wolfe line search (after 2; independent of 3 and 4).
6. SPSA calibration and resampling (after 3).
7. Python, the VQE example and the guide page (`tools/sync_guide.py`).
8. The close-out, then a minor release.

PRs 4, 5 and 6 touch separate parts of `optimize.rs` and can be drafted in parallel
once their prerequisites land.

### Delivery record

| Step | Issue / PR | What landed |
|---|---|---|
| 1 | #317 / #320 | This record, with the owner's decisions. |
| 2 | #323 / #325 | `tools/gen_scipy_fixtures.py`, the `scipy==1.15.3` and `numpy==2.2.6` pins, `fixtures/scipy/nelder_mead.json` (11 runs) and `fixtures/scipy/wolfe.json` (9 searches) (D6). |
| 3 | #350 / #351 | `Bounds` and `bounds: Option<Bounds>` on `GradientDescent`, `Adam` and `Spsa`, by projection (D1, D3). |
| 4 | #353 / #357 | `NelderMead`, `StopReason::{SimplexTolerance, MaxEvaluations}`, `Simplex` and `NelderMead::minimize_with_simplex` (D1, D2). |
| 5 | #354 / #355 | `LineSearch::{Armijo, StrongWolfe}` and `Lbfgs::line_search` (D1, D4). |
| 6 | #352 / #356 | `Spsa::resamplings`, `SpsaCalibration`, `Spsa::calibration` and `Spsa::calibrated` (D1, D5). |
| 7 | #358 / #359 | The Python API of D8, a calibrated SPSA run with two resamplings in `vqe.rs` / `vqe.py`, and the guide's expectation and Rust pages. |
| 8 | #360 | This close-out. |

Where the delivery departs from or adds to D1–D8:

- **Final simplex.** `OptimizeResult` has no place for it, but the fixture tests check
  it, so `Simplex` and `NelderMead::minimize_with_simplex` (SciPy's `final_simplex`)
  were added; `minimize` drops the simplex. `max_evaluations < n + 1` is
  `InvalidOptions`, and an iteration cut off by the evaluation limit adds no history
  entry and does not count, as in SciPy.
- **Strong-Wolfe search as a hook.** `strong_wolfe_search` is `#[doc(hidden)] pub` so
  the fixture tests can drive it with SciPy's points and directions; D1 does not list
  it, and whether it becomes documented API is open (`docs/DESIGN.md`, known
  follow-ups). Trial steps after a cubic step differ from SciPy by a few ULP (about
  1.3e-18 in `α`), because NumPy's `np.dot` in `_cubicmin` fuses a product and
  Q-Core never uses FMA; D6's 1e-12 margin covers it.
- **Bounds with momentum.** Gradient descent sets its velocity to the step actually
  taken after clipping, so a wall stops it; Adam leaves its moments unchanged. An open
  box (`(None, None)` on every side) takes the projected path and agrees with a run
  without bounds to rounding (1 ULP seen), not bit for bit; the bit-for-bit promise
  holds when `bounds` is not given.
- **SPSA calibration.** `calibrated()` with no calibration returns an unchanged copy;
  calibration points are clipped to the box (owner decision 3); a flat cost at the
  start (`m̄ = 0`) is `InvalidOptions`. With resampling, `history.value` is the mean of
  the `2r` evaluations in evaluation order.
- **Python options.** `target_magnitude` or `calibration_seed` without
  `calibration_steps > 0` is a `ValueError` rather than a silent no-op.
- **The VQE example.** The calibrated run uses `target_magnitude = 0.3`, ten calibration
  steps and 150 iterations of two resamplings (621 evaluations against the plain run's
  601); with 0.1 it reached only −1.349. It ends within 5σ of the exact energy at its
  parameters (−1.413), and Rust and Python print the same numbers.
- **Mutation checks.** Every mutation listed above failed a test and was reverted (the
  PR bodies say which). Three survived the first tests and got one of their own: the
  unstable sort (`tied_vertices_keep_their_order`), `≤` at the expansion choice
  (`an_expansion_that_only_ties_the_reflection_is_rejected`) and `c₂` without the
  absolute value in the zoom only (`zoom_rejects_a_step_that_is_still_steep`).

## Owner decisions (2026-12-16)

The owner took the proposed answer to each point; the first alternative not taken is
named.

1. **Fixture generator.** A new `tools/gen_scipy_fixtures.py` writing
   `fixtures/scipy/`, with `scipy==1.15.3` and `numpy==2.2.6` pinned. (Not taken:
   extend `tools/gen_aer_fixtures.py` and write into `fixtures/aer/`, which mixes
   sources under one name.)
2. **Where bounds live.** One shared `Bounds` type and an `Option<Bounds>` field on
   each optimizer that supports them. (Not taken: a `bounds` argument to
   `Optimizer::minimize`, which changes the trait for every optimizer and forces L-BFGS
   to reject it at run time anyway.)
3. **SPSA perturbations next to a wall.** Clip them, so the cost never sees a point
   outside the box, at the price of a biased estimate there. (Not taken: evaluate
   them where they land, which keeps the estimate unbiased but requires the cost to
   accept points up to `c_k` outside the box.)
4. **Calibration stream.** Its own `SeededRng` with its own seed. (Not taken: draw
   the calibration from the start of the iteration stream, as Qiskit does, so the
   iteration draws shift when calibration is switched on.)
5. **A start outside the box.** An `InvalidOptions` error. (Not taken: clip it
   silently, as SciPy does with a warning.)
6. **Nelder–Mead's evaluation limit.** Stop before an evaluation that would pass it,
   leaving a consistent simplex (D2). (Not taken: reproduce SciPy's stale shrink
   values for an exact match in that case too.)
7. **Stop reasons.** New `SimplexTolerance` and `MaxEvaluations` variants.
   (Not taken: reuse `ValueTolerance` and `MaxIterations`, which avoids a breaking
   change but blurs what stopped the run.)
