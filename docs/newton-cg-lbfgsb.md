# Newton-CG, trust-region and L-BFGS-B optimizers (M25): design record

**Status:** approved by the owner (#386, PR #389) with the proposed answer to each open
point (recorded at the end), for the scope proposed in #383. Delivered in #394, #405,
#410, #412, #414 and #417 (see "Delivery record").

**Goal.** The optimizers of M14, M22 and M24 (`qcore_rt::optimize`,
`docs/optimizers.md`, `docs/optimizer-extensions.md`,
`docs/natural-gradient-newton.md`) gain three methods that SciPy also implements, so
each can be checked against SciPy's iterates: Newton-CG (a Newton step solved by
truncated conjugate gradients, then a Wolfe line search), trust-region Newton-CG
(Steihaug's conjugate gradients inside a trust region) and L-BFGS-B (limited-memory
BFGS with box bounds). The first two read the Hessian that M24 put in `Evaluation`;
the third takes M22's `Bounds`. The `Optimizer` trait and `Evaluation` stay as they
are, and with default options every existing optimizer gives the same result bit for
bit (M25 row in `docs/DESIGN.md`).

**Out of scope** (#383): trust-exact and trust-krylov; a cost signature that receives
a request (#368), QN-SPSA, shot-based or block-diagonal metrics, adaptive shot
schedules and automatic choice of the gradient method (the next optimizer milestone);
COBYLA, general constraints, CMA-ES and population optimizers (the one after);
metric-aware Adam, metric approximations, bounds for QNG and Newton; Hessians or
metrics on MPS or through measurements and control flow.

**Reference.** SciPy 1.15.3 and NumPy 2.2.6, already pinned in
`tools/requirements-fixtures.txt` and used by `tools/gen_scipy_fixtures.py` (M22 D6):

- `minimize(method="trust-ncg")`: `_minimize_trust_region` with
  `CGSteihaugSubproblem` (`scipy/optimize/_trustregion.py`, `_trustregion_ncg.py`),
  pure Python, no line search;
- `minimize(method="Newton-CG")`: `_minimize_newtoncg`
  (`scipy/optimize/_optimize.py`), pure Python, whose line search
  `_line_search_wolfe12` runs MINPACK-2's `dcsrch` (`_dcsrch.py`, a Python
  translation) and falls back to `line_search_wolfe2`, the search M22's
  `strong_wolfe_search` already follows;
- `minimize(method="L-BFGS-B")`: the compiled `_lbfgsb.setulb`, Byrd, Lu, Nocedal and
  Zhu's algorithm in its version 3.0 (with Morales and Nocedal's 2011 correction of the
  subspace step), whose line search is the same `dcsrch`.

The algorithms are Nocedal and Wright, *Numerical Optimization* (2nd ed.), Algorithm
7.1 (line-search Newton-CG), Algorithm 7.2 (CG-Steihaug) and Algorithm 4.1 (trust
region), and Byrd, Lu, Nocedal and Zhu, *A limited memory algorithm for bound
constrained optimization* (SIAM J. Sci. Comput. 16, 1995).

## D1. API additions

Three optimizers, each `Clone, Debug` with a `Default`, behind the unchanged
`Optimizer` trait. Field names follow the existing optimizers; the SciPy option each
one maps to is named in its rustdoc.

```rust
pub struct NewtonCg {
    pub max_iterations: usize,        // default 1000 (SciPy: 200·P)
    pub step_tolerance: f64,          // SciPy xtol, default 1e-5: stop when ‖Δx‖₁ ≤ P·xtol
    pub gradient_tolerance: f64,      // default 1e-8, ‖g‖∞ (SciPy has none; 0 turns it off)
    pub value_tolerance: f64,         // default 0
    pub max_cg_iterations: Option<usize>, // default None = 20·P, as SciPy
    pub armijo: f64,                  // SciPy c1, default 1e-4
    pub curvature: f64,               // SciPy c2, default 0.9
}

pub struct TrustNcg {
    pub initial_radius: f64,          // default 1.0
    pub max_radius: f64,              // default 1000.0
    pub eta: f64,                     // acceptance threshold, default 0.15, in [0, 0.25)
    pub max_iterations: usize,        // default 1000 (SciPy: 200·P)
    pub gradient_tolerance: f64,      // SciPy gtol, default 1e-4, on ‖g‖₂ (see below)
    pub value_tolerance: f64,         // default 0
}

pub struct LbfgsB {
    pub memory: usize,                // SciPy maxcor, default 10
    pub max_iterations: usize,        // default 15000
    pub max_evaluations: usize,       // SciPy maxfun, default 15000
    pub gradient_tolerance: f64,      // SciPy gtol (pgtol), default 1e-5, on the projected gradient's ‖·‖∞
    pub value_tolerance: f64,         // SciPy ftol (factr·eps), default 2.220446049250313e-9
    pub max_line_search_steps: usize, // SciPy maxls, default 20
    pub bounds: Option<Bounds>,       // None: every side infinite
}
```

- **Stop reasons.** `StopReason` gains `StepTolerance` (Newton-CG's `xtol` test, the
  only stop test of SciPy's Newton-CG). The other stops map onto existing variants
  (owner decision 4): `GradientTolerance` for trust-ncg's `gtol` and L-BFGS-B's
  projected-gradient `pgtol`; `ValueTolerance` for L-BFGS-B's relative reduction;
  `MaxEvaluations` for L-BFGS-B's `maxfun`; `MaxIterations` for the iteration limit
  and for every run that ends without an acceptable step, as L-BFGS, QNG and Newton
  already do (a failed line search, a trust-region model that predicts no decrease,
  Newton-CG's inner loop exhausted on a non-positive-definite Hessian), with
  `converged = false`.
- **Norms.** Each method keeps SciPy's norm in its stop test, so a fixture run stops
  at the same iterate: trust-ncg tests `‖g‖₂ < gtol`, L-BFGS-B the projected gradient's
  `‖·‖∞`, Newton-CG the step's `‖·‖₁`. The rustdoc of `StopReason::GradientTolerance`
  changes from "`‖g‖∞ ≤ gradient_tolerance`" to "the optimizer's gradient test (see its
  `gradient_tolerance`)". `history.gradient_norm` stays `‖g‖∞` for every method.
- **Value tolerance.** `NewtonCg` and `TrustNcg` use the shared test
  (`|f_k − f_{k−1}| ≤ value_tolerance · max(1, |f_k|)`), off by default. `LbfgsB` uses
  SciPy's `(f_k − f_{k+1}) / max(|f_k|, |f_{k+1}|, 1) ≤ value_tolerance`, on by
  default as in SciPy, and its rustdoc says so.
- **Errors.** No new `OptimizeError` variant. `NewtonCg` and `TrustNcg` require a
  Hessian (`HessianRequired`, M24 D2); `LbfgsB` requires a gradient
  (`GradientRequired`); a start outside the box is `InvalidOptions` (M22 owner
  decision 5); options out of range (`eta` outside `[0, 0.25)`,
  `initial_radius ≥ max_radius`, `armijo ≥ curvature`, `memory = 0`, …) are
  `InvalidOptions` with SciPy's condition as the message.
- **Defaults.** SciPy's defaults that depend on `P` (`maxiter = 200·P`) become a fixed
  1000, as the other optimizers have fixed defaults; `max_cg_iterations` keeps SciPy's
  `20·P` because it bounds the inner solve, not the run. The fixtures set every option
  explicitly, so the defaults do not affect them.
- A new public variant breaks exhaustive matches on `StopReason`; the crates are at
  0.x, so this ships in a minor release and the changelog names it.

## D2. Evaluations

- Every evaluation goes through the existing `Evaluator`, with M24's checks: the
  Hessian (Newton-CG, trust-ncg) for presence, length `P²` and finite entries at the
  start and at every point that becomes an iterate; the gradient for L-BFGS-B.
- **Hessian–vector products.** Both Newton-CG methods use the Hessian only through
  products `H v`, computed by one crate-private routine that reads the lower triangle
  (M24 D2: a cost's matrix counts by its lower triangle) and sums each row in index
  order. For a symmetric `H` this equals `H.dot(v)`. The methods never factorise `H`,
  so a later cost that supplies only products (the request signature of the next
  optimizer milestone) can feed them without changing their steps.
- **Wasted work.** A rejected trust-region step and a rejected line-search trial were
  evaluated in full (M24 D2 and its owner decision 5); a rejected trust-region step's
  Hessian is not read. `OptimizeResult::evaluations` counts every call, so it is not
  SciPy's `nfev`, which counts values only; the fixtures compare points, not counts.

## D3. Newton-CG

Per iteration `k` at `x` with gradient `∇f` and Hessian `H`, following
`_minimize_newtoncg` line by line:

1. Stop tests: `k = max_iterations`, then (Q-Core's addition, off when
   `gradient_tolerance = 0`) `‖∇f‖∞ ≤ gradient_tolerance` and the value tolerance.
   SciPy's own test, `‖Δx‖₁ ≤ P·step_tolerance` on the step just taken, ends the
   iteration that took it (`StepTolerance`).
2. **Truncated CG** on `H p = −∇f` from `p = 0`, with `r = ∇f`, `d = −r`,
   `tol = min(0.5, √‖∇f‖₁)·‖∇f‖₁`, for at most `max_cg_iterations` inner steps: stop
   when `‖r‖₁ ≤ tol`; with curvature `κ = dᵀ H d`, stop if `0 ≤ κ ≤ 3ε_mach`; if `κ < 0`,
   stop, and on the first inner step take `p = (rᵀr / −κ)·(−∇f)` (steepest descent
   scaled by the curvature); otherwise the standard CG update. An inner loop that runs
   out ends the run (`MaxIterations`, `converged = false`), as SciPy's status 3.
3. **Line search** (owner decision 1): MINPACK-2's `dcsrch` as SciPy's
   `scalar_search_wolfe1` calls it (`c1 = armijo`, `c2 = curvature`, `amax = 50`,
   `amin = 1e-8`, `xtol = 1e-14`, at most 100 trials, the first trial
   `α₁ = min(1, 1.01·2(f_k − f_{k−1}) / ∇fᵀp)`, or 1 when that is negative or on the
   first iteration). When `dcsrch` returns no step, M22's `strong_wolfe_search`
   (SciPy's `line_search_wolfe2`) runs from the same point, as `_line_search_wolfe12`
   does; when both fail the run ends (`MaxIterations`, `converged = false`).
4. `x ← x + α p`, in index order.

`dcsrch` becomes a crate-private module, a line-by-line port of SciPy's `_dcsrch.py`
(`DCSRCH._iterate` and `dcstep`), shared with L-BFGS-B (D5). Like
`strong_wolfe_search` it takes a closure returning `(φ(α), φ'(α))` from one
evaluation, and it is `#[doc(hidden)] pub` only so the fixture tests can call it.

## D4. Trust-region Newton-CG

Per iteration `k` at `x` with value `f`, gradient `∇f`, Hessian `H` and radius `Δ`,
following `_minimize_trust_region` with `CGSteihaugSubproblem`:

1. Stop test before the first iteration and after each: `‖∇f‖₂ < gradient_tolerance`
   (`GradientTolerance`), then `k = max_iterations` (`MaxIterations`). The value
   tolerance, when set, is tested on accepted steps only.
2. **Steihaug CG** for `min m(p) = f + ∇fᵀp + ½ pᵀHp` with `‖p‖₂ ≤ Δ`: from `z = 0`,
   `r = ∇f`, `d = −r`, `tol = min(0.5, √‖∇f‖₂)·‖∇f‖₂`. If `dᵀHd ≤ 0`, return the
   boundary point `z + τd` (`‖z + τd‖₂ = Δ`, both roots by SciPy's stable formula) with
   the lower model value; if the next CG iterate leaves the region, return the
   boundary point along `d` with the larger root; if `‖r_next‖₂ < tol`, return the
   interior iterate. The routine has no iteration cap, as in SciPy: in exact
   arithmetic CG ends within `P` steps or reaches the boundary.
3. Evaluate at `x + p`. With `ρ = (f − f(x + p)) / (f − m(p))`: a predicted reduction
   `f − m(p) ≤ 0` ends the run (`MaxIterations`, `converged = false`, SciPy's status
   2); `ρ < 0.25` sets `Δ ← Δ/4`; `ρ > 0.75` on a boundary step sets
   `Δ ← min(2Δ, max_radius)`; `ρ > eta` accepts the step. A rejected step counts as an
   iteration, as in SciPy.

The model value `m(p)`, the root formula and the order of the tests are SciPy's, so
the accept and radius decisions agree with it on the fixture cases.

## D5. L-BFGS-B

`LbfgsB` follows the routines of the compiled L-BFGS-B that SciPy 1.15.3 ships, one
Rust function per routine, with the same names in comments (owner decision 2):

- **Projection and start.** `x₀` is checked against the box (`InvalidOptions` when
  outside, D1); the projected gradient's `‖·‖∞` is the stop test (`pgtol`).
- **Compact limited-memory matrix** (`matupd`, `formt`, `bmv`): the last `memory`
  pairs `(s, y)` and `θ = yᵀy / sᵀy`; a pair with `sᵀy ≤ ε_mach·yᵀy` is skipped, as
  in the reference. `formt` factorises the middle matrix by Cholesky (LINPACK `dpofa`
  order).
- **Generalised Cauchy point** (`cauchy`): breakpoints `t_i` along the projected
  steepest-descent path, visited in increasing order with the reference's heap
  (`hpsolb`) so ties fall the same way; the first local minimiser of the quadratic
  model along the path gives the Cauchy point and the free set.
- **Subspace minimisation** (`formk`, `cmprlb`, `subsm`): the direct primal method on
  the free variables, followed by the 2011 correction (project the subspace minimiser
  onto the box and keep it only if it is a descent direction, else backtrack to the
  feasible segment).
- **Line search** (`lnsrlb`): the shared `dcsrch` (D3) with `ftol = 1e-3`,
  `gtol = 0.9`, `xtol = 0.1`, `stpmin = 0`; on a problem with bounds `stpmax` is 1 on
  the first iteration and afterwards the largest step that keeps `x + α d` in the box
  (unbounded: `1e10`); the first trial is `min(1/‖d‖₂, stpmax)` on the first iteration
  of a problem that is not bounded on every side, and 1 otherwise; at most
  `max_line_search_steps` trials. A failed search restores the last iterate, discards
  the memory and restarts from steepest descent, as the reference does; a failure
  with an empty memory ends the run (`MaxIterations`, `converged = false`).
- **Stops** in the reference's order: projected gradient (`GradientTolerance`) and
  relative reduction (`ValueTolerance`) inside the iteration, then, at each new
  iterate, `max_iterations` and `max_evaluations` (`MaxEvaluations`, once the
  evaluations exceed it, as SciPy's wrapper tests `nfev > maxfun`).

`LbfgsB` with `bounds = None` is still L-BFGS-B, not `Lbfgs`: its line search,
`θ` scaling and stop tests differ, so the two are separate types. `Lbfgs` keeps
refusing bounds.

## D6. Fixtures

`tools/gen_scipy_fixtures.py` gains three outputs, written by the same conventions as
M22's (cost functions as scalar Python expressions with explicit products, written in
the order the Rust tests evaluate them, every evaluated point and value recorded in
call order by wrapping the cost, the result, the generator's versions):

- `fixtures/scipy/trust_ncg.json` — convex quadratic (`P = 2` and `P = 4`),
  Rosenbrock (`P = 2`, from `(−1.2, 1)`), and `x² − y² + y⁴` from `(0.5, 0.01)`
  (indefinite Hessian, so Steihaug's negative-curvature exit runs), plus a run whose
  radius hits `max_radius` (small `max_radius`);
- `fixtures/scipy/newton_cg.json` — the same functions, plus a case whose first CG
  step meets negative curvature and one where `dcsrch` fails and `line_search_wolfe2`
  takes over (found by the generator, which records which search accepted each step);
- `fixtures/scipy/lbfgsb.json` — quadratics with the minimum inside the box, on a
  face and in a corner, Rosenbrock with a bound active at the solution, an unbounded
  Rosenbrock, `memory = 2` on a `P = 4` quadratic (so pairs are dropped), and a case
  that stops on `maxfun`;
- `fixtures/scipy/dcsrch.json` — direct calls of `DCSRCH` on one-dimensional
  functions (accepted at the first trial, after extrapolation, after interpolation,
  and at `stpmax`), with every trial step, for the port's own tests.

Every case has `P ≤ 4` and exact, symmetric Hessians. SciPy computes inner products
with NumPy (`np.dot`, `np.linalg.norm`) and the compiled L-BFGS-B with BLAS, whose
summation order and fused multiply-adds can differ from Q-Core's sequential sums, so
the comparison is a tolerance, not bitwise (owner decision 3): every evaluated point
and value within `1e-12` relative for trust-ncg, Newton-CG and `dcsrch`, within
`1e-10` for L-BFGS-B. The generator rejects a case where one of SciPy's branch tests
(curvature sign, `ρ` thresholds, the boundary test) lands within `1e-9` of its
threshold, so a rounding difference cannot flip a decision in a fixture.

Two additions from the L-BFGS-B slice (#413, owner's answers of 2026-12-18): on the
36-iteration unbounded Rosenbrock case the intermediate points drift from SciPy's by up
to `7e-10` (rounding that grows along the valley and shrinks again; calls, iterations
and stop agree), so that case's path is compared within `1e-9` and its final point
within `1e-10`; and `lbfgsb.json` gains `concave2_pair_skipped`
(`−x₀² + x₁² + 0.5x₀ + 0.3x₁` on `[−1, 1]²`), the only case where a pair with
`sᵀy ≤ ε_mach·yᵀy` is skipped, so the skip test's mutation check has a case to fail.

## D7. Determinism

- All three optimizers and `dcsrch` are sequential `f64` arithmetic in a fixed order,
  as in M14 D3: the same cost, start and options give the same result bit for bit,
  across runs and thread counts. None draws random numbers.
- No kernel, sampler or RNG use outside `qcore_rt::optimize` changes, so counts per
  seed of every existing circuit stay unchanged. `strong_wolfe_search` keeps its
  arithmetic; Newton-CG only calls it.

## D8. Python

- `qcore.minimize(fun, x0, method="newton_cg", ...)` with `max_iterations`,
  `step_tolerance`, `gradient_tolerance`, `value_tolerance`, `max_cg_iterations`,
  `armijo`, `curvature`; `method="trust_ncg"` with `initial_radius`, `max_radius`,
  `eta`, `max_iterations`, `gradient_tolerance`, `value_tolerance`. For both, `fun(x)`
  returns `(value, gradient, hessian)`, as for `"newton"`, so
  `lambda x: qcore.hessian(circuit, terms, x)` is a valid `fun`; `bounds` is a
  `ValueError`.
- `method="lbfgs_b"` with `memory`, `max_iterations`, `max_evaluations`,
  `gradient_tolerance`, `value_tolerance`, `max_line_search_steps` and `bounds` in
  the form the other bounded methods take; `fun(x)` returns `(value, gradient)`;
  `jac=False` is a `ValueError`.
- `OptimizeResult.reason` gains `"step_tolerance"`. The stub and docstrings come
  through the generator (#135).

## Tests (implementation)

- **SciPy fixtures** (D6): each run's evaluated points and values in call order, the
  final point, the iteration count and the stop reason, within D6's tolerances.
- **`dcsrch` against its fixture**: every trial step and the accepted step of each
  direct call.
- **Analytic.** Newton-CG on a strictly convex quadratic with `max_cg_iterations ≥ P`
  reaches `A⁻¹b` in one outer step within `1e-12`. Both Newton-CG methods started
  beside the saddle of `x² − y² + y⁴` reach a minimum `(0, ±1/√2)` within `1e-6`.
  trust-ncg's accepted steps never exceed the radius in force, and the radius never
  exceeds `max_radius`. L-BFGS-B never evaluates a point outside the box (a cost that
  fails outside it), reaches the analytic minimum of bounded quadratics (inside, on a
  face, in a corner) within `1e-8`, and stops on the projected gradient.
- **VQE.** `vqe.rs` gains a trust-ncg run on `qcore_rt::hessian` and an L-BFGS-B run
  with bounds `[−π, π]` per parameter; both reach the ground energy (`−√2`) within
  `1e-6`.
- **Errors.** A Newton-CG or trust-ncg cost without a Hessian fails with
  `HessianRequired` after one evaluation; an L-BFGS-B start outside the box and each
  out-of-range option is `InvalidOptions`.
- **Unchanged.** Pinned M14, M22 and M24 runs give the same `x`, `value`,
  `evaluations` and `history` bitwise as before; the existing tests pass unmodified.
- **Python tests** mirror the Rust tests through `qcore.minimize`, including each
  `ValueError` and `"step_tolerance"`.
- **Mutation checks.** Each must fail a test:
  - Newton-CG without the negative-curvature exit (the indefinite fixture);
  - Newton-CG's forcing term with `‖∇f‖₂` in place of `‖∇f‖₁` (the fixture points);
  - `dcsrch` with `xtrapu = 4` changed to `2` (the `dcsrch` fixture);
  - no fallback to `strong_wolfe_search` (the fallback fixture case);
  - Steihaug returning the smaller root on a CG step that leaves the region;
  - the radius grown on an interior step (`hits_boundary` ignored);
  - L-BFGS-B's breakpoints visited in index order instead of increasing `t`;
  - L-BFGS-B without the 2011 projection of the subspace step (the corner case);
  - L-BFGS-B's `sᵀy` skip test removed (the `memory = 2` case or a curvature case);
  - the Hessian–vector product reading the upper triangle (a test with an asymmetric
    matrix whose lower triangle is the true Hessian).

## Delivery

Ordered by what each PR's tests read (`AGENTS.md`):

1. The design (this record).
2. The SciPy fixtures (D6): `tools/gen_scipy_fixtures.py` and the four JSON files.
3. `dcsrch` (D3) with its fixture tests, the Hessian–vector product (D2) and
   `StopReason::StepTolerance` (D1) (after 2).
4. `TrustNcg` (D4) (after 3 for the product; it does not use `dcsrch`).
5. `NewtonCg` (D3) (after 3; independent of 4).
6. `LbfgsB` (D5) (after 3; independent of 4 and 5).
7. Python, the VQE examples (Rust and Python) and the guide's expectation and Rust
   pages (`tools/sync_guide.py`) (after 4, 5 and 6).
8. The close-out, then a minor release.

PRs 4, 5 and 6 touch separate parts of `optimize.rs` and can be drafted in parallel
once 3 lands; they still merge one at a time.

### Delivery record

| Step | Issue / PR | What landed |
|---|---|---|
| 1 | #383 / #385, #386 / #389 | The proposal, then this record with the owner's decisions. |
| 2 | #393 / #394 | `tools/gen_scipy_fixtures.py` and `fixtures/scipy/{trust_ncg, newton_cg, lbfgsb, dcsrch}.json` (6, 6, 7 and 7 cases) from SciPy 1.15.3, each case kept only if a sequential-sum re-trace stays within `1e-12` and no branch test lies within `1e-9` of its threshold (D6). |
| 3 | #402 / #405 | The `dcsrch` port (`#[doc(hidden)] pub`, with the reverse-communication `Dcsrch` for L-BFGS-B), `linalg::symmetric_mul_vec` (D2) and `StopReason::StepTolerance` with its Python name `"step_tolerance"` (D1, D3). |
| 4 | #406 / #410 | `TrustNcg` (D4), point for point within `1e-12` on the six trust-ncg cases. |
| 5 | #409 / #412 | `NewtonCg` (D3), point for point within `1e-12` on the six Newton-CG cases, including the negative-curvature step and the `line_search_wolfe2` fallback. |
| 6 | #413 / #414 | `LbfgsB` (D5), point for point within `1e-10` on the eight L-BFGS-B cases (one within `1e-9`, below), and the eighth case `concave2_pair_skipped` in the generator. |
| 7 | #415 / #417 | `qcore.minimize(method="newton_cg" / "trust_ncg" / "lbfgs_b")` (D8), Newton-CG (5 iterations), trust-ncg (11) and bounded L-BFGS-B (14) runs to −√2 in `vqe.rs` and `vqe.py`, the guide's expectation and Rust pages. |
| 8 | #419 | This close-out. The minor release follows separately. |

Where the delivery departs from or adds to D1–D8:

- **Fixture lengths.** Long Rosenbrock runs drift from SciPy's iterates by more than
  `1e-12` (NumPy's and BLAS's summation order, magnified along the valley): Newton-CG
  reaches `4e-9` by iteration 85 and trust-ncg with a small radius `1.1e-11` by 46. Those
  cases stop on `maxiter` in the fixtures (Newton-CG's Rosenbrock after 40 iterations),
  and full convergence is left to the analytic tests (#394).
- **L-BFGS-B's tolerance.** On the 36-iteration unbounded Rosenbrock case the points
  drift by up to `7e-10` and come back to `1.5e-14` at the end, with calls, iterations and
  stop identical; the owner set that case's path to `1e-9` and its final point to
  `1e-10` (D6, #414). Gradients are not compared: Rosenbrock's gradient magnifies the
  same rounding past `1e-10`, and the design asks for points and values.
- **The evaluation cache.** SciPy's `ScalarFunction` answers a request at its last
  evaluated point from a cache. `NewtonCg` and `LbfgsB` do the same (such a trial costs
  no call), so the evaluated points match SciPy's one for one, including the fallback
  re-evaluating `dcsrch`'s trials (#412, #414).
- **The fallback's first trial.** SciPy's `scalar_search_wolfe2` starts at
  `min(1, 1.01·2(φ₀ − φ₋₁)/φ′₀)` once the previous value is known, while M22's
  `strong_wolfe_search` always starts at 1. `strong_wolfe_search` now wraps a
  crate-private `strong_wolfe_search_from` that takes the first trial and both
  constants; with `1` and the defaults it is the same arithmetic, and the M22 tests pass
  unchanged (#412).
- **Newton-CG on a quadratic.** "One outer step to `A⁻¹b`" (Tests) does not hold with
  SciPy's forcing term, which lets CG stop at a relative residual of up to ½. The test
  pins one outer step where the gradient is an eigenvector of `H`, and convergence to
  `A⁻¹b` within `1e-8` separately (#412, and the same pair in Python, #417).
- **Stops.** `StepTolerance` is `converged = true`. A Newton-CG run whose line searches
  fail (SciPy's status 2) or whose inner loop runs out (status 3) ends on
  `MaxIterations`, as does a trust-ncg model that predicts no decrease (status 2), with
  `converged = false` (D1, owner decision 4). With `max_iterations = 0` `TrustNcg`
  stops before the first step, in the design's order, where SciPy takes one (#410).
- **Rejected trust-region steps.** A rejected step is evaluated in full but only its
  value is read, and it counts as an iteration, as in SciPy (#410).
- **L-BFGS-B's quirks.** After a failed line search the reference restores `x` and `g`
  but keeps the last trial's `f`; `LbfgsB` reports the iterate's own value as
  `OptimizeResult::value`. The C translation's `nbreak == n` exit in `cauchy` never
  fires with a zero-based count; it is kept, commented. `memory = 0`,
  `max_line_search_steps = 0` and negative or NaN tolerances are `InvalidOptions`
  before any evaluation, and a value-only cost is `GradientRequired` (#414).
- **Python.** `max_cg_iterations=None` keeps the `20·P` default. The
  `"step_tolerance"` mapping landed with #405, since the binding's exhaustive `match`
  needed it to compile, and #417 documented it.
- **Mutation checks.** Every mutation listed under "Tests" failed a test and was
  reverted: `xtrapu = 4 → 2` and the product reading the upper triangle (#405); the
  smaller Steihaug root and the radius grown on an interior step (#410); no
  negative-curvature exit, the forcing term with `‖∇f‖₂` and no fallback (#412); the
  breakpoints popped without the heap, no 2011 projection and no `sᵀy` skip (#414, the
  last on the case added for it). The fixture generator's own checks caught four
  mutations of its re-trace (#394), and `lbfgs_b` ignoring `bounds` failed four Python
  tests (#417).

## Owner decisions (2026-12-18)

The owner took the proposed answer to each point; the first alternative not taken is
named.

1. **Line search for Newton-CG and L-BFGS-B.** Port `dcsrch` from SciPy's
   `_dcsrch.py` (about 300 lines of logic) and share it, so both methods match
   SciPy's iterates (D3, D5). (Not taken: reuse M22's `strong_wolfe_search` for
   both, which avoids the port but changes every step length, so the fixtures could
   compare only final points.)
2. **L-BFGS-B's subspace step.** Follow the reference's routines one by one
   (compact matrices, `cauchy`, `subsm` with the 2011 correction), so the iterates
   match (D5). (Not taken: a simpler projected-quasi-Newton step, about half the
   code, checked against SciPy's final points within `1e-8` only.)
3. **Fixture tolerance.** `1e-12` relative for the pure-Python references
   and `dcsrch`, `1e-10` for the compiled L-BFGS-B, with near-threshold cases
   rejected by the generator (D6). (Not taken: final points only for L-BFGS-B,
   which tolerates any BLAS but no longer checks the path.)
4. **Stop reasons.** One new variant, `StepTolerance`; runs without an
   acceptable step stop with `MaxIterations`, as L-BFGS, QNG and Newton do (D1).
   (Not taken: also a `NoProgress` variant for those runs across all optimizers,
   clearer but a change to existing optimizers' reported reasons.)
5. **Shared CG.** Two routines, as SciPy has, since the stopping rules,
   norms and negative-curvature handling differ in every branch; only the
   Hessian–vector product is shared (D2). (Not taken: one CG with the rules as
   parameters, less code but harder to compare line by line with SciPy.)
