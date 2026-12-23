# COBYLA and inequality constraints (M29): design record

**Status:** approved by the owner (#461) with the proposed answer to each open point
(recorded at the end), for the scope proposed in #459 (PR #460).

**Goal.** `qcore_rt::optimize` gains `Cobyla`, Powell's derivative-free trust-region
method on linear approximations, and a `Constraints` type for inequality constraints
`g(x) >= 0`, with the Python API, a constrained VQE run and the guide (M29 row in
`docs/DESIGN.md`). Every existing optimizer gives the same result bit for bit.

**Out of scope** (#459): CMA-ES and population optimizers (M30); constrained gradient
methods and constraints on any other optimizer; constraint functions that evaluate
circuits or report shots; COBYQA, BOBYQA; automatic gradient-method choice; metrics on
MPS or through measurements and control flow.

**References.**

- M. J. D. Powell, *A direct search optimization method that models the objective and
  constraint functions by linear interpolation*, in Advances in Optimization and
  Numerical Analysis (1994), 51–67.
- SciPy 1.15.3, already in `.venv-fixtures`: `scipy/optimize/cobyla/cobyla2.f`
  (`COBYLA`, `COBYLB`) and `trstlp.f` (`TRSTLP`), driven by `_cobyla_py.py`.

SciPy 1.15.3 compiles Powell's Fortran 77. SciPy 1.16.0 replaced it with the Python
version from PRIMA, which fixes defects of the Fortran code and takes other iterates
(1.16.0 release notes). So the pin is to 1.15.3 only: moving the fixture environment to
SciPy 1.16 or later must keep `cobyla.json` as generated.

## D1. API

```rust
/// Inequality constraints `g(x) >= 0`, in the order they were added.
#[derive(Clone, Default)]
pub struct Constraints { /* Vec<Arc<dyn Fn(&[f64]) -> Vec<f64> + Send + Sync>> */ }

impl Constraints {
    pub fn new() -> Self;
    /// Every value `g` returns must be non-negative.
    pub fn at_least_zero(self, g: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static) -> Self;
    /// Every value `h` returns must be zero: `h(x) >= 0`, then `-h(x) >= 0`.
    pub fn equal_zero(self, h: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static) -> Self;
}

pub struct Cobyla {
    pub initial_radius: f64,         // 1.0    SciPy `rhobeg`
    pub final_radius: f64,           // 1e-4   SciPy `tol` (`rhoend`)
    pub max_evaluations: usize,      // 1000   SciPy `maxiter`
    pub feasibility_tolerance: f64,  // 2e-4   SciPy `catol`
    pub constraints: Option<Constraints>,
    pub bounds: Option<Bounds>,
}
```

- **Where constraints live.** In the optimizer that reads them, as `bounds` does.
  `Optimizer`, `Evaluation` and `Request` do not change. No other optimizer has the
  field, so in Rust the refusal is by type, as for `Lbfgs` and `bounds`; in Python it is
  a `ValueError` (D6).
- **Evaluation.** Constraints are evaluated once per cost evaluation, at the same point,
  after the cost. They add nothing to `evaluations` or `shots`. The cost gets
  `Request::value()`; a gradient it returns is ignored.
- **Errors.** Constraint functions cannot fail. A value that is not finite ends the run
  with `NonFinite`; a function that returns another number of values than at the start is
  `DimensionMismatch`.
- **`Debug`** for `Constraints` prints the number of functions.
- **Options.** `initial_radius` and `final_radius` positive and finite,
  `final_radius <= initial_radius`, `feasibility_tolerance` non-negative and finite, and
  `max_evaluations >= P + 1` (the initial simplex, as for Nelder–Mead); `InvalidOptions`
  otherwise. SciPy accepts a smaller limit and returns from an incomplete simplex.
- `OptimizeResult` gains `max_violation: Option<f64>`: `max(0, −g_1(x), …)` at the
  returned `x`, bounds included; `None` for every other optimizer.
- `StopReason` gains `RadiusTolerance` (the trust region reached `final_radius`),
  `Infeasible` (it did, but no evaluated point is within the tolerance, D4) and
  `RoundingErrors` (D2).
- The new field and variants break struct literals and exhaustive matches. The crates
  are at 0.x: a minor release, named in the changelog.

## D2. The algorithm

`COBYLB` and `TRSTLP` are ported routine by routine, in the Fortran's loop order and
with its column-major indexing, as `lbfgsb.rs` does for its reference. In outline:

- **Simplex.** `P + 1` vertices: the start, then the start with `initial_radius` added to
  one component at a time, moving on from the best vertex so far. The code keeps the
  best vertex, the displacements of the others and the inverse of their matrix.
- **Merit.** `f(x) + μ · max(0, −g_1(x), …)`, with `μ` from 0. A vertex is best by merit;
  while `μ = 0`, equal merits go to the smaller violation.
- **Step.** Linear interpolation through the vertices gives a model of the cost and of
  each constraint. `TRSTLP` first reduces the greatest modelled violation within the
  radius `ρ`, then the modelled cost without increasing that violation.
- **Penalty.** When `μ` is below `3/2` of the least value for which the step should
  reduce the merit, it becomes twice that value; if the best vertex changes, the step is
  computed again.
- **Geometry.** A simplex is acceptable when every vertex is at least `ρ/4` from the
  opposite face and at most `2.1ρ` from the best vertex. Otherwise, after a step that did
  not reduce the merit by at least a tenth of the prediction, one vertex is replaced to
  repair it.
- **Radius.** With an acceptable simplex and no such reduction, `ρ` is halved, or set to
  `final_radius` once at most `1.5 · final_radius`; `μ` may fall. `ρ` never grows. At
  `final_radius` the run ends with `RadiusTolerance`.
- **Rounding.** The run ends with `RoundingErrors` when the kept inverse is off by more
  than `0.1` in an entry (SciPy status 3), or a step is NaN (status 5).
- **Limit.** `MaxEvaluations` before an evaluation that would pass `max_evaluations`
  (status 2).

`iterations` counts the evaluations after the initial simplex, so
`evaluations = iterations + P + 1`. `history` has one `Step` per iteration, the initial
simplex included, with the cost at the best vertex by merit and `gradient_norm = None`.
That cost can rise when `μ` changes or a violation is repaired.

## D3. Bounds

`Bounds` become linear constraints after the caller's, as SciPy orders them: `x_i − l_i`
for every finite lower bound, then `u_i − x_i` for every finite upper one. The checks
before the run are those of the other optimizers: a start outside the box is
`InvalidOptions`.

Unlike every other optimizer with `bounds`, COBYLA **evaluates the cost outside the
box**: it treats the box as constraints that hold at the end. The initial simplex alone
steps by `initial_radius`: with box `[−1, 1] × [−1, 0.5]`, start (0, 0) and radius 1,
SciPy evaluates (1, 1), 0.5 outside. The rustdoc and the guide say so (owner decision 4).

## D4. Feasibility and the returned point

- **Start.** A start that violates a constraint is allowed: the first aim of every step is
  to reduce the violation.
- **Returned point.** The run returns the point SciPy returns when its violation is at
  most `feasibility_tolerance`. SciPy's point is the last trial when the run ends at
  `final_radius` after a step of full length, and the best vertex by merit otherwise.
- **Fallback.** When that point violates more, the run returns the evaluated point with
  the lowest cost among those within the tolerance (the first of equals), or, if none
  is, the evaluated point with the least violation. SciPy returns its own point with
  status 4.
- **`converged` and `reason`.** For a run that reached `final_radius`:

  | Outcome | `reason` | `converged` | `max_violation` |
  |---|---|---|---|
  | SciPy's point is within the tolerance | `RadiusTolerance` | `true` | within |
  | It is not, an earlier point is | `RadiusTolerance` | `false` | within |
  | No evaluated point is | `Infeasible` | `false` | above |

  Every other reason stays as it is, with `converged = false`; `max_violation` then tells
  whether the point is within the tolerance. So a converged result never violates a
  constraint by more than the tolerance.
- `Infeasible` speaks of the evaluated points, not of the problem. Take
  `(x_0 − 2)² + (x_1 − 1)²` in the unit disc with `initial_radius = 0.5`: from the
  infeasible start (3, 2.6) with `final_radius = 0.1`, SciPy evaluates no
  point inside the disc before it stops. A feasible fallback can also be far from the minimum, because it is an
  early point: from (0, 0) with `final_radius = 0.05` its cost is 2.5, against 1.528 at
  the minimum. The remedy for both is a smaller `final_radius`, and the rustdoc says so.

The lowest cost among *all* points within the tolerance is not used as the general rule.
Such a point gains by violating: in the probe with an active linear constraint and
`tol = 1e-8` it lay `3.5e-4` below the constrained minimum, which SciPy's point met
within `1.5e-9` in `x`.

## D5. How far SciPy can be matched

COBYLA decides by comparisons (best vertex, vertex to drop, active set), and a flipped
comparison leads to another run. (*Distance* below is `(x_0 − 2)² + (x_1 − 1)²`.) To see how soon rounding does that, each probe case was
run again 100 times on SciPy 1.15.3 with every cost and constraint value changed by at
most one unit in the last place. The table gives the evaluations before any run left the
original by more than `1e-10`.

| Case (`tol = 1e-4`) | Evaluations | Stable for | Largest change of the final `x` |
|---|---|---|---|
| Quadratic, 2 parameters | 43 | 17 | 2.3e-4 |
| Quadratic, 4 parameters | 73 | 15 | 1.9e-4 |
| Rosenbrock from (−1.2, 1) | 3657 | 16 | 6.4e-2 |
| Distance, half-plane | 30 | 8 | 1.8e-4 |
| Distance, disc | 41 | 12 | 2.1e-4 |
| Distance, disc, infeasible start | 50 | 50 | 5.7e-15 |
| `x_0 x_1`, disc and `x_1 ≥ 0` | 37 | 37 | 8.9e-16 |
| Distance, box | 13 | 13 | 0 |
| Rosenbrock, disc | 2844 | 56 | 6.3e-3 |

Two consequences for the M29 exit criteria as proposed in #459:

- **Iterates** can be required within `1e-10` over a stable stretch, not over any run.
- **Final points** cannot be required within `1e-8` of SciPy's on long runs. On
  Rosenbrock SciPy itself stops 0.16 from the minimum with `tol = 1e-4`, and after 5000
  evaluations with `tol = 1e-8` is still 0.09 away.

The probe overstates the port's error: the port evaluates the same cost bits, and only
its own arithmetic can differ. That may not happen at all, since `cobyla2.f` uses plain
loops without BLAS and SciPy's compiled module holds no fused multiply-add. This is a
possibility the port will settle, not a requirement (owner decision 1).

**Fixtures.** `tools/gen_scipy_fixtures.py` writes `fixtures/scipy/cobyla.json`: every
evaluated point, cost and constraint value in call order, and SciPy's `x`, `fun`,
`maxcv`, `status` and `nfev`. The generator cannot see the Fortran's comparisons, so the
margin check of the other methods is replaced by the probe above: 100 reruns with fixed
seeds, and the length of the stable stretch stored as `stable`. A case is

- a *whole run*, when all its evaluations are stable: the test compares every point
  within `1e-10`, the final point within `1e-8`, and the evaluations and status exactly;
- a *prefix*, otherwise: the test compares the first `stable` points within `1e-10`. A
  prefix that covers only the initial simplex and fewer than three further points is an
  error, not a fixture.

The cases are those of the table, one run stopped by `maxiter`, and one with an equality
constraint. Costs and constraints are scalar expressions with explicit products, as for
the other methods.

## D6. Python

- `method="cobyla"` with `initial_radius`, `final_radius`, `max_evaluations`,
  `feasibility_tolerance`, `bounds` and `constraints`. `jac` defaults to `False`, as for
  `"nelder_mead"`.
- `constraints` is a list of SciPy's dictionaries `{"type": "ineq" | "eq", "fun": f}`,
  where `f(x)` returns a float or a sequence of floats. `"eq"` is two inequalities
  (SciPy 1.15.3 refuses it for COBYLA). Another key or type is a `ValueError`, as is
  `constraints` with any other method.
- An exception in a constraint function propagates unchanged: the binding keeps it,
  returns NaN to stop the run, and raises it in place of the `NonFinite` error.
- `OptimizeResult.max_violation` is a float or `None`; `reason` gains
  `"radius_tolerance"`, `"infeasible"` and `"rounding_errors"`. Stub and docstrings
  through the generator (#135).

## D7. Determinism

`Cobyla` is sequential `f64` arithmetic in a fixed order without FMA and draws nothing.
Given deterministic cost and constraint functions, results are identical across runs and
thread counts. No kernel or sampler changes, so counts per seed of existing circuits are
unchanged. No new dependency.

## D8. The constrained VQE run

The problem is that of `examples/vqe.rs`: `Ry(θ_0)`, `Ry(θ_1)`, `CX`, `Ry(θ_2)`, `Ry(θ_3)`
with `H = ZZ + 0.5 (XI + IX)`, ground energy −√2. The constraint bounds the entanglement
the ansatz may use. The last two rotations are local, so the state's concurrence is
`C = |sin θ_0 · cos θ_1|`, a classical function of the parameters, and the constraint is

`1/4 − (sin θ_0 · cos θ_1)² ≥ 0`, that is `C ≤ 1/2`.

**The minimum.** A real two-qubit state of concurrence `C` has Bloch vectors of length
`√(1 − C²)`. With opposite `Z` components, equal `X` components `−s` and the favourable
sign of the `C` term, the energy is `−1 + (1 − C)s² − √(1 − C²)·s`. It is least at
`s = ½√((1 + C)/(1 − C))`, which is at most 1 for `C ≤ 3/5`, and there
`E(C) = −1 − (1 + C)/4`. This falls with `C`, so the constraint is active and the minimum
is `E(1/2) = −1.375`, against −1.41421 without the constraint.

This was checked numerically: SLSQP from 60 random starts finds no lower energy than
−1.375, and COBYLA from the example's start `(0.5, −0.5, 0.5, −0.5)` with
`initial_radius = 0.5` reaches it within `5.2e-9` at `final_radius = 1e-4` (138
evaluations) and `1.1e-12` at `1e-6` (180 evaluations), with no violation at the end.
`Bounds` of `[−π, π]` on every angle change neither run.

The example runs with the constraint and those bounds, in Rust and Python.

## Tests (implementation)

- **Fixtures** as D5 says.
- **Analytic minima** with `final_radius = 1e-8`, each within `1e-6` in `x`:
  `(x_0 − 2)² + (x_1 − 1)²` under `x_0 + x_1 ≤ 1` (minimum (1, 0)), under
  `x_0 + x_1 = 1` (the same point), in the unit disc (minimum `(2, 1)/√5`) from a feasible
  and an infeasible start, and in a box; `max_violation` within the tolerance for each.
- **Feasibility.** Contradictory constraints (`x_0 ≥ 1`, `x_0 ≤ 0`) give `Infeasible`,
  `converged = false` and `max_violation = 0.5` within `1e-6`. The unit-disc problem from
  (0, 0) with `initial_radius = 0.5` and `final_radius = 0.05` gives `RadiusTolerance`,
  `converged = false` and the feasible point (0.5, 0.5), where SciPy returns a violation of
  `5.0e-3`; from (3, 2.6) with `final_radius = 0.1` it gives `Infeasible`. A run cut by
  `max_evaluations` while its best vertex violates returns the best feasible evaluated
  point; one without a feasible point returns the least violation.
- **Bounds** give the same run bit for bit as the same constraints written by hand in
  D3's order.
- **VQE** as D8, within `1e-6` of −1.375 and with `max_violation` within the tolerance.
- **Errors.** Each option out of range, a start outside the box, a NaN constraint and a
  constraint that changes length.
- **Accounting.** `evaluations = iterations + P + 1`; every request is value-only; the
  constraints are called once per evaluation; `shots` sums the cost's shots.
- **Unchanged.** Pinned runs of every existing optimizer are bitwise the same, with
  `max_violation = None`.
- **Python** mirrors these through `qcore.minimize`, with each `ValueError` and an
  exception raised inside a constraint.
- **Mutation checks.** Each must fail a test: the constraint's sign flipped; `μ` fixed at
  0; `μ` raised to `1 ×` instead of `2 ×` the least value; the geometry step skipped; the
  second stage of `TRSTLP` skipped; the radius reduced by a factor other than ½; the last
  trial of a full step not returned; the fallback of D4 replaced by SciPy's point; `converged = true` on a feasible fallback;
  `equal_zero` with one side only.

## Delivery

Ordered by what each PR's tests read (`AGENTS.md`):

1. The design (this record).
2. The SciPy fixture: the generator and `cobyla.json` (D5).
3. `Constraints`, `Cobyla`, `max_violation` and the stop reasons (D1–D4) (after 2).
4. Python, the VQE examples (Rust and Python) and the guide's Optimizers section
   (`tools/sync_guide.py`) (after 3).
5. The close-out, then a minor release.

**Not checked yet.** D2 follows `cobyla2.f` as read in SciPy's v1.15.3 tag. `trstlp.f` was
not read for this record: its two stages are described from Powell's method and the call
in `COBYLB`. Step 3 reads it before porting, and any departure goes into the delivery
record.

## Owner decisions (2026-12-23)

The owner took the proposed answer, (a), to each point. Each names the alternative not
taken.

1. **The SciPy criteria.** The M29 row asked for iterates within `1e-10` and final points
   within `1e-8` on long runs; D5 shows the second cannot hold on every run. (a) Whole
   runs where the run is stable, prefixes elsewhere, and analytic minima within `1e-6`
   for the final points of the rest; the M29 row changes to match (point 6). (b) Keep
   the row and rely on the port being bitwise equal to the Fortran, which is unproven
   and depends on the compiler. *Decided: (a).* Should the port turn out bitwise equal, longer
   stretches can be stored.
2. **The feasibility tolerance.** (a) SciPy's `2e-4`, so the same options give the same
   verdict. (b) A tighter default such as `1e-6`: the feasible probe runs ended within
   `2e-8`, but runs with a large `final_radius` and a curved constraint would then
   more often end with `converged = false`. *Decided: (a).*
3. **The last trial of a full step.** SciPy returns it even when an earlier point is
   slightly better, by up to `8.1e-7` in the probes at `tol = 1e-4`. (a) Follow SciPy.
   (b) Return the better of it and the best vertex by merit, a departure that only
   matters near `final_radius`. *Decided: (a).*
4. **Evaluations outside the box.** (a) Follow SciPy and document it. (b) Clip each trial
   to the box before evaluating it, as Nelder–Mead does: the cost never sees a point
   outside, but the linear models are then built on moved points and no reference pins
   the run. *Decided: (a).*
5. **Constraint functions that can fail.** (a) They return plain values, and a NaN stops
   the run. (b) They return a `Result` with the cost's error type, which `Constraints`
   would then carry as a type parameter into `Cobyla`. *Decided: (a).*
6. **The wording of the M29 row.** "It never returns a point that violates a constraint
   beyond the design's tolerance" cannot hold whatever the answer to point 1: when no
   evaluated point is feasible, some violating point is all there is to return. (a) The
   row's criteria become, in this PR: "COBYLA matches SciPy's iterates
   within 1e-10 over the stretch where SciPy's own run is stable under rounding, and its
   final point within 1e-8 on runs stable to the end; a converged result never violates a
   constraint beyond the design's tolerance, any other result reports its violation". The
   first half depends on point 1 (a). (b) Return an error instead of a violating point,
   which loses the least-violating point and the history. *Decided: (a).*

## Delivery record

| Step | Issue / PR | What landed |
|---|---|---|
| 1 | #459 / #460, #461 / #467 | The proposal, then this record with the owner's decisions. |
| 2 | #471 / #473 | `fixtures/scipy/cobyla.json` and its generator (D5): 11 cases, 4 of them whole runs. |
| 3 | #478 / #479 | `Cobyla`, `Constraints`, `OptimizeResult::max_violation` and the three stop reasons (D1–D4). |
| 4 | #480 / #481 | `method="cobyla"`, `constraints` and `max_violation` in Python (D6), the constrained VQE run in both examples (D8) and the guide. |
| 5 | #482 | The close-out: the check of the exit criteria below and the M29 entries in `docs/DESIGN.md`. The release follows on its own. |

**Exit criteria (M29 row in `docs/DESIGN.md`).** All are met:

| Criterion | Evidence |
|---|---|
| Iterates within `1e-10` of SciPy's over the stable stretch, final points within `1e-8` on stable runs | `runs_follow_scipy` on the 11 fixture cases, in Rust and Python; the port is in fact bitwise equal there |
| A converged result never violates a constraint beyond the tolerance, any other reports its violation | The feasibility tests: a violating end, no feasible point, contradictory constraints, runs cut by the limit |
| The analytic constrained minimum of a quadratic within `1e-6` | `analytic_constrained_minima`, `an_equality_binds_from_both_sides` |
| The constrained VQE run within `1e-6` of −1.375 | `vqe_with_bounded_entanglement` and both `vqe` examples |
| Existing optimizers unchanged bit for bit | `existing_optimizers_give_the_same_results_bit_for_bit`, against fingerprints taken before the change |
| Identical results per seed and thread count | `Cobyla` is sequential and draws nothing (D7); `repeated_runs_are_bitwise_equal` |
| Counts per seed unchanged, no new dependency | `qcore-ir`, `qcore-sim`, the lock files and the fixture requirements are unchanged since the proposal |

**`trstlp.f` as read (step 3).** D2's outline holds: stage one finds the shortest step that
minimises the greatest modelled violation within `ρ`, stage two uses the freedom left to
reduce the modelled cost without increasing a greatest violation. What the outline does
not say, and the port keeps:

- When a new constraint's gradient depends on the active ones, one has to leave. The
  Fortran computes which (`IOUT`) and never reads it: the loop that would move it last runs
  only for `ICON < NACT`, which cannot hold there, so the last active constraint leaves.
- Five literals are single precision (`1.0E-6` twice, `2.2E-16`, `0.1` and `0.2` in the
  residual test). The port uses their single-precision values.

**The port is bitwise equal to SciPy 1.15.3 on the fixture.** On all 11 cases every stored
point, the final `x` and the evaluation count are SciPy's exactly, over up to 3657
evaluations (Rosenbrock). This settles the open point of D5 for these cases; the
tolerances of owner decision 1 stay.

**Departures and additions.**

- The fixture test compares the final point, the evaluation count, the status and the
  violation on every case, not only on whole runs, at D5's tolerances.
- Where the Fortran would read outside `Z` (a zero gradient with no active constraint),
  the port ends the stage, which is what the Fortran's arithmetic on that zero gives.
- An inverse with a NaN entry also ends the run with `RoundingErrors`. The Fortran's
  comparison lets NaN pass, to be caught at the step.
- A constraint that changes length reports `DimensionMismatch` with its own lengths, for
  `equal_zero` those of `h`. The messages of `DimensionMismatch` and `NonFinite` now name
  constraints too.
- `max_violation` is never `−0`, which SciPy's `maxcv` can be.
- The Python binding already maps the three new stop reasons to D6's strings, because its
  `match` is exhaustive. No Python method returns them before step 4.
- The constrained VQE run of D8 is a Rust test here; the examples come with step 4.

**Python and the examples (step 4).**

- A constraint function that returns something other than a float or a sequence of floats
  is a `ValueError`, reported as an exception in the function is.
- SciPy's optional keys `"jac"` and `"args"` are refused like any other key (D6), and so is
  a single dictionary outside a list, which SciPy accepts.
- D8's run takes 119 evaluations from the examples' cost, in SciPy 1.15.3 too, not the 138
  of the design's probe. The count depends on the last bit of the cost: over 500 runs with
  every value changed by at most one unit in the last place it lay between 115 and 143,
  while the energy stayed within `2.5e-8` of −1.375. So the examples print the energy
  to six decimals and not the count.
- **Mutation checks.** 25 mutations of the binding and the Rust example (each option
  ignored, `ineq` and `eq` exchanged, the exception lost or the run going on after it, the
  refusals, the reasons, `max_violation`, the example's constraint) each fail a test.

**Mutation checks.** Every mutation of the list above fails a test, as do others on the
drop rule, the penalty, the active set, the checks of options and constraints, the
accounting and the pinned runs. Two of them (`μ` raised to `1 ×`, the geometry step
skipped) also make some runs loop for ever. **Not covered by a run:** no input was found
that ends a run through the inverse check alone (SciPy status 3), so only a unit test
covers the check; removing its call survives the tests.
