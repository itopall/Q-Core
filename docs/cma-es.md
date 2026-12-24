# CMA-ES (M30): design record

**Status:** approved by the owner (#492) with the proposed answer to each open point
(recorded at the end).

**Goal.** `qcore_rt::optimize` gains `CmaEs`, the covariance matrix adaptation evolution
strategy: a derivative-free method that ranks a population of points and learns the shape
of the cost from the ranking. It comes with box bounds, the Python API, a VQE run and the
guide (M30 row in `docs/DESIGN.md`). Every existing optimizer gives the same result bit
for bit.

**Out of scope.** Other population methods (differential evolution, particle swarm);
restarts with a growing population; noise handling that re-evaluates points or adapts the
shots (UH-CMA-ES); a shot budget; parallel evaluation of a population; the diagonal and
limited-memory variants; general constraints; mixed-integer parameters.

**References.**

- N. Hansen, *The CMA Evolution Strategy: A Tutorial*, arXiv:1604.00772: Figure 6 (the
  algorithm), Table 1 (default parameters), Appendix B (boundaries, termination).
  Equation numbers below are the tutorial's.
- `cma/more_algorithms/purecma.py` in pycma r4.6.0, Hansen's minimal implementation:
  public domain, standard library only. It was read, not run.

## What was measured

A NumPy prototype of D2 to D4, outside the repository, gave the numbers in this record.
They are evidence for the choices, not tests. The prototype drew from NumPy's generator and
did not evaluate the start or test for `Diverged`. "Excess" is the exact cost at the returned
point minus the minimum.

**When it helps.** An open transverse-field Ising chain on 4 qubits with a 12-parameter
`Ry`/`CX` ansatz, from 20 random starts:

| Energies | Method | Median excess | Median evaluations |
|---|---|---|---|
| Exact | L-BFGS with gradients | 1.2e-4 | 239 |
| Exact | CMA-ES, `initial_step` 0.5 | 1.1e-3 | 5995 (limit 6000) |
| Exact | COBYLA | 1.4e-3 | 6000 (limit) |
| Exact | Nelder–Mead | 1.8e-3 | 3769 |
| Noise 0.084 | CMA-ES, population 24 | 3.8e-2 | 1992 |
| Noise 0.084 | CMA-ES, population 12 (default) | 9.6e-2 | 1991 |
| Noise 0.084 | SPSA, default gains | 2.4e-1 | 2001 |
| Noise 0.084 | COBYLA | 5.3e-1 | 124 |

The noise is Gaussian, about that of 1000 shots per term. So CMA-ES is for costs that are
noisy or have no gradient. With exact gradients L-BFGS stays the method to use, and the
guide says so. This is one problem; the guide must not turn it into a general claim.

**Local minima.** On the 4-parameter Rastrigin function from (2, 2, 2, 2) with
`initial_step` 2, populations of 8, 32 and 128 find the global minimum in 0, 6 and 16 of
20 runs. The population is the option that matters there.

## D1. API

```rust
pub struct CmaEs {
    pub initial_step: f64,              // 0.5    σ₀, the first standard deviation
    pub population: Option<usize>,      // None:  4 + ⌊3 ln P⌋ (48)
    pub max_evaluations: Option<usize>, // None:  100 λ + 150 (P + 3)² √λ (purecma)
    pub value_tolerance: f64,           // 1e-12  TolFun
    pub step_tolerance: f64,            // 1e-11  TolX
    pub seed: u64,                      // 0
    pub return_mean: bool,              // false  (D5)
    pub bounds: Option<Bounds>,
}
```

- `Optimizer`, `Evaluation`, `Request` and `OptimizeResult` do not change. The cost gets
  `Request::value()`; a gradient it returns is ignored.
- **Options.** `initial_step` positive and finite, both tolerances non-negative and
  finite, `population` at least 4, `max_evaluations` at least `λ + 1` (`λ + 2` with
  `return_mean`), and a start inside the box; `InvalidOptions` otherwise. The tutorial
  advises against fewer points than the default.
- A cost that is not finite ends the run with `NonFinite`, as everywhere else.

## D2. The algorithm

Figure 6 with the parameters of Table 1, negative weights included (active CMA). In
outline, with `P` parameters and mean `m`, step `σ` and covariance `C = B D² Bᵀ`:

1. Draw `z_k ~ N(0, I)`, set `y_k = B D Bᵀ z_k` and `x_k = m + σ y_k` for `k = 1 … λ`.
2. Rank the costs, equal ones in the order drawn. Move `m` by the weighted mean of the
   better half (42).
3. Update the path `p_σ` and the step `σ` (43, 44), then the path `p_c` (45).
4. Update `C` by the rank-one and rank-µ terms with the weights of (46) and (47), and
   symmetrise it.

Choices the tutorial leaves open, or where this differs:

- **Sampling by the symmetric root.** (39) is `y = B D z`. That has the right
  distribution but depends on the signs and the order of the eigenvectors, which an
  eigensolver chooses freely. In the prototype, flipping signs changed the run in the
  first generation. `B D Bᵀ z` has the same distribution and depends on `C` alone: the
  same flips left the run within `1e-10` to its end. This is what lets another
  implementation reproduce a run (D6).
- **Eigendecomposition** by the existing `symmetric_eigen` (cyclic Jacobi) in every
  generation. The tutorial's rule for skipping it (B.2) first skips one at `P = 200`.
- **Step growth.** The exponent of (44) is capped at 1, as `purecma` does.
- **Expected norm** `E‖N(0, I)‖` by the tutorial's approximation, not the gamma function.
- **Start.** The start is evaluated first and is a candidate for the result, so on an
  exact cost a run never returns a worse point than it was given. The tutorial does not
  evaluate the initial mean.

`purecma` uses other formulas in three places: the step update (squared path norm, other
damping), the test `h_σ`, and `c_µ` without the `1/4` of (58). On the sphere, an ellipsoid
of condition `1e6` and Rosenbrock, each with 2, 5 and 10 parameters and 15 seeds, both
sets reached `1e-10` in every run, and the tutorial's needed 3 to 15 % fewer
evaluations. The tutorial's are used: they are numbered and can be cited.

## D3. Bounds

The cost is evaluated at the point clipped to the box, so **no evaluation leaves the box**.
The ranking adds a penalty to the cost:

`(max f − min f) · ‖x − clip(x)‖² / (σ² · tr C / P)`, over the generation's costs.

This is (63) with a weight that makes both terms similar in size, as the tutorial asks.
The unclipped point enters the update. Four ways were compared on 5 parameters in
`[−1, 1]⁵`, 15 seeds each, target within `1e-8` of the minimum:

| Successes of 15 | Clip only | Clip and update with it | Penalty | Resample |
|---|---|---|---|---|
| Minimum inside | 14 | 15 | 15 | 15 |
| On one face | 14 | 15 | 15 | 15 |
| In a corner | 13 | 5 | 15 | 2 |
| Rosenbrock, minimum in the corner | 15 | 15 | 15 | 15 |

Only the penalty solved every case.

## D4. Termination

| Test, after each generation unless said | `reason` | `converged` |
|---|---|---|
| The best costs of the last `10 + ⌈30 P/λ⌉` generations and all costs of this one lie within `value_tolerance` | `ValueTolerance` | `true` |
| `σ √C_ii` and `σ \|p_c,i\|` are below `step_tolerance` for every `i` | `StepTolerance` | `true` |
| The condition number of `C` exceeds `1e14`, or an eigenvalue is not positive | `RoundingErrors` | `false` |
| `σ √(max eigenvalue)` is over `1e4` times `initial_step` | `Diverged` (new) | `false` |
| Before a generation that would pass `max_evaluations` | `MaxEvaluations` | `false` |

- These are the tutorial's TolFun, TolX, ConditionCov and TolXUp. Its `σ p_c` is read as
  written, and `Stagnation`, `NoEffectAxis` and `NoEffectCoord` are left out.
- Without the fourth test, the unbounded cost `f(x) = x_0` ran until `σ` was `3e95`.
- `Diverged` can also mean that `initial_step` was far too small; the rustdoc says so. The
  new variant breaks exhaustive matches: a minor release at 0.x, named in the changelog.
- With a noisy cost the tolerances cannot tell when noise hides all progress: a run goes on
  for long and then ends with `RoundingErrors` or even `StepTolerance` (corrected in step 4,
  see the delivery record). The default of `max_evaluations` is large (21 588 for 4
  parameters): the guide sets it for shot-based costs.

## D5. The returned point

The best evaluated point, with the cost seen there. For a noisy cost that value is biased
low, being the least of many noisy ones.

With `return_mean = true` the run ends with one more evaluation, at the final mean clipped
to the box, and returns that point and cost. In the noisy chain above, the median excess at
the best point and at the mean was 9.6e-2 and 8.0e-2 with a population of 12, 3.8e-2 and
3.7e-2 with 24, and 9.8e-2 and 3.0e-2 with 48. On a noisy sphere with the default
population the best point was slightly better. So the mean pays with large populations.

`iterations` counts generations and `evaluations = 1 + λ · iterations`, plus 1 with
`return_mean`. `history` has the start, then the best cost of each generation, with
`gradient_norm = None`.

## D6. Random numbers and the reference

**Draws.** One `SeededRng::new(seed)` stream; normal numbers in pairs by Marsaglia's polar
method, point by point and parameter by parameter. It needs only `ln` and `sqrt`. The run
is otherwise sequential `f64` arithmetic in a fixed order without FMA. `ln` and `exp` come
from the platform's mathematics library, so equal bits are promised for one build on one
platform, across runs and thread counts.

**Reference.** SciPy has no CMA-ES. `tools/gen_scipy_fixtures.py` gets a NumPy
implementation of D2 to D4, written from the tutorial, with `SeededRng` and the polar
method in Python. It writes `fixtures/scipy/cma_es.json`: the draws, and per generation the
points, costs, mean, step, both paths and `C`. The test runs the public API with the same
seed.

One author writing both sides can misread the tutorial twice. So the generator also runs
its own code with `purecma`'s formulas in the three places of D2 and requires the state to
match `purecma`'s `tell` within `1e-10` on the same points (owner decision 1).

**Tolerance.** Whole runs can be compared, unlike COBYLA's (M29 D5):

- 40 reruns with every cost changed by at most one unit in the last place gave the same
  run: only the ranking enters the update.
- LAPACK's `eigh` and a Jacobi solver, on the same draws, stayed within `5e-14` in every
  state entry over 12 runs of 104 to 288 generations.

So the test asks for `1e-10` over whole runs, with equal evaluations and reason. The
generator repeats both probes and refuses a case that is not stable.

## D7. Python

`method="cma_es"` with the options of D1. `jac` defaults to `False`, as for
`"nelder_mead"`. `reason` gains `"diverged"`. An option of another method is a
`ValueError`, as today. Stub and docstrings through the generator (#135).

## D8. The VQE run

The problem of `examples/vqe.rs`, exact ground energy −√2, from the example's start with
`initial_step = 0.5` and bounds of `[−π, π]`. In the prototype all 20 seeds came within
`1.3e-15` of it, in 896 to 1080 evaluations. A second run uses shot-based energies with
`population` and `max_evaluations` set, beside the example's SPSA run.

## Tests (implementation)

- **Fixtures** as D6 says: sphere, ellipsoid, Rosenbrock with 2 and 5 parameters, one
  parameter, a corner minimum in a box, a run stopped by `max_evaluations`.
- **Parameters.** Weights and rates for 1, 2, 5 and 10 parameters against Table 1; the
  positive weights sum to 1; `c_1 + c_µ Σw = 0` for 4 and more parameters.
- **Draws.** Mean, variance and fourth moment of `1e5` normal numbers.
- **Minima** within `1e-6`: quadratic, Rosenbrock, on a face and in a corner of a box, and
  the VQE of D8 for several seeds.
- **Bounds.** No evaluated point leaves the box; bounds that are never reached change
  nothing, bit for bit.
- **Termination.** Each row of D4, a flat cost (`ValueTolerance`) and `f(x) = x_0`
  (`Diverged`).
- **Result.** Never worse than the start on an exact cost; `return_mean`; the counts of D5;
  every request is value-only; `shots` sums the cost's shots.
- **Determinism.** Same seed, same bits; another seed, another run.
- **Unchanged.** Pinned runs of every existing optimizer are bitwise the same.
- **Python** mirrors these, with each `ValueError`.
- **Mutation checks.** Each must fail a test: negative weights set to 0; the factor
  `n/‖C^(−1/2) y‖²` of (46) dropped; `h_σ` always 1; rank-one term dropped; `B D z` in
  place of `B D Bᵀ z`; clipped point used in the update; penalty dropped; start not
  evaluated; mean returned without `return_mean`.

## Delivery

1. The design (this record) and the M30 row.
2. The fixture: generator and `cma_es.json` (D6).
3. `CmaEs` in Rust with its tests (D1 to D5) (after 2).
4. Python, the VQE examples and the guide's Optimizers section (after 3).
5. The close-out, then a minor release.

## Owner decisions (2026-12-23)

The owner took the proposed answer, (a), to each point. Each names the alternatives not
taken.

1. **Checking the reference.** (a) Add `cma` 4.6.0 (pycma, BSD) to
   `tools/requirements-fixtures.txt`; it is needed only to regenerate the fixture, never by
   `cargo test` or by users. (b) Copy the public-domain `purecma.py` into `tools/`: no new
   package, but 50 kB of foreign code in the repository. (c) Neither: the reference then
   rests on one reading of the tutorial. *Decided: (a).*
2. **Bounds.** (a) The penalty of D3. (b) No bounds in M30. *Decided: (a).*
3. **Returned point.** (a) The best evaluated point, with `return_mean` as an option.
   (b) Always the mean. (c) The best point only, no option. *Decided: (a).*
4. **Restarts.** (a) Out: the guide shows a loop that doubles `population`. (b) A `restarts`
   option that does it (IPOP). It helps on costs with many local minima, which the VQE
   measured here does not show. *Decided: (a).*
5. **The new stop reason.** (a) `Diverged`, which breaks exhaustive matches as M29's
   reasons did. (b) Reuse `RoundingErrors`, which would name the wrong cause.
   *Decided: (a).*

## Delivery record

| Step | Issue / PR | What landed |
|---|---|---|
| 1 | #492 / #493 | This record with the owner's decisions. |
| 2 | #494 / #495 | `fixtures/scipy/cma_es.json` and its generator (D6): 9 cases, all whole runs. |
| 3 | #496 / #497 | `CmaEs` in Rust with its tests (D1 to D5) and `StopReason::Diverged`. |
| 4 | #498 / #499 | `method="cma_es"` in Python (D7), the VQE runs in both examples (D8), a restart example and the guide. |
| 5 | #500 | The close-out: the check of the exit criteria below and the M30 entries in `docs/DESIGN.md`. The release follows on its own. |

**Exit criteria (M30 row in `docs/DESIGN.md`).** All are met:

| Criterion | Evidence |
|---|---|
| Whole runs within `1e-10` of an independent reference | `the_state_follows_the_reference` and `runs_follow_the_reference` on the 9 fixture cases; `test_runs_follow_the_reference` in Python |
| The reference matches `purecma`'s update on the same points | `check_against_purecma` in `tools/gen_scipy_fixtures.py`, which writes no fixture when it fails; rerun for the close-out, it wrote the committed `cma_es.json` byte for byte. No test on `main` runs it |
| Analytic minima within `1e-6`, on a face and in a corner of a box too | `analytic_minima`, 5 problems with 5 seeds each, in Rust and Python |
| The VQE ground energy within `1e-6` | `vqe_reaches_the_ground_energy` with 8 seeds, in Rust and Python, and `vqe_example_reaches_the_ground_energy` |
| No evaluated point leaves the box | `no_evaluation_leaves_the_box`, with a one-sided bound, a fixed parameter and `return_mean`, in Rust and Python |
| Existing optimizers unchanged bit for bit | `existing_optimizers_give_the_same_results_bit_for_bit` and `cobyla_gives_the_same_results_bit_for_bit`, against fingerprints taken before the change |
| Identical results per seed and thread count | Per seed: `the_seed_decides_the_run`. Per thread count by construction, without a test of its own: `CmaEs` is sequential (D6). For the close-out, a run on an 18-qubit energy gave the same points and values, bit for bit, with 1, 2 and 8 threads |
| Counts per seed unchanged, no new dependency in the workspace | `qcore-ir`, `qcore-sim` and the lock files are unchanged since the design; `cma` 4.6.0 is in the fixture environment only (owner decision 1) |

Every item under "Tests (implementation)" has its test. The draws, the weights and the
order of the termination tests are internal, so only the Rust module tests them; Python
mirrors the others. The mutation checks are the runs recorded below, not tests on `main`.

**The fixture (step 2).** Sphere, ellipsoid and Rosenbrock with 2 and 5 parameters each,
one parameter, a corner minimum in a box (3 parameters) and a run stopped by
`max_evaluations`; 16 to 276 generations.

| Check | Limit | Worst case |
|---|---|---|
| State against `purecma`'s `tell`, with `purecma`'s formulas | `1e-10` | `4.3e-12` |
| Run with LAPACK's `eigh` in place of Jacobi | `1e-12` | `3.2e-14` |
| 40 reruns with every cost moved by at most one unit in the last place | `1e-12` | 0 |

`h_σ` is 0 in some generation of 5 cases, so that branch is in the fixture. The draws are
bit for bit those of `qcore_sim::SeededRng` with the same polar method in Rust.

**Read in the sources.**

- The generation just drawn counts in the exponent `2(g + 1)` of `h_σ`: it is 2 in the
  first generation. Figure 6, which counts from 1, can be read as one more; the tutorial's
  own code (Appendix C) and `purecma` settle it.
- Beyond the three places of D2, `purecma`'s class `CMAES` leaves the negative weights
  out: its parameters take `RecombinationWeights` as an argument that the class does not
  pass. The comparison builds them with it. `purecma` also samples by `B D z` and skips
  some eigendecompositions; neither is part of `tell` as compared.

**Departures and additions.**

- The reference computes on Python floats, not NumPy arrays, with its own Jacobi solver.
  So the file does not depend on the BLAS kernel NumPy picks; NumPy gives the `eigh` of the
  probe.
- `purecma` gets each point relative to the mean. It computes `y = (x − m)/σ`, which loses
  its digits as `σ` falls: with the points themselves the states drift apart by up to
  `1.6e-5` late in a run. For the same reason the Rust code must keep `y_k` from step 1 of
  D2 and not recompute it from `x_k`.
- The ellipsoids have condition `1e4`. At `1e6`, as in D2's comparison, `purecma`'s
  eigensolver is not accurate enough for the smallest eigenvalue, and `p_σ` differs by
  `1.6e-10`; with the Jacobi solver in its place the difference was `2.4e-15`.
- Every cost is 0 at its minimum. With another minimum value the last costs differ by a few
  units in the last place, rounding decides the ranking, and the generator refuses the case.
- The probes' limit is `1e-12`, a margin to the Rust test's `1e-10`.
- The fixture also holds the weights and rates of each case.

**What the tolerance tests use** (D4 leaves it open). `ValueTolerance` takes the costs
without the penalty and needs a full window of generations; the tests run in the order of
D4's table; a spare normal number carries over to the next generation.

**For step 3.** `serde_json` without its `float_roundtrip` feature reads about one number in
eight of the draws one unit in the last place off. That is far below the tolerance, but a
bitwise comparison with the file would fail.

**Mutation checks (step 2).** 14 mutations of the reference (among them the negative
weights, the factor of (46), `h_σ`, `δ(h_σ)`, the rank-one and rank-µ terms, the whitening
in (43), the bound (51), the exponent's cap and the ranking) each fail the `purecma`
comparison. Sampling by `B D z` fails the LAPACK probe. **Not covered by `purecma`:** the
three formulas of D2 where it differs (read against the tutorial's Table 1 and Appendix C),
the penalty of D3, the termination of D4 and the draws.

**The optimizer (step 3).** All 9 cases follow the fixture within `1e-10` over the whole
run, with equal evaluations and reason: the unclipped points, both paths, the step, the
mean and `C` in the module's own tests, the evaluated points and the result through the
public API. `Diverged` is `"diverged"` in the Python binding already, so that it compiles;
the stub names it in step 4.

Choices the design leaves open:

- A penalty of D3 that overflows to NaN ranks its point last. Costs of `0.0` and `−0.0` are
  equal in the ranking.
- The `(1 − c_σ)^(2(g + 1))` of `h_σ` is a running product, not `powi`, whose precision
  Rust does not specify.
- With `return_mean` the evaluation at the mean is reserved: a generation that would leave
  no room for it does not start.
- `Cobyla` had no pinned run. It has two now, taken from the commit before `CmaEs`.

**Mutation checks (step 3).** 21 mutations each fail a test: the nine listed under "Tests
(implementation)" and twelve more (`y` recomputed from `x`, the spare normal number dropped,
the window, the tests for `Diverged` and `RoundingErrors`, the clipping of the points and of
the mean, the ranking of equal costs, `δ(h_σ)`, the exponent of `h_σ`, the cap of the step's
growth). The last two passed every whole run of the fixture and have tests of their own.

**Python and the examples (step 4).**

- `population` and `max_evaluations` take `None` for their defaults, as in Rust. `bounds=None`
  is refused, as for every other method.
- D8's exact run takes 961 evaluations from the examples' start with seed 0; 20 seeds took
  897 to 1089 and came within `2.2e-15` of −√2. In 500 reruns with every energy changed by
  at most one unit in the last place the count stayed 961, so the examples print it.
- D8's shot-based run uses a population of 24, a limit of 600 evaluations (578 are used,
  601 by the SPSA run beside it) and `return_mean`. The last evaluation is then the returned one, so the
  printed standard error belongs to the printed estimate. Over 40 seeds of this one problem
  the median of the reported value minus the exact minimum was `+3.1e-3` with `return_mean`
  and `−3.5e-2` without it: the bias of D5.
- **D4's note on noisy costs was wrong and is corrected**, in the rustdoc of `CmaEs` too. It
  said that no tolerance is met in practice, so `max_evaluations` ends the run. With the
  default limit it did not: the shot-based VQE (4000 shots, population 8) ended with
  `"rounding_errors"` for all 40 seeds, after 5266 to 9826 evaluations of 21 588. With 1000 shots 2 of 12 runs, and on a noisy
  sphere with 2 parameters 28 of 60, ended with `"step_tolerance"` and `converged=True`.
  Among random rankings the step and `C` drift until one of D4's tests holds. D4's advice
  to set the limit stands, and the guide gives this reason for it.
- The restart loop of owner decision 4 is an example of its own,
  `bindings/python/examples/cma_es_restarts.py`, on the Rastrigin function of "Local
  minima" above. With the binding, populations of 8, 32 and 128 found the global minimum
  in 0, 6 and 17 of 20 runs (16 and 64: 0 and 10).
- **Mutation checks.** 17 mutations of the binding (each of the eight options ignored, two
  pairs of options exchanged, `None` refused, an unknown option accepted, the default of
  `jac`, the name of the reason and the two messages that list the methods) each fail a
  test.
