# Shot-aware optimization (M27): design record

**Status:** approved by the owner (#429, PR #430) with the proposed answer to each open
point (recorded at the end), for the scope proposed in #427 (PR #428).

**Goal.** The optimizers of M14, M22, M24 and M25 (`qcore_rt::optimize`,
`docs/optimizers.md`, `docs/optimizer-extensions.md`,
`docs/natural-gradient-newton.md`, `docs/newton-cg-lbfgsb.md`) learn to tell the cost
what they need: which parts (value, gradient, metric, Hessian) and, for a cost
estimated from shots, how many shots. Today a cost receives only `&[f64]` and computes
everything on every call, so a rejected line-search trial pays for parts nobody reads
(M24 D2 and its owner decision 5), and no optimizer can spend shots where they help
most. On that request M27 builds two shot-frugal methods from the literature, QN-SPSA
and iCANS, and Rosalin, which is iCANS over a term-sampling estimator. With default
options and a cost that ignores the request, every existing optimizer gives the same
result bit for bit (M27 row in `docs/DESIGN.md`).

**Out of scope** (#427): shot-based and block-diagonal metrics for QNG, automatic
choice of the gradient method (the next optimizer milestone, on this request);
COBYLA, general constraints, CMA-ES and population optimizers (the one after);
shot-adaptive variants of other optimizers (shot-adaptive Adam, L-BFGS with shots);
QN-SPSA's blocking and Hessian delay, and calibration for QN-SPSA; requests on MPS or
through measurements and control flow (M23's limits).

**References.** No installed library pins these methods (`qiskit-algorithms` and
PennyLane are not in the fixture environment, and their NumPy random streams cannot be
matched), so each method is pinned by its formulas on given random inputs and by
statistical tests (open point 4):

- QN-SPSA: J. Gacon, C. Zoufal, G. Carleo, S. Woerner, *Simultaneous Perturbation
  Stochastic Approximation of the Quantum Fisher Information*, Quantum 5, 567 (2021).
- iCANS: J. M. Kübler, A. Arrasmith, L. Cincio, P. J. Coles, *An Adaptive Optimizer for
  Measurement-Frugal Variational Algorithms*, Quantum 4, 263 (2020), Algorithm 1.
- Rosalin: A. Arrasmith, L. Cincio, R. D. Somma, P. J. Coles, *Operator Sampling for
  Shot-frugal Optimization in Variational Algorithms*, arXiv:2004.06252 (2020).

The formulas below are this record's reading of those papers. The implementation PR
of each method checks every line against the paper before its tests pin it; where
they differ the paper wins and this record is corrected in that PR.

## D1. The request and the new entry point

```rust
/// What an optimizer asks of one cost evaluation.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Request {
    pub gradient: bool,
    pub metric: bool,
    pub hessian: bool,
    /// Shots for the value's estimate; `None`: the cost chooses (exact, or its own default).
    pub value_shots: Option<u64>,
    /// Shots per gradient component (`P` entries); `None`: the cost chooses.
    pub gradient_shots: Option<Vec<u64>>,
}

pub trait Optimizer {
    /// Minimizes `cost` from `start`, telling the cost what each evaluation needs.
    fn minimize_requested<E>(
        &self,
        cost: &mut dyn FnMut(&[f64], &Request) -> Result<Evaluation, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>>;

    /// Minimizes a cost that ignores requests (today's signature).
    fn minimize<E>(
        &self,
        cost: &mut dyn FnMut(&[f64]) -> Result<Evaluation, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        self.minimize_requested(&mut |x, _| cost(x), start)
    }
}
```

- **Shape** (open point 1, answer (a)). Every optimizer moves its body to
  `minimize_requested`; `minimize` becomes the provided wrapper, so no caller in the
  repository or outside changes. An external type that implements `Optimizer` must
  rename its `minimize` to `minimize_requested` and add the `_request` argument; the
  changelog names it (0.x minor release). `Simplex::minimize_with_simplex` gains a
  `minimize_with_simplex_requested` twin the same way.
- **The value is always part of a request**, because `Evaluation::value` is not
  optional; a request's `value_shots` says how much to spend on it.
- **More is allowed, less is an error** (open point 2). A cost may return parts that
  were not requested (today's costs return everything); the optimizer ignores them or
  reuses them (D2). A requested part that is missing fails as today
  (`GradientRequired`, `MetricRequired`, `HessianRequired`). `#[non_exhaustive]` lets
  M28 add metric shots without another break; `Request::value()` and
  `Request::with_gradient()` constructors and one builder method per field
  (`with_value_shots`, `with_gradient_shots`, …) cover what tests and cost helpers
  outside the crate need, since `#[non_exhaustive]` forbids struct literals there.
- Shots are a request, not a contract: the optimizer never checks that the cost spent
  what it asked, only what the cost reports (D3).

## D2. What each optimizer requests

The `Evaluator` (the one place every optimizer calls the cost) builds each call's
request from what the call will read, and keeps today's checks.

| Optimizer | Iterate | Trial point |
|---|---|---|
| `GradientDescent`, `Adam` | value, gradient | — |
| `Lbfgs` with `LineSearch::StrongWolfe`, `LbfgsB`, `NewtonCg` (`dcsrch`) | value, gradient (+ Hessian for `NewtonCg`) | value, gradient |
| `Lbfgs` with `LineSearch::Armijo` (its default) | value, gradient | value |
| `Qng` (with `backtracking`), `Newton` (Armijo backtracking) | value, gradient, metric / Hessian | value |
| `TrustNcg` | value, gradient, Hessian | value |
| `Spsa`, `NelderMead`, `Simplex` | value | value |
| `QnSpsa`, `Icans` | D5, D6 | — |

- **Accepted trials.** A trial that becomes the next iterate needs the parts the
  iterate row lists. The Evaluator first reuses whatever the trial's evaluation
  already carries; only parts still missing are fetched by one follow-up call at the
  same point, requesting just those parts. The trial's value stays the iterate's value
  (the follow-up's value is not read), so the step decisions do not change.
- **Bit for bit.** A cost that ignores the request returns every part on every call,
  as today, so no follow-up call happens: the same calls in the same order, the same
  `evaluations`, `history`, `x` and `value`. Only request-aware costs see the saving,
  and pay one extra call per accepted trial that lacked a part.
- `OptimizeResult::evaluations` counts follow-up calls too; its rustdoc says so.
- A value-only cost given to a gradient method still fails with `GradientRequired`
  at the start, after one evaluation, as today; a trial never reaches a cost that
  cannot give a gradient.

## D3. Shot accounting

```rust
pub struct Evaluation {
    // existing: value, gradient, metric, hessian
    /// Shots this evaluation spent, when the cost reports them.
    pub shots: Option<u64>,
    /// Standard error of `value`.
    pub value_std_error: Option<f64>,
    /// Standard error of each gradient component (`P` entries).
    pub gradient_std_errors: Option<Vec<f64>>,
}
// Evaluation::with_shots(self, u64), ::with_std_errors(self, Option<f64>, Option<Vec<f64>>)

pub struct Step      { /* existing */ pub shots: Option<u64> }  // cumulative after the step
pub struct OptimizeResult { /* existing */ pub shots: Option<u64> }
```

- The existing constructors set the new fields to `None`, so every existing cost and
  test keeps compiling unless it builds a struct literal (none in the repository does).
- `OptimizeResult::shots` is the sum over every evaluation, follow-ups included, when
  every evaluation reported shots, and `None` as soon as one did not. `Step::shots`
  is the same running sum at that step.
- The Evaluator checks `gradient_std_errors` for length `P` and finite non-negative
  entries, and `value_std_error` for a finite non-negative value, only when the
  optimizer reads them (iCANS); otherwise they pass through unread.
- **Errors.** `OptimizeError` gains `StdErrorRequired` (iCANS got a gradient without
  standard errors) and `FidelityRequired` (D5). `StopReason` gains `ShotBudget` (D6).
  New public variants break exhaustive matches; 0.x minor release, changelog.

## D4. Estimators, fidelity and request-aware costs

Building blocks in `qcore_rt`, each deterministic per seed and thread-independent like
`estimate_with_options`.

- **Term sampling** (Rosalin's weighted random sampling). `Allocation` gains
  `Sampled`: `shots` in total; with `M = Σ_k |c_k|` over the non-identity terms, the
  shots are split among terms by a multinomial draw with probabilities `|c_k| / M`
  (one `SeededRng::next_u64` per shot from the estimate's seed, in shot order, its top
  53 bits mapped to `[0, 1)` and then by cumulative probability in term order); each drawn term is then measured with its
  count of shots in its own circuit, in term order. A shot of term `k` with outcome
  `b ∈ {±1}` contributes `M · sign(c_k) · b`; the estimate is the identity terms'
  constant plus the mean contribution, the standard error is the sample standard
  deviation over all shots divided by `√shots`. It is unbiased, and its per-shot
  variance is `M² − (⟨O⟩ − c_I)²`, which the tests check analytically. `groups`
  counts the drawn terms and `group_shots` their shots in term order; fewer than two
  shots is `TooFewShots`. Grouping options are ignored under `Sampled` (each draw
  measures one term), and the rustdoc says so.
- **Per-component parameter shift.** `parameter_shift_per_component(backend, circuit,
  observable, values, shots: &[usize], options, seed)`: as `parameter_shift`, with
  `shots[i]` for every shifted estimate of parameter `i`'s occurrences, seeds drawn in
  the same occurrence order. With all entries equal to `s` it equals
  `parameter_shift(…, s, …)` bit for bit, which a test checks.
- **Fidelity** (open point 3, and new point 7). `fidelity(circuit, x, y)` returns
  `|⟨ψ(x)|ψ(y)⟩|²` from two state vectors. `fidelity_shots(backend, circuit, x, y,
  shots, seed) -> Estimate` runs the compute–uncompute circuit `U(y)† U(x)` and
  estimates the probability of all zeros (standard error `√(p(1−p)/shots)`).
  `U(y)†` is built in `qcore_rt` by a crate-private routine that binds `y` and
  appends the inverse of each op in reverse order (`Sdg` for `S`, `Tdg` for `T`, the
  negated constant angle for `Rx`, `Ry`, `Rz`, `Phase` and `Mcp`; self-inverse gates
  as they are); a circuit with measurement, reset, delay, classical control or noise is
  `SimError::NonUnitaryCircuit` (#433; this record first named `InvalidParameters`).
  The IR is not changed.
- **Request-aware costs.** `exact_cost(circuit, observable)` returns a cost
  `FnMut(&[f64], &Request) -> Result<Evaluation, SimError>` that computes only the
  requested parts (value by `expectation`, gradient by adjoint differentiation, metric
  by `metric_tensor`, Hessian by `hessian`). `shot_cost(backend, circuit, observable,
  default_shots, options, seed)` returns one that estimates the value with
  `value_shots` (or `default_shots`) and the gradient by
  `parameter_shift_per_component` with `gradient_shots` (or `default_shots` for every
  component); it reports `shots` and both standard errors, refuses a metric or Hessian
  request (`EstimateError::UnsupportedRequest`, until M28; #433, this record first named
  `SimError::InvalidParameters`), and draws two seeds per call from one
  `SeededRng::new(seed)` it owns, value before gradient, whether or not the gradient is
  requested, so a call's seeds do not depend on earlier requests. With
  `options.allocation = Allocation::Sampled` it is Rosalin's estimator.

## D5. QN-SPSA

`QnSpsa` has `Spsa`'s gains and options (`a`, `c`, `big_a`, `alpha`, `gamma`,
`max_iterations`, `seed`, `bounds`, `resamplings`) and `regularization` `β`
(default `1e-2`); no calibration. Per iteration `k` at `x`, with `a_k` and `c_k` as in
`Spsa`, and for each of the `r` resamplings:

1. Draw `Δ₁` then `Δ₂` with `Spsa`'s Rademacher helper from one
   `SeededRng::new(seed)`, resampling by resampling.
2. Gradient estimate as SPSA: `ĝ = (f(x + c_k Δ₁) − f(x − c_k Δ₁)) / (2 c_k) · Δ₁`
   (two value-only requests, points clipped to the bounds as in `Spsa`).
3. Metric estimate from four fidelities with the reference point `x`:
   `δF = F(x, x + c_kΔ₁ + c_kΔ₂) − F(x, x + c_kΔ₁) − F(x, x − c_kΔ₁ + c_kΔ₂) + F(x, x − c_kΔ₁)`,
   `Ĝ = −½ · δF / (2 c_k²) · (Δ₁Δ₂ᵀ + Δ₂Δ₁ᵀ) / 2`.
   With bounds, the four fidelity points are clipped to the box like the cost's
   (`x ± c_kΔ₁ + c_kΔ₂` clipped once, after both perturbations; #436, this record named
   clipping for the cost's points only).

Then, with `ĝ` and `Ĝ` the means over the resamplings:

4. Running average `Ḡ_k = (k · Ḡ_{k−1} + Ĝ) / (k + 1)`.
5. Regularised metric `M = |Ḡ_k| + β I`, where `|Ḡ|` is the symmetric matrix with
   `Ḡ`'s eigenvectors and the absolute values of its eigenvalues (the paper's
   `√(Ḡ²)`), from a crate-private cyclic Jacobi eigensolver in `linalg`, sequential
   with a fixed sweep order.
6. Step `x ← clip(x − a_k M⁻¹ ĝ)`, the solve through the same eigenvectors.

- **The fidelity** comes through `QnSpsa::minimize_with_fidelity(cost, fidelity,
  start)` with `fidelity: &mut dyn FnMut(&[f64], &[f64]) -> Result<f64, E>`, in the
  shape `Simplex` uses for its extra input. `Optimizer::minimize(_requested)` on
  `QnSpsa` fails with `FidelityRequired` before any evaluation. `fidelity` and a
  closure over `fidelity_shots` both fit the signature.
  `QnSpsa::minimize_with_fidelity_requested` is its twin for a request-taking cost
  (every call requests the value only), as `Simplex`'s methods come in pairs (#436).
- History, stop and result follow `Spsa`: `Step::value` is the mean of the iteration's
  two perturbed values, the run ends at `max_iterations` (`converged = false`) with one
  final value-only evaluation at `x`. Fidelity calls are not counted in
  `evaluations`; `OptimizeResult` reports them nowhere else, and the rustdoc says so.
- Cost per iteration: `2r` values and `4r` fidelities.

## D6. iCANS, and Rosalin

`Icans` options: `learning_rate` `α`, `lipschitz` `L` (no default: `None` is
`InvalidOptions`; for an observable `Σ c_k P_k` under Pauli rotations `L = Σ|c_k|` is
a valid bound, and the rustdoc says so), `min_shots` (default 2), `mu` (default 0.99),
`bias` `b` (default 1e-6), `value_shots` (default 100), `max_iterations`,
`shot_budget: Option<u64>`. `0 < α < 2/L` or `InvalidOptions`. Per iteration `k`
from 0, with `s_i = min_shots` at the start and `χ = ξ = 0`:

1. Evaluate at `x` with `Request { gradient: true, value_shots, gradient_shots: s }`;
   read `g` and the standard errors `σ_i` (`StdErrorRequired` without them).
2. Per-shot variance `S_i = s_i σ_i²`.
3. `x ← x − α g`.
4. `χ_i ← μχ_i + (1−μ) g_i`, `ξ_i ← μξ_i + (1−μ) S_i`, bias-corrected
   `χ̂ = χ / (1 − μ^{k+1})`, `ξ̂ = ξ / (1 − μ^{k+1})`.
5. `s_i ← ⌈ (2Lα / (2 − Lα)) · ξ̂_i / (χ̂_i² + b μ^k) ⌉`.
6. Expected gain per shot `γ_i = ((α − Lα²/2) χ̂_i² − (Lα² / (2 s_i)) ξ̂_i) / s_i`;
   `s_max = s_{i*}` at the first `i*` maximising `γ`; `s_i ← max(min_shots, min(s_i, s_max))`.

- **Stops.** `max_iterations`, or `ShotBudget` when the next iteration's requested
  shots (`value_shots + Σ s_i`) would take the requested total past `shot_budget`
  (open point 5: the budget counts requested shots, which the optimizer knows exactly,
  not reported ones, which depend on the cost's grouping). `converged = false` in both
  cases; a final value-only evaluation at `x` with `value_shots` gives `value`. As
  delivered (#435) the budget test also reserves that final evaluation's
  `value_shots`, so the requested total never passes `shot_budget`, and a
  `shot_budget` below `value_shots` is `InvalidOptions`.
- **Zero variance.** A component whose variance average is zero gets `s_i = 0` in
  step 5 and no defined gain per shot; as delivered (#435) its `γ_i` is `−∞`, so it
  never sets `s_max` and ends at `min_shots`.
- `Step::value` is the iteration's value estimate; `Step::gradient_norm` is `‖g‖∞`.
- iCANS2 (the paper's variant with a per-parameter cap) is left out; adding it later is
  one option flag.
- **Rosalin** (new point 6) is `Icans` with a `shot_cost` whose allocation is
  `Allocation::Sampled`: the paper's method is iCANS's shot rule over weighted random
  sampling of terms, so it needs no optimizer of its own. The guide and the Python
  docstring call that pairing Rosalin.

## D7. Determinism

- `QnSpsa` draws only from its `SeededRng`; `Icans` draws nothing. Both are sequential
  `f64` arithmetic in a fixed order: the same cost, start and options give the same
  result bit for bit, across runs and thread counts.
- `Allocation::Sampled`, `parameter_shift_per_component`, `fidelity_shots` and
  `shot_cost` draw every seed from `SeededRng` in the documented order and run through
  the existing estimators, so they are thread-independent.
- No kernel or sampler changes, and the existing allocations keep their draws: counts
  per seed of every existing circuit stay unchanged.

## D8. Python

- `qcore.minimize(fun, x0, method=..., pass_request=False, ...)`. With
  `pass_request=True` the binding calls `fun(x, request)` with a frozen
  `qcore.Request` (`gradient`, `metric`, `hessian`, `value_shots`, `gradient_shots`),
  for every method; without it, `fun(x)` as today.
- `fun` may return today's tuples or a `qcore.Evaluation(value, gradient=None,
  metric=None, hessian=None, shots=None, value_std_error=None,
  gradient_std_errors=None)`.
- `method="qnspsa"` with `Spsa`'s options, `regularization` and a required
  `fidelity=callable(x, y) -> float` (`ValueError` without it); `method="icans"` with
  D6's options, requiring `pass_request=True` (`ValueError` otherwise).
- `qcore.exact_cost(circuit, terms)` and `qcore.shot_cost(circuit, terms,
  default_shots, seed, allocation="equal" | "weighted" | "variance" | "sampled")`
  return callables taking `(x, request)`; `qcore.fidelity(circuit, x, y, shots=None,
  seed=0)` is exact without `shots` and an `Estimate`'s value with them.
- `OptimizeResult.shots`, `Step.shots`, `reason` `"shot_budget"`. Stub and docstrings
  through the generator (#135).
- **As delivered (#439).** `OptimizeResult.history` keeps its `(iteration, value,
  gradient_norm)` tuples, so code that unpacks three items keeps working; each entry's
  running shot total is in `OptimizeResult.history_shots`, in place of a `Step.shots`.
  `qcore.Request(...)` is constructible with the same keywords, for calling a cost
  directly. `exact_cost` and `shot_cost` return `qcore.ExactCost` and `qcore.ShotCost`
  callables; `shot_cost` rests on a new owned Rust form, `qcore_rt::ShotCost`, which gives
  the closure's results call for call (the binding cannot lend the circuit for the
  closure's lifetime). `qcore.fidelity(..., shots=n)` returns the estimate's value, a
  float. `allocation="sampled"` is accepted wherever `allocation` is (`estimate`,
  `parameter_shift`, `shot_cost`).

## Tests (implementation)

- **Unchanged.** Pinned M14, M22, M24 and M25 runs, through `minimize`, give the same
  `x`, `value`, `evaluations` and `history` bitwise as before; existing tests pass
  unmodified apart from struct literals of `Step` or `OptimizeResult`, if any.
- **Requests.** A recording cost through `minimize_requested` sees, per optimizer, the
  requests of D2's table: value-only trials for `Qng`, `Newton` and `TrustNcg`,
  value-and-gradient trials for the Wolfe searches, and a follow-up call requesting
  exactly the missing parts on acceptance. With `exact_cost`, a `Newton` run computes
  Hessians only at iterates and reaches the same `x` as the request-ignoring run.
- **Shots.** `OptimizeResult::shots` equals the sum of a counting cost's reported
  shots, and is `None` when one evaluation reports none.
- **Term sampling.** Over 200 seeds the mean of `Allocation::Sampled` estimates is
  within three standard errors of the exact `⟨O⟩`; the sample variance of single-shot
  contributions matches `M² − (⟨O⟩ − c_I)²` within its own sampling error; the term
  counts follow the multinomial (a χ² check at a fixed seed set); same seed gives the
  same estimate on every thread count.
- **Shift and fidelity.** `parameter_shift_per_component` with equal shots equals
  `parameter_shift` bitwise; `fidelity` matches the analytic overlap of product
  states within `1e-12`; `fidelity_shots` is within three standard errors of it; the
  inverse routine gives `U(y)†U(y) = I` on every gate kind within `1e-12` and refuses
  each non-unitary op.
- **QN-SPSA.** For a fixed seed, the test replays the `Δ`s from `SeededRng` in D5's
  order and checks the first three iterates against a direct evaluation of D5's
  formulas within `1e-12` (value, `ĝ`, `Ĝ`, `Ḡ`, `M`, step); the Jacobi
  eigensolver reconstructs random symmetric matrices within `1e-12` (a unit test in
  `linalg`, since the solver is crate-private; #436); on the VQE
  example with exact fidelity QN-SPSA reaches the ground energy within `1e-3` at a
  fixed seed (no claim that it beats `Spsa` at every seed).
- **iCANS.** D6's shot rule on given `g` and `S` sequences equals a direct evaluation
  within `1e-12` and never goes below `min_shots` nor above `s_max`; on a quadratic
  whose gradient noise has known per-shot variance it reaches the minimum within the
  noise floor the design's test fixes; the shot-based VQE run (`shot_cost`, equal
  allocation) reaches the ground energy within `1e-2` with fewer total shots than
  gradient descent at 1000 shots per component reaching the same accuracy, in the
  median over 11 seeds; `ShotBudget` stops before the budget is exceeded.
- **Rosalin.** The VQE run with `Allocation::Sampled` reaches the ground energy within
  `1e-2` (median over the same seeds); its total shots are recorded against iCANS on
  equal allocation, without a claim on which is lower for a Hamiltonian with few terms.
- **Errors.** `Icans` without `lipschitz`, with `α ≥ 2/L`, or on a cost without
  standard errors; `QnSpsa` through `minimize`; `shot_cost` asked for a metric.
- **Python** mirrors the Rust tests through `qcore.minimize`, the cost helpers and
  `qcore.fidelity`, with each `ValueError`.
- **Mutation checks.** Each must fail a test:
  - the Evaluator always fetching a follow-up, even when the trial carried the parts
    (the bitwise `evaluations` check);
  - a trial requesting the gradient for `Newton` (the request recording);
  - `Allocation::Sampled` without `sign(c_k)` (the unbiasedness test, whose observable
    has negative coefficients);
  - `Ĝ` without the `−½` (the QN-SPSA formula test);
  - `M` built from `Ḡ` instead of `|Ḡ|` (an indefinite-average case);
  - iCANS without bias correction (`χ̂ = χ`), or with `s_max` taken at the largest
    `s_i` instead of the largest `γ_i` (the shot-rule test);
  - the shot budget counting reported instead of requested shots (a cost that
    reports twice what it was asked);
  - the inverse routine keeping `S` instead of `Sdg` (the `U†U = I` test).

## Delivery

Ordered by what each PR's tests read (`AGENTS.md`):

1. The design (this record).
2. The request (D1–D3): `Request`, `minimize_requested` on every optimizer, the
   Evaluator's per-call requests and follow-ups, the shot fields, `StdErrorRequired`,
   `FidelityRequired`, `StopReason::ShotBudget`; the unchanged and request tests.
3. Estimators and costs (D4): `Allocation::Sampled`,
   `parameter_shift_per_component`, `fidelity`, `fidelity_shots` with the inverse
   routine, `exact_cost`, `shot_cost` (after 2, for `Request` and `Evaluation`).
4. `Icans` (D6), with the Rosalin VQE run (after 3).
5. `QnSpsa` (D5) with the Jacobi eigensolver (after 3; independent of 4).
6. Python, the VQE examples (Rust and Python) and the guide's expectation and Rust
   pages (`tools/sync_guide.py`) (after 4 and 5).
7. The close-out, then a minor release.

PRs 4 and 5 touch separate parts of `optimize.rs` and can be drafted in parallel once
3 lands; they still merge one at a time.

## Owner decisions (2026-12-20)

The owner took the proposed answer to each point: the five points of #427, then the
two this record adds. Each names the alternative not taken.

1. **How the request reaches the cost.** A new required `minimize_requested` with
   `minimize` as a provided wrapper (D1). (Not taken: changing `minimize`'s
   signature, which breaks every caller; a `Cost` trait with blanket impls for both
   closure shapes, which needs no second method but makes every error message and
   Python adapter generic over it.)
2. **What a request holds.** Parts, value shots and per-component gradient shots;
   more than requested is allowed and reused, less is today's error (D1, D2). (Not
   taken: requiring exactly the requested parts, which would break every existing
   cost.)
3. **QN-SPSA's fidelity.** A second closure through `minimize_with_fidelity`, and
   `FidelityRequired` through the trait (D5). (Not taken: a fidelity part in the
   request, which keeps one closure but forces a value into every fidelity call.)
4. **No pinned reference.** The fixture environment stays unchanged; formulas on
   replayed random inputs plus statistical tests (D5, D6, Tests). (Not taken:
   adding `qiskit-algorithms` to pin one QN-SPSA step with injected perturbations,
   a new fixture dependency for one check.)
5. **Shot budget and stops.** `StopReason::ShotBudget` on requested shots, plus
   `max_iterations`; `Step::shots` cumulative (D3, D6). (Not taken: a budget on
   reported shots, which depends on the cost's grouping and cannot be checked before
   the iteration runs.)
6. **Rosalin as a pairing, not a type** (D6). `Icans` plus `Allocation::Sampled`; the
   proposal's `method="rosalin"` becomes `method="icans"` with
   `shot_cost(..., allocation="sampled")`. (Not taken: a `Rosalin` type and
   method name that only fix the allocation.)
7. **Shot-based fidelity without an IR change** (D4). A crate-private inverse of a
   bound unitary circuit in `qcore_rt`. (Not taken: `Circuit::inverse` in the IR,
   which is a public IR change, or exact fidelity only, which leaves QN-SPSA without
   a shot-based run.)

## Delivery record

M27 landed in five implementation PRs after the proposal (#427, PR #428) and this
record (#429, PR #430):

| Step | Issue / PR | What landed |
|---|---|---|
| 2 | #431 / #432 | `Request`, `Optimizer::minimize_requested` (required) with `minimize` as a provided wrapper, the Evaluator's per-call requests and one follow-up per accepted trial, `Evaluation::{shots, value_std_error, gradient_std_errors}`, `Step::shots`, `OptimizeResult::shots`, `StdErrorRequired`, `FidelityRequired`, `StopReason::ShotBudget`, the public alias `RequestedCost` |
| 3 | #433 / #434 | `Allocation::Sampled`, `parameter_shift_per_component`, `fidelity` and `fidelity_shots` with a crate-private inverse, `exact_cost`, `shot_cost`, `EstimateError::UnsupportedRequest` |
| 4 | #435 / #437 | `optimize::Icans` in its own module, Rosalin as `Icans` over `Allocation::Sampled` |
| 5 | #436 / #438 | `optimize::QnSpsa` with `minimize_with_fidelity(_requested)`, a crate-private cyclic Jacobi eigensolver in `linalg`; written in a parallel session, merged after step 4 |
| 6 | #439 / #440 | Python (`pass_request`, `Request`, `Evaluation`, `"icans"`, `"qnspsa"`, `exact_cost`, `shot_cost`, `fidelity`, `OptimizeResult.shots` and `history_shots`), `qcore_rt::ShotCost`, the `shot_aware` examples and the guide's expectation and Rust sections |

**Departures and additions**, each recorded where it applies above:

- Errors (D4): non-invertible ops fail with `SimError::NonUnitaryCircuit`, and
  `shot_cost` refuses a metric or Hessian with the new `EstimateError::UnsupportedRequest`
  (this record first named `SimError::InvalidParameters` for both).
- `shot_cost` draws two seeds per call whatever the request (D4), so a call's seeds do not
  depend on earlier requests.
- QN-SPSA (D5): with bounds the fidelity points are clipped to the box too, and
  `minimize_with_fidelity_requested` was added beside `minimize_with_fidelity`; the
  Jacobi reconstruction test is a unit test, the solver being crate-private.
- iCANS (D6): the budget test also reserves the final evaluation's `value_shots`, so the
  requested total never passes `shot_budget` (a smaller budget is `InvalidOptions`); a
  component with zero variance average gets `γ_i = −∞` and ends at `min_shots`.
- Python (D8): `history` keeps its 3-tuples and the shots go to `history_shots`;
  `Request` is constructible; the costs are `ExactCost` and `ShotCost` callables over
  a new owned `qcore_rt::ShotCost`; `fidelity(..., shots=n)` returns a float;
  `allocation="sampled"` is accepted wherever `allocation` is.
- The examples run iCANS and Rosalin with `min_shots = 10`: at the default 2 the
  variance estimate is noisy enough that Rosalin, at the example's seed, asked for one
  iteration larger than the remaining budget and stopped after one step.

**Results.** On the VQE problem (11 seeds, median reported shots until the exact energy is
within `1e-2` of −√2) iCANS needed 15 568 shots and gradient descent at 1000 shots per
component 469 800; Rosalin reaches the same target (median about 100 000 shots,
recorded without a comparison, as the record asks). QN-SPSA with the exact fidelity
reaches the ground energy within `1e-3` at seed 5. Every pinned M14–M25 run gives the same
result bit for bit through `minimize` (a 13-run snapshot was compared before and after
step 2).

**Mutation checks**, each failing a test as the Tests section requires: the Evaluator
always fetching a follow-up; a `Newton` trial requesting the gradient; `Sampled` without
`sign(c_k)`; `Ĝ` without the `−½`; `M` from `Ḡ` instead of `|Ḡ|`; iCANS without bias
correction or with `s_max` at the largest `s_i`; the budget counting reported shots; the
inverse keeping `S` for `Sdg` (and `Tdg`, `Rz` and `Mcp` left uninverted). The first
inverse test missed the `S` mutation, its phase gates acting on basis states; the test
circuit now puts every qubit in superposition first.

**Left for later** (beyond the Out of scope list): iCANS2's per-parameter cap; requests
that ask a cost for shot-based metrics (M28); `shot_budget` on other optimizers.
