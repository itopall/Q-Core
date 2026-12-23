# Shot-based and block-diagonal metrics for QNG (M28): design record

**Status:** approved by the owner (#447, PR #448) with the proposed answer to each open
point (recorded at the end), for the scope proposed in #445 (PR #446).

**Goal.** `Qng` (`docs/natural-gradient-newton.md`) needs the exact metric of a state
vector: `shot_cost` refuses a metric request, so natural gradient cannot run from shots.
M28 adds the full metric from shots, block-diagonal and diagonal approximations (exact
and from shots), metric shots in `Request` and in the shot accounting, a regularisation
for sampled metrics and a shot budget for `Qng`. With default options and exact costs
every existing optimizer gives the same result bit for bit (M28 row in `docs/DESIGN.md`).

**Out of scope** (#445): automatic choice of the gradient method; Hessians through
`shot_cost`; COBYLA, general constraints, CMA-ES and population optimizers; metrics on
MPS, through measurements or control flow; metric-aware Adam and shot-adaptive variants
of other optimizers.

**References.** As in M27, no library in the fixture environment implements these, so
each method is pinned by its formulas against the exact `metric_tensor` and by
statistical tests:

- A. Mari, T. R. Bromley, N. Killoran, *Estimating the gradient and higher-order
  derivatives on quantum hardware*, Phys. Rev. A 103, 012405 (2021).
- J. Stokes, J. Izaac, N. Killoran, G. Carleo, *Quantum Natural Gradient*, Quantum 4,
  269 (2020).

## D1. The three metrics

```rust
/// Which part of the metric tensor to form.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum MetricApprox {
    #[default]
    Full,
    BlockDiagonal,
    Diagonal,
}

/// The exact metric, or its block-diagonal or diagonal part. `Full` is `metric_tensor`.
pub fn metric_tensor_approx(circuit, values, approx) -> Result<Vec<f64>, SimError>;

/// The metric estimated from shots on `backend`.
pub fn metric_tensor_shots(backend, circuit, values, approx, shots: usize, seed: u64)
    -> Result<MetricEstimate, EstimateError>;

pub struct MetricEstimate {
    /// Row-major `num_params × num_params`, symmetric.
    pub metric: Vec<f64>,
    /// Shots spent in total.
    pub shots: u64,
    /// Circuits run.
    pub circuits: usize,
}
```

Every metric is formed per **occurrence** (a parametric top-level op, as in
`metric_tensor`) and mapped to the parameters by the chain rule, `g_ab = Σ c_j c_k g_jk`.
An approximation drops occurrence pairs, not parameter entries: `BlockDiagonal` keeps
the pairs within one layer (D3), `Diagonal` the pairs `j = k`. So each stays positive
semidefinite when exact, and equals the corresponding entries of `metric_tensor` when no
parameter is used twice (owner decision 1).

`shots` is per circuit; fewer than two is `TooFewShots`. A circuit with no parametric op
gives the zero matrix from no circuits. A non-unitary op is `NonUnitaryCircuit`, as in
`fidelity`. No standard errors are reported (owner decision 2). On a noisy backend the
circuits measure the noisy device, and the result is not an estimate of the pure-state
metric; the rustdoc says so.

## D2. Full metric: the fidelity shift rule

With `θ` the bound occurrence angles and `F(θ') = |⟨ψ(θ)|ψ(θ')⟩|²`, the metric is
`g = −½ ∂²F/∂θ'∂θ'` at `θ' = θ`. Every parametric gate (`Rx`, `Ry`, `Rz`, `Phase`,
`Mcp`) has a generator with eigenvalue gap 1, so `F` has one frequency in each
occurrence angle and the two-point shift rule is exact:

- `j = k`: `g_jj = (1 − F(θ + π e_j)) / 4`;
- `j < k`, `s = π/2`:
  `g_jk = −(F(θ + s e_j + s e_k) − F(θ + s e_j − s e_k) − F(θ − s e_j + s e_k) + F(θ − s e_j − s e_k)) / 8`.

Each `F` is the all-zeros probability of `U(θ')† U(θ)`, the circuit `fidelity_shots`
runs, with a single occurrence's angle shifted (a crate-private routine on bound
circuits). `Full` therefore costs `m` circuits for the diagonal and `4` per pair,
`2m² − m` in all for `m` occurrences. A linear combination of unbiased estimates is
unbiased. One `SeededRng::new(seed)` gives one `next_u64` per circuit, over the pairs
`j ≤ k` in lexicographic order, and for `j < k` in the order of the four terms above.

The same code with exact fidelities is a crate-private function; a unit test compares it
with `metric_tensor`.

## D3. Layers, and the block-diagonal and diagonal metrics

A **layer** is a maximal run of consecutive parametric ops whose generators can be read
in one product basis: `Rx` needs its qubit in `X`, `Ry` in `Y`, `Rz` and `Phase` in `Z`,
`Mcp` all its qubits in `Z`. An op that needs another basis on a qubit the layer already
uses starts a new layer; any other op (a gate with a constant angle, `Cx`, a barrier)
ends the run (owner decision 3). For these generators "readable in one basis" is the same as
"commuting".

The generators of a layer commute with every gate of the layer, so for `j, k` in one
layer `g_jk = Cov(K_j, K_k)` on the state before the layer's first op. Each circuit is
the ops before the layer, then `H` (for `X`) or `Sdg, H` (for `Y`) on the layer's
qubits, then a measurement of every qubit. A shot gives a value of every generator of
the layer at once:

| Gate | Value per shot (`b` the measured bit, `z = 1 − 2b`) |
|---|---|
| `Rx`, `Ry`, `Rz` | `z / 2` |
| `Phase` | `−b` |
| `Mcp` | `−(product of its qubits' b)` |

The sign of `Phase` and `Mcp` matters for off-diagonal entries: `Phase(θ) = e^{iθ Π}`,
while the rotations are `e^{−iθ P/2}`.

`g_jk` is the sample covariance of the values (divisor `shots − 1`), which is unbiased
and positive semidefinite. `BlockDiagonal` and `Diagonal` run the same circuits, one per
layer, with the same seeds (one `next_u64` per layer, in op order); `Diagonal` drops the
off-diagonal occurrence pairs. The exact forms take one forward pass of the state vector
and, at each layer, the same covariances from the probabilities of a rotated copy, summed
sequentially in basis order.

## D4. The request and the costs

`Request` (`#[non_exhaustive]`, so no break) gains:

```rust
/// Which part of the metric is asked for; `Full` by default.
pub metric_approx: MetricApprox,
/// Shots per metric circuit; `None`: the cost chooses.
pub metric_shots: Option<u64>,
```

with `with_metric_approx` and `with_metric_shots`. Both are read only when `metric` is
true. A cost that returns the full metric when a part was asked for is accepted ("more is
allowed", M27 D1).

- `exact_cost` computes `metric_tensor_approx` with the request's `metric_approx`.
- `shot_cost` and `ShotCost` answer a metric request with `metric_tensor_shots`, with
  `metric_shots` (or `default_shots`) per circuit, and add its shots to
  `Evaluation::shots`. A Hessian request still fails with `UnsupportedRequest`.
- **Seeds** (owner decision 4). Metric seeds come from a second generator the cost owns,
  `SeededRng::new(seed ^ 0x6D65_7472_6963)`, one `next_u64` per call whether or not the
  metric is asked for. The value and gradient draws are those of v0.19.0, so existing
  `shot_cost` runs repeat.

## D5. `Qng`

New fields, all defaulting to today's behaviour:

| Field | Default | Meaning |
|---|---|---|
| `metric` | `Full` | `metric_approx` of each request |
| `absolute_metric` | `false` | solve `(|g| + εI) d = ∇f` |
| `value_shots` | `None` | `value_shots` of every request |
| `gradient_shots` | `None` | shots per component (the request repeats it `P` times) |
| `metric_shots` | `None` | `metric_shots` of each request |
| `shot_budget` | `None` | stop on reported shots |

- **Regularisation.** With `absolute_metric`, `|g|` is the matrix with `g`'s eigenvectors
  and the absolute values of its eigenvalues, from the Jacobi eigensolver QN-SPSA uses,
  and the solve goes through the same eigenvectors. A full sampled metric can be
  indefinite; without the option this stays `NotPositiveDefinite`, as today. A zero
  eigenvalue with `ε = 0` is `NotPositiveDefinite` too.
- **Shot budget** (owner decision 5). The optimizer cannot count the metric's circuits, so it
  uses the shots the cost reports: before an iteration it stops with `ShotBudget` when
  the total so far plus the previous iteration's spend (the first evaluation's, for the
  first iteration) would exceed `shot_budget`. With fixed shots and no backtracking every
  iteration spends the same, so the total never passes the budget, apart from the first
  evaluation, whose cost is unknown before it runs. With `backtracking` it is a
  prediction, and the rustdoc says so. A budget with a cost that reports no shots is the
  new `OptimizeError::ShotsRequired`.
- **Backtracking** on a noisy value is allowed and keeps today's Armijo test.
- A struct literal of `Qng` without `..Default::default()` breaks (0.x minor release,
  changelog), as does an exhaustive match on `OptimizeError`.

## D6. Determinism

`metric_tensor_shots` draws every seed from `SeededRng` in the documented order and runs
through `Backend::run_shots`; all sums are sequential. The eigensolver is sequential with
a fixed sweep order. Results are identical per seed, across runs and thread counts. No
kernel or sampler changes, so counts per seed of existing circuits are unchanged.

## D7. Python

- `qcore.metric_tensor(circuit, values, approx="full" | "block" | "diag", shots=None,
  seed=0)`: exact without `shots`.
- `qcore.Request` gains `metric_approx` (the same strings) and `metric_shots`.
- `method="qng"` gains `metric`, `absolute_metric`, `value_shots`, `gradient_shots`,
  `metric_shots`, `shot_budget`; a shot option without `pass_request=True` is a
  `ValueError`.
- `exact_cost` and `shot_cost` follow D4. Stub and docstrings through the generator
  (#135).

## Tests (implementation)

- **Unchanged.** Pinned optimizer runs, `Qng`'s included, and pinned `shot_cost` runs give
  the same results bit for bit.
- **Fidelity shift.** With exact fidelities it equals `metric_tensor` within `1e-12` on
  circuits with every parametric gate kind, a repeated and a scaled parameter and `Mcp`.
- **Layers.** Exact `BlockDiagonal` and `Diagonal` equal the corresponding entries of
  `metric_tensor` within `1e-12` on circuits with no repeated parameter and with `X`,
  `Y`, `Z`, `Phase` and `Mcp` layers, mixed within one layer where the basis allows; with
  a repeated parameter they equal the chain rule applied to the same circuit with
  distinct parameters. A test lists the layers of a mixed circuit.
- **Shots.** For each approximation the mean over 200 fixed seeds is within four standard
  errors (of the mean, from those seeds) of the exact matrix; same seed gives the same
  matrix on every thread count; `shots` and `circuits` equal the counts of D2 and D3.
- **Costs and `Qng`.** A recording cost sees `metric_approx` and `metric_shots` on
  iterates only; reported totals equal the sum of the costs' shots; the budget stops as
  D5 says, on a cost without shots it is `ShotsRequired`; `absolute_metric` on an
  indefinite metric steps as the formula does within `1e-12`.
- **VQE.** `Qng` over `shot_cost` on the VQE example (1000 shots per circuit,
  `absolute_metric`, a fixed budget of iterations) reaches −√2 within `1e-2` for `Full`
  and `BlockDiagonal`, in the median over 11 seeds; both shot totals are recorded,
  without a claim on which is lower.
- **Python** mirrors these through `qcore`, with each `ValueError`.
- **Mutation checks.** Each must fail a test: the diagonal fidelity term with `/2`
  instead of `/4`; the off-diagonal term with its sign flipped; `Phase` valued `+b`; the
  `Y` rotation with `S` instead of `Sdg` (an off-diagonal `Y` entry); a layer not ended
  by a non-parametric gate; the covariance with divisor `shots`; the metric seed drawn
  from the value generator (the pinned `shot_cost` runs); `M` built from `g` instead of
  `|g|`.

## Delivery

1. The design (this record).
2. The metrics (D1–D3): `MetricApprox`, `metric_tensor_approx`, `metric_tensor_shots`.
3. The request, the costs and `Qng` (D4, D5).
4. Python, the VQE examples (Rust and Python) and the guide's Optimizers section
   (`tools/sync_guide.py`).
5. The close-out, then a minor release.

## Owner decisions (2026-12-21)

The owner took the proposed answer, (a), to each point. Each names the alternative not
taken.

1. **Repeated parameters in an approximation.** (a) drop occurrence pairs, then the chain
   rule (D1): positive semidefinite and `O(layers)` circuits, but a parameter shared
   across layers loses those cross terms. (b) keep every occurrence pair of one
   parameter: matches `metric_tensor`'s entries, but needs the `O(m²)` cross-layer
   circuits the approximation exists to avoid. *Decided: (a).* The M28 exit criterion
   "equal the corresponding entries" then holds for circuits without a repeated
   parameter.
2. **Standard errors of the metric.** (a) none; unbiasedness is tested over seeds.
   (b) per entry, which for covariances needs fourth moments that nothing reads.
   *Decided: (a).*
3. **Layer boundaries.** (a) op order: any non-parametric op ends a layer, and nothing is
   reordered. (b) reorder gates on disjoint qubits to merge layers: fewer circuits for
   interleaved ansätze, at the cost of a scheduling pass. *Decided: (a).*
4. **Metric seeds.** (a) a second generator (D4): v0.19.0 runs repeat. (b) a third draw
   from the one generator: simpler, but changes every existing shot-based run.
   *Decided: (a).*
5. **`Qng`'s shot budget.** (a) predicted from reported shots (D5). (b) no budget on
   `Qng`, dropping that line of the proposal. *Decided: (a).*

## Delivery record

M28 landed in three implementation PRs after the proposal (#445, PR #446) and this
record (#447, PR #448):

| Step | Issue / PR | What landed |
|---|---|---|
| 2 | #449 / #450 | `MetricApprox`, `metric_tensor_approx`, `metric_tensor_shots` and `MetricEstimate` in `qcore-rt`; the metric layers and `metric_tensor_layers` in the state-vector backend |
| 3 | #451 / #452 | `Request::{metric_approx, metric_shots}`, the metric seed stream in `shot_cost` and `ShotCost`, `exact_cost` over `metric_tensor_approx`, the `Qng` options and shot budget, `OptimizeError::ShotsRequired` |
| 4 | #453 / #454 | Python (`metric_tensor` with `approx`, `shots`, `seed`; `Request.metric_approx` and `metric_shots`; the `qng` options), the `qng_shots` example in Rust and Python, the guide's expectation and Rust pages |

**Departures and additions.**

- `shot_cost` answers a metric request, so the v0.19.0 refusal (`UnsupportedRequest`)
  now applies to a Hessian request only; the Python test and docstring that named the
  metric were changed with it.
- Python (D7): a `qng` option that needs the request is also `metric != "full"`, not only
  the four shot options, because `minimize` would otherwise drop it silently without
  `pass_request=True`. The `Request` constructor now returns a `ValueError` for an unknown
  `metric_approx`.
- Python `metric_tensor` takes `"full"`, `"block"` and `"diag"`; any other string is a
  `ValueError`.

**Results.** On the VQE problem (`Qng` over `shot_cost`, 1000 shots per circuit,
`absolute_metric`, 60 iterations, 11 seeds) the median gap to −√2 is below `1e-2` for
`Full` and for `BlockDiagonal`. Median reported shots: `Full` 2 806 000, `BlockDiagonal`
1 220 000; the record makes no claim about which is lower in general. The `qng_shots`
example (seed 7) prints a block metric within 0.0158 of the exact one and gaps of 0.0007
(`Full`) and 0.0019 (`BlockDiagonal`).

**Mutation check.** Drawing the metric seed from the value generator fails
`shot_cost_answers_a_metric_request_with_its_shots` and
`the_value_draws_are_those_of_v0_19_0`.
