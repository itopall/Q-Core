# Second-order gradients and higher-accuracy time evolution (M23): design record

**Status:** approved by the owner (#318, PR #321) with the proposed answer to each
open point (recorded at the end), for the scope approved in #312. Delivered in #329, #335,
#340 and #338 (see "Delivery record").

**Goal.** Q-Core gains the Hessian of an expectation value (exact on the state
vector, from shots on the estimator), the Fubini–Study metric tensor with a
regularised natural-gradient direction, Suzuki product formulas of order 4 and
above, and iterative phase estimation (IPE) as a dynamic circuit, with the Python
API, a guide section and an example. It builds on M13 (`docs/variational.md`) and
keeps its conventions: parameters enter only through `Angle::Param`, the parametric
ops are `Rx`, `Ry`, `Rz`, `Phase` and `Mcp` (M13 D1), and identity terms of a
Hamiltonian stay out of the IR.

**Reference.** Qiskit 2.6.2 and `AerSimulator` 0.17.2 (the pinned fixture
versions): `PauliEvolutionGate` with `SuzukiTrotter(order=4|6)`, `QuantumCircuit.if_test`
with mid-circuit `measure` and `reset`, Aer's `statevector` and `density_matrix`
methods, and Qiskit's `Statevector` for derivative states. Qiskit 2.6 ships no
gradient, Hessian or QFI module and no iterative phase estimation, so those
references are built in the fixture generator from first principles.

## Observed behaviour of the pinned versions

A probe (outside the repository, not committed) on the 2-qubit
`H = 0.5·XX + 0.3·IZ − 0.2·YI`, `t = 0.8`:

| Question | Observation |
|---|---|
| `SuzukiTrotter(order=4, reps=r)` | Its synthesized unitary equals `S₄(t/r)^r` with Suzuki's recursion `S_{2k}(τ) = S_{2k−2}(u_k τ)² · S_{2k−2}((1 − 4u_k)τ) · S_{2k−2}(u_k τ)²`, `u_k = 1/(4 − 4^{1/(2k−1)})`, built from M13's second-order step `S₂` (same term order) within `1e-15`. Order 6 also matches (`5e-15`). |
| Merged half steps | None: adjacent half steps of the same term from neighbouring `S₂` blocks are not merged. Order 4 has 5 `S₂` blocks per step (25 rotations here), order 6 has 25. |
| Accuracy | Distance to the exact `expm(−iHt)`: order 4, 1 step `6.4e-5`, 3 steps `7.8e-7`; order 6, 1 step `4.8e-8`, 3 steps `6.4e-11`. |
| IPE on Aer | A one-ancilla IPE built with `if_test` corrections, `measure` and `reset` runs on the `density_matrix` method. For `U = P(2π·φ)` on `|1⟩` with 3 bits, `φ = 1/8` and `3/8` give a single outcome with probability 1; `φ = 0.3` gives `k = 2` (0.576), `3` (0.256), `1` (0.057), `4` (0.042), the textbook QPE distribution (Griffiths–Niu: the semiclassical QFT equals the QFT followed by measurement). |
| IPE reference | The M11 deferred-measurement twin in `tools/gen_aer_fixtures.py` (`deferred_twin`) already handles one-qubit gates under a one-clbit `if_test`, `measure` and `reset`, so it gives exact IPE probabilities on Aer's `density_matrix` method with no change. |

## D1. Exact Hessian (state vector)

- `H_ab = ∂²⟨O⟩/∂values[a]∂values[b]` for every `a, b < num_params`.
- Work per **occurrence**: occurrence `j` is a parametric op with
  `θ_j = coeff_j · values[index_j]`. An internal adjoint pass returns the
  per-occurrence derivatives `d_k = ∂⟨O⟩/∂θ_k` (M13 D2 before the chain rule).
- For each occurrence `j`, run that pass twice, with only `θ_j` shifted by `±π/2`:
  `h_jk = (d_k(θ_j + π/2) − d_k(θ_j − π/2)) / 2` for every `k`.
  - Exact: as a function of one angle `θ_j`, `⟨O⟩` and every `d_k` are
    `A + B cos θ_j + C sin θ_j`, since each generator has two eigenvalues one apart.
  - This also covers a parameter used in several gates: the shift moves one
    occurrence, never the whole parameter.
- Chain rule: `H_ab = Σ_{j∈a, k∈b} coeff_j · coeff_k · h_jk`.
- The result is symmetrised as `(H + Hᵀ)/2`. The unsymmetrised matrix is equal up to
  rounding, and a Newton step expects symmetry.
- `value` and `gradient` come from the unshifted pass and are returned with it.
- Cost: `1 + 2 × occurrences` adjoint passes. Memory: three state vectors plus the
  `occurrences × occurrences` matrix `h`.

## D2. Shot-based Hessian (estimator)

- Second-order parameter-shift on occurrences, each term exact for the expectation:
  - off-diagonal `j < k`:
    `h_jk = (E₊₊ − E₊₋ − E₋₊ + E₋₋) / 4`, with `θ_j, θ_k` shifted by `±π/2`;
  - diagonal: `h_jj = (E(θ_j + π) − E(θ_j)) / 2`.
- Every `E` is one `estimate_with_options` run with the caller's `shots`, backend and
  `EstimateOptions`, as in M13 D3.
- Seeds: one `SeededRng::new(seed)`; each run takes the next `next_u64()`.
  - Pairs `(j, k)` with `j ≤ k` go in occurrence order (row by row).
  - Within a pair the order is `++, +−, −+, −−`; a diagonal pair runs `+π`, then unshifted.
  - Each pair has its own runs, so the terms are independent.
- Chain rule as in D1. A pair with `j ≠ k` whose occurrences belong to the same
  parameter enters `H_aa` twice.
- Standard error of `H_ab`: `sqrt(Σ_terms w² · Var(term))` over the independent pair
  terms that enter it.
  - `w` is the term's total weight: `coeff_j·coeff_k`, doubled for the double entry above.
  - `Var(term)` is the sum of its runs' `σ²`, divided by 16 off the diagonal and by 4
    on it.
- Cost: `2 × occurrences²` estimates. The docstrings say so.
- Noise: accepted as in M13 decision 4. The rule stays exact for noise that does not
  depend on the angle.

## D3. Metric tensor and natural gradient

- **Definition.** The Fubini–Study metric (the real part of the quantum geometric
  tensor) is `g_ab = Re(⟨∂_aψ|∂_bψ⟩ − ⟨∂_aψ|ψ⟩⟨ψ|∂_bψ⟩)`. The quantum Fisher
  information of a pure state is `4g`.
- **Per occurrence.** `∂_jψ = U_N…U_{j+1}(−iG_j)ψ_j`, where `ψ_j = U_j…U_1|0⟩`. The
  unitaries after `max(j, k)` cancel, so `g_jk` is a covariance of generators:
  `g_jk = Re⟨ψ_k| G̃_j G_k |ψ_k⟩ − ⟨G_j⟩_{ψ_j} ⟨G_k⟩_{ψ_k}`, for `j ≤ k`, where
  `G̃_j = U_{j+1..k} G_j U_{j+1..k}†`.
- **Algorithm.** One forward pass records `⟨G_j⟩_{ψ_j}` for every occurrence. Then, for
  each occurrence `j`:
  1. run forward to `ψ_j` and set `χ = G_j ψ_j` (the generator kernel of M13 D2);
  2. continue applying the same gates to `ψ` and `χ`;
  3. at every later occurrence `k`, and at `k = j`, add
     `Re⟨χ| G_k ψ⟩ − ⟨G_j⟩⟨G_k⟩` to `g_jk`, using a third vector for `G_k ψ`.

  This needs four state vectors, and time is about `occurrences` forward passes
  (`O(occurrences × ops)` gate applications). Jones (2020, arXiv:2011.02991) gives
  the same order.
- **Chain rule and symmetry.** `g_ab = Σ_{j∈a, k∈b} coeff_j coeff_k g_jk`, filled from
  `j ≤ k` by symmetry. The metric needs no observable.
- **Natural gradient.** `natural_gradient(circuit, observable, values, regularization)`
  solves `(g + εI) x = ∇⟨O⟩` with `ε = regularization`.
  - The solve is a Cholesky factorisation in `qcore-rt`, with sequential loops.
  - It returns the value, the gradient, the metric and the direction `x`.
  - `ε` must be finite and `≥ 0`. If the matrix is not positive definite (for example
    `ε = 0` with a redundant parameter), the call fails with an error that names the
    pivot.
  - It is a building block. An optimizer that steps along it belongs to the optimizer
    track (M22 keeps natural gradients out; a later issue may add it).
- **Scope.** The exact path only. Shot-based metric estimators (Hadamard tests, a
  block-diagonal approximation) stay out (owner decision 4).

## D4. Determinism (D1–D3)

- Like M13's adjoint pass: one gate at a time, with no fusion, blocking or remapping.
  Kernels are element-wise and inner products are sequential reductions, so the
  results are bitwise the same for every `SimOptions` and thread count.
  `tests/kernel_equivalence.rs` gains a Hessian case and a metric case.
- Shot-based Hessians are reproducible per seed and options (D2).
- No existing kernel, sampler or RNG use changes, so counts per seed of every existing
  circuit stay unchanged.

## D5. Suzuki formulas above order 2

- `TrotterOrder` gains `Suzuki(k)` for even `k ≥ 4`, built by the recursion of the
  table above from M13's `Second` step. The order of terms is the same as there, and
  adjacent half steps are not merged, so circuits match Qiskit's rotation for rotation.
  - `k` is capped at 12. That gives `5^{k/2−1}` second-order blocks per step, 3125 at
    order 12.
  - An odd `k`, `k < 4` or `k > 12` is an `AlgoError::InvalidTrotterOrder`.
  - `First` and `Second` are unchanged (owner decision 3).
- Each rotation angle is still `time` scaled by a constant (`2·c_k·w/steps`, where `w`
  is the product of the recursion weights). A parametric time therefore works, and
  gradients with respect to `t` work as in M13 D4.
- Identity terms follow M13 decision 3. `trotter` drops them, and `append_trotter`
  with a control applies them as one `Phase(−c_I·t)` on the control. Their total angle
  does not depend on the order.

## D6. Iterative phase estimation

- **Circuit.** `iterative_phase_estimation(num_bits, powers)` and
  `iterative_phase_estimation_from(num_bits, prep, powers)` mirror
  `phase_estimation_powers(_from)`:
  - `powers[j]` is the caller's circuit for `U^{2^j}`, for `j < m = num_bits`;
  - qubit 0 is the single ancilla, and the target register is qubits `1..`;
  - the circuit has `m` clbits.
- **Iteration.** Bit `b_i` is the `i`-th binary digit of `φ = 0.b_1 b_2 … b_m`.
  Iteration `i = m, m−1, …, 1` estimates `b_i`:
  1. `h` on the ancilla;
  2. controlled `powers[i−1]` (`append_controlled`, control on the ancilla);
  3. for each bit `l > i` already measured, `Phase(−2π / 2^{l−i+1})` on the ancilla,
     conditioned (M11 `if`) on that bit's clbit being 1;
  4. `h`, then `measure` into the bit's clbit;
  5. `reset` of the ancilla, except after the last iteration.
- **Clbit layout.** Clbit `j` holds `b_{j+1}`, so the count keys are those of
  `phase_estimation` for the same `U`. `phase_from_bits` decodes both, and an IPE and a
  QPE of the same unitary give the same distribution key for key (owner decision 2).
- **Corrections.** There are `m(m−1)/2` conditioned `Phase` ops, one per earlier bit.
  Each is an M11 single-clbit condition with no new IR, so `to_qasm3`, every backend
  with feed-forward, the outcome tree and `outcome_average` take it as it is.
- **Backends.** IPE runs on the state vector, MPS and density matrix, with and without
  noise. The stabilizer backend refuses non-Clifford ops as it does today. Corrections
  of `π/4` and below (from `m ≥ 3`) and most controlled powers are not Clifford, so
  IPE is not tested there.
- **Errors.** The same as `phase_estimation_powers`: register sizes and widths.
  `controlled` also refuses measurements, resets and control flow inside `powers`.

## D7. Fixture reference

`fixtures/aer/m23_variational_extensions.json`, from `tools/gen_aer_fixtures.py`:

- **Hessians.** The M13 gradient circuits plus a parameter used three times with
  different coefficients, and a `Phase`/`Mcp` case.
  - The generator forms the second-order shift rule of D2 over occurrences from
    Aer's exact `statevector` expectation values. This is exact and independent of
    Q-Core.
  - Guard: a central finite difference of M13's fixture gradient (step `1e-5`,
    within `1e-6`).
  - Tests: the exact Hessian within `1e-10`; the shot Hessian within 5σ per entry.
- **Metric tensors.** The same circuits.
  - The generator builds each `∂_jψ` with Qiskit's `Statevector`: prefix, then the
    generator's matrix, then the suffix. It then forms `g` from the definition.
  - Guard: the Hessian of the fidelity `|⟨ψ(θ)|ψ(θ+δ)⟩|²` by finite difference, which
    equals `−2g` (within `1e-6`).
  - Also stored: `g + εI` solved for a fixed `ε` against the fixture gradient.
  - Tests: metric and direction within `1e-10`.
- **Suzuki.** `PauliEvolutionGate` with `SuzukiTrotter(order=4)` at steps 1 and 3, and
  `order=6` at step 1, with a fixed and a bound parametric time, after a non-trivial
  preparation layer; the generator stores Aer's state.
  - Tests: Q-Core's state times `e^{−i c_I t}` within `1e-10`.
- **IPE.** The D6 circuit built with `if_test` in the generator, for `P(2π·φ)` with an
  exact and an inexact `φ`, a 2-qubit `Rz`/`Cx` unitary and one Trotter step, with the
  target in an eigenstate and in a superposition.
  - Stored: the twin's exact clbit probabilities on Aer's `density_matrix` method,
    and 4096-shot counts of the dynamic circuit (the generator checks them against the
    twin within 5σ, as M11 does).
  - Tests: `outcome_average` within `1e-10` on the density matrix; counts within 5σ on
    the state vector and MPS.

## D8. Python

- `qcore.hessian(circuit, terms, values)` returns `(value, gradient, hessian)`, with
  `hessian` a `(P, P)` `float64` array.
- `qcore.parameter_shift_hessian(circuit, terms, values, shots, seed=0, noise=None, …)`
  returns `(hessian, std_errors)`. The other options are those of `parameter_shift`.
- `qcore.metric_tensor(circuit, values)` returns a `(P, P)` array.
- `qcore.natural_gradient(circuit, terms, values, regularization)` returns
  `(value, gradient, direction)`.
- `qcore.trotter(..., order=k)` also accepts even `k` from 4 to 12.
- `qcore.iterative_phase_estimation(num_bits, powers)` and
  `qcore.iterative_phase_estimation_from(num_bits, prep, powers)`.
- The stub and docstrings come through the generator (#135).
- One example, `bindings/python/examples/natural_gradient.py` with a Rust twin in
  `crates/qcore-rt/examples/`: it compares plain and natural-gradient descent on the
  M13 VQE ansatz and prints the iterations each needs to reach `1e-6`. A test runs
  the Rust loop.
- A section on the guide page for variational algorithms, synced with
  `tools/sync_guide.py`.

## Tests (implementation)

- **Analytic tests (`1e-12`).**
  - `Ry(θ)` then `⟨Z⟩`: `H = −cos θ`.
  - `Ry(θ)·Rz(φ)` on `|0⟩`: `g = diag(1/4, sin²θ/4)`.
  - `h` then `Rx(θ)`: `g = 0`, since the phase term cancels the overlap term.
  - A parameter used twice with `coeff = −0.5`, against the chain rule.
  - The Hessian with respect to the Trotter time.
  - Symmetry of `H` and `g`, and positive semidefiniteness of `g`.
  - The exact and shot Hessians agree within 5σ.
- **Natural gradient.** On a circuit with a redundant parameter, `ε = 0` fails and
  `ε > 0` solves. The direction satisfies `(g + εI)x = ∇` within `1e-12`.
- **Suzuki.** On commuting terms, any order equals the exact exponential. The error
  falls as `1/steps⁴` at order 4 (the slope is checked between 2, 4 and 8 steps).
  Orders 4, 6 and 8 are below order 2 at equal steps.
- **IPE.**
  - An exact `φ` gives one outcome with probability 1 on every backend.
  - For several inexact `φ`, the distribution equals `phase_estimation`'s key for key
    within `1e-12` (via `outcome_average` and exact QPE probabilities).
  - Counts per seed are reproducible and bitwise independent of the execution options
    (existing determinism tests gain an IPE case).
- **Aer tests.** The fixture tests of D7.
- **Python tests.** They mirror the Rust tests.
- **Mutation checks**, each confirmed to fail before it is trusted:
  - a Hessian that drops `coeff_k` in the chain rule;
  - a shift of the whole parameter instead of one occurrence;
  - a metric without the phase term `⟨G_j⟩⟨G_k⟩`;
  - a Suzuki recursion with `u_k` and `1 − 4u_k` swapped;
  - an IPE correction with the wrong sign.

## Out of scope

- Gradients, Hessians or metrics on MPS or stabilizer backends, or through
  measurements and control flow. Parameter-shift already runs on any estimator
  backend, an exact adjoint on MPS needs its own design, and differentiating through
  mid-circuit measurement needs a new estimator model.
- Shot-based metric tensors (owner decision 4) and a mixed-state (noisy) QFI.
- Noise-specific gradient methods.
- A global phase in the IR (M13 decision 3).
- Chemistry Hamiltonians, which need a new dependency.
- Bayesian phase estimation. IPE gives the circuit it would run.
- An optimizer that uses the metric (QNG) or the Hessian (Newton). It belongs to the
  optimizer library (M22 keeps both out).

## Delivery

PRs are ordered by what each one's tests read (`AGENTS.md`):

1. The design (this record).
2. The Aer fixture (`tools/gen_aer_fixtures.py` and the regenerated JSON).
3. Hessians, metric tensor and natural gradient in `qcore-sim` / `qcore-rt`, with
   their fixture tests.
4. `TrotterOrder::Suzuki` and IPE in `qcore-algo`, with their fixture tests. This PR
   is independent of PR 3 (different crates and files) and can run in parallel.
5. Python, the guide section and the example.
6. The close-out: the M23 row, `CHANGELOG.md`, then a release with the owner.

### Delivery record

| Step | Issue / PR | What landed |
|---|---|---|
| 1 | #318 / #321 | This record, with the owner's decisions. |
| 2 | #324 / #329 | `write_m23` in `tools/gen_aer_fixtures.py` and `fixtures/aer/m23_variational_extensions.json`: 6 Hessian, 6 metric, 5 Suzuki and 5 IPE cases (D7). |
| 3 | #331 / #335 | `StateVector::adjoint_hessian`, `StateVector::metric_tensor`, `qcore_rt::hessian`, `parameter_shift_hessian`, `metric_tensor` and `natural_gradient`, `SimError::NotPositiveDefinite` and `InvalidRegularization` (D1–D4). |
| 4 | #333 / #340 | `TrotterOrder::Suzuki(k)`, `MAX_SUZUKI_ORDER`, `AlgoError::InvalidTrotterOrder`, `iterative_phase_estimation` and `iterative_phase_estimation_from` (D5–D6). |
| 5 | #337 / #338 | The Python API of D8, `natural_gradient.py` with its Rust twin and a guide section. |
| 6 | #347 | This close-out. |

PRs 3 and 4 were cut from PR 2's branch and PR 5 from PR 3's; each was brought up to
date by merging `main`, never by a rebase.

Where the delivery departs from or adds to D1–D8:

- **Cholesky pivot floor.** D3 leaves the failure test open. A pivot fails when it is
  at or below `1e-12` times the largest diagonal entry of `g + εI` (or is NaN), so a
  singular metric with `ε = 0` fails as `NotPositiveDefinite` instead of returning a
  huge direction from a rounding-level pivot.
- **`NaturalGradient` carries the metric.** The Rust result holds `value`, `gradient`,
  `metric` and `direction`; Python returns `(value, gradient, direction)` as D8 says.
- **The guide section.** It is on the expectation page (`docs/guide/expectation.md`,
  where gradients live) and the Rust page, not on a page of its own. The guide has no
  section on Trotter circuits or on `phase_estimation` itself, so Suzuki orders and
  IPE are documented only in rustdoc and the Python stub.
- **The example.** With step 0.1 and `ε = 1e-3`, natural-gradient descent reaches the
  VQE ground energy within `1e-6` in 78 steps against 353 for plain descent;
  `crates/qcore-rt/tests/examples.rs` checks that natural needs fewer.
- **IPE counts against Aer.** The shot comparison allows 5σ plus one count per key, as
  `aer_m13.rs` does for QPE; a key with probability below `1e-6` may hold at most three
  counts.
- **Mutation checks.** Each of D's five mutations failed at least one test and was
  reverted (PR bodies list which), as did, in Python, mapping every Suzuki order to
  `Second`.

## Owner decisions (2026-12-16)

The owner accepted the proposed answer to each point; the alternatives are kept for
the record.

1. **Return types.**
   - Decided: `qcore_rt::hessian(circuit, observable, values) -> Result<Hessian, SimError>`
     with `Hessian { value, gradient, hessian: Vec<f64> }` (row-major `P × P`);
     `qcore_rt::parameter_shift_hessian(...) -> Result<ShiftHessian, EstimateError>`;
     `qcore_rt::metric_tensor(circuit, values) -> Result<Vec<f64>, SimError>`;
     `qcore_rt::natural_gradient(...) -> Result<NaturalGradient, SimError>`. The kernels
     live on `StateVector` as in M13 decision 1.
   - Alternative: a small `SymmetricMatrix` type, clearer but a new public type for one
     use.
2. **IPE clbit layout.**
   - Decided: Qiskit's QPE layout (clbit `j` holds `b_{j+1}`), so the keys equal
     `phase_estimation`'s and `phase_from_bits` decodes both.
   - Alternative: clbit `j` is bit `j` of `k`, which reads as `k` directly but differs
     from QPE's keys.
3. **The Suzuki variant.**
   - Decided: `TrotterOrder::Suzuki(k)` for even `4 ≤ k ≤ 12`, with `First` and
     `Second` kept. Adding a variant breaks exhaustive `match`es downstream; the crate
     is pre-1.0 and the change goes in `CHANGELOG.md`.
   - Alternative: replace the enum with an `order: usize`, a larger break.
4. **Shot-based metric.**
   - Decided: out. The exact metric covers the natural-gradient direction at the sizes
     the state vector reaches.
   - Alternative: the block-diagonal metric from shots (Stokes et al. 2020), at the
     cost of a fourth implementation PR and a new fixture section.
