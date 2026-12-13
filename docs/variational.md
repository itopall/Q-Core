# Variational and time-evolution algorithms (M13): design record

**Status:** approved by the owner (#179, PR #180) with the proposed answer to each
open point (recorded at the end). Implemented so far: the Aer fixture (#181), the
gradients (#183), Trotter, controlled circuits and phase estimation (#185), and the
Python API with the VQE example (#187).

**Goal.** Q-Core gains gradients of an expectation value with respect to circuit
parameters, Trotter circuits for `e^{-iHt}` from an `Observable`, quantum phase
estimation (QPE), a small VQE example and the Python API for all of them. Each is
cross-checked against Qiskit Aer (M13 row in `docs/DESIGN.md`, #177). A general
optimizer library, gradient methods specific to noisy runs and chemistry
integrations are out of scope.

**Reference.** Qiskit 2.6.2 and `AerSimulator` 0.17.2 (the pinned fixture
versions): `PauliEvolutionGate` with `LieTrotter` / `SuzukiTrotter(order=2)`,
`qiskit.circuit.library.phase_estimation`, and exact expectation values from Aer's
`statevector` method.

## Observed behaviour of the pinned versions

A probe (outside the repository, not committed) on a 2-qubit
`H = 0.5·XX + 0.3·ZI − 0.2·IY + 0.7·II`, `t = 0.8`, 3 steps:

| Question | Observation |
|---|---|
| Gradient reference | Qiskit 2.6 ships no gradient module, and `qiskit-algorithms` is not in the fixture environment. |
| `Operator(PauliEvolutionGate)` | The **exact** `expm(-iHt)`, not the product formula. A reference must come from the synthesized circuit (`decompose()`), which is also what Aer runs after `transpile`. |
| Term order, `LieTrotter(reps=r)` | The synthesized circuit equals `(Π_k e^{-i c_k P_k t/r})^r` with the terms in the operator's order (the first term is applied first). Only orders that keep the non-commuting `XX` before `ZI` match. |
| `SuzukiTrotter(order=2, reps=r)` | `(Π_{k<K} e^{-i c_k P_k t/2r} · e^{-i c_K P_K t/r} · Π_{k<K, reversed} e^{-i c_k P_k t/2r})^r`. |
| Identity terms | Become the circuit's `global_phase` (`−c_I·t`). Without the `II` term, the unitary matches up to exactly that phase. |
| Aer state | Aer's `statevector` after `transpile` equals the synthesized product formula, global phase included. It does not equal the exact exponential. |
| `phase_estimation(m, U)` | Hadamards on the evaluation qubits `0..m`, then controlled-`U^{2^j}` controlled by qubit `j`, then `QFTGate(m).inverse()` and a `PermutationGate` that reverses the evaluation qubits. **Evaluation qubit 0 ends as the most significant bit.** For `U = P(2π·0.125)` on `|1⟩` with `m = 3`, the outcome read little-endian is 4 (binary `100`), not 1. The class `PhaseEstimation` is deprecated since Qiskit 2.1. |

## D1. Which parameters a gradient sees

- A parameter enters a circuit only through `Angle::Param { index, coeff }`, meaning
  `θ = coeff · values[index]`. One angle depends on at most one parameter.
- The parametric ops are `Rx`, `Ry`, `Rz`, `Phase` and `Mcp`. Each is `U(θ) = e^{-iθG}`
  with generator `G` = `X/2`, `Y/2`, `Z/2`, `−|1⟩⟨1|` and minus the projector onto the
  all-ones state, so `dU/dθ = −i G U`. Every `G` has two eigenvalues, one apart.
- The gradient is the vector `∂⟨O⟩/∂values[i]` for every `i < num_params`. By the chain
  rule, each occurrence of a parameter adds `coeff · ∂⟨O⟩/∂θ` for its own angle. A
  parameter used in several gates sums those contributions, and a parameter used
  nowhere gets 0.
- Both methods take the **parametric** circuit and the values, not a bound circuit,
  and refuse a value count that differs from `num_params` (`IrError::ParamCountMismatch`).
  Like `expectation` and `estimate`, they refuse measurements, resets and control flow
  (`SimError::NonUnitaryCircuit`). `Barrier` and `Delay` are the identity.

## D2. Adjoint differentiation (exact, state vector)

The algorithm is Jones and Gacon (2020, arXiv:2009.02823). For `|ψ⟩ = U_N…U_1|0⟩`:

1. Run the circuit forward to get `ψ`; set `λ = O ψ`. Then `value = Re⟨ψ|λ⟩`.
2. For `k = N … 1` (now `ψ = ψ_k = U_k…U_1|0⟩`): if `U_k` is parametric, add
   `coeff · 2 Re⟨λ| (−i G_k) ψ⟩` to `grad[index]`. Then set `ψ ← U_k† ψ` and
   `λ ← U_k† λ`.

Implementation notes:

- `U_k†` is the same op with the angle negated, or the op's own inverse (`S ↔ Sdg`,
  `T ↔ Tdg`; the others are self-inverse).
- `−i G_k ψ` uses a third vector: a copy of `ψ`, then the generator (a 2×2 kernel or a
  projector mask). `G_k` commutes with `U_k`, so this equals `−i G_k U_k ψ_{k−1}`.
- `O ψ` is a new state-vector kernel, `Σ c_k P_k ψ`.
- Memory is three state vectors. Time is about one forward pass plus two gate
  applications and one generator per op.

Determinism:

- The run applies one gate at a time: no fusion, blocking or remapping. The
  result is the same for every `SimOptions`.
- Kernels stay element-wise and parallel. Inner products are sequential reductions,
  as in `expectation`, so the gradient is bitwise independent of the thread count
  (`tests/kernel_equivalence.rs` gains a gradient case).
- `value` equals `expectation` of the bound circuit only within rounding, because
  `expectation` fuses gates. It is returned because a VQE loop needs both.

## D3. Parameter-shift (shots, estimator)

- For each occurrence `j` of a parametric gate, in op order, the estimator runs the
  circuit twice: once with only that angle at `θ_j + π/2`, once at `θ_j − π/2`. The
  occurrence contributes `coeff_j · (E₊ − E₋)/2`. For the generators of D1 this rule
  is exact for the expectation value, so the only error is shot noise.
- Each run is `estimate_with_options` with the caller's `shots`, backend and
  `EstimateOptions`. The seeds come from one `SeededRng::new(seed)`: each run takes
  `next_u64()` in a fixed order (occurrence order, `+` before `−`). So the same seed
  and options give the same gradient.
- Standard error of each component:
  `sqrt(Σ_j coeff_j² · (σ₊,j² + σ₋,j²) / 4)` over that parameter's occurrences
  (independent runs).
- Cost: `2 × occurrences × groups` measured circuits. The design note says so, and
  the Python docstring warns about it.
- Noise: the shift rule stays exact when the noise does not depend on the angle, and
  Q-Core's noise rules attach by gate name and qubits, not by angle. A noise model
  is therefore accepted as in `estimate_with_noise`, with no noise-specific method
  (owner decision 4).

## D4. Trotter circuits

- `trotter(observable, time, steps, order)` in `qcore-algo` returns a circuit for the
  product formula of the table above. `order` is `First` (Lie) or `Second` (Suzuki),
  terms are taken in the observable's order, and `steps ≥ 1`.
- `time` is an `Angle`, so a parametric time works. Each rotation angle is
  `time.scaled(2·c_k/steps)`, halved for the outer terms at second order, so
  gradients with respect to `t` come for free.
- `e^{-iθP}` on the qubits where `P` is not `I`:
  - a basis change per qubit (`X`: `h`; `Y`: `sdg`, `h`; `Z`: nothing);
  - a CX chain into the highest of those qubits, then `Rz(2θ)` on it;
  - the chain and the basis change undone.

  This is exact, so the state matches Qiskit's within rounding even though Qiskit's
  gates differ.
- **Identity terms.** The IR has no global phase. `trotter` leaves identity terms
  out, so its state equals Qiskit's times `e^{+i c_I t}`, and the fixture tests apply
  that phase. A controlled evolution needs the identity terms (D5):
  `append_trotter(c, …, control: Option<Qubit>)` applies them as
  `Phase(−c_I·t)` on the control (owner decision 3).

## D5. Phase estimation and controlled circuits

- `controlled(circuit)` in `qcore-algo` returns the circuit with one extra
  control qubit: qubit 0, as in Qiskit's `QuantumCircuit.control()`, with circuit
  qubit `q` moved to `q + 1`. `append_controlled(c, unitary, control, targets)` places
  it in a larger circuit. Every op becomes its exactly controlled form:
  - `X` → `Cx`; `Y` → `sdg`, `Cx`, `s` on the target; `Z` → `Cz`;
  - `S`, `Sdg`, `T`, `Tdg`, `Phase(λ)` → `Mcp([c, t], ±π/2, ±π/4, λ)`;
  - `Rz(θ)` → `Rz(θ/2)`, `Cx`, `Rz(−θ/2)`, `Cx`;
  - `Rx`, `Ry` → the `Rz` pattern inside a basis change;
  - `H` → controlled `Ry(π/2)` after `Cz`, since `H = Ry(π/2)·Z` exactly;
  - `Cx` → `h`, `Mcp([c, a, b], π)`, `h`; `Cz` → `Mcp` on three qubits; `Mcp` gains
    the control;
  - `Swap` → Fredkin through `Cx` and the controlled `Cx`;
  - `I`, `Barrier` and `Delay` are copied unchanged;
  - measurements, resets and control flow are refused with a new
    `AlgoError::NotControllable`.

  Parametric angles stay parametric (`Angle::scaled`).
- `phase_estimation(num_evaluation, unitary)` builds Qiskit's layout: evaluation
  qubits `0..m`, the target register after them, Hadamards, then controlled-`U^{2^j}`
  on evaluation qubit `j` (the controlled circuit repeated `2^j` times). Qiskit's
  inverse QFT plus its reversal of the evaluation qubits equals the gates of
  `append_inverse_qft` without its swaps, applied to the evaluation qubits in reverse
  order (`append_inverse_qft` without swaps on the original order is `QFT†·R`, not
  `R·QFT†`, for the reversal `R`). The circuit has `m` clbits for measuring the
  evaluation qubits (clbit `j` for qubit `j`); like the other `qcore-algo` circuits, it
  holds no measurement.
- With Qiskit's layout (owner decision 2), counts have the same keys as Qiskit's: the
  estimate is `k / 2^m`, where `k` reads the evaluation bits with qubit 0 as the most
  significant. `phase_from_bits(bits, m)` decodes it.
- `phase_estimation_powers(num_evaluation, powers)` takes the circuits for
  `U^{2^j}` from the caller, for example Trotter evolution over `2^j·t`, instead of
  repeating `U`.

## D6. Fixture reference

`fixtures/aer/m13_variational.json`, from `tools/gen_aer_fixtures.py`:

- **Gradients.** Several parametric circuits: a shared parameter, coefficients other
  than 1, `Phase` and `Mcp` angles, and multi-term observables. For each, the
  generator binds values and computes exact `⟨O⟩` with Aer's `statevector` method
  at every shifted point, then forms the gradient with D3's rule. The rule is exact,
  so this gradient is exact, and it is independent of Q-Core's code. As a guard, the
  generator also checks it against a central finite difference (step `1e-5`, within
  `1e-6`). Tests: the adjoint gradient within `1e-10`; parameter-shift on shots
  within 5σ of the fixture, per component.
- **Trotter.** `PauliEvolutionGate` with `LieTrotter` / `SuzukiTrotter(order=2)`,
  steps 1 and 3, a fixed and a bound parametric time. The generator runs each on Aer
  after a non-trivial preparation layer and stores the state. Tests: Q-Core's state
  times `e^{-i c_I t}` within `1e-10`.
- **QPE.** `phase_estimation` with unitaries Q-Core can express: a `P` gate with an
  exact and an inexact phase, a 2-qubit `Rz`/`Cx` circuit, and one Trotter step. The
  target starts in an eigenstate and in a superposition. Stored per case: Aer's exact
  evaluation-register probabilities and 4096-shot counts. Tests: Q-Core's
  probabilities within `1e-10`, and its counts within 5σ.

## D7. Python and the VQE example

- **Python functions:**
  - `qcore.gradient(circuit, terms, values)` returns `(value, gradient)` (D2);
  - `qcore.parameter_shift(circuit, terms, values, shots, seed=0, noise=None, …)`
    returns `(gradient, std_errors)`, with the estimator's other options;
  - `qcore.trotter(terms, num_qubits, time, steps=1, order=1)`, where `time` is a
    float or a `Param`;
  - `qcore.controlled(circuit)`, `qcore.phase_estimation(num_evaluation, unitary)`,
    `qcore.phase_estimation_powers(...)` and `qcore.phase_from_bits(...)`.

  Terms are as in `expectation`. The stub and docstrings come through the generator
  (#135).
- **VQE example.** `crates/qcore-rt/examples/vqe.rs` and
  `bindings/python/examples/vqe.py` run a real-amplitude ansatz (`Ry` layers and a CX
  chain) on a 2-qubit Hamiltonian with an analytic ground energy. A plain
  gradient-descent loop uses `gradient`; there is no optimizer library. A test runs
  the Rust example's loop and checks the energy within `1e-6` of the analytic value.

## D8. Counts per seed

- The milestone adds functions and one kernel (`O ψ`) and changes no existing
  kernel, sampler or RNG use.
- Counts per seed of every existing circuit stay unchanged on every backend, and the
  existing seed tests check it.

## Tests (implementation)

- **Analytic tests.**
  - Single-qubit cases with closed forms: `d⟨Z⟩/dθ = −sin θ` after `Ry(θ)` (`1e-12`).
  - A parameter used twice, and a `coeff` of `−0.5`.
  - `Phase` and `Mcp` gradients.
  - A gradient with respect to the Trotter time.
  - The adjoint and parameter-shift gradients agree within 5σ.
- **Trotter tests.** One commuting-term step against the exact exponential
  (`1e-12`); the error falls as `1/steps` at first order and `1/steps²` at second.
- **QPE tests.** An exactly representable phase gives a single outcome, and
  `phase_from_bits` round-trips. Each `controlled` gate is compared with its 2×2 or
  4×4 controlled matrix (`1e-12`).
- **Aer tests.** The fixture tests of D6.
- **Python tests.** They mirror the Rust tests.
- **Mutation checks.**
  - An adjoint pass that skips `coeff`, or that drops one occurrence of a shared
    parameter, must fail.
  - A Suzuki step without the reversed half must fail.
  - A controlled `H` built from a decomposition equal to `H` only up to a global
    phase must fail.

## Out of scope

- An optimizer library (SPSA, Adam, BFGS).
- Natural gradients and Hessians.
- Gradients through measurements or control flow, and on MPS or stabilizer
  backends.
- Gradient methods specific to noise.
- Higher Suzuki orders.
- A global phase in the IR (owner decision 3).
- Chemistry Hamiltonians or integrations.
- Iterative or Bayesian phase estimation.

## Delivery

The PRs follow M11 and M12, ordered by what each PR's tests read (`AGENTS.md`):

1. The design (this record).
2. The Aer fixture.
3. Gradients: the `O ψ` kernel, adjoint and parameter-shift in `qcore-sim` /
   `qcore-rt`, and their fixture tests.
4. `trotter`, `controlled`, the phase estimation functions and their fixture tests in
   `qcore-algo`.
5. Python and the VQE example.
6. The close-out, then v0.10.0.

## Owner decisions (2026-12-12)

1. **Gradient API.** `qcore_rt::gradient(circuit, observable, values) ->
   Result<Gradient, SimError>` with `Gradient { value, gradient: Vec<f64> }`, and
   `qcore_rt::parameter_shift(backend, circuit, observable, values, shots, seed,
   options) -> Result<ShiftGradient, EstimateError>` with `ShiftGradient { gradient,
   std_errors }`; the kernels live in `qcore-sim` (`StateVector`). (Alternative not
   taken: methods on `StateVector` only, with no `qcore-rt` wrapper.)
2. **QPE bit order.** Qiskit's layout: evaluation qubit 0 ends as the most
   significant bit, so a Q-Core and a Qiskit QPE give the same count keys, and a QASM
   export of either runs the same way. (Alternative not taken: the natural
   little-endian integer, which needs the swaps that Qiskit's reversal removes and
   gives count keys different from Qiskit's.)
3. **Identity terms and global phase.** No IR change: `trotter` drops identity terms
   (documented), and `append_trotter` with a control applies them as a `Phase` on the
   control. (Alternative not taken: a `Circuit::global_phase` field, which changes
   the IR, `to_qasm3` (`gphase`) and every backend's equality checks.)
4. **Parameter-shift with noise.** A noise model is accepted, since the same rule
   stays exact for angle-independent noise; this is not a noise-specific method.
   (Alternative not taken: noiseless only.)
