# Noise-model parity with Qiskit Aer (M9): design record

**Status:** approved by the owner (#84, PR #85, at 3f5cc90) as written, with the
answers to the open points recorded at the end and one added condition (open point
3: exceeding the Pauli size cap is an error), and implemented in #86 with this
design. Changes during implementation:

- The density-matrix backend samples terminal measurements once (M8) only when no
  qubit with an error on `measure` is measured twice; otherwise it runs shot by
  shot, since the second error acts after the first outcome is recorded.
- `Session::reset` on a noisy session runs through the noisy path (the same draws
  as before when the model has no error on `reset`).
- For the cases with errors on `measure`, the fixture's reference is Aer's density
  matrix before the measurements with the errors applied by Qiskit's own
  `QuantumError.compose` / `DensityMatrix.evolve` (Aer has no exact output that
  includes them). The generator checks every case against Aer's sampled counts
  (200 000 shots, 5σ), so Aer's own placement confirms that reference; the
  density-matrix backend is checked against it within 5σ, and within 1e-12 against
  an analytic value in a unit test, instead of 1e-10.

**Goal.** A `NoiseModel` built with the same calls as a Qiskit Aer `NoiseModel`
gives the same channel on every op, so Q-Core's density matrix matches Aer's
`density_matrix` method within 1e-10 and the trajectory backends match it within
5σ, without the fixture generator having to emulate Q-Core's own precedence rules
(`rules_noise_model` in `tools/gen_aer_fixtures.py` does that today).

**Reference.** `qiskit_aer.noise.NoiseModel` from qiskit-aer 0.17.2 (the pinned
fixture version). Every Aer behaviour below was checked on that version with a
probe script against `AerSimulator(method="density_matrix")` (or `statevector`
where noted), not only read from its source.

## Aer's semantics, as measured

| Aer call | What Aer does |
|---|---|
| `add_all_qubit_quantum_error(e, names)` twice for the same name | composes: the error added first acts first (amplitude damping then X on `x` gives \|1⟩, X then damping gives \|0⟩) |
| `add_quantum_error(e, names, qubits)` twice for the same name and qubits | composes, in the same order |
| a local (qubit-specific) error and an all-qubit error on the same name | the local error replaces the all-qubit one on those qubits; they are not composed |
| an error with no non-identity term (`ideal()`) | not added at all, so it neither replaces nor composes |
| an error on `measure` | acts on the state before the measurement (X on `measure`, measured twice into two clbits, records 1 then 0) |
| an error on `reset` | acts after the reset (X on `reset`, then measure, records 1) |
| `add_all_qubit_readout_error(r)` | one-qubit only; a second call replaces the first |
| `add_readout_error(r, [q])` | replaces the all-qubit readout error on `q`; a second call on `q` replaces the first |
| `add_readout_error(r, [q0, q1])` (correlated) | applies only to a measure instruction on exactly those qubits; Qiskit's `measure([0, 1], [0, 1])` emits one instruction per qubit, so a correlated error never applied in the probe, on any method |
| `MCPhaseGate` | named `mcphase` for any number of controls; `statevector` applies an n-qubit error on it; `density_matrix` and `matrix_product_state` reject the gate, but accept it as a `UnitaryGate` labelled `mcphase`, and noise attached to `mcphase` then applies |

Q-Core today: rules from `with_gate_error` never compose (the most specific,
last added rule wins, #66); the all-gate slots (`with_one_qubit_error`,
`with_one_qubit_kraus`, `with_two_qubit_error`) are replaced by any matching rule;
an ideal rule still replaces; `measure` and `reset` take no error; readout errors
are the same on every qubit; multi-controlled phases on three or more qubits take
no error; Pauli channels have one or two qubits.

## Decisions

### D1. Errors on the same gate compose, in the order they were added

The error after an op is resolved as in Aer:

1. **Local chain:** every rule that names the op's qubits (in order) and matches
   its name (or names no gate), in the order the rules were added. If there is at
   least one, this chain is the error.
2. **Default chain** otherwise: the matching all-gate slot first, then every
   matching rule without qubits, in the order they were added.
3. No error when both chains are empty.

A local chain replaces the default chain; the two are never composed, as in Aer.
Q-Core's rule without gate names keeps its meaning ("every gate with as many
qubits as the error") and behaves as Aer's call naming all of those gates.

**No compose/replace switch.** Aer has none, and replacing is what building a new
model does. The Rust slot setters keep their documented "replaces the slot"
meaning, because a slot is Q-Core's own construct: setting a slot replaces the
earlier slot, and the slot always sits first in the default chain (open point 1).

**How a chain is applied.** Adjacent Pauli channels in a chain fold into one Pauli
channel when the model is built: probabilities multiply, the Pauli strings
multiply with the phase dropped. A Pauli-only model therefore keeps one draw per
noisy gate, the pre-sampling path and the stabilizer backend. A chain that holds
a Kraus channel is applied component by component, each sampled as today (a Pauli
component one draw when the gate is reached, a Kraus component one draw from the
state). Folding Kraus channels into one would multiply operator counts and give
nothing the sequential sample does not; both have the same distribution.

The model resolves each `(gate name, qubits)` key once, when it is built, into a
table, so an op's error is one lookup per shot as now.

| Backend | Behaviour |
|---|---|
| State vector | trajectories; a chain runs its components in order inside `run_trajectory`; Pauli-only chains are one pre-sampled channel |
| MPS | the same through `NoiseModel::after`, which returns the chain instead of one error |
| Stabilizer | unchanged rule: a chain with any Kraus component is `UnsupportedNoise`; Pauli chains are folded, so they run |
| Density matrix | `kraus_for` returns the chain's superoperators multiplied into one (`S = S_k ⋯ S_1`, 4×4 or 16×16), applied in the one pass the backend already makes, so its cost does not grow with the chain |

**Reproducibility (explicit decision needed, AGENTS.md invariant).** Counts per
seed change only for models in which some op matches more than one error at the
same level, which today silently drops all but one:

- a slot and a rule without qubits on the same gate (the slot now composes with
  the rule instead of being replaced);
- two rules without qubits, or two rules with the same qubits, on the same gate;
- Python models that call an `add_*` method twice without `gates`/`qubits` (D1a).

Every other model keeps its counts per seed: slot-only models, readout-only
models, and models whose rules never overlap (one error per op, same draw order).
`tests/noise_rules.rs::pauli_only_counts_per_seed_match_the_previous_release`
keeps passing unchanged; `rules_pick_by_qubits_then_gate_then_slot_and_the_last_one_wins`
is rewritten for the new rule. Decision 4 allows a version to change counts; the
CHANGELOG names the affected models.

#### D1a. Python `add_*` without `gates`/`qubits` adds a rule

Today `add_depolarizing(p)` without `gates`/`qubits` sets the all-gate slot, so a
second such call replaces the first, and `add_amplitude_damping(g)` replaces an
earlier `add_depolarizing(p)` (the Kraus slot clears the Pauli slot). Code ported
from Aer, which composes, gets a different model. Every Python `add_*` call
therefore appends a rule (no gates = every gate of the error's size, no qubits =
any qubits), so calls compose in call order, as Aer's. A single call per kind
gives the same model as today, so its counts per seed do not change.

### D2. Errors on `measure` and `reset`

Rules may name `measure` (the error acts on the qubit before it is measured) and
`reset` (after it is reset), with one-qubit errors only, as Aer does. Rules
without gate names do **not** cover them, and neither do the slots: in Aer a
measurement error exists only when a call names `measure`, so existing models
keep their counts per seed. Device models built by Aer's `from_backend` put thermal
relaxation on `measure`; this is what lets such a model be rebuilt in Q-Core.

| Backend | Behaviour |
|---|---|
| State vector, MPS | an error on `measure` is a gate error: the circuit runs shot by shot (the terminal-sampling path needs no gate errors, as now); Kraus sampled from the state before the projection |
| Stabilizer | Pauli errors on `measure`/`reset` run on the per-shot path (the measurement plan of #72 already requires no gate errors); Kraus errors are `UnsupportedNoise` |
| Density matrix | the channel is applied to ρ before the measurement or after the reset channel; terminal measurements are still sampled once from `diag ρ`, because the channel comes before the sampling |
| `Session` | `measure(q)` applies the `measure` error before projecting; `reset(q)` applies the `reset` error after it |

Draws: one per noisy measure/reset in op order, like a gate; nothing changes for
models that do not name them.

### D3. Per-qubit readout errors; correlated readout stays out

- `NoiseModel::with_readout_error_on(qubit, error)` (Rust) and
  `add_readout(p1_given_0, p0_given_1, qubits=[q])` (Python) set the readout error
  of one qubit. It replaces the all-qubit error on that qubit, and a second call on
  the same qubit replaces the first, as Aer. `with_readout_error` stays the
  all-qubit error (a second call replaces it, as Aer).
- The readout error of a clbit is that of the qubit whose measurement last wrote
  it. The draws stay as they are: one per measured clbit, in clbit order, after
  the run. Models with only the all-qubit readout error keep their counts per
  seed, and readout-only circuits with terminal measurements are still simulated
  once and sampled.
- **Correlated (multi-qubit) readout errors: keep out.** Q-Core measures one qubit
  per op, as Qiskit emits, and in Aer 0.17.2 such an error never applied to those
  measurements, so there is nothing to match. `qubits` with more than one entry is
  an error naming this.

All backends share `misread`, which gains the qubit per clbit; the density matrix
and sessions use the same lookup. A readout error with both probabilities 0 is
ideal and ignored when given per qubit (D5).

### D4. Multi-controlled phases on three or more qubits; Pauli channels of any size

- A multi-controlled phase on k ≥ 3 qubits is named `mcphase`, Qiskit's name. One-
  and two-qubit `Op::Mcp` keep `p` and `cp`. A rule naming `mcphase` matches an
  `mcp` on as many qubits as its error, in the rule's qubit order when it has one.
- `PauliChannel::new` and `PauliChannel::depolarizing` accept any number of
  qubits up to 8 (open point 3); today they stop at two. A label or `num_qubits`
  above 8 returns a `NoiseError` (`InvalidPauliLabel` / `WrongChannelSize`); the
  channel is never truncated or approximated.
- Kraus channels on three or more qubits stay out: they need a k-qubit kernel on
  every backend and Aer's device models do not produce them. Such a rule is
  `NoiseError::WrongChannelSize`.
- The all-gate slots stay one- and two-qubit, and a rule without gate names
  matches an `mcp` only when its error has as many qubits; existing models give
  `mcp` on three or more qubits no error as before, so their counts per seed do not
  change.

| Backend | Behaviour |
|---|---|
| State vector, MPS | the sampled Pauli string is inserted as X/Y/Z gates, as for two-qubit channels |
| Stabilizer | Pauli errors are Clifford; the gate itself still has to be Clifford (`mcp` on 3+ qubits only with λ ≡ 0) |
| Density matrix | a new `KrausOps` variant for Pauli channels on k ≥ 3 qubits, applied as `ρ → Σ p_P · P ρ P` without a 4^k × 4^k superoperator: one pass per X-pattern of the terms (≤ 2^k passes) that moves entries between `(r, c)` and `(r ⊕ x, c ⊕ x)`, with the Z/Y parts as a sign table over the block's 2k bits |

The density-matrix cost is measured during implementation (prototype first, as
M8 did); a depolarizing error on a 3-qubit `mcphase` is 8 passes over ρ.

### D5. Ideal errors are ignored when added as rules

Aer does not add an error with no non-identity term, so an ideal local error does
not hide the all-qubit one. Q-Core's `with_gate_error` and per-qubit readout
errors do the same: a Pauli channel whose probabilities are all 0, a Kraus channel
with one operator equal to a phase times the identity (within 1e-12), and a
readout error with both probabilities 0 are dropped. The slots keep an ideal
channel: in a slot it changes no distribution, and dropping it would change the
draws (and counts per seed) of a model built with p = 0, for example in a sweep.

Counts per seed change only for models that hold an ideal rule.

### D6. Other differences: keep

| Difference | Decision | Reason |
|---|---|---|
| Aer gate names Q-Core has no op for (`u`, `sx`, `ccx`, ...) | keep | Q-Core's IR has no such op; circuits arrive in Q-Core's basis and their errors attach to those names (the M5/M8 fixtures do this) |
| `delay` and idle noise | done (#98) | `Op::Delay`; errors named `delay`; thermal relaxation over each delay's duration as Aer's `RelaxationNoisePass` (see "After M9: `delay` and idle noise") |
| `reset_error`, `mixed_unitary_error`, `coherent_unitary_error` | keep | each is a one- or two-qubit Kraus channel, so `add_kraus` expresses it exactly |
| Kraus channels on 3+ qubits | keep (D4) | no k-qubit kernel; not produced by device models |
| `NoiseModel.from_backend`, or reading an Aer `NoiseModel` in Python | keep (later candidate) | needs Qiskit at run time; with D1–D5 a converter becomes a direct mapping, so it is a small follow-up |
| `add_basis_gates`, `basis_gates` | keep | Q-Core's gate set is fixed |
| Aer's warnings when an error composes or overrides | keep | Q-Core logs nothing; the rule is documented instead |

## Python API after M9

```python
m = qcore.NoiseModel()
m.add_depolarizing(0.01)                              # every 1-qubit gate (a rule, D1a)
m.add_thermal_relaxation(50, 40, 2)                   # composes after it on every 1-qubit gate
m.add_amplitude_damping(0.05, gates=["x"], qubits=[0])  # replaces both on x(0)
m.add_thermal_relaxation(50, 40, 300, gates=["measure"])  # before every measurement (D2)
m.add_pauli([("XXX", 0.01)], gates=["mcphase"])       # 3-qubit mcp (D4)
m.add_readout(0.02, 0.04)                             # all qubits
m.add_readout(0.10, 0.10, qubits=[3])                 # qubit 3 only (D3)
```

The stub (`__init__.pyi`) and docstrings change with it; `noise=` arguments are
unchanged.

## Testing plan

- **Generator.** `rules_noise_model` stops emulating Q-Core's precedence and
  replays the spec's calls on Aer in the same order: a slot becomes
  `add_all_qubit_quantum_error(e, every gate name of its size)` added first, a rule
  without qubits `add_all_qubit_quantum_error`, a rule with qubits
  `add_quantum_error`, a per-qubit readout `add_readout_error`. If the two
  implementations then agree, the rule is Aer's by construction.
- **Regenerated:** `fixtures/aer/noise_rules.json` and the noise-rule cases of
  `fixtures/aer/m8_density_matrix.json` (case `per_qubit_and_per_gate_pauli`
  composes a slot with a rule, so its probabilities change; the others have no
  overlapping errors and should come out equal, which the regeneration checks).
- **New `fixtures/aer/m9_noise_parity.json`**, Aer `density_matrix`, each case
  checked at 1e-10 on the density-matrix backend and at 5σ on the state vector and
  MPS (and the stabilizer where Clifford and Pauli-only):
  - non-commuting composition in both orders (amplitude damping and X on `x`;
    thermal relaxation and depolarizing), slot + rule, two local rules, a local
    chain replacing a default chain;
  - thermal relaxation and a Pauli error on `measure`, with a mid-circuit
    measurement read twice, and an error on `reset`;
  - per-qubit readout over an all-qubit default, and a second per-qubit call
    replacing the first;
  - a 3-qubit Pauli error and a 3-qubit depolarizing error on `mcphase`, written in
    the Aer circuit as a `UnitaryGate` labelled `mcphase` (Aer's density matrix
    rejects `MCPhaseGate` itself; the probe confirmed the label route);
  - an ideal local rule that leaves the default in place.
- **Seeds.** `pauli_only_counts_per_seed_match_the_previous_release` unchanged; a
  new pinned-counts test for a model with slots, non-overlapping rules and an
  all-qubit readout error shows those counts did not change; Python tests for
  D1a and D3.
- **Aer probes become fixtures.** The probe scripts behind the "Aer's semantics,
  as measured" table ran against qiskit-aer 0.17.2 outside the repository. The
  implementation turns each probed behaviour (composition order, local replacing
  default, ideal errors not added, `measure`/`reset` error placement, per-qubit
  readout override, correlated readout not applied, `mcphase` through a labelled
  `UnitaryGate`) into a case in `tools/gen_aer_fixtures.py`, so the table is
  reproducible from the pinned environment.
- **Size cap.** A Pauli label of 9 qubits and `depolarizing(9, p)` return a
  `NoiseError`, in Rust and Python.
- **Mutation checks.** Swapping the order of a chain, composing a local with a
  default chain, and applying a `measure` error after the measurement each fail a
  test before the tests are trusted.

## Later candidates (not M9, not designed here)

- Branch sharing for circuits with mid-circuit measurement (all backends).
- A faster 16×16 density-matrix error kernel (AVX2, product channels as two 4×4
  passes).
- Converting an Aer `NoiseModel` in Python (D6). (`delay` and idle noise: done in
  #98, see below.)

## Open points: the owner's answers

The owner approved D1–D6 as written and each proposal below (relayed on PR #85).

1. **Slot position in the default chain.** The Rust slot acts first, then rules
   without qubits in added order. Approved.
2. **Python `add_*` without `gates`/`qubits` (D1a).** Always a rule, so repeated
   calls compose as in Aer. Approved.
3. **Cap on Pauli channel size.** 8 qubits. Approved on condition that exceeding it
   returns a `NoiseError`, never a silent truncation (D4).
4. **Ideal rules (D5).** Dropped only when added as rules; slots keep them.
   Approved.
5. **Reproducibility.** Counts per seed may change only for the models listed
   under D1, D1a and D5, recorded in the CHANGELOG, with the new pinned-counts test
   showing that the other models keep theirs. Approved.

Added by the owner: the Aer probe scripts become reproducible generator cases in
`tools/gen_aer_fixtures.py` during implementation (testing plan).

## After M9: `delay` and idle noise (#98)

Approved by the owner in the session that designed it (recorded on #98). Probed on
qiskit 2.6.2 / qiskit-aer 0.17.2 with `AerSimulator(method="density_matrix")`:

| Aer behaviour | Q-Core |
|---|---|
| a noiseless `delay` is the identity | `Op::Delay` is skipped by every backend before fusion and kernels, so a circuit runs bitwise, and samples per seed, as without its delays (also under models with no error on `delay`) |
| `add_quantum_error(e, "delay", ...)` applies a fixed channel after the delay, whatever its duration (0 included) | `delay` is a rule name (one-qubit errors), resolved by the D1 chains; slots and rules without names never cover it, so existing models see no change on circuits with delays |
| Aer adds no idle error by itself: a model with gate errors only leaves a long delay noiseless | the same; automatic idle insertion would need gate durations and scheduling (Qiskit's `ALAPScheduleAnalysis` + `PadDelay`), out of scope |
| `RelaxationNoisePass(t1s, t2s, dt, op_types=[Delay], excited_state_populations)`, installed by `NoiseModel.from_backend(thermal_relaxation=True)`, appends `thermal_relaxation_error(T1_q, T2_q, duration_s, p1_q)` after each delay; a `dt` duration without `dt` is an error | `NoiseModel::with_delay_relaxation(t1, t2, p1, qubits)` (seconds; the last call covering a qubit wins) and `with_dt(seconds)`; the channel acts after the delay's named errors; a `dt` delay without `dt` is `SimError::MissingDt`, at run time on every backend; a duration of 0 adds no channel (the identity, no draw) |
| a named error and the pass on the same delay: the named error first | the same order |
| `Delay` is one qubit; unit `dt` by default and integer there; `qasm3.dumps` writes `delay[100.0ns] q[0];`, `delay[20dt] q[1];`, and `ps` as `ns` | `Duration { value, unit }` with units `dt`, `ns`, `us`, `ms`, `s` (QASM 3's; no `ps`); `push` rejects negative, non-finite and non-integer `dt` values; the parser takes duration literals only |

Relaxation is a Kraus channel, so a model with delay relaxation runs shot by shot on
the trajectory backends and the stabilizer rejects it, for every circuit (the model
decides the path, not the circuit). `fixtures/aer/delay_noise.json` applies the pass
to the circuit for the exact reference and checks each case against Aer's sampled
counts with the pass installed on the model, as `from_backend` does; the
density-matrix backend matches within 1e-10, the trajectory backends (and the
stabilizer for the Pauli-only case) within 5σ.
