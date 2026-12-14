# Classical state shared across `Session` calls (M16): design record

**Status:** approved by the owner (#227, PR #228) with the proposed answer to each
open point (recorded at the end). The Rust engine entries and the `Session` API (#229),
Python, the guide and the example (#233) and the close-out (#237) are in; v0.13.0 is
the release (Delivery). Builds on M4 (`Session`), M11 (`docs/dynamic-circuits.md`),
M12 (`docs/control-flow.md`) and M15
(`docs/classical-variables.md`): the register rules, the readout rule, the `Frames`
cursor and the variable semantics carry over.

**Goal.** A `Session` can own a classical register and M15 variables that persist
across `apply` / `apply_on` calls, so a game-style loop can measure in one call and
branch on that outcome, or on a counter it keeps, in a later call, on every session
engine, with and without noise, and from Python (M16 row in `docs/DESIGN.md`, #225).

**Reference.** There is no Qiskit or Aer counterpart: Aer has no interactive session,
and a circuit run there starts its register at zero. The reference is Q-Core itself,
the whole circuit applied in one call (D5), plus analytic outcome distributions.

## What happens today

- `Session::apply` runs a circuit with measure, reset, a condition or a `Store` at
  once, after the queued gates, with a register of `circuit.num_clbits()` bits that
  starts at zero and variables that start at their declared initial values; it
  returns the register and drops it, and drops the variables (M15 owner decision 6).
- A purely unitary circuit is queued and runs, fused with the queue, at the next call
  that needs the state.
- `Session::measure` and `Session::reset` work on qubits only and touch no register.
- Every engine's `run_circuit` / `run_circuit_with_noise` (`qcore-sim`) builds its own
  zero register and its own `Frames` cursor (or the stabilizer program's cursor) from
  the circuit's declarations.

## D1. Declaring the shared state

```rust
impl Session {
    /// Gives the session a register of `num_clbits` bits (all false) and the
    /// variables `vars` at their initial values; replaces any shared state it had.
    pub fn share_classical(&mut self, num_clbits: usize, vars: &[VarDecl]) -> Result<(), SimError>;
    /// The same, taking the clbit count and declarations of `template`.
    pub fn share_classical_of(&mut self, template: &Circuit) -> Result<(), SimError>;
    /// An empty circuit of the session's width with the shared clbits and variable
    /// declarations (same ids), for building the next call.
    pub fn circuit(&self) -> Circuit;
    pub fn register(&self) -> &[bool];
    pub fn set_register(&mut self, bits: &[bool]) -> Result<(), SimError>;
    pub fn value(&self, var: Var) -> Result<u64, SimError>;
    pub fn set_value(&mut self, var: Var, value: u64) -> Result<(), SimError>;
}
```

- A session has no shared state until `share_classical` is called; until then every
  call behaves exactly as today (open point 1). The names are the record's proposal;
  the implementation slice may adjust them, not the semantics.
- The declarations follow `Circuit::declare_var`'s rules (distinct names, each `init`
  fits its type); `set_register` needs exactly `num_clbits` bits, `set_value` a value
  that fits the variable's type (`SimError::ClassicalStateMismatch` and
  `SimError::ValueOutOfRange`, new variants; like earlier milestones' variants they
  make exhaustive `SimError` matches need new arms).
- `Session` stays `Clone`; a clone carries its own copy of the shared state.

## D2. Which circuits use it

With shared state, a call's circuit reads and writes the session's register and
variables when its classical declarations match (open point 2):

- `circuit.num_clbits()` is at most the session's register size, and the circuit's
  clbit `i` is the session's clbit `i`;
- the circuit's variable declarations are a prefix of the session's (same id, name,
  type and initial value), as `if_else`, `while_loop` and `switch` already require of a
  body's declarations in Python (`docs/classical-variables.md`, D4).

A circuit with no clbits and no variables always matches. Any other circuit fails with
`SimError::ClassicalStateMismatch` before anything is applied. `apply_on` maps qubits
only, as today; clbits and variables are never remapped.

## D3. Semantics of a call

- **Start.** The call's register is the session's first `circuit.num_clbits()` bits;
  its variables hold the session's current values (the declared initial values are
  used only by `share_classical`).
- **During the call** nothing changes from M11–M15: conditions, `while` checks and
  `switch` values read the register and variables when reached, measurements and
  `Store` write them, the iteration limit applies per `While` entry.
- **Readout errors** follow the call's own circuit, as today (open point 4): in a
  circuit with conditions, each measurement's readout error is drawn right after its
  outcome and the register holds the misread bit; otherwise readout errors are drawn
  at the end, one per measured clbit in clbit order, and flip the bits written back.
  A clbit the call did not measure keeps its carried value and takes no readout error.
- **End.** The call's register and variable values are written back to the session;
  clbits beyond the circuit's and variables beyond its prefix are untouched.
- **Return value.** As today, the call's `circuit.num_clbits()` bits, now read after
  the call from the shared register (open point 3).
- **Failure.** On an error the shared state is left as it was before the call. The
  quantum state follows the rules that hold today (the MPS snapshot under
  `fail_on_truncation`; checks before any op for the others); the implementation slice
  checks what a mid-run `LoopLimit` or `DivisionByZero` leaves behind on each engine
  and documents it, without changing it in M16.
- **Queued gates.** A purely unitary circuit with no clbits and no variables is queued
  as today; it cannot read or write the classical state, so queuing it is unobservable.
- **`measure`, `reset`.** Unchanged: they return or discard their outcome and touch no
  register (open point 5).
- **`run` / `run_on`**, the estimator and every other entry point are unchanged.

## D4. Execution

- Each engine gains a crate-visible run entry that takes the register and the variable
  values by `&mut` instead of creating them: the state-vector, density-matrix and MPS
  cursors pass the carried values to `Frames` (a `Frames::with_values` beside
  `Frames::new`), the stabilizer program's cursor takes them the same way, and the
  noise paths (`NoiseModel::run`, `run_trajectory`, `sample_errors`) take the register
  they are given. The existing `run_circuit` / `run_circuit_with_noise` become that
  entry with a zero register and the declared initial values, so their code path, draws
  and kernels are unchanged.
- No kernel, sampler, RNG use, fusion rule, blocking or remapping changes. A call with
  shared state applies exactly the kernels and draws the same call would apply on a
  session without shared state whose register and variables started at the carried
  values: the classical state only changes which bodies run and what conditions read.
- The session keeps the shared state beside `pending` and `rng`; it is copied into the
  call and written back only when the call returns `Ok`.

## D5. What can be promised per seed

The M16 row (#225) asked that a circuit split across calls give the same outcomes bit
for bit per seed as the whole circuit in one call, noiseless and noisy. Reading the
engines shows that cannot hold in general, so the acceptance is corrected (open
point 6):

- **Noise.** On the state-vector and stabilizer engines, Pauli-only gate errors of a
  circuit without loops are pre-sampled per call, in op order, before the call's first
  measurement (`NoiseModel::run`, `StabilizerState::run_circuit_with_noise`); a whole
  circuit samples all of them before its first measurement. On the state-vector, MPS
  and stabilizer engines, readout errors are drawn at the end of a call without conditions but right after each
  measurement in one with conditions. A
  split run therefore takes the same draws in a different order, and its outcomes per
  seed differ from the whole circuit's, though their distribution is the same.
- **Measurement draws.** Every engine's `run_circuit` draws once per measurement, in
  op order (no terminal sampling in a session), so a measurement that is terminal in
  one call and mid-circuit in the whole circuit takes the same draw.
- **Fusion.** A whole circuit can keep single-qubit and two-qubit blocks pending across
  a measurement on other qubits; a call ends by flushing them. With fusion on, the same
  gates are multiplied in a different grouping, so amplitudes may differ in the last
  bits, and a draw that falls on a rounding boundary may differ.
- **What does hold.** Noiseless with fusion off, the split run applies the same kernels
  in the same order and takes the same draws in the same order as the whole circuit:
  outcomes, register, variables and the final state are bitwise equal on every engine.
  With fusion on, the final state agrees within 1e-12 and the outcomes per seed agree
  on the test set. Under noise, the outcome distribution of the split run matches the
  whole circuit's within 5σ on the trajectory engines; on the density-matrix engine
  with gate noise and no readout error (channels take no draw), fusion off, it stays
  bitwise equal.
- **Independence.** A run with shared state stays bitwise independent of the thread
  count, blocking and remapping, and equal to its straight-line path, as every
  control-flow run is (M11 D3); `tests/kernel_equivalence.rs` gains shared-state cases.

## D6. Counts per seed

- A session without shared state runs the code it ran before: counts and outcomes per
  seed of every existing circuit and session are unchanged on every engine, and the
  existing seed tests check it.
- No existing enum loses a variant; `SimError` gains two (D1).

## D7. Python

- `Session.share(template)` takes a `Circuit` whose clbits and `Circuit.vars` become
  the shared state (`share_classical_of`); `Session.share(clbits=n)` without variables.
- `Session.circuit()` returns an empty circuit of the session's width with the shared
  clbits and variables (same `Var` ids), so `c = s.circuit(); c.measure(0, 0);
  c.store(score, score + 1); s.apply(c)` builds the next call.
- `Session.register` (a list of bools), `Session.set_register(bits)`,
  `Session.value(var)` and `Session.set_value(var, v)`; errors are `ValueError` as
  for other session misuse.
- Stub and docstrings through the generator (#135); a guide page section and an
  example (a small game loop that keeps a score and branches on the last outcome),
  synced with `tools/sync_guide.py`.

## Tests (implementation)

- **Split equals whole.** For a set of circuits (teleportation, repeat-until-success as
  `while`, a syndrome decoder that stores its decision, a counter-driven loop), every
  split at an op boundary of the top level, on every engine, noiseless with fusion off:
  outcomes, register, variables and state bitwise equal to the whole circuit in one call
  on a fresh shared session with the same seed. Fusion on: state within 1e-12,
  outcomes equal.
- **Noise.** The same circuits with Pauli and Kraus gate errors and readout errors:
  outcome frequencies of the split and whole runs over many seeds within 5σ; density
  matrix with gate noise only, fusion off: bitwise.
- **Matching.** Fewer clbits, a variable prefix, mismatched name, type, initial value
  or order, too many clbits: accepted or `ClassicalStateMismatch`, with nothing applied.
- **State access.** `set_register` / `set_value` round trips, out-of-range values,
  writes visible to the next call's conditions; a failed call leaves the shared state
  as it was; a clone diverges independently.
- **Unchanged paths.** Sessions without shared state draw as v0.12.0 on every engine
  (seed tests), and `run` is untouched.
- **Mutation checks.** Each must fail a test: the call's register starting at zero
  instead of the carried bits; variables restarting at their initial value; the
  register written back when the call failed; a clbit the call did not measure reset to
  false on write-back; readout errors applied to unmeasured carried clbits.

## Decisions the Rust slice (#229) made

Where this record left room, or where reading the code corrected it:

- **The engine entries are public.** D4 calls them crate-visible, but `Session` lives
  in `qcore-rt`, so `StateVector`, `DensityMatrix`, `MpsState` and `StabilizerState`
  each gain public `run_circuit_carrying(circuit, rng, clbits, values)` and
  `run_circuit_with_noise_carrying(circuit, noise, rng, clbits, values)`. They check
  the circuit's size first, then that `clbits` has one bit per clbit and `values` one
  value per declaration (`ClassicalStateMismatch`) fitting its type
  (`ValueOutOfRange`), before anything runs or draws; on a later error `clbits` may
  hold partial results and `values` is unchanged.
- **`sample_errors` is unchanged.** It pre-samples one error per noisy op without
  reading the register, so only `NoiseModel::run`, `run_trajectory` and the
  state-vector and density-matrix `run_ops` take the register and the values; the MPS
  and stabilizer noisy runs take them through their own `run_ops` / `run`. `Frames::new`
  remains for the cursor's unit tests; every run builds its cursor with
  `Frames::with_values`.
- **Errors.** `ValueOutOfRange { value, ty }` names the value and the type it does not
  fit; `ClassicalStateMismatch` has no fields. `share_classical` returns
  `ClassicalStateMismatch` for a duplicate name or an invalid type and
  `ValueOutOfRange` for an initial value that does not fit, and keeps the shared state
  it had on error. `value` / `set_value` of a variable the session does not declare
  return `ClassicalStateMismatch`. Without shared state, `register` is empty,
  `set_register(&[])` succeeds and `circuit` has no clbits.
- **A queued unitary call** with clbits returns the shared clbits as they are (it
  cannot write them).
- **Errors in the middle of a run** (checked on every engine by
  `mid_run_errors_keep_the_ops_already_run`, not changed). A `LoopLimit` or
  `DivisionByZero` is found only when the run reaches it. The state vector, density
  matrix and stabilizer then keep the ops already run and the generator the draws
  already taken; with fusion, a gate still waiting in the fuser is dropped. An MPS
  session does the same, unless `fail_on_truncation` is set, when `Session` restores
  its snapshot of the state and the generator. A state-vector session whose noise is
  sampled during the run (Kraus channels, or gate errors and a loop) holds back the
  ops since the last Kraus channel, with their sampled Pauli errors, and runs them
  before the next channel and before every read of the register, so an error, found
  at such a read, comes after them and the state keeps them, fusion on or off (found
  in the review of #231, documented in #233, fixed in #235: before the fix a
  read reached straight from the end of a nested block, such as the enclosing
  `while` check, ran without that flush, read measurements too late and dropped the
  held-back ops on an error; checked by `mid_run_errors_keep_the_trajectory_queue`).
  In every case the shared register and variables are unchanged. One finding was a defect from before M16, fixed after
  this slice in #231: with cache blocking or remapping in use (a state vector wider
  than `block_qubits`, a density matrix wider than half of it), kernels waiting in the
  state's blocked run were neither applied nor discarded on the error, so the next run
  applied them late (a state vector's reads and `measure` skipped them meanwhile) and
  what a failed call left depended on the block size. The run now applies them before
  it returns the error, so the state holds every op already run, bitwise as without
  blocking or remapping. `Session`'s documentation said "on error nothing is applied
  or queued", which was already untrue for these errors in v0.12.0; it now says this.

## Decisions the Python slice (#233) made

- **`share`** takes the template positionally or `clbits=` by keyword; both, or
  neither, raise `ValueError`. `register` is a property, like `num_qubits`; `value`
  returns an `int` for a `bool` variable too, as `Var.init` does.
- **A `Var` must be the session's.** `value` and `set_value` accept a `Var` only when
  the session's declaration with its id has the same name, type and initial value
  (the D2 rule for a call's variables), so a `Var` of an unrelated circuit raises
  `ValueError` instead of reading whichever variable shares its id.
- **Errors** are `ValueError` (D7). `set_register` with the wrong length names the
  expected count instead of `ClassicalStateMismatch`'s text, which speaks of a
  circuit; a negative value raises `OverflowError`, as `Circuit.var` does.

## Out of scope

- Floating-point, angle and signed `int` variables; unary minus.
- Measurement directly into a variable (`u = measure q;`); `Index` expressions and bit
  slicing.
- Variables scoped to a block; the `for` loop variable in expressions.
- Any change to `run` / `run_on`, the estimator, the OpenQASM 3 subset or
  `to_qasm3` (a session's history is not a program).
- `Session::measure` / `reset` writing into the register (open point 5).
- Draws of a split run matching the whole circuit's under noise (D5).

## Delivery

1. The design (this record).
2. Rust: the engine entries that take the classical state, the `Session` API, the
   shared-state cases of `tests/kernel_equivalence.rs`, and the tests above. No fixture:
   there is no Aer reference (Reference).
3. Python, the guide section and the example.
4. The close-out, then the release.

## Owner decisions (2026-12-14)

The owner took the proposed answer to each point; the first alternative not taken is
named. The references to "open point N" above are to these decisions.

1. **How a session gets shared state.** Opt in once per session with
   `share_classical` (D1); sessions that never call it behave as today. (Not taken: a
   separate `apply_shared` per call, which lets one session mix shared and private
   registers and makes a call's meaning depend on which method ran it; or sharing
   whenever a circuit has clbits, which changes every existing session.)
2. **Which circuits match.** Clbits up to the register size by index, variable
   declarations a prefix of the session's by id, name, type and initial value (D2),
   the rule Python bodies follow. (Not taken: matching variables by name only, which
   lets independent circuits share state but silently pairs a renamed or retyped
   variable; or exact equality, which forbids a short circuit that reads two bits of a
   ten-bit register.)
3. **What `apply` returns.** The call's own clbits, read after the call, so the return
   shape is unchanged. (Not taken: the whole shared register, which changes the length
   of the return value with the session's state.)
4. **Readout errors.** Each call keeps the rule its circuit would follow alone (D3).
   (Not taken: in shared mode, always draw a measurement's readout error right after its
   outcome, which makes a later call read the misread bit in every case but changes the
   draws of circuits without conditions relative to a session without shared state.)
5. **`measure` and `reset`.** Unchanged, touching no register; a measurement that must
   land in the register is a one-op circuit through `apply`. (Not taken: a
   `measure_into(qubit, clbit)`, a convenience that duplicates `apply` and needs its own
   readout rule.)
6. **Acceptance.** Replace the M16 row's "bit for bit per seed, noiseless and noisy" by
   D5: bitwise equal to the whole circuit noiseless with fusion off (and on the
   density matrix with gate noise only), state within 1e-12 and equal outcomes with
   fusion on, the same distribution within 5σ under noise on the trajectory engines.
   PR #228 updates the row accordingly. (Not taken: making a split run draw like the
   whole circuit, which would need the calls not yet made, and is impossible for an
   interactive session; or turning fusion off in shared mode, which costs every
   shared-state session its fusion to make the fusion-on case bitwise.)
