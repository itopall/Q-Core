# Classical feed-forward (M11): design record

**Status:** implemented in #151 (PR #154), #152 (PR #155) and #153. Approved by the owner (#145, PR #148) with the proposed answer to each
open point (recorded at the end). The two Aer and Qiskit behaviours it rests on
(D3, D6) were confirmed on the pinned versions (qiskit 2.6.2, qiskit-aer 0.17.2) by
the M11 fixture work (#149, PR #150, `fixtures/aer/m11_feed_forward.json`).

**Goal.** One `Circuit` can hold ops that run only when measured clbits hold a
given value, so teleportation corrections, syndrome correction and
repeat-until-success rounds run as one circuit on every backend, read from OpenQASM 3
and from Python, and match Qiskit Aer (M11 row in `docs/DESIGN.md`).

**Reference.** `QuantumCircuit.if_test` / `IfElseOp` in Qiskit 2.6 and
`AerSimulator` 0.17.2 (the pinned fixture versions).

## D1. IR: one block op

```rust
pub struct Condition {
    /// Bit i of `value` is compared with `clbits[i]` (little-endian, as Qiskit
    /// compares a register with an integer).
    pub clbits: Vec<Clbit>,
    pub value: u64,
}

pub enum Op {
    // existing variants unchanged
    IfElse {
        condition: Condition,
        then_ops: Vec<Op>,
        else_ops: Vec<Op>,
    },
}
```

- A block, not a condition on each op: it maps one to one onto Qiskit's `IfElseOp`
  and OpenQASM's `if … else`, so `to_qasm3` writes back what was parsed. A condition
  per op cannot express a body that measures into a clbit its own condition reads
  (later ops of the body would see the new value).
- `Condition::bit(c, bool)` and `Condition::register(clbits, value)` build the two
  forms; a single clbit is a register of length one.
- `Circuit::push` validates the condition (clbits non-empty, in range, distinct, at
  most 64; `value < 2^len`) and every body op with the same rules as a top-level op,
  recursively, nesting at most 16 levels deep. New `IrError` variants:
  `EmptyCondition`, `ConditionTooWide` (more than 64 clbits; added in #151),
  `DuplicateClbit`, `ConditionValueOutOfRange`, `NestingTooDeep`.
  Empty bodies are valid (an empty `else_ops` is a plain `if`).
- `Op::qubits()` of an `IfElse` is the sorted union of both bodies' qubits;
  `Op::is_non_unitary()` is true for it, so every path that requires a unitary
  circuit (`StateVector::from_circuit`, `DensityMatrix::from_circuit`, `expectation`)
  refuses it as it refuses a measurement. Parameters in bodies count towards
  `num_params`, and `bind` binds them.
- `Op` and `IrError` are not `#[non_exhaustive]`: the release notes must say that
  exhaustive matches need the new arms (as for v0.6.0).

## D2. Semantics

- A condition is evaluated against the register when the op is reached in program
  order. The register starts at zero; a clbit never written reads 0 (as in Aer).
- The chosen body runs in order; its measurements write the register and nested
  conditions see them. The other body does nothing: no kernels, no noise, no draws
  (except D4's up-front Pauli draws).
- `Session::apply(circuit)` evaluates conditions against that circuit's own
  register, which starts at zero on each `apply`, as today. There is no register
  shared across `apply` calls.

## D3. Readout errors are applied at the measurement in conditioned circuits

Today every readout error is drawn at the end of a shot: one draw per measured
clbit, in clbit order, flipping the final value. A condition reads the register
mid-shot, so in a circuit with an `IfElse` each measurement's readout error is drawn
right after its outcome, and the register (and so every later condition) holds the
misread value. Confirmed: Aer's conditions see the misread bit, not the true outcome
(`aer_probes` in the M11 fixture, asserted by the generator: with qubit 0 always
misread and `if (c[0]) x q[1];`, a true 0 read as 1 gives `11` in all 256 shots, a
true 1 read as 0 gives `00`).

Circuits without an `IfElse` keep the end-of-shot draws, so their counts per seed do
not change.

## D4. Execution

- **Cursor.** The state-vector, density-matrix and MPS cursors keep a stack of
  (ops, next index) frames instead of one index, and take the register in
  `advance`. At an `IfElse` they evaluate the condition and push the chosen body.
  The executed ops reach the fuser, the kernel queue, blocking and remapping exactly
  as the straight-line circuit of that path would: **a conditioned run is bitwise
  equal to running the ops its path executed as a plain circuit with the same draws**
  (without readout errors). This is the main equivalence test, and it carries the
  thread-count, blocking and remapping invariants over unchanged.
- **Outcome tree (#100).** A condition is fixed by the path's register, so the tree
  needs no new branch point: nodes stay at measurements and resets, and the walker
  evaluates conditions while advancing. With readout errors (D3) each measurement
  adds a second draw point, the flip, whose resolve writes only the register. Same
  bits per seed as the per-shot path, for every tree budget.
- **Gate errors.** Pauli-only models keep drawing every error up front, now for every
  op of both bodies in program order (a fixed number of draws); errors of the body
  not taken are dropped. Kraus errors are drawn when their op runs, so only on the
  executed body. Both match Aer's rule that an error on a conditioned gate applies
  only when the gate runs.
- **Stabilizer.** The step program gets conditional blocks; both bodies must be
  Clifford, checked before the first shot, so `NotClifford` does not depend on an
  outcome. The terminal symbolic measure-all path (#72) is used only without
  `IfElse`.
- **Terminal sampling.** `terminal_measurements` returns `None` for any circuit with
  an `IfElse`, on every backend.
- **`method="auto"`.** An `IfElse` counts as a mid-circuit measurement in the
  existing rule; no new threshold. Its counts still equal an explicit run with the
  reported method.

## D5. Exact reference on the density matrix

Q-Core's density-matrix backend samples mid-circuit measurements per shot, so the
1e-10 check needs an exact path:

`DensityMatrix::outcome_average(circuit, noise, options)` walks the outcome tree
depth first with both branches of every random point (measurement, readout flip),
weighting each by its probability and dropping branches of probability zero. It
returns the probability of every final register value and the averaged ρ (the sum
of the leaves' ρ weighted by their probabilities). Memory is one ρ per tree level
on the current path; time grows with the number of leaves, capped by a
`max_branches` limit (default 2^16) that returns `SimError::TooManyBranches`.
Python: `outcome_average(circuit, noise=None)` returns `(rho, {bitstring: p})`.

The fixture's reference for it is a deferred-measurement twin run exactly on Aer's
`density_matrix` method (record qubits for clbits, controlled ops for conditions,
conditioned errors and readout errors as Kraus channels on the record qubits),
checked in the generator against the dynamic circuit's Aer shot counts within 5σ.

## D6. OpenQASM 3

- `parse` accepts `if (cond) body [else body]`, where a body is one statement or a
  `{ … }` block of gates, `measure`, `reset`, `barrier`, `delay` and nested `if`
  (declarations inside a body are an error). Conditions: `c[i]`, `!c[i]`,
  `c[i] == 0|1|true|false`, `reg == integer` (bit `k` of the integer is `reg[k]`),
  parentheses, and `&&` of bit terms.
- `to_qasm3` writes as Qiskit does: one clbit as `c[i]` (value 1) or `!c[i]`
  (value 0), the whole register `c` in order as `c == k`, any other clbit set as an
  `&&` of bit terms; bodies always braced; `else` only when non-empty.
- Confirmed text of `qasm3.dumps` (M11 fixture): `if (c[1]) {` on one clbit,
  `if (syn == 1) {` on a register, `} else {` for `if_else`, bodies indented two
  spaces. The fixture's QASM cases are the parser's Qiskit-export tests.

## D7. Python

`Circuit.if_else(condition, then_body, else_body=None)`: `condition` is
`(clbit, bool)` or `([clbits], int)`; the bodies are `Circuit`s with the parent's
qubit and clbit counts, and their parameters share the parent's indices. Plus
`outcome_average` (D5). Stub and docstrings through the generator (#135).

## D8. Counts per seed

Unchanged for every circuit without an `IfElse`, on every backend (checked bitwise
against v0.7.0 outputs). Conditioned circuits draw as D3 and D4 define.

## Tests (implementation)

- Analytic: teleportation of random states (fidelity 1 within 1e-12 per shot),
  conditions on unwritten clbits, nested blocks, a body measuring into its own
  condition's clbit.
- Path equivalence (D4) on random conditioned circuits, every backend and
  `SimOptions` combination, tree budgets from zero up.
- Aer: the M11 fixture cases within 1e-10 through `outcome_average` and within 5σ
  on the state vector, MPS, stabilizer (Clifford cases) and density-matrix shots.
- QASM round trip and the Qiskit exports; Python mirrors the Rust tests.
- Mutation check: a cursor that ignores the condition must fail the analytic tests.

## Out of scope

`while`, `for`, `switch`, classical arithmetic and expressions beyond D6's;
correlated readout; a register shared across `Session::apply` calls; any change of
the `method="auto"` thresholds.

## Owner decisions (2026-12-06)

1. **Readout timing (D3).** Readout errors are drawn at the measurement only in
   conditioned circuits; every other circuit keeps the end-of-shot draws and its
   counts per seed. (Alternative not taken: one rule for every circuit, which would
   change the counts of circuits with readout errors and mid-circuit measurements.)
2. **Exact path (D5).** `outcome_average` is public API in Rust and Python.
3. **Delivery.** Three implementation PRs, in order: IR + backends;
   `outcome_average` + fixture tests; QASM + Python. The fixture keeps the circuits
   as Qiskit's QASM text only, so the owner moved the QASM parser (`if` / `else` and
   conditions) into the second PR (#152); `to_qasm3` and Python stay in #153.
