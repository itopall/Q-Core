# Classical control flow (M12): design record

**Status:** approved by the owner (#163, PR #164) with the proposed answer to each
open point (recorded at the end); implementation not started. Builds on M11 (`docs/dynamic-circuits.md`): its condition type, the readout
rule (D3), the `Frames` cursor (D4) and `outcome_average` (D5) carry over.

**Goal.** One `Circuit` can hold `while` loops, `for` loops over a constant integer
range and `switch` on a register value, so repeat-until-success, repeated syndrome
rounds and syndrome decoders run as one circuit on every backend, read from and write
to OpenQASM 3, and match Qiskit Aer (M12 row in `docs/DESIGN.md`, #161).

**Reference.** `QuantumCircuit.while_loop` / `for_loop` / `switch` /
`break_loop` / `continue_loop` in Qiskit 2.6.2 and `AerSimulator` 0.17.2 (the
pinned fixture versions).

## Observed behaviour of the pinned versions

A probe (outside the repository, not committed) ran each case through
`qasm3.dumps` and through `AerSimulator` with `method="density_matrix"` and
`"statevector"`, 2048 shots, seed 1234:

| Case | `qasm3.dumps` text (key lines) | Aer |
|---|---|---|
| RUS, `while_loop((c[0], 1))` | `while (c[0]) {` | terminates, `{"0": 2048}` |
| RUS, `while_loop((c, 0))` | `while (c == 0) {` | terminates, `{"1": 2048}` |
| `for_loop(range(3))`, no loop variable | `for int _ in [0:2] {` | `{"1": 2048}` (three `x`) |
| `for_loop(range(0, 6, 2))`, variable in `rx(0.3*i)` | `for int _loop_i_1 in [0:2:5] {` and `rx(0.3*_loop_i_1) q[0];` | `P(1) ≈ 0.61 = sin²(0.9)` |
| `switch` on `bit[2] c`: case 0, case (1, 2), default | `int switch_dummy;` … `switch_dummy = c;` `switch (switch_dummy) {` `case 0 {` `case 1, 2 {` `default {` | as expected |
| same, `experimental=SWITCH_CASE_V1` | `case 0: { … } break;` (C-style) | — |
| `while` → `for` → `if` nested | three nested braced blocks | as expected |
| `break_loop` in `while`, `continue_loop` in `for` | `break;`, `continue;` | as expected |
| `while` that never ends | `while (!c[0]) {` | **hangs** on both methods (20 s timeout); no Aer option names a loop or iteration limit |
| RUS under a readout error that always reads 1 | — | hangs: the `while` condition sees the misread bit, as `if` does (M11 D3) |

## D1. IR: three block ops and two jumps

```rust
/// A Python-style range: start, start + step, … while below `stop` (above it for a
/// negative step). Kept as written so `to_qasm3` writes back what was parsed.
pub struct LoopRange { pub start: i64, pub stop: i64, pub step: i64 }

pub struct Case {
    /// The register values that select this body (bit i of a value is `clbits[i]`).
    pub values: Vec<u64>,
    pub body: Vec<Op>,
}

pub enum Op {
    // existing variants unchanged, IfElse included
    While { condition: Condition, body: Vec<Op> },
    For { range: LoopRange, body: Vec<Op> },
    Switch { clbits: Vec<Clbit>, cases: Vec<Case>, default: Vec<Op> },
    Break,
    Continue,
}
```

- Blocks map one to one onto Qiskit's `WhileLoopOp`, `ForLoopOp`, `SwitchCaseOp`,
  `BreakLoopOp` and `ContinueLoopOp`, as `IfElse` does onto `IfElseOp`.
- `Circuit::push` validates: the `While` condition as an `IfElse` condition; `step ≠ 0`
  and at most 2^32 iterations; `Switch` clbits as a condition's (non-empty, in range,
  distinct, at most 64), every value `< 2^len`, no value in two cases; `Break` and
  `Continue` only inside a `While` or `For` body (through any `IfElse` or `Switch`
  between them). Every block counts towards the 16 nesting levels. New `IrError`
  variants: `ZeroStep`, `TooManyIterations`, `DuplicateCaseValue`, `CaseValueOutOfRange`,
  `JumpOutsideLoop`.
- `qubits()` is the union over the bodies; every new op is `is_non_unitary()`, so the
  unitary-only paths refuse it as they refuse `IfElse`. `has_conditions()` becomes
  true for any control flow.
- `Op` and `IrError` are not `#[non_exhaustive]`: the release notes must name the new
  arms (as v0.8.0 did for `IfElse`).

## D2. Semantics

- `While`: evaluate the condition on the register; if it holds run the body, then
  evaluate again. `For`: run the body once per value of the range (none for an empty
  range). `Switch`: read the register value of `clbits` when reached, run the case
  that lists it, else `default` (possibly empty). Bodies not taken do nothing.
- `Break` leaves the innermost loop; `Continue` ends its current iteration (the
  `While` condition is evaluated next, the `For` moves to its next value).
- The register rules of M11 D2 hold: it starts at zero, unwritten clbits read 0, and
  each `Session::apply` has its own register.
- **Iteration limit.** A `While` that runs more than `max_while_iterations` times in
  one entry fails the run with `SimError::LoopLimit { max }`, default 2^20 (owner
  decision 2). Aer hangs instead (table above), so this differs from Aer only where Aer
  gives no result. MPS and stabilizer runs take no `SimOptions`; they use the
  constant `DEFAULT_MAX_WHILE_ITERATIONS` (2^20) as their limit (#167).

## D3. Readout errors

M11 D3 extends to every circuit with control flow: each measurement's readout error
is drawn right after its outcome, and conditions, `while` checks and `switch` values
see the misread bit (confirmed above). Circuits without control flow keep the
end-of-shot draws.

## D4. Execution

- **Cursor.** `Frames` gets one frame kind per block: a body (from `IfElse` or
  `Switch`), a `For` frame with its remaining iterations, a `While` frame that
  re-evaluates its condition at the end of the body. `Break` pops to the innermost
  loop frame; `Continue` moves to its end. The state-vector, density-matrix and MPS
  cursors take their ops from it as today, so **a control-flow run stays bitwise
  equal to the straight-line circuit of the ops its path executed, with the same
  draws** (without readout errors); this is again the main equivalence test, and it
  carries over the thread-count, fusion, blocking and remapping invariants.
- **Outcome tree (#100).** Unchanged in kind: nodes stay at measurements, resets and
  readout flips; the walker runs loops as it advances. A `While` grows the tree by
  its measurements per iteration; the existing tree budget bounds it.
- **Gate errors.** Pauli-only models draw every error up front today. That stays for
  circuits without loops: a `Switch` draws every case then `default` in order, and
  errors of bodies that do not run are dropped, so the number of draws stays fixed. A
  circuit with a `While` or a `For` draws its gate errors when their op runs: on the
  state vector through the existing trajectory path (as Kraus errors are), on the
  stabilizer through a noise step after each op (before a measurement). Both follow
  Aer's rule that an error applies only when its gate runs. (Changed in #167 from
  "a `For` draws its errors up front, once per iteration": `Break` makes a `For`'s
  number of iterations path-dependent, so up-front draws would need every iteration
  sampled and the unused ones dropped; drawing at run time is one rule for both
  loops.)
- **Stabilizer.** The step program gets `While` (a test step at the top that checks
  the condition and counts iterations against the limit, a `Jump` back at the end),
  `For` (an entry step that sets a per-loop counter and a test step at the top) and
  `Switch` (a jump table); `Break` and `Continue` compile to jumps. Every body must be Clifford,
  checked before the first shot. The terminal symbolic measure-all path (#72) stays
  for circuits without control flow only.
- **Terminal sampling** is off for any circuit with control flow, on every backend.
- **`method="auto"`.** Control flow counts as a mid-circuit measurement in the
  existing rule; no new threshold.

## D5. Exact reference

`outcome_average` walks loops as the cursor does. A `For` or `Switch` adds no new
kind of branch. A `While` whose body measures can make the tree infinite (RUS has a
path for every number of rounds), so inside a `While` a path whose *absolute*
probability falls to `NEGLIGIBLE_PATH = 1e-15` or below is dropped, and
`OutcomeAverage` gets a `dropped: f64` field with the total probability dropped
(owner decision 3). `max_branches` and the iteration limit still apply.

**Fixture reference** (#165, PR #166, `fixtures/aer/m12_control_flow.json`). The
outcome tree, generalised from M11's per-path check: gate segments (resets included,
exact channels on Aer's density matrix) run on Aer's `density_matrix` method from
`set_density_matrix`, measurements and readout flips split between them, and every
block and jump followed per path on the recorded register. A `while` path at
absolute probability ≤ 1e-15 is dropped, as in `outcome_average`, and the generator
stores the dropped total per case (at most about 1e-15). The dynamic circuits are
also run on Aer with shots: counts within 5σ, and per-shot states within 1e-10 where
the final register fixes the state. (Proposed first and not used: a deferred-
measurement twin, with a reset-based flag qubit unrolling `while` for `k` rounds; the
tree is as exact, needs no extra qubits and handles every construct the same way.)

## D6. OpenQASM 3

- `parse` accepts:
  - `while (cond) body`, with M11's conditions;
  - `for int name in [a:b] body` and `for int name in [a:s:b] body`, inclusive end, as
    Qiskit writes them (`[0:2]` for `range(3)`, `[0:2:5]` for `range(0, 6, 2)`); a
    body that uses the loop variable is an error (owner decision 1);
  - `switch (x) { case v, … { … } … default { … } }` where `x` is the integer Qiskit
    declares (`int x;`) and assigns a whole register or one clbit (`x = c;`) right
    before the `switch`; that declaration and assignment are accepted only in this
    pattern. The experimental C-style syntax (`case 0: { … } break;`) is an error;
  - `break;` and `continue;` inside a loop body.
- `to_qasm3` writes as Qiskit's default `dumps` does: `for int _ in [a:b]` (step
  shown only when it is not 1), the `int switch_dummy;` declaration and assignment
  (a fresh name per `switch`), cases and `default` braced, bodies indented two spaces.
  The fixture's QASM cases are the parser's Qiskit-export tests.

## D7. Python

`Circuit.while_loop(condition, body)`, `Circuit.for_loop(range, body)` (`range` a
Python `range` or `(start, stop, step)`), `Circuit.switch(clbits, cases,
default=None)` (`cases` a list of `(values, body)`), `Circuit.break_loop()`,
`Circuit.continue_loop()`; names as in Qiskit. Bodies are `Circuit`s with the
parent's qubit and clbit counts, as for `if_else`. `Circuit::push` refuses a jump
outside a loop, so a body that holds `break_loop` / `continue_loop` at its top level
is built with `Circuit.loop_body(num_qubits, num_clbits)` (Rust:
`Circuit::loop_body`), whose top level counts as inside a loop; its ops are checked
again when they go into a loop, and run on its own a top-level jump fails with
`SimError::JumpOutsideLoop` (#171). `outcome_average` returns the
dropped probability too (owner decision 3). Stub and docstrings through the generator
(#135).

## D8. Counts per seed

Unchanged for every circuit without the new ops, M11 conditions included, on every
backend (checked bitwise against v0.8.0 outputs). Circuits with control flow draw
as D3 and D4 define.

## Tests (implementation)

- Analytic: RUS terminates with the expected register; `for` over empty, single,
  negative-step ranges; `switch` with unlisted values hitting `default`; `Break` and
  `Continue` through nested `IfElse`; the iteration limit returns `LoopLimit`.
- Path equivalence (D4) on random control-flow circuits, every backend and
  `SimOptions` combination, tree budgets from zero up.
- Aer: the M12 fixture cases within 1e-10 through `outcome_average` (within the
  recorded residual for `while`) and within 5σ on the state vector, MPS, stabilizer
  (Clifford cases) and density-matrix shots, noiseless and noisy.
- QASM round trip and the Qiskit exports; Python mirrors the Rust tests.
- Mutation checks: a cursor that ignores `Continue`, or runs a `For` once too few,
  must fail the analytic tests.

## Out of scope

The `for` loop variable in angles (owner decision 1), classical arithmetic and
expressions beyond M11's conditions, classical variables beyond the `switch`
pattern of D6, a register shared across `Session::apply` calls, any change of the
`method="auto"` thresholds.

## Delivery

As M11, ordered by what each PR's tests read (`AGENTS.md`): the design (this
record); the Aer fixture; IR and backends; `outcome_average`, the QASM parser and the
fixture tests; `to_qasm3` and Python.

## Owner decisions (2026-12-12)

1. **Loop variable.** Out of M12: the parser refuses a `for` body that uses its loop
   variable, and `to_qasm3` writes `for int _`. (Alternative not taken: a new `Angle`
   variant bound per iteration, which changes a public enum and `bind`; Qiskit writes
   the variable into angles, e.g. `rx(0.3*_loop_i_1)`.)
2. **Iteration limit.** A new `SimOptions` field `max_while_iterations`, default 2^20.
   `SimOptions` has public fields, so struct literals without `..Default::default()`
   need the field; the release notes say so. (Alternative not taken: a fixed
   constant.)
3. **Dropped probability.** `outcome_average` drops paths at absolute probability
   ≤ 1e-15 only inside a `While` and reports the total in a new
   `OutcomeAverage::dropped` field, also in Python's result. (Alternative not taken:
   `TooManyBranches` for an unbounded loop, which would leave `while` without an
   exact path.)
4. **`break` / `continue`.** In M12 (Aer runs them; RUS is often written with
   `break`). The M12 row in `DESIGN.md` names them (#161, PR #162).
