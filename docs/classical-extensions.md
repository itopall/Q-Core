# Float variables, `Index` and loop-variable angles (M21): design record

**Status:** approved by the owner (#319, PR #322) with the proposed answer to each open
point (recorded at the end). Scope approved in #313 (PR #316). Builds on M12 (`docs/control-flow.md`), M15
(`docs/classical-variables.md`) and M16 (`docs/session-state.md`): the `Frames` cursor,
the outcome tree, `outcome_average`, the M15 typing and evaluation rules and the M16
shared session state carry over.

**Goal.** Three pieces of Qiskit 2.6.2's classical model that Q-Core cannot read, run
or write yet:

- `float[64]` variables, float literals, `+ - * /`, comparisons, unary minus, and casts
  between `float[64]`, `uint[n]` and `bool`;
- `Index` expressions: one bit of a register or a `uint` variable, read as a `bool` or
  written by a `Store`;
- the `for` loop variable in affine gate angles (`ry(0.1 + 0.3*i)`).

Each runs on every backend, in `Session` shared state, in the OpenQASM 3 subset and in
Python, and is checked against an independent reference (M21 row in `docs/DESIGN.md`).

**Reference.** `qiskit.circuit.classical.expr` and `types`, `QuantumCircuit.add_var` /
`store` / `for_loop`, `qasm3.dumps` in Qiskit 2.6.2, and `AerSimulator` 0.17.2 (the
pinned fixture versions).

## Observed behaviour of the pinned versions

A probe (outside the repository, not committed):

| Question | Observation |
|---|---|
| `Float` typing | `Float` has no width. `ADD`, `SUB`, `MUL`, `DIV` and the six comparisons take two `Float`s; a `Float` with a `Uint` is refused (`invalid types for 'Binary.Op.ADD'`) without a cast. Bit, shift and logical operators refuse `Float` (`BIT_AND`, `SHIFT_LEFT`, `LOGIC_NOT`). |
| `NEGATE` | Allowed on `Float`, refused on `Uint` (`cannot apply 'Unary.Op.NEGATE' to type 'Uint(2)'`). |
| Casts | `Uint(n)` → `Float`, `Float` → `Uint(n)`, `Float` → `Bool` and `Bool` → `Float` are explicit casts. A `Store` of a `Float` into a `Uint` variable needs one (`an explicit cast is required ... which may be lossy`). |
| `Float` export | `float[64] x_0;` then `x_0 = 1.5;` (as M15's two-line form). Literals in Python `repr`: `0.1`, `3.0`, `1e-05`, `1e+20`, `2.5e-300`, `0.30000000000000004`, and `inf` for an infinite value. `x_0 = -(x_0 + float[64](3));`, `x_0 = float[64](c[0]);`, `c[1] = bool(x_0);`, `switch_dummy = uint[2](x_0);`. |
| Floats as gate parameters | Refused: `Invalid param type ... Var ... for gate rz`. |
| `Index` | `expr.index(target, index)` takes a `Uint` target (register or variable) and a `Uint` index, constant or expression, and is a `Bool`; a `Bool` target or a `Bool` index is refused. A constant index out of range is not checked (`c[0] = u[7];` with `uint[4] u` exports). Written `u[2]`, `u[k]`, `c[k]`. |
| `Index` as a target | `store(expr.index(u, 1), true)` exports `u[1] = true;`. |
| Loop variable | `for_loop(range(3)) as i` gives a `Parameter`; gate angles may be affine in it. `ry(0.3*i + 0.1)` exports `for int _loop_i_0 in [0:2] { ry(0.1 + 0.3*_loop_i_0) q[0]; }`; nested loops name `_loop_i_0`, `_loop_i_1` and one angle may use both (`rz(0.5*_loop_i_0 + 0.25*_loop_i_1 - 1)`); any gate slot takes it (`U(_loop_i_0, 0.1, _loop_i_1)`). With an `input` parameter, `rz(_loop_i_2*th)` (a product) and `rx(th + 2*_loop_i_2)` (a sum). The loop variable still cannot enter an expression (M15 open point 3). |
| Loop ranges | Found while building the fixture: `qasm3.dumps` writes the inclusive end of `range(a, b, s)` as `b - 1` for any step, which is right for `s > 0` and wrong for `s < 0`: `range(4, 0, -2)` (4, 2) becomes `[4:-2:-1]` (4, 2, 0). Q-Core reads the text as OpenQASM 3 defines it, so such a text does not mean the Qiskit circuit; the fixture keeps every range's step positive and builds its negative-step loop in Rust only. |
| Aer: runs | Loop-variable angles, correctly: `ry(0.1 + 0.3*i)` over `[0:2]` gave P(1) = 0.319 on 4000 shots against sin²(0.6) = 0.3188. |
| Aer: does not run | Any `Float` variable (`'Float' object has no attribute 'width'`), `Index` (`unsupported expression`). |

So Aer checks the loop-variable angles directly and the float and `Index` circuits only
through their quantum segments (D5).

## D1. IR

```rust
pub enum ClassicalType { Bool, Uint(u8), Float }   // Float: IEEE-754 binary64

pub enum UnaryOp { BitNot, LogicNot, Negate }      // Negate: Float only

pub enum Expr {
    // M15 variants, with Literal { ty, value: u64 } holding a Float as its bit pattern
    Index(Box<Expr>, Box<Expr>),                   // Uint target, Uint index → Bool
}

pub enum Target { Var(Var), Clbit(Clbit), Register(Vec<Clbit>),
                  Index(Var, Expr) }               // one bit of a uint variable

pub enum Angle {
    Value(f64),
    Param { index: usize, coeff: f64 },
    Loop { up: u8, coeff: f64, offset: f64 },     // offset + coeff × (loop value)
}
```

- **Floats in the existing slots** (open point 1). A `Float` value is its
  `f64::to_bits` pattern in the `u64` that `Literal`, `VarDecl::init`, `Env::values`,
  the `Frames` cursor, the stabilizer cursor and the M16 session state already carry, so
  none of them changes shape and `Expr` keeps `Eq` and `Hash` (bitwise, so `0.0` and
  `-0.0` literals differ, as they print differently). `Expr::float(v)` builds a literal;
  `Circuit::declare_var(name, Float, init)` takes the bits, and a `declare_float_var(name,
  v)` convenience takes an `f64`. A non-finite initial value or literal is refused
  (`InitOutOfRange`, `ExprType`), since OpenQASM has no literal for it (open point 2).
  *Amended after M21 (395):* ±∞ is accepted, written `inf` as Qiskit does; only
  NaN is refused.
- **Typing** follows the table: `Float` with `Float` for `Add`, `Sub`, `Mul`, `Div` and
  the comparisons; `Negate` on `Float` only; `Cast` between `Float` and `Uint(n)` and
  between `Float` and `Bool`; everything else that touches a `Float` is `ExprType`. A
  `Store` of a `Float` takes a `Float` target; a `Float` condition or `switch` value
  needs a cast, as a `Uint` condition does.
- **`Index`.** The target is a `Uint` expression (a register or a variable, or any
  `Uint` expression, as Qiskit allows), the index a `Uint` expression; the result is a
  `Bool`. A literal index not below the target's width is refused at `push`
  (`ExprType`), stricter than Qiskit, which exports `u[7]` of a `uint[4]` unchecked
  (open point 4). `Target::Index(var, index)` writes one bit of a `Uint` variable; one
  bit of a register is already `Target::Clbit`, and the parser folds a constant `c[k]`
  into it.
- **`Angle::Loop`** (open point 5): the value of the `For` that encloses the gate `up`
  levels out (`0` the innermost), times `coeff`, plus `offset`. `up` is relative, so a
  body built apart and given to `Circuit::for_loop` keeps its meaning wherever it is
  placed. `push` refuses an `Angle::Loop` with no enclosing `For` that far out
  (`IrError::LoopVarOutOfScope`, new). One angle holds one loop term; a sum of terms
  lowers as decision 10 lowers several parameter terms, one gate per term, for the
  gates whose angles add (`rx`, `ry`, `rz`, `p`, `cp`, `ctrl @ p`), so
  `rx(th + 2*i)` is `rx(th)·rx(2*i)` and `rz(0.5*i + 0.25*j - 1)` is three `rz`s
  (the constant joins the first loop term's `offset`). Products (`i*th`) stay refused,
  and so does a sum in a slot of `U`, which does not add.
- **New `IrError` variants**: `LoopVarOutOfScope` and `IndexOutOfRange`; `ClassicalType`,
  `UnaryOp`, `Expr`, `Target` and `Angle` gain variants. Exhaustive matches downstream
  need new arms; the release notes say so, as for M11, M12 and M15.

## D2. Semantics

- **Float arithmetic** is IEEE-754 binary64 with round-to-nearest-even, one rounding per
  operator, through Rust's `f64` operators; no `mul_add`, no reassociation, so a value is
  the same on every CPU, thread count and build (decision 6). Comparisons are IEEE's
  (every ordering with a NaN is false, `!=` is true). `Negate` flips the sign bit.
- **Float division by zero and non-finite values** (open point 2): follow IEEE, as
  OpenQASM 3 declares `float[64]` to be binary64: `x / 0.0` is ±∞ or NaN, and such
  values flow on. Only a literal or initial value must be finite.
- **Casts.** `Uint(n)` → `Float` rounds to nearest (exact below 2^53); `Bool` → `Float`
  is 0.0 or 1.0; `Float` → `Bool` is `x != 0.0` (NaN is true, as in C); `Float` →
  `Uint(n)` truncates toward zero and fails the run with `SimError::CastOutOfRange`
  (new) when the result is NaN or outside `0 ..= 2^n − 1` (open point 3).
- **`Index`** reads bit `k` of the target's value (bit 0 the least significant, so `c[k]`
  of a register is `clbits[k]`, as M15 reads a register); an index at or above the
  target's width fails the run with `SimError::IndexOutOfRange` (new). A `Store` to
  `Target::Index(v, k)` sets or clears bit `k` of `v` and leaves the others.
- **Loop variable.** In iteration `t` of `For { range, .. }` the value is
  `range.start + t·range.step` (an `i64`, converted to `f64`, exact below 2^53); an
  `Angle::Loop` in the body is `offset + coeff × value`, computed once per gate per
  iteration with one multiply and one add (no `mul_add`). `break` and `continue` keep
  M12's meaning.
- **Counts** still report the clbit register only; float variables never reach the
  counts key, `Memory` or the result (M15 D2).

## D3. Execution

- **Classical steps.** The `Frames` cursor and the stabilizer cursor evaluate `Float`,
  `Negate`, `Index` and `Target::Index` like the M15 operators; nothing else changes, so
  the outcome tree, `outcome_average` and the trajectory paths need no new state.
- **Loop angles.** The cursor knows the loop values of the `For` frames it is inside;
  when it hands out a gate with an `Angle::Loop`, it hands out a copy with the angle
  bound to `Angle::Value`. The kernels, the fusers and the noise model see only numeric
  gates, so **a run with loop angles is bitwise the straight-line circuit of the gates
  its path executed, with the same draws**, the M15 equivalence, which carries the
  thread-count, fusion, blocking and remapping invariants. Gates without a loop angle
  are handed out as today.
- **Stabilizer** (open point 6): a gate with an `Angle::Loop` is `NotClifford` when the
  program is compiled, before the state is touched, whatever the loop values; the
  float and `Index` steps run there as on the other backends.
- **Unbound parameters.** `Circuit::bind` substitutes `Angle::Param` only; an
  `Angle::Loop` stays until the cursor binds it. `is_bound()` treats it as bound.
- **Fast paths.** A circuit with a `For` already takes the control-flow paths (no
  terminal sampling), so loop angles change no rule; `method="auto"` counts them as
  control flow, as it counts the `For`.
- **Unitary-only paths** (gradients, `expectation` of a circuit, Trotter) refuse a `For`
  already; they need no change.
- **Session.** `apply` and `apply_on` run the new ops through the same cursor. In shared
  mode (M16) a float variable is part of the shared state, matched by id, name, type and
  initial bits like the others; `Session::value` and `set_value` keep their `u64` form,
  and `value_f64` / `set_value_f64` read and write a float variable as an `f64`.

## D4. OpenQASM 3 and Python

- `parse` accepts, in addition to M15's forms:
  - `float[64] x;` with or without `= expr`, and Qiskit's two-line initial value
    (`x = 1.5;`), read as M15 reads `uint[n]`; `float` without a width and other widths
    are errors;
  - float literals in the forms Python's `repr` writes (`1.5`, `3.0`, `1e-05`,
    `1e+20`); `inf` and `nan` are errors (D1; *amended after M21 (395)*: `inf`
    is the infinite float literal, `nan` stays an error);
  - unary minus on a float operand (`-x`, `-(x + 1.0)`); `-1.5` is the literal −1.5;
    unary minus on a `uint` stays an error;
  - casts `float[64](e)`, and `bool(e)` / `uint[n](e)` of a float;
  - `u[k]` and `c[k]` with a non-literal `k` as `Index`, `u[2]` of a `uint` variable as
    `Index`, `u[k] = e;` as `Target::Index` (a constant `c[k]` keeps reading and writing
    the clbit, as today);
  - the loop variable of `for int i in [a:b]` (and `int[32]`, `_` excepted) in gate
    angles, as an affine form over the enclosing loop variables, the angle parameters
    and the constants, lowered as D1 says; `i` in an expression, a qubit index or a
    `pow(i)` stays an error, with a message naming the loop variable.
- `to_qasm3` writes as Qiskit's `dumps`: `float[64] x;` then `x = init;`, float
  literals as Python's `repr` writes them (the shortest digits that round-trip, in
  exponent form below 1e-4 and from 1e16, spelled `1e-05` / `1e+20`, so the text matches
  Qiskit's byte for byte), `-x`,
  `float[64](e)`, `u[k]`, `u[k] = e;`. A `For` whose body uses its value writes
  `for int _loop_i_<d> in …` with `<d>` its nesting depth and the angle as
  `offset + coeff*_loop_i_<d>` with Qiskit's term order; other loops keep
  `for int _ in …`.
- **Python.**
  - `Circuit.var(name, "float", init=1.5)`; a Python `float` operand lifts to a `Float`
    literal (an `int` still lifts to the narrowest `uint`, as in Qiskit);
    `expr.negate`, `expr.index`, `-x`, and `v[k]` on a `uint` `Expr` for `Index`;
    `Circuit.store(v[k], value)` for `Target::Index`; `Var.init` returns a `float` for
    a float variable; `Session.value` / `set_value` take and return `float` for one.
  - `qcore.LoopVar(up=0, coeff=1.0, offset=0.0)`, built like `qcore.Param`, with `*` and
    `+` by a float (`0.1 + 0.3 * qcore.LoopVar()`); gate methods accept it wherever
    they accept a `Param`.
  - Stub and docstrings through the generator (#135).

## D5. Reference

As M15 D5, extended:

- **Loop-variable angles**: Aer runs them (table). Fixture circuits with one and two
  nested loops, a loop angle in `U`, a sum with an `input` parameter (bound in the
  fixture) and a `break` under a measured condition; noiseless and noisy; Aer's
  `density_matrix` state within 1e-10 and counts within 5σ.
- **Float and `Index`**: the fixture generator walks the outcome tree, runs the gate
  segments on Aer's `density_matrix` method and tracks the classical state with its own
  evaluator, extended with `Float`, `NEGATE`, `Index`, the casts and D2's rules (Python
  floats are binary64; the evaluator maps a `ZeroDivisionError` to IEEE's result and a
  failing cast to the expected error). It stays a second implementation of D2, so a
  disagreement is a real finding.
- Cases: a float accumulator steering an `if` (a running mean of measured bits compared
  to a threshold), a float counter driving a `while`, `-x` and the casts at their
  edges, `Index` reads with a constant and a measured index, `u[k] = …` stores, and a
  decoder that picks a bit by `Index`. Each case also stores its `qasm3.dumps` text.
- **Analytic checks**: the accumulator's and the loop-angle circuits' distributions in
  closed form, written in the tests.

## D6. Counts per seed

- No kernel, sampler or RNG use changes. A circuit without the new types, operators or
  angles runs the code it ran before: the cursor binds angles only for gates with an
  `Angle::Loop`, and the M15 operators keep their evaluation.
- Counts per seed of every existing circuit stay unchanged on every backend; the
  existing seed tests check it.

## Tests (implementation)

- **Typing.** Every row of the table, accepted and refused, including `Negate` on
  `Uint`, mixed `Float`/`Uint` arithmetic, `Float` in bit and logical operators, `Index`
  on a `Bool`, a `Bool` index, a constant index out of range, `Angle::Loop` outside a
  `For` and a product of loop variable and parameter.
- **Semantics.** Float operators against hand values, including −0.0, subnormals, ±∞
  and NaN from a division by zero; the casts at 2^53, 2^n − 1, 2^n, −0.5, −1.0 and NaN;
  `Index` at bit 0, the top bit and past it; `Target::Index` leaving the other bits.
- **Equivalence.** A run with floats, `Index` or loop angles is bitwise the straight-line
  circuit of its path on the state vector, the density matrix and MPS, over thread
  count, fusion, blocking and remapping; stabilizer runs of float and `Index` circuits
  match the state vector's counts within 5σ; a loop angle on the stabilizer is
  `NotClifford` with the state untouched.
- **Session.** M16's split-equals-whole tests with float variables and `Index` stores.
- **Fixture tests.** D5's cases, noiseless and noisy, within 1e-10 on the density matrix
  and 5σ on the trajectory backends.
- **QASM and Python.** The parser on Qiskit's export text of every fixture case, round
  trips through `to_qasm3` byte for byte, the refused forms; the Python tests mirror the
  Rust ones.
- **Mutation checks.** Each must fail a test: `Negate` that also accepts `Uint`; a
  `Float` → `Uint` cast that saturates instead of failing; `Index` reading the bit from
  the top; a `Target::Index` store that clears the other bits; a loop angle bound with
  the iteration count instead of the range value; `up` counted from the outermost loop;
  float literals exported with Rust's `1e-5` instead of `1e-05`.

## Out of scope

As approved in #313: signed `int` and `angle` variables (no Qiskit type); `float`
variables in gate angles (Qiskit refuses a `Var` as a gate parameter); the loop variable
in expressions, qubit indices or `pow` (Qiskit cannot lift it); bit slicing (not in
Qiskit's `expr`); `input` / `output` variables beyond angle parameters (they need their
own value-binding decision); measurement into a variable (Qiskit refuses a `Var` as a
measurement target); block-scoped variables (Qiskit declares variables circuit-wide);
`Session::measure` / `reset` writing into the shared register (declined in M16); a split
session run drawing like the whole circuit under noise (M16 D5); `duration` and
`stretch`.

## Delivery

Ordered by what each PR's tests read (`AGENTS.md`):

1. The design (this record).
2. The fixture: `tools/gen_aer_fixtures.py` writes D5's cases, the evaluator's classical
   traces and the QASM texts.
3. Float, `Negate` and `Index` in the IR and on every backend, with `Session` state and
   the fixture tests that need no parser.
4. `Angle::Loop` in the IR, the cursor binding and the stabilizer refusal, with the loop
   fixture tests that need no parser. Independent of PR 3; either may land first.
5. The OpenQASM 3 parser and `to_qasm3` for both, and the fixture tests that read
   Qiskit's export text.
6. Python, the guide section and an example.
7. The close-out, then the release.

PR 4 changes `Angle`, which `qcore-rt`'s gradient code matches on; M23 (gradients and
algorithms) edits the same crate, so the later of the two rebases onto the other.

### Delivery record

| Step | Issue / PR | What landed |
|---|---|---|
| 1 | #319 / #322 | This record, with the owner's decisions. |
| 2 | #327 / #330 | `tools/gen_aer_fixtures.py` cases for D5 (15 circuits, noiseless and noisy, with `qasm3.dumps` texts and the evaluator's classical traces). |
| 3 | #332 / #334 | `ClassicalType::Float`, `UnaryOp::Negate`, `Expr::Index`, `Target::Index` and D2's rules on every backend and in `Session`. |
| 4 | #336 / #339 | `Angle::Loop`, `IrError::LoopVarOutOfScope`, the cursor binding and the stabilizer refusal. |
| 5 | #341 / #342 | `parse` and `to_qasm3` for D4's forms; Qiskit's text of every fixture case parses and round-trips. |
| 6 | #343 / #344 | Python (`"float"` variables, `-x`, `/`, `u[k]`, `expr.negate`, `expr.index`, `store(v[k], …)`, `qcore.LoopVar`), the stub and a guide section with `loop_angles.py`. |
| 7 | #345 | This close-out. |

PR 5 carries PR 3's commit cherry-picked onto PR 4, and PR 6 sits on PR 5, so each
diff shrinks to its own commit as the earlier ones land.

Where the delivery departs from or adds to D1–D6:

- **Python `/`.** `Expr` also takes `/`, IEEE division on floats and the same integer
  division as `//` on `uint`s, so `x / 2.0` reads as Python does. A `str` or a negative
  `int` as a `uint` initial value keeps M15's `TypeError` / `OverflowError`. An `Expr`
  has `__getitem__` for `u[k]` and refuses iteration with `TypeError`.
- **Reserved names.** `float` and `_loop_i_<k>` join the names a variable may not take,
  since `to_qasm3` writes them. A variable named after a gate (`x`, `s`) is refused at
  export, as before.
- **One whole register among several.** The fixture's `index_reads` case reads the
  first of its three bit registers whole (`u = c;`); Q-Core flattens the registers into
  one, so `to_qasm3` cannot name that part and refuses it, M15's export rule
  (`docs/classical-variables.md`: the whole register `c` or single clbits).
  The QASM test asserts that refusal. *Amended after M21 (396):* `to_qasm3` now
  splits the clbits into registers `c0`, `c1`, … at the ends of every register read,
  so the case round-trips.
- **A loop and its unrolled copy.** A `for` with loop angles runs the same kernels as its
  unrolled body, bitwise (D3), but the sampler takes another path for a circuit with a
  loop than for a loop-free one, so a loop-free copy draws differently for the same seed. The
  equivalence tests therefore wrap the unrolled copy in a one-iteration `for` (Rust) or
  compare exact outcome probabilities (Python). Counts per seed of circuits without the
  new forms are unchanged (D6).
- **Mutation checks.** Each PR body lists the mutations it ran, every one of which
  failed a test; beyond the list above they include the exponent written without two
  digits, the constant not joined to the first loop term, a negative float literal not
  folded, `LoopVar * k` not scaling the offset and the binding dropping the offset.

## Owner decisions (2026-12-16)

The owner took the proposed answer to each point; the alternative not taken is named.
The references to "open point N" above are to these decisions.

1. **How a float is stored.** Taken: its bit pattern in the existing `u64` slots (D1),
   so `Env`, the cursors, `VarDecl` and the M16 session state keep their shape and
   `Expr` keeps `Eq`. (Not taken: a `ClassicalValue { Bits(u64), Float(f64) }` enum,
   typed but touching every classical slot and losing `Eq` on `Expr`.)
2. **Float division by zero and non-finite values.** Taken: IEEE results (±∞, NaN)
   that flow on, as OpenQASM 3's binary64 says; only literals and initial values must
   be finite. (Not taken: `SimError::DivisionByZero` as for `Uint`, which treats one
   type's rule as another's and still leaves NaN from `0.0 * inf`.)
3. **A `float` → `uint[n]` cast that does not fit.** Taken: truncate toward zero, and
   fail the run with `SimError::CastOutOfRange` for NaN or a result outside the type, as
   Q-Core fails rather than approximating. (Not taken: saturate as Rust's `as` does,
   which turns NaN into 0 silently; or wrap modulo 2^n, which C leaves undefined.)
4. **`Index` out of range.** Taken: refuse a literal index at `push`, fail the run
   with `SimError::IndexOutOfRange` for a computed one. (Not taken: read 0 past the
   width, which accepts every Qiskit export but hides a decoder bug.)
5. **How the loop variable reaches an angle.** Taken: `Angle::Loop { up, coeff,
   offset }`, bound by the cursor per iteration (D3), so the loop stays a loop in the IR,
   in memory and in `to_qasm3`. (Not taken: unroll the `For` into numeric copies at
   `push`, with no `Angle` change but up to `MAX_FOR_ITERATIONS` copies of the body and
   an export that no longer shows the loop.)
6. **Loop angles on the stabilizer.** Taken: `NotClifford` at compile time for any
   gate with an `Angle::Loop`, so the stabilizer keeps its rule of refusing before the
   state is touched. (Not taken: check every iteration's angle when compiling, which
   accepts `rz(pi/2*i)` but costs one check per gate per iteration, up to 2^32.)
