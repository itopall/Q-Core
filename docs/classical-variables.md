# Classical variables and expressions (M15): design record

**Status:** approved by the owner (#207, PR #208) with the proposed answer to each
open point (recorded at the end). The fixture (#211), the IR (#213), the execution on
every backend (#215), the OpenQASM 3 forms (#217), Python (#219) and the close-out (#221)
are in; v0.12.0 is the release (Delivery). Builds on M11 (`docs/dynamic-circuits.md`) and M12
(`docs/control-flow.md`): the register rules, the readout rule, the `Frames` cursor, the
outcome tree and `outcome_average` carry over.

**Goal.** One `Circuit` can declare typed classical variables (`bool`, `uint[n]`),
assign them with a `Store` op, and use expressions over clbits, registers and
variables in `if` and `while` conditions and as a `switch` value, so a running parity,
a counter-driven loop or a decoder that keeps its decision run as one circuit on every
backend, read from and write to OpenQASM 3, and match Qiskit where Qiskit can run them
(M15 row in `docs/DESIGN.md`, #205).

**Reference.** `QuantumCircuit.add_var` / `store` and `qiskit.circuit.classical.expr`
in Qiskit 2.6.2, `qasm3.dumps`, and `AerSimulator` 0.17.2 (the pinned fixture
versions).

## Observed behaviour of the pinned versions

A probe (outside the repository, not committed):

| Question | Observation |
|---|---|
| Types | `Bool`, `Uint(n)`, `Float`, `Duration`. M15 takes the first two. |
| Operators | Unary `BIT_NOT`, `LOGIC_NOT`, `NEGATE`; binary `BIT_AND`, `BIT_OR`, `BIT_XOR`, `LOGIC_AND`, `LOGIC_OR`, `EQUAL`, `NOT_EQUAL`, `LESS`, `LESS_EQUAL`, `GREATER`, `GREATER_EQUAL`, `SHIFT_LEFT`, `SHIFT_RIGHT`, `ADD`, `SUB`, `MUL`, `DIV`; `Index` (one bit of a value) and `Cast`. `NEGATE` is refused for `Uint`. |
| Typing | An integer literal takes the narrowest `Uint` that holds it (`3` is `Uint(2)`, `0` is `Uint(1)`) and is refused when wider than the other operand. Binary operators widen the narrower `Uint` operand (`add(Uint(4), Uint(8))` is `Uint(8)`); comparisons give `Bool`. `BIT_AND` / `BIT_OR` / `BIT_XOR` take two `Bool`s or two `Uint`s, never one of each; `BIT_NOT` takes either; ordering comparisons refuse `Bool`; `LOGIC_*` take either (a `Uint` counts as non-zero). A shift keeps the left operand's type, whatever the amount's type. |
| Casts | `Uint(m)` → `Uint(n)` (also narrowing) and `Bool` ↔ `Uint(n)` are explicit casts. |
| `add_var(name, initial)` | Needs an initial value (no uninitialised variable). |
| `store(target, value)` | The target is a variable, a clbit or a register. The value must widen to the target's type with no cast; `Uint(8)` into `Uint(4)`, `Bool` into `Uint(4)` and a literal that does not fit need an explicit cast or are refused. A register of 3 bits stores into a `Uint(4)` variable. |
| Overflow and division | Qiskit's constructors only type the node; no document or code in `qiskit` fixes overflow, wrap-around, `DIV` rounding or division by zero for `Uint`. |
| The `for` loop variable | `for_loop(range(3)) as i` gives a `Parameter`; `expr.lift(i)` fails (`failed to infer a type`). The loop variable cannot appear in an expression in Qiskit 2.6.2. |
| `qasm3.dumps` | `bool b;`, `uint[4] u;` then `u = 0;` (declaration and initial store as two lines); stores `u = uint[4](c) ^ 3;`, `b = b && u < 2;`, `w = w << 1;`, `w = w * uint[8](u);`, `c[1] = b;`, `c = c & 5;`; conditions `if (b \|\| u == 3)`, `while (n < 3)`; operators written as in the spec. `switch` on a variable writes `int switch_dummy;`, `switch_dummy = v;`, then `switch (switch_dummy)`. A variable declared by `add_input` writes `input uint[4] x_0;`. |
| Aer: runs | Conditions built from clbits and registers with `EQUAL`, `NOT_EQUAL`, `LESS`, `GREATER_EQUAL` (and their siblings), `BIT_AND`, `BIT_OR`, `BIT_XOR`, `BIT_NOT`, `LOGIC_AND`, `LOGIC_OR`, `LOGIC_NOT`; a top-level `store` into a register or a clbit, from a literal or from a bit-operator expression (`bit_xor(d, 3)`). |
| Aer: runs wrongly | A `store` inside an `if` block is applied whatever the condition (probed with a false condition: the register still took the stored value), so the fixture cases that Aer runs keep every store at the top level. |
| Aer: does not run | `ADD`, `SUB`, `MUL`, `DIV`, `SHIFT_LEFT`, `SHIFT_RIGHT` (`AerError: unknown op`); `Index` (`unsupported expression`); a standalone `Bool` variable (`AttributeError: ... has no attribute 'width'`); a standalone `Uint` variable (the process aborts with `invalid cbit index`). |

So Aer can check only the part of M15 that stays on clbits and registers, with stores outside blocks. Everything
with a variable, arithmetic or a shift needs another reference (D5).

## D1. IR

```rust
pub enum ClassicalType { Bool, Uint(u8) }        // Uint width 1..=64
pub struct Var(pub u32);                         // index into Circuit's variable table
pub struct VarDecl { pub name: String, pub ty: ClassicalType, pub init: u64 }

pub enum Expr {
    Literal { ty: ClassicalType, value: u64 },
    Clbit(Clbit),                                // Bool
    Register(Vec<Clbit>),                        // Uint(len), bit i is clbits[i]
    Var(Var),
    Unary(UnaryOp, Box<Expr>),                   // BitNot, LogicNot
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    Cast(ClassicalType, Box<Expr>),
}

pub enum Target { Var(Var), Clbit(Clbit), Register(Vec<Clbit>) }

pub enum Op {
    // existing variants
    Store { target: Target, value: Expr },
    // IfElse and While take a `Condition`, Switch a `Value` (open point 1)
}
```

- `BinaryOp` is the table's list without `NEGATE` and `Index`: `BitAnd`, `BitOr`,
  `BitXor`, `LogicAnd`, `LogicOr`, `Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge`, `Shl`, `Shr`,
  `Add`, `Sub`, `Mul`, `Div`.
- `Circuit` gets `declare_var(name, ty, init) -> Result<Var, IrError>` (distinct
  names, `init` fits the type) and a read-only `vars()`. A variable is declared once,
  for the whole circuit, not inside a block.
- **Typing** follows the table: `Circuit::push` computes every expression's type and
  refuses what Qiskit refuses (`BIT_*` on mixed types, ordering on `Bool`, a literal
  wider than its partner, a `Store` whose value needs a cast). The result of a
  binary operator on `Uint(m)` and `Uint(n)` is `Uint(max(m, n))`; a condition
  or `switch` value is a `Bool` or a `Uint`; `If` and `While` conditions are `Bool`,
  with a `Uint` read as "non-zero" only through an explicit `Cast`.
- New `IrError` variants: `UnknownVar`, `DuplicateVar`, `InitOutOfRange`,
  `ExprType(String)`, `StoreType(String)`. Like the M11 and M12 variants they make
  `IrError` matches that are exhaustive need new arms (the release notes say so).
- `qubits()` is unchanged by `Store` (no qubit); `Store` is `is_non_unitary()`, so
  the unitary-only paths refuse it as they refuse `IfElse`.

## D2. Semantics

- **Classical state** is the clbit register and the variable table. Both start at the
  declared initial values (the register at zero) at the start of every run and every
  `Session::apply` call; a variable is not shared across calls (out of scope).
- **Reads.** A clbit is a `Bool`; a register is a `Uint` of its length with
  `clbits[i]` as bit `i`; a variable is its stored value.
- **Operators on `Uint(n)`** (the table fixes types, not values, so these are
  Q-Core's rules, open point 2):
  - `Add`, `Sub`, `Mul` and `Shl` wrap modulo `2^n`;
  - `Shr` is logical; a shift by `n` or more gives 0;
  - `Div` is integer division rounding toward zero; a zero divisor fails the run with
    `SimError::DivisionByZero`;
  - comparisons are unsigned; `BitNot` flips the `n` bits;
  - `Cast` to a narrower `Uint` keeps the low bits; `Uint` → `Bool` is "non-zero";
    `Bool` → `Uint` is 0 or 1.
- **`Store`** evaluates the expression, then writes the target: a variable takes the
  value; a clbit takes the `Bool`; a register takes the `Uint`'s low `len` bits, bit
  `i` into `clbits[i]` (the value's type is no wider than the register, as `push`
  checked). A store into a clbit is a classical write: no readout error applies to
  it (M11 D3 stays for measurements).
- **Conditions** evaluate their expression when the op is reached. `While` re-evaluates
  at the top of every iteration; the iteration limit (M12 D2) is unchanged. `Switch` on
  an expression reads its `Uint` value when reached, as it reads a register today.
- **Counts** report the clbit register only. A variable is not part of the counts
  key, `Memory` or the result; it exists to steer the circuit.

## D3. Execution

- The `Frames` cursor evaluates `Store` and the expressions of the ops it hands out; a
  `Store` is a classical step, not a branch, so the outcome tree gains no node kind and
  stays at measurements, resets and readout flips. The state-vector, density-matrix
  and MPS cursors take their ops from it as before, so **a run with variables stays
  bitwise equal to the straight-line circuit of the ops its path executed, with the
  same draws** (without readout errors): the main equivalence test, which carries over
  the thread-count, fusion, blocking and remapping invariants.
- **Terminal sampling** is off for a circuit with a `Store`, as for any control flow.
- **Stabilizer.** The step program gets a `Store` step and expression tests at its
  `If` / `While` / `Switch` steps; the classical state is a small vector beside the
  register. Bodies must still be Clifford.
- **`outcome_average`** walks the same cursor; the classical state is a function of the
  path, so the path key stays the register, and the existing `max_branches` and the
  `While` pruning of M12 D5 apply as they are.
- **Gate errors.** Unchanged: a circuit with a `Store` and no loop draws as one
  without; a `While` draws when the op runs (M12 D4).
- **`method="auto"`.** A `Store` counts as classical control flow in the existing
  rule; no new threshold.

## D4. OpenQASM 3 and Python

- `parse` accepts, in addition to M12's forms:
  - `bool b;` and `uint[n] u;` declarations with or without `= expr`, and the
    form Qiskit writes (every `uint[n] u;` declaration, then one `u = lit;` per
    variable), which is read as the declaration's initial value when the assignment is
    a literal that fits, at the top level, before the program's first op and the
    variable's first initial value; every other assignment stays a `Store` (a
    declaration `= expr` with a literal that fits is an initial value, any other
    initialiser a `Store` at the declaration);
  - assignments `x = expr;` to a variable, `c[i] = expr;` and `c = expr;`;
  - expressions with the spec's precedence over: `true` / `false`, decimal, hex and
    binary integer literals, clbit and register names, variable names, the unary
    operators `!` and `~`, the binary operators `* / + - << >> < <= > >= == != & ^ | && ||`,
    parentheses and the casts `bool(e)` and `uint[n](e)` (no unary minus);
  - conditions and `switch` values as such expressions; the `int switch_dummy`
    pattern of M12 D6 is read as the `switch` on the expression it was assigned;
  - `input` stays for angle parameters only: `input uint[n] x;` is an error.
- `to_qasm3` writes as Qiskit's `dumps` does (every declaration after `qubit[..] q;`,
  then `u = init;` for every variable, one statement per line, casts as `uint[n](e)`),
  so the fixture's QASM cases are the parser's Qiskit-export tests. (The first draft
  of this record wrote `u = init;` only for a non-zero value; Qiskit writes it always
  and an uninitialised OpenQASM variable has no defined value, so Q-Core does too.)
- **Python.** `Circuit.var(name, ty, init=0)` with `ty` `"bool"` or `"uint[n]"` returns
  a `Var`; `Var`, `qcore.expr` constructors (`expr.bit_and(a, b)`, `expr.add(a, 1)`, …,
  names as Qiskit's) and Python operators on expressions (`a & b`, `n + 1`, `n < 3`,
  `~a`, `a << 1`) build an `Expr`; `Circuit.store(target, value)`; `if_else`,
  `while_loop` and `switch` accept an expression where they accept a condition or
  clbits today. Stub and docstrings through the generator (#135).

Decisions the Python slice (#219) made:

- **Classes.** `Expr` wraps an IR expression; `Var` extends it (so every operator works
  on a variable) and adds `name`, `ty` and `init`. Neither can be built directly.
  `qcore.expr` is the `Expr` class itself, so its static methods (Qiskit's names:
  `bit_and`, `logic_or`, `equal`, `less`, `shift_left`, `add`, …, plus `lift`, `clbit`,
  `register`, `cast`) read as `expr.add(n, 1)`.
- **Operands.** An `int` is a literal of the narrowest `uint` (as Qiskit lifts one;
  `expr.lift(v, "uint[n]")` fixes the width), a `bool` is a `Bool` literal, a clbit is
  `expr.clbit(i)` and a register `expr.register([…])`; an unsupported operand makes the
  operator return `NotImplemented`.
- **Comparisons.** `<`, `<=`, `>`, `>=`, `==` and `!=` all build expressions; an `Expr`
  has no truth value (`bool(e)` raises `TypeError`) and no hash, so `and`, `or`, `not`,
  `in` and `if` on an expression fail loudly instead of reading a structural `==`
  (which would store `false` for `c.store(0, n == 5)`). `//` is `Div`; there is no
  Python spelling of `LogicAnd` / `LogicOr` / `LogicNot`, only `expr.logic_*`.
- **Types** are checked when the expression reaches the circuit, so building
  `a & flag` is fine and `c.store(a, a & flag)` raises `ValueError`.
- **Bodies.** A body that uses a variable is made with `Circuit.body(loop_body=False)`,
  an empty circuit with the parent's qubits, clbits and variable declarations (same
  ids); `if_else`, `while_loop` and `switch` refuse a body whose variables are not a
  prefix of the parent's, so a body made with `Circuit(n, m)` still works when it uses
  none.
- **`switch`** keeps its first parameter's name, `clbits`, and accepts a list of clbits
  or an `Expr`; a condition is a tuple as before or an `Expr`.
- **`Circuit.vars`** lists the declarations as `Var`s; `from_qasm3` fills it.

## D5. Reference

Aer cannot run variables or arithmetic (table), so the fixture splits the work:

- **Aer runs the quantum part and, where it can, the classical part.** Circuits whose
  classical logic stays on clbits and registers (comparisons, bit and logical
  operators, `store` into a register) run on Aer as they are: counts within 5σ, and
  exact per-path states as in M12.
- **The fixture generator walks the outcome tree itself.** Gate segments run on
  Aer's `density_matrix` method from `set_density_matrix` (as M12's fixture does);
  measurements and readout flips split between them; the classical state, including
  variables, is tracked by a small independent evaluator of Qiskit's `expr` tree
  (`Binary`, `Unary`, `Cast`, `Value`, `Var`) written in Python with the D2 rules and
  stored with the fixture. It is a second implementation of D2, so a disagreement with
  Q-Core's evaluator is a real finding. The evaluator also writes each circuit's
  `qasm3.dumps` text, which the parser reads in `tests/qiskit_exports.rs` style.
- **Analytic checks.** A running parity, a counter-driven `while` and a decoder that
  stores its decision have closed-form outcome distributions that the tests state by
  hand.

## D6. Counts per seed

- No existing kernel, sampler or RNG use changes, and a circuit without variables or
  expressions runs the code it ran before: `Condition` and `Switch` on clbits keep
  their evaluation path (open point 1).
- Counts per seed of every existing circuit stay unchanged on every backend, and the
  existing seed tests check it.

## Tests (implementation)

- **Typing.** Every row of the table's typing rules, accepted and refused, including
  the mixed `BIT_*`, ordering on `Bool`, literal width, widening, and the casts.
- **Semantics.** Each operator against hand values at width 1, 4 and 64: wrap-around
  of `Add` / `Sub` / `Mul` / `Shl`, `Shr` by the width and more, `Div` rounding,
  `DivisionByZero`, unsigned comparison, `BitNot` masking, narrowing casts.
- **Store.** Into a variable, a clbit and a register (low bits kept), then read back
  through a condition; a store into a clbit draws no readout error.
- **Equivalence.** A run with variables is bitwise the straight-line circuit of its
  path on the state vector, the density matrix and MPS, over thread count, fusion,
  blocking and remapping; stabilizer runs match the state vector's counts within 5σ.
- **Loops.** A counter-driven `while`, the iteration limit, `break` under a variable
  condition.
- **Fixture tests.** D5's cases, noiseless and noisy, within 1e-10 on the density
  matrix backend and 5σ on the trajectory backends.
- **QASM and Python.** The parser on Qiskit's export text of every fixture case, round
  trips through `to_qasm3`, the refused forms; the Python tests mirror the Rust ones.
- **Mutation checks.** Each must fail a test: `Sub` that saturates instead of wrapping;
  `Shr` arithmetic instead of logical; `Div` by zero returning 0; a register store
  that fills the high bits instead of the low; a `While` that reads the condition once;
  `Switch` on an expression read before the preceding `Store`.

## Implementation notes

Decisions the IR slice (#213) made where this record left room:

- `Condition` became an enum, `Register { clbits, value }` (the M11/M12 data and
  evaluation) and `Expr(Expr)`; the constructors `Condition::bit` / `register` are
  unchanged. `Condition::holds` is replaced by `Condition::eval(&Env)`, since an
  expression can read variables and divide by zero.
- `Op::Switch` holds `value: Value` (`Register(clbits)` or `Expr(expr)`); the
  `Circuit::switch(clbits, …)` builder stays and `switch_on(value, …)` takes either.
- `LogicAnd` and `LogicOr` stop at the left operand when it decides the result, so
  `d != 0 && n / d > 1` does not divide by zero; every other operator evaluates both
  operands, and an error in either propagates.
- A `Literal` carries its own type; `Expr::uint(v)` picks the narrowest `Uint` as
  Qiskit does. A literal wider than the other operand is refused, and `Store` needs
  the value's type to be no wider than the target's.
- A `Store` counts as control flow for the fast paths (`Op::is_control_flow`,
  `Circuit::has_conditions`): terminal sampling is off and readout errors apply to the
  clbits it reads, as for a condition.
Decisions the OpenQASM slice (#217) made:

- **Conditions.** A condition made only of M11's forms (`c[i]`, `!c[i]`, `c == k`,
  `&&`) is still read as a register `Condition`, so existing programs parse as before
  and keep their error messages; a condition that fails that reading for its shape
  (`!(c == 3)`) or is not of those forms (`n < 3`, `c[0] == c[1]`) is an expression. A
  condition the register reader rejects for its meaning (`c[0] && !c[0]`, a value too
  wide for the register) stays an error.
- **Literals** are decimal, `0x` or `0b` integers that fit 64 bits and read as
  `Expr::uint` (the narrowest type, as Qiskit lifts an integer); floating-point
  literals and unary minus are refused. `uint` needs its width (`uint[n]`, 1 to 64).
- **Names.** A variable cannot take the name of a register, gate, constant, keyword or
  `input` parameter; an expression reads a bit register as a whole (`c`) or one bit
  (`c[i]`), never a slice.
- **`switch`.** `x = c;` and `x = c[i];` keep reading a register; any other value is an
  expression (`x = d;`, `x = a + 1;`).
- **Export.** An expression or store may use the whole register `c` or single clbits
  (`ExportError` otherwise, as for `switch`); a condition requiring one clbit to be
  both 0 and 1 is refused because it would read back as an error; a variable name that
  is not a plain identifier or that the program already uses (`c`, `q`, `p<k>`,
  `switch_dummy*`, a gate or keyword) is refused. Operators are written with the
  fewest parentheses (left-associative levels), a literal wider than its narrowest
  type as `uint[w](v)`.

Decisions the execution slice (#215) made:

- The variables live in the `Frames` cursor (`values`, one `u64` per declaration),
  not in the clbit register: a cursor cloned at an outcome-tree branch carries its own
  copy, so the tree, `outcome_average` and the trajectory paths need no new state, and
  the path key stays the register. `Frames::next` takes the register mutably, because a
  `Store` into a clbit or register writes it; `reads_register` is true before a
  `Store`, so queued measurements run first (since #235 the trajectory runs them
  from `Frames::next_with`, right before every read).
- The stabilizer program has `Step::Store(id)` with `Program::stores`, and its cursor
  holds the values the same way.
- A `Store` never reaches a cursor's op loop: `Frames` (and the stabilizer cursor)
  carry it out, so the state-vector, density-matrix and MPS kernels see exactly the
  straight-line ops of the path.
- `Session::apply_on` copies the variable declarations into the mapped circuit.

## Out of scope

- A register or variable shared across `Session::apply` calls.
- Floating-point, angle, `int` (signed) and `duration` variables; unary minus.
- The `for` loop variable (open point 3).
- `Index` expressions (one bit of a value) and bit slicing; Aer does not run them
  either.
- `input` / `output` variables beyond the existing angle parameters.
- Measurement directly into a variable (`u = measure q;`).
- Variables inside a block's own declaration scope (all are circuit-wide).

## Delivery

The PRs follow M11–M14, ordered by what each PR's tests read (`AGENTS.md`):

1. The design (this record).
2. The fixture: `tools/gen_aer_fixtures.py` writes the cases, the evaluator's
   classical traces and the QASM texts.
3. The IR: types, `Var`, `Expr`, `Store`, `push` validation, `declare_var`, and the
   `Condition` / `Switch` extension, with the execution on every backend and the
   fixture tests that need no parser.
4. The OpenQASM 3 parser and `to_qasm3`, and the fixture tests that read Qiskit's
   export text.
5. Python, the guide page and an example.
6. The close-out, then v0.12.0.

## Owner decisions (2026-12-13)

The owner took the proposed answer to each point; the first alternative not taken is
named.

1. **How conditions take an expression.** Keep `Condition { clbits, value }` for
   M11/M12 and add the expression forms beside it: `IfElse` and `While` take a new
   `Condition::Expr` variant, `Switch` a `Value::{Register, Expr}` (the M12
   `clbits` field becomes the `Register` variant). Circuits without expressions keep
   their data and evaluation path. (Not taken: replace `Condition` by an `Expr` of type
   `Bool` everywhere, which is one concept but rewrites every M11/M12 consumer and
   risks the counts-per-seed guarantee; or new ops `IfElseExpr` / `WhileExpr`, which
   duplicate the block machinery.)
2. **Overflow and division.** `Uint` arithmetic wraps modulo `2^n`, `Shr` is logical,
   `Div` rounds toward zero and a zero divisor is `SimError::DivisionByZero`, as in
   D2. Qiskit and Aer define none of it. (Not taken: overflow as an error, which makes
   a counter's last increment a failure; or saturation, which no classical language
   does.)
3. **The `for` loop variable.** Out of M15, because Qiskit 2.6.2 has no way to use it
   in an expression, so there would be neither a reference nor an export to check
   against. The M15 row in `docs/DESIGN.md` drops it. (Not taken: a Q-Core-only
   extension, `for uint[n] i in [a:b]` readable in expressions, which would need its own
   reference and could not be exported to Qiskit.)
4. **Reference plan.** Aer for the quantum segments and for what it can run as it
   stands, the generator's own evaluator for the classical state elsewhere, as in D5.
   (Not taken: waiting for a newer Aer that runs variables, which has no date; or
   analytic checks alone, which cover too few circuits.)
5. **Python expression API.** Operator overloading on `Expr` plus `qcore.expr`
   constructors named as Qiskit's. (Not taken: constructors only, which is closer to
   Qiskit and clumsier to read in a decoder.)
6. **Variables and `Session`.** Not shared across `apply` calls, reset to their
   initial values each time, as the register is today. (Not taken: keep them for the
   life of the session, which is the "shared across `apply`" follow-up and changes
   what a call means.)
